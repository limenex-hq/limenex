from __future__ import annotations

import multiprocessing as mp
import sqlite3
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from queue import Empty

import pytest

from limenex.core.policy import (
    HoldTarget,
    ReservationCheck,
    ReservationRequest,
    ReservationTransitionError,
)
from limenex.core.sqlite_store import SQLiteStateStore
from limenex.core.stores import (
    LocalFileStateStore,
    migrate_json_to_sqlite,
    open_local_state_store,
    recover_migration_provenance,
)


@dataclass
class Clock:
    now: datetime = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now


def _spend(key: str, *, pending: bool = False) -> ReservationRequest:
    return ReservationRequest(
        idempotency_key=key,
        skill_id="finance.spend",
        agent_id="agent",
        argument_identity=b'{"amount":10}',
        targets=(HoldTarget("spend", 10),),
        checks=(
            ReservationCheck(
                "spend",
                "lte",
                0 if pending else 10,
                10,
                "ESCALATE" if pending else "BLOCK",
            ),
        ),
        execution_ttl_seconds=5,
        pending_ttl_seconds=5,
    )


def _ordered_pending(store, request, policy="threshold"):
    observed = store.inspect_checks(request.agent_id, request.checks)
    index = observed.index(False)
    verdict = request.checks[index].breach_verdict
    decision, recorded = store.reserve_ordered(
        request, observed, verdict, index, policy
    )
    assert recorded == policy and decision.pending_id is not None
    assert not decision.replayed
    return decision


def _numeric_admit(store, method, request):
    if method == "reserve_with_policy_history":
        policies = tuple(f"policy-{i}" for i in range(len(request.checks)))
        return store.reserve_with_policy_history(request, policies)[0]
    return getattr(store, method)(request)


@pytest.mark.parametrize(
    "method", ["reserve", "reserve_many", "reserve_with_policy_history"]
)
def test_numeric_admission_rejects_only_fresh_escalation(tmp_path, method):
    path = tmp_path / "state.db"
    store = SQLiteStateStore(path, clock=Clock())
    req = _spend("restricted", pending=True)
    with pytest.raises(
        ValueError, match=r"ESCALATE.*governed skill.*approval or editing"
    ):
        _numeric_admit(store, method, req)
    with sqlite3.connect(path) as db:
        for table in (
            "reservations",
            "targets",
            "events",
            "pending_requests",
            "admission_triggers",
        ):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)

    escalate = req.checks[0]
    block = replace(escalate, breach_verdict="BLOCK")
    blocked = _numeric_admit(store, method, replace(req, checks=(block, escalate)))
    assert blocked.verdict == "BLOCK" and blocked.triggered_check_index == 0
    assert blocked.reservation is None
    allowed = _numeric_admit(
        store, method, replace(req, checks=(replace(escalate, threshold=10),))
    )
    assert allowed.verdict == "ALLOW" and allowed.may_dispatch


@pytest.mark.parametrize(
    "method", ["reserve", "reserve_many", "reserve_with_policy_history"]
)
def test_numeric_replay_of_ordered_escalation(tmp_path, method):
    path = tmp_path / "state.db"
    clock = Clock()
    req = _spend("historical", pending=True)
    first = _ordered_pending(SQLiteStateStore(path, clock=clock), req)
    replay = _numeric_admit(SQLiteStateStore(path, clock=clock), method, req)
    assert replay.verdict == "ESCALATE" and replay.replayed and not replay.may_dispatch
    assert replay.reservation.id == first.reservation.id
    assert replay.pending_id == first.pending_id
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT id FROM reservations").fetchall() == [
            (first.reservation.id,)
        ]
        assert db.execute("SELECT id FROM pending_requests").fetchall() == [
            (first.pending_id,)
        ]


@pytest.mark.parametrize("kind", ["empty", "garbage", "foreign", "unsupported"])
def test_open_rejects_invalid_existing_db_without_modifying_it(tmp_path, kind):
    path = tmp_path / "state.db"
    legacy = tmp_path / "state.json"
    legacy.write_bytes(b'{"spend":{"agent":19}}')

    if kind == "empty":
        path.touch()
    elif kind == "garbage":
        path.write_bytes(b"not a sqlite database")
    elif kind == "foreign":
        db = sqlite3.connect(path)
        try:
            db.execute("CREATE TABLE unrelated (amount INTEGER)")
            db.execute("INSERT INTO unrelated VALUES (19)")
            db.commit()
        finally:
            db.close()
    else:
        SQLiteStateStore(path).record("agent", "spend", 19)
        db = sqlite3.connect(path)
        try:
            db.execute("PRAGMA user_version=999")
        finally:
            db.close()

    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError):
        SQLiteStateStore(path)
    assert path.read_bytes() == before
    assert legacy.read_bytes() == b'{"spend":{"agent":19}}'


def test_recognized_version_with_missing_schema_is_rejected(tmp_path):
    path = tmp_path / "state.db"
    SQLiteStateStore(path)
    db = sqlite3.connect(path)
    try:
        db.execute("DROP INDEX events_usage")
    finally:
        db.close()

    with pytest.raises(sqlite3.DatabaseError, match="schema"):
        SQLiteStateStore(path)


@pytest.mark.parametrize(
    ("pending", "expected_status"),
    [(False, "unknown"), (True, "expired")],
)
def test_rejected_late_settlement_commits_expiry_before_replay(
    tmp_path, pending, expected_status
):
    path = tmp_path / "state.db"
    clock = Clock()
    req = _spend("original", pending=pending)
    store = SQLiteStateStore(path, clock=clock)
    first = _ordered_pending(store, req) if pending else store.reserve(req)
    assert first.reservation is not None
    rid = first.reservation.id
    clock.now = first.reservation.expires_at

    reopened = SQLiteStateStore(path, clock=clock)
    with pytest.raises(ReservationTransitionError):
        reopened.settle(rid)

    # Inspect before replay or sweep: neither may repair a rolled-back expiry
    # and accidentally make this test pass.
    db = sqlite3.connect(path)
    try:
        assert db.execute(
            "SELECT status FROM reservations WHERE id=?", (rid,)
        ).fetchone() == (expected_status,)
        assert db.execute(
            "SELECT kind FROM events WHERE rid=? ORDER BY seq", (rid,)
        ).fetchall() == [("reservation",), (expected_status,)]
        if pending:
            assert db.execute(
                "SELECT status FROM pending_requests WHERE rid=?", (rid,)
            ).fetchone() == ("expired",)
    finally:
        db.close()

    again = SQLiteStateStore(path, clock=clock)
    replay = again.reserve(req)
    assert replay.replayed and not replay.may_dispatch
    assert replay.verdict == first.verdict
    assert replay.reservation is not None
    assert replay.reservation.id == rid
    assert replay.reservation.status == expected_status
    assert again.get("agent", "spend") == 0
    assert again.reserve(_spend("new")).may_dispatch


def test_pruning_preserves_signed_totals_and_cutoff_after_reopen(tmp_path):
    path = tmp_path / "state.db"
    clock = Clock()
    store = SQLiteStateStore(path, clock=clock, retention_seconds={"spend": 60})

    store.record("agent", "spend", 10)
    store.record("agent", "spend", -3)
    store.record("other", "spend", 4)
    store.record("agent", "unpruned", 8)
    clock.now += timedelta(seconds=60)
    store.record("agent", "spend", 2)

    assert store.get("agent", "spend", 60) == 2
    store.sweep_expired()
    store.sweep_expired()

    reopened = SQLiteStateStore(path, clock=clock, retention_seconds={"spend": 600})
    assert reopened.get("agent", "spend") == 9
    assert reopened.get("other", "spend") == 4
    assert reopened.get("agent", "spend", 60) == 2
    assert reopened.get("other", "spend", 60) == 0
    assert reopened.get("agent", "unpruned", 600) == 8

    with pytest.raises(ValueError, match="pruned"):
        reopened.get("agent", "spend", 61)

    request = ReservationRequest(
        "windowed",
        "finance.spend",
        "agent",
        b"one",
        (HoldTarget("spend", 1),),
        (ReservationCheck("spend", "lte", 100, 1, "BLOCK", window_seconds=61),),
    )
    with pytest.raises(ValueError, match="pruned"):
        reopened.reserve(request)


def test_lifetime_read_uses_one_snapshot_across_pruning(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    clock = Clock()
    reader = SQLiteStateStore(path, clock=clock)
    writer = SQLiteStateStore(path, clock=clock, retention_seconds={"spend": 60})
    writer.record("agent", "spend", 10)
    clock.now += timedelta(seconds=61)

    # Commit pruning on an independent connection just as the reader starts
    # its ledger SELECT, after its roll-up SELECT established the snapshot.
    original = reader._connection
    fired = []
    errors = []

    @contextmanager
    def traced_connection():
        with original() as db:

            def trace(statement):
                sql = " ".join(statement.upper().split())
                if not fired and sql.startswith("SELECT") and "FROM EVENTS" in sql:
                    fired.append(True)
                    try:
                        writer.sweep_expired()
                    except Exception as exc:
                        # sqlite3 trace callbacks do not propagate exceptions.
                        errors.append(exc)

            db.set_trace_callback(trace)
            yield db

    monkeypatch.setattr(reader, "_connection", traced_connection)
    assert reader.get("agent", "spend") == 10
    assert fired == [True]
    assert not errors, errors
    assert writer.get("agent", "spend") == 10
    with pytest.raises(ValueError, match="pruned"):
        writer.get("agent", "spend", 62)


def _race_worker(path, key, gate, output):
    try:
        gate.wait(timeout=30)
        store = SQLiteStateStore(path)
        result = store.reserve(_spend_for_race(key))
        rid = result.reservation.id if result.reservation is not None else None
        output.put(("ok", key, result.verdict, rid))
    except Exception:
        output.put(("error", key, traceback.format_exc(), None))


def _spend_for_race(key: str) -> ReservationRequest:
    # Leave enough time for Windows process startup and parent-side verification.
    return replace(_spend(key), execution_ttl_seconds=300)


@pytest.mark.parametrize("preexisting", [False, True], ids=["first-open", "existing"])
@pytest.mark.slow
def test_two_processes_admit_exactly_one_shared_hold(tmp_path, preexisting):
    path = tmp_path / "state.db"
    if preexisting:
        SQLiteStateStore(path)

    ctx = mp.get_context("spawn")
    gate = ctx.Barrier(2)
    output = ctx.Queue()
    children = [
        ctx.Process(target=_race_worker, args=(str(path), key, gate, output))
        for key in ("a", "b")
    ]
    started = []
    rows = []
    try:
        for child in children:
            child.start()
            started.append(child)
        deadline = time.monotonic() + 50
        for _ in started:
            try:
                rows.append(output.get(timeout=max(0.1, deadline - time.monotonic())))
            except Empty:
                pytest.fail(f"Timed out waiting for workers; received {rows!r}")
        for child in started:
            child.join(timeout=10)
            assert child.exitcode == 0
    finally:
        for child in started:
            if child.is_alive():
                child.terminate()
            child.join(timeout=10)
        output.close()
        output.join_thread()

    assert all(row[0] == "ok" for row in rows), rows
    assert sorted(row[2] for row in rows) == ["ALLOW", "BLOCK"]
    _, winner, _, rid = next(row for row in rows if row[2] == "ALLOW")
    assert rid is not None

    reopened = SQLiteStateStore(Path(path))
    replay = reopened.reserve(_spend_for_race(winner))
    assert replay.replayed and not replay.may_dispatch
    assert replay.reservation is not None
    assert replay.reservation.id == rid
    assert reopened.get("agent", "spend") == 0
    reopened.settle(rid)
    assert reopened.get("agent", "spend") == 10


def test_factory_selects_fresh_existing_and_legacy_stores(tmp_path):
    fresh = tmp_path / "fresh"
    store = open_local_state_store(fresh)
    assert isinstance(store, SQLiteStateStore)
    store.record("a", "spend", 3)
    assert open_local_state_store(fresh).get("a", "spend") == 3
    assert not (fresh / "state.json").exists()

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "state.json").write_bytes(b'{"spend":{"a":7}}')
    store = open_local_state_store(legacy)
    assert isinstance(store, LocalFileStateStore)
    assert store.get("a", "spend") == 7
    assert not (legacy / "state.db").exists()


@pytest.mark.parametrize("kind", ["empty", "garbage", "foreign", "unsupported"])
def test_factory_never_falls_back_to_json(tmp_path, kind):
    source = tmp_path / "state.json"
    path = tmp_path / "state.db"
    source.write_bytes(b'{"spend":{"a":11}}')
    if kind == "empty":
        path.touch()
    elif kind == "garbage":
        path.write_bytes(b"not sqlite")
    else:
        if kind == "unsupported":
            SQLiteStateStore(path)
        db = sqlite3.connect(path)
        try:
            db.execute(
                "CREATE TABLE unrelated (id INTEGER)"
                if kind == "foreign"
                else "PRAGMA user_version=999"
            )
        finally:
            db.close()

    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError):
        open_local_state_store(tmp_path)
    assert path.read_bytes() == before
    assert source.read_bytes() == b'{"spend":{"a":11}}'


def test_migration_is_repeatable_after_new_activity(tmp_path):
    source = tmp_path / "state.json"
    path = tmp_path / "state.db"
    raw = b'{\r\n "spend":{"alice":12.5,"bob":-2},"calls":{"alice":3}\r\n}'
    source.write_bytes(raw)

    migrate_json_to_sqlite(source, path)
    assert source.read_bytes() == (tmp_path / "state.json.bak").read_bytes() == raw
    store = open_local_state_store(tmp_path)
    assert isinstance(store, SQLiteStateStore)
    assert store.get("alice", "spend", 3600) == 12.5
    assert store.get("bob", "spend") == -2
    assert store.get("alice", "calls") == 3

    db = sqlite3.connect(path)
    try:
        at = db.execute("SELECT imported_at FROM migrations").fetchone()[0]
        assert db.execute(
            "SELECT DISTINCT usage_at FROM events WHERE kind='settled'"
        ).fetchall() == [(at,)]
    finally:
        db.close()

    store.record("alice", "spend", 4)
    migrate_json_to_sqlite(source, path)
    assert open_local_state_store(tmp_path).get("alice", "spend") == 16.5
    assert LocalFileStateStore(source).get("alice", "spend") == 12.5


def test_empty_json_is_a_completed_migration(tmp_path):
    source = tmp_path / "state.json"
    path = tmp_path / "state.db"
    source.write_bytes(b"{}")
    migrate_json_to_sqlite(source, path)
    migrate_json_to_sqlite(source, path)
    assert isinstance(open_local_state_store(tmp_path), SQLiteStateStore)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"   ",
        b"{",
        b"[]",
        b'{"spend":1}',
        b'{"spend":{"a":true}}',
        b'{"spend":{"a":"10"}}',
        b'{"spend":{"a":NaN}}',
        b'{"spend":{"a":1e999}}',
        b'{"spend":{"a":4,"a":0}}',
    ],
)
def test_invalid_legacy_data_is_not_an_empty_budget(tmp_path, raw):
    source = tmp_path / "state.json"
    path = tmp_path / "state.db"
    source.write_bytes(raw)
    with pytest.raises(ValueError, match="Invalid state file"):
        open_local_state_store(tmp_path)
    with pytest.raises(ValueError, match="Invalid state file"):
        LocalFileStateStore(source).record("a", "spend", 1)
    with pytest.raises(ValueError, match="Invalid state file"):
        migrate_json_to_sqlite(source, path)
    assert source.read_bytes() == (tmp_path / "state.json.bak").read_bytes() == raw
    assert not path.exists()


def test_changed_source_conflicts_with_backup_and_migration_marker(tmp_path):
    source = tmp_path / "state.json"
    path = tmp_path / "state.db"
    backup = tmp_path / "state.json.bak"
    original = b'{"spend":{"a":10}}'
    changed = b'{"spend":{"a":20}}'
    source.write_bytes(original)
    migrate_json_to_sqlite(source, path)
    source.write_bytes(changed)

    with pytest.raises(ValueError, match="Ambiguous"):
        open_local_state_store(tmp_path)
    with pytest.raises(ValueError, match="backup"):
        migrate_json_to_sqlite(source, path)
    assert backup.read_bytes() == original

    backup.unlink()
    with pytest.raises(ValueError, match="different migration"):
        migrate_json_to_sqlite(source, path)
    assert SQLiteStateStore(path).get("a", "spend") == 10
    assert source.read_bytes() == changed


def test_released_key_makes_destination_nonempty(tmp_path):
    source = tmp_path / "state.json"
    path = tmp_path / "state.db"
    source.write_bytes(b'{"spend":{"agent":5}}')
    store = SQLiteStateStore(path)
    admitted = store.reserve(_spend_for_race("old-key"))
    store.release(admitted.reservation.id)
    assert store.get("agent", "spend") == 0

    with pytest.raises(ValueError, match="Ambiguous"):
        open_local_state_store(tmp_path)
    with pytest.raises(ValueError, match="unused destination"):
        migrate_json_to_sqlite(source, path)
    assert store.reserve(_spend_for_race("old-key")).reservation.status == "released"


def test_failed_import_rolls_back_balances_keys_and_marker(tmp_path, monkeypatch):
    source = tmp_path / "state.json"
    path = tmp_path / "state.db"
    raw = b'{"spend":{"a":3,"b":4}}'
    source.write_bytes(raw)
    original_admit = SQLiteStateStore._admit
    seen = []

    def interrupted(self, db, request, now):
        seen.append(request.agent_id)
        if len(seen) == 2:
            raise RuntimeError("interrupted import")
        return original_admit(self, db, request, now)

    with monkeypatch.context() as patch:
        patch.setattr(SQLiteStateStore, "_admit", interrupted)
        with pytest.raises(RuntimeError, match="interrupted import"):
            migrate_json_to_sqlite(source, path)

    assert seen == ["a", "b"]
    db = sqlite3.connect(path)
    try:
        for table in ("migrations", "reservations", "targets", "events"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)
    finally:
        db.close()
    with pytest.raises(ValueError, match="Ambiguous"):
        open_local_state_store(tmp_path)
    assert source.read_bytes() == (tmp_path / "state.json.bak").read_bytes() == raw

    migrate_json_to_sqlite(source, path)
    migrated = open_local_state_store(tmp_path)
    assert migrated.get("a", "spend") == 3
    assert migrated.get("b", "spend") == 4


def test_cancellation_total_is_invariant_across_pruning_and_reopen(tmp_path):
    path = tmp_path / "state.db"
    clock = Clock()
    store = SQLiteStateStore(path, clock=clock, retention_seconds={"spend": 10})
    store.record("a", "spend", 1e16)
    clock.now += timedelta(seconds=1)
    store.record("a", "spend", -1e16)
    clock.now += timedelta(seconds=1)
    store.record("a", "spend", 1)
    assert store.get("a", "spend") == 1

    clock.now += timedelta(seconds=8)
    for remaining in (2, 1, 0):
        store.sweep_expired()
        db = sqlite3.connect(path)
        try:
            assert (
                db.execute(
                    "SELECT COUNT(*) FROM events WHERE kind='settled'"
                ).fetchone()[0]
                == remaining
            )
        finally:
            db.close()
        assert store.get("a", "spend") == 1
        store = SQLiteStateStore(path, clock=clock, retention_seconds={"spend": 10})
        assert store.get("a", "spend") == 1
        clock.now += timedelta(seconds=1)


def test_legacy_overflow_preserves_last_valid_snapshot(tmp_path):
    path = tmp_path / "state.json"
    store = LocalFileStateStore(path)
    store.record("a", "spend", 1e308)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="finite"):
        store.record("a", "spend", 1e308)
    assert path.read_bytes() == before
    assert LocalFileStateStore(path).get("a", "spend") == 1e308


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan"), True])
def test_invalid_legacy_increment_leaves_snapshot_untouched(tmp_path, value):
    path = tmp_path / "state.json"
    store = LocalFileStateStore(path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="finite"):
        store.record("a", "spend", value)
    assert path.read_bytes() == before


@pytest.mark.parametrize("bad", [2**53 + 1, -(2**53 + 1)])
def test_lossy_json_integer_cannot_be_migrated(tmp_path, bad):
    source = tmp_path / "state.json"
    path = tmp_path / "state.db"
    raw = ('{"spend":{"valid":3,"bad":%d}}' % bad).encode("ascii")
    source.write_bytes(raw)

    with pytest.raises(ValueError, match="exactly representable"):
        migrate_json_to_sqlite(source, path)
    assert source.read_bytes() == (tmp_path / "state.json.bak").read_bytes() == raw
    assert not path.exists()

    with pytest.raises(ValueError, match="exactly representable"):
        LocalFileStateStore(source).get("bad", "spend")


def test_exact_large_json_integer_migrates_without_rounding(tmp_path):
    source = tmp_path / "state.json"
    path = tmp_path / "state.db"
    source.write_bytes(b'{"spend":{"agent":9223372036854775808}}')
    migrate_json_to_sqlite(source, path)
    store = SQLiteStateStore(path)
    assert store.get("agent", "spend") == 2**63
    probe = ReservationRequest(
        "probe",
        "finance.spend",
        "agent",
        b"probe",
        (HoldTarget("spend", 0),),
        (ReservationCheck("spend", "lte", 2**63 - 1, 0, "BLOCK"),),
    )
    assert store.reserve(probe).verdict == "BLOCK"


def test_lossy_legacy_increment_preserves_snapshot(tmp_path):
    source = tmp_path / "state.json"
    store = LocalFileStateStore(source)
    store.record("agent", "spend", 3)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="exactly representable"):
        store.record("agent", "spend", 2**53 + 1)
    assert source.read_bytes() == before


@pytest.mark.parametrize("pending", [False, True])
def test_inspection_excludes_due_holds_without_expiring_them(tmp_path, pending):
    path = tmp_path / "state.db"
    clock = Clock()
    store = SQLiteStateStore(path, clock=clock)
    store.record("agent", "spend", 40)
    check = ReservationCheck("spend", "lte", 50, 1, "BLOCK")
    request = replace(
        _spend("hold", pending=pending),
        checks=(
            ReservationCheck(
                "spend",
                "lte",
                0 if pending else 50,
                10,
                "ESCALATE" if pending else "BLOCK",
            ),
        ),
    )
    decision = _ordered_pending(store, request) if pending else store.reserve(request)
    hold = decision.reservation
    assert store.inspect_checks("agent", (check,)) == (False,)
    clock.now = hold.expires_at
    assert store.inspect_checks("agent", (check,)) == (True,)
    with sqlite3.connect(path) as db:
        assert db.execute(
            "SELECT status FROM reservations WHERE id=?", (hold.id,)
        ).fetchone() == (hold.status,)
        if pending:
            assert db.execute(
                "SELECT status FROM pending_requests WHERE rid=?", (hold.id,)
            ).fetchone() == ("pending",)
        assert db.execute(
            "SELECT kind FROM events WHERE rid=?", (hold.id,)
        ).fetchall() == [("reservation",)]


def test_zero_target_unknown_evidence_survives_reopen(tmp_path):
    path = tmp_path / "state.db"
    clock = Clock()
    store = SQLiteStateStore(path, clock=clock)
    req = ReservationRequest("key", "call", "agent", b"args", (), ())
    hold = store.reserve_many(req).reservation
    clock.now = hold.expires_at
    for _ in range(2):
        reopened = SQLiteStateStore(path, clock=clock)
        decision, policy = reopened.lookup_call("key", "call", "agent", b"args")
        assert decision.reservation.id == hold.id
        assert decision.reservation.status == "unknown"
        assert not decision.may_dispatch and policy is None
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT rid FROM unknown_outcomes").fetchall() == [(hold.id,)]
        assert db.execute("SELECT COUNT(*) FROM events").fetchone() == (0,)


def test_lookup_retains_original_policy(tmp_path):
    path = tmp_path / "state.db"
    req = _spend("historical", pending=True)
    store = SQLiteStateStore(path)
    original = _ordered_pending(store, req, '{"threshold":0}')
    reopened = SQLiteStateStore(path)
    replay, policy = reopened.lookup_call(
        req.idempotency_key, req.skill_id, req.agent_id, req.argument_identity
    )
    assert replay.reservation.id == original.reservation.id
    assert replay.replayed and policy == '{"threshold":0}'


def test_upgrade_preserves_prior_tables_and_rolls_back_failed_ddl(
    tmp_path, monkeypatch
):
    from limenex.core import sqlite_store as module

    path = tmp_path / "state.db"
    source = tmp_path / "state.json"
    source.write_text('{"spend":{"agent":40}}', encoding="utf-8")
    migrate_json_to_sqlite(source, path)
    store = SQLiteStateStore(path)
    hold = _ordered_pending(store, _spend("pending", pending=True)).reservation
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE pending_requests")
        db.execute("DROP TABLE imported_reservations")
        db.execute("DROP TABLE migration_provenance")
        db.execute("DROP TABLE admission_triggers")
        db.execute("DROP TABLE unknown_outcomes")
        db.execute("PRAGMA user_version=2")
        tables = (
            "reservations",
            "targets",
            "events",
            "rollups",
            "cutoffs",
            "migrations",
        )

        def contents():
            return [
                db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                for table in tables
            ]

        baseline = contents()
        with monkeypatch.context() as m:
            m.setattr(module, "_ADDITIONS", (module._ADDITIONS[0], "INVALID DDL"))
            with pytest.raises(sqlite3.DatabaseError):
                SQLiteStateStore(path)
        assert db.execute("PRAGMA user_version").fetchone() == (2,)
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='admission_triggers'"
        ).fetchall()
        assert contents() == baseline
        reopened = SQLiteStateStore(path)
        assert contents() == baseline
        assert reopened.get("agent", "spend") == 40
        replay = reopened.reserve(_spend("pending", pending=True))
        assert replay.replayed and replay.reservation.id == hold.id


def _legacy_import(path, source, raw):
    source.write_bytes(raw)
    migrate_json_to_sqlite(source, path)
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE pending_requests")
        db.execute("DROP TABLE imported_reservations")
        db.execute("DROP TABLE migration_provenance")
        db.execute("PRAGMA user_version=3")


def _ledger(path):
    with sqlite3.connect(path) as db:
        return [
            db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
            for table in (
                "reservations",
                "targets",
                "events",
                "rollups",
                "cutoffs",
                "migrations",
                "admission_triggers",
                "unknown_outcomes",
            )
        ]


def test_provenance_upgrade_rollback(tmp_path, monkeypatch):
    from limenex.core import sqlite_store as module

    path, source = tmp_path / "state.db", tmp_path / "state.json"
    _legacy_import(path, source, b'{"spend":{"a":5}}')
    before = _ledger(path)
    with monkeypatch.context() as m:
        m.setattr(module, "_PROVENANCE_DDL", (*module._PROVENANCE_DDL, "INVALID DDL"))
        with pytest.raises(sqlite3.DatabaseError):
            SQLiteStateStore(path)
    assert _ledger(path) == before
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (3,)
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name IN ('migration_provenance','imported_reservations')"
        ).fetchall()
    assert SQLiteStateStore(path).get("a", "spend") == 5
    assert _ledger(path) == before
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT state FROM migration_provenance").fetchone() == (
            "unresolved",
        )


def test_recovery_collision_and_backup_selection(tmp_path):
    import hashlib

    from limenex.core.stores import _source_identity

    source, path = tmp_path / "state.json", tmp_path / "state.db"
    backup = tmp_path / "state.json.bak"
    raw = b'{"spend":{"a":5}}'
    source.write_bytes(raw)
    backup.write_bytes(raw)
    clock = Clock()
    store = SQLiteStateStore(path, clock=clock, retention_seconds={"spend": 60})
    store._import_snapshot(
        _source_identity(source), hashlib.sha256(raw).hexdigest(), {"spend": {"a": 5}}
    )
    direct = ReservationRequest(
        "real", "migration", "a", b"", (HoldTarget("spend", 5),), ()
    )
    rid = store.reserve(direct).reservation.id
    store.settle(rid)
    clock.now += timedelta(seconds=61)
    store.sweep_expired()
    with sqlite3.connect(path) as db:
        expected = db.execute("SELECT rid FROM imported_reservations").fetchall()
        assert len(expected) == 1 and expected[0] != (rid,)
        db.execute("DROP TABLE pending_requests")
        db.execute("DROP TABLE imported_reservations")
        db.execute("DROP TABLE migration_provenance")
        db.execute("PRAGMA user_version=3")
    changed = b'{"spend":{"a":999}}'
    source.write_bytes(changed)
    SQLiteStateStore(path)
    with pytest.raises(ValueError, match="Ambiguous"):
        open_local_state_store(tmp_path)
    before = _ledger(path)
    for _ in range(2):
        recover_migration_provenance(path, backup)
        assert SQLiteStateStore(path).get("a", "spend") == 10
    with pytest.raises(ValueError, match="digest"):
        recover_migration_provenance(path, source)
    with sqlite3.connect(path) as db:
        assert (
            db.execute("SELECT rid FROM imported_reservations").fetchall() == expected
        )
        assert db.execute(
            "SELECT COUNT(*) FROM reservations WHERE status='settled' AND id NOT IN (SELECT rid FROM imported_reservations)"
        ).fetchone() == (1,)
    assert _ledger(path) == before
    assert source.read_bytes() == changed and backup.read_bytes() == raw
    with pytest.raises(ValueError, match="Ambiguous"):
        open_local_state_store(tmp_path)


def test_recovery_transaction_rollback(tmp_path, monkeypatch):
    path, source = tmp_path / "state.db", tmp_path / "state.json"
    _legacy_import(path, source, b'{"spend":{"a":5,"b":6}}')
    with pytest.raises(sqlite3.DatabaseError):
        recover_migration_provenance(path, source)
    SQLiteStateStore(path)
    before = _ledger(path)
    connect = sqlite3.connect

    def interrupted(*args, **kwargs):
        db = connect(*args, **kwargs)

        def authorize(op, table, column, schema, cause):
            if op == sqlite3.SQLITE_UPDATE and table == "migration_provenance":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(authorize)
        return db

    with monkeypatch.context() as m:
        m.setattr(sqlite3, "connect", interrupted)
        with pytest.raises(sqlite3.DatabaseError):
            recover_migration_provenance(path, source)
    assert _ledger(path) == before
    with sqlite3.connect(path) as db:
        assert not db.execute("SELECT rid FROM imported_reservations").fetchall()
        assert db.execute("SELECT state FROM migration_provenance").fetchone() == (
            "unresolved",
        )
    recover_migration_provenance(path, source)


def test_recovery_rejects_mismatched_prefix(tmp_path):
    path, source = tmp_path / "state.db", tmp_path / "state.json"
    _legacy_import(path, source, b'{"spend":{"a":5}}')
    SQLiteStateStore(path)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE targets SET amount=6")
    with pytest.raises(ValueError, match="prefix"):
        recover_migration_provenance(path, source)
    with sqlite3.connect(path) as db:
        assert not db.execute("SELECT rid FROM imported_reservations").fetchall()
        assert db.execute("SELECT state FROM migration_provenance").fetchone() == (
            "unresolved",
        )


def test_empty_recovery_requires_existing_database_and_evidence(tmp_path):
    path, source = tmp_path / "state.db", tmp_path / "state.json"
    source.write_bytes(b"{}")
    with pytest.raises(sqlite3.OperationalError):
        recover_migration_provenance(path, source)
    assert not path.exists()
    SQLiteStateStore(path)
    with pytest.raises(ValueError, match="one recorded migration"):
        recover_migration_provenance(path, source)
    _legacy_import(path, source, b"{}")
    SQLiteStateStore(path)
    with pytest.raises(FileNotFoundError):
        recover_migration_provenance(path, tmp_path / "missing")
    recover_migration_provenance(path, source)
    with sqlite3.connect(path) as db:
        assert not db.execute("SELECT rid FROM imported_reservations").fetchall()
        assert db.execute("SELECT state FROM migration_provenance").fetchone() == (
            "verified",
        )

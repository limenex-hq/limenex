import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction

import pytest

from limenex.core import sqlite_store as module
from limenex.core.engine import _identity_bytes
from limenex.core.policy import (
    HoldTarget,
    ReservationCheck,
    ReservationRequest,
    ReservationTransitionError,
)
from limenex.core.sqlite_store import SQLiteStateStore

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
ARGS = {"items": [("dict", {"tuple": [1, True]})]}


def request():
    return ReservationRequest(
        idempotency_key="job",
        skill_id="charge",
        agent_id="alice",
        argument_identity=_identity_bytes(ARGS),
        targets=(HoldTarget("spend", 10),),
        checks=(ReservationCheck("spend", "lte", 0, 10, "ESCALATE"),),
        pending_ttl_seconds=5,
    )


@pytest.fixture
def linked(tmp_path):
    path = tmp_path / "state.db"
    clock = [START]
    store = SQLiteStateStore(path, clock=lambda: clock[0])
    req = request()
    with store._transaction(write=True) as db:
        decision = store._admit(db, req, store._now())
        hold = decision.reservation
        pid = store._create_pending(
            db,
            rid=hold.id,
            skill_id=req.skill_id,
            argument_identity=req.argument_identity,
            proposed_amount=10,
            totals_before=[],
            triggered_by="spend-limit",
        )
    return path, clock, store, hold, pid


def statuses(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(
            "SELECT r.status,p.status FROM reservations r "
            "JOIN pending_requests p ON p.rid=r.id"
        ).fetchone()


@pytest.mark.parametrize("first", ["get", "default-list", "expired-list"])
def test_inspection_first_at_deadline(linked, first):
    path, clock, store, hold, pid = linked
    clock[0] = hold.expires_at - timedelta(microseconds=1)
    original = store.get_pending(pid)
    assert original.status == "pending"
    assert original.kwargs == ARGS
    assert original.targets == {"spend": 10}
    assert original.approved_exemptions == ()
    assert store.list_pending(agent_id="bob") == []
    assert store.get_pending("missing") is None

    clock[0] = hold.expires_at
    if first == "get":
        assert store.get_pending(pid).status == "expired"
    elif first == "default-list":
        assert store.list_pending() == []
    else:
        assert [p.id for p in store.list_pending(status="expired")] == [pid]

    assert store.get_pending(pid).status == "expired"
    assert store.list_pending() == []
    assert [p.id for p in store.list_pending("alice", "expired")] == [pid]
    assert statuses(path) == ("pending", "pending")
    assert store.expire_pending() == 1
    assert store.expire_pending() == 0
    assert statuses(path) == ("expired", "expired")


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_direct_release_at_deadline(linked, offset):
    path, clock, store, hold, pid = linked
    clock[0] = hold.expires_at + timedelta(microseconds=offset)
    if offset < 0:
        store.release(hold.id)
        clock[0] = hold.expires_at
        store.release(hold.id)
        expected = ("released", "rejected")
    else:
        for _ in range(2):
            with pytest.raises(ReservationTransitionError):
                store.release(hold.id)
        expected = ("expired", "expired")

    reopened = SQLiteStateStore(path, clock=lambda: clock[0])
    assert statuses(path) == expected
    assert reopened.get_pending(pid).status == expected[1]
    assert reopened.get("alice", "spend") == 0
    assert reopened.expire_pending() == 0


def test_replay_persists_paired_expiry(linked):
    path, clock, store, hold, pid = linked
    clock[0] = hold.expires_at
    replay, _ = store.lookup_call("job", "charge", "alice", _identity_bytes(ARGS))
    assert replay.replayed and replay.reservation.id == hold.id
    assert statuses(path) == ("expired", "expired")
    assert store.get_pending(pid).status == "expired"
    assert store.expire_pending() == 0


@pytest.mark.asyncio
async def test_pending_upgrade_rolls_back_then_retries(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    kwargs = {"amount": 10}
    req = replace(request(), argument_identity=_identity_bytes(kwargs))
    historical_policy = json.dumps(
        {
            "dimension": "spend",
            "operator": "lte",
            "value": 0,
            "param": "amount",
            "breach_verdict": "ESCALATE",
            "stateful": True,
            "values": None,
            "window": None,
            "velocity_count": None,
            "velocity_window": None,
            "reservation_ttl_seconds": None,
        },
        sort_keys=True,
        allow_nan=False,
    )
    rid = "historical-hold"
    created = module._micros(START)
    expires = created + 5_000_000

    def snapshot(db):
        schema = db.execute(
            "SELECT type,name,sql FROM sqlite_master ORDER BY type,name"
        ).fetchall()
        hold = db.execute("SELECT * FROM reservations").fetchall()
        targets = db.execute("SELECT * FROM targets").fetchall()
        return schema, hold, targets

    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        for statement in module._SCHEMA_V4:
            db.execute(statement)
        db.execute(f"PRAGMA application_id={module._APPLICATION_ID}")
        db.execute("PRAGMA user_version=4")
        db.execute(
            "INSERT INTO reservations "
            "(id,idem_key,agent,identity,verdict,trigger_idx,created,expires,status) "
            "VALUES (?,?,?,?,'ESCALATE',0,?,?,'pending')",
            (rid, "job", "alice", module._identity(req), created, expires),
        )
        db.execute("INSERT INTO targets VALUES (?,0,'spend',10)", (rid,))
        db.execute(
            "INSERT INTO admission_triggers VALUES (?,?)", (rid, historical_policy)
        )
        db.commit()
        baseline = snapshot(db)

    with monkeypatch.context() as patch:
        patch.setattr(module, "_PENDING_DDL", (module._PENDING_DDL[0], "INVALID DDL"))
        with pytest.raises(sqlite3.DatabaseError):
            SQLiteStateStore(path, clock=lambda: START)

    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (4,)
        assert snapshot(db) == baseline

    store = SQLiteStateStore(path, clock=lambda: START)
    decision, policy = store.lookup_call(
        "job", "charge", "alice", req.argument_identity
    )
    assert decision.replayed and decision.reservation.id == rid
    assert decision.reservation.status == "pending"
    assert decision.reservation.expires_at == START + timedelta(seconds=5)
    assert policy == historical_policy and decision.pending_id is None
    _, engine = runtime(path, [])
    replay = await engine.evaluate_and_reserve(
        "charge", "alice", kwargs, idempotency_key="job"
    )
    assert replay.replayed and not replay.may_dispatch
    assert replay.verdict == "ESCALATE" and replay.reservation_status == "pending"
    assert replay.reservation_id == rid and replay.pending_id is None
    assert replay.triggered_by.dimension == "spend" and replay.triggered_by.value == 0
    assert store.list_pending() == []
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (6,)
        assert db.execute("SELECT COUNT(*) FROM pending_requests").fetchone() == (0,)


@pytest.mark.asyncio
async def test_async_pending_inspection_and_explicit_expiry(linked):
    path, clock, store, hold, pid = linked
    assert (await store.aget_pending(pid)).id == pid
    assert await store.aget_pending("missing") is None
    assert [r.id for r in await store.alist_pending("alice")] == [pid]
    assert await store.alist_pending("bob") == []

    clock[0] = hold.expires_at
    assert await store.alist_pending() == []
    assert (await store.aget_pending(pid)).status == "expired"
    assert statuses(path) == ("pending", "pending")
    assert await store.aexpire_pending(now=clock[0]) == 1
    assert await store.aexpire_pending() == 0
    assert statuses(path) == ("expired", "expired")


def test_terminal_request_cannot_be_reopened_or_resolved_again(linked):
    path, _, store, hold, pid = linked
    store.release(hold.id)
    for status in ("pending", "approved", "expired", "superseded"):
        with closing(sqlite3.connect(path)) as db:
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(
                    "UPDATE pending_requests SET status=? WHERE id=?", (status, pid)
                )
    assert store.get_pending(pid).status == "rejected"


def yaml_policy(tmp_path, rule):
    import yaml

    from limenex.core.policy_store import LocalFilePolicyStore

    path = tmp_path / "policies.yaml"
    path.write_text(yaml.safe_dump({"charge": {"policies": [rule]}}), encoding="utf-8")
    return LocalFilePolicyStore(path).get("charge").policies[0]


@pytest.mark.parametrize(
    "rule",
    [
        {
            "type": "deterministic",
            "dimension": "spend",
            "operator": "lte",
            "value": 10,
            "param": "amount",
            "breach_verdict": "ESCALATE",
        },
        {
            "type": "deterministic",
            "dimension": "recipient",
            "operator": "in",
            "values": ["alice"],
            "param": "recipient",
            "breach_verdict": "ESCALATE",
        },
        {"type": "semantic", "rule": "Manual review", "verdict_ceiling": "ESCALATE"},
    ],
)
def test_yaml_escalation_ttl_optional_and_explicit(tmp_path, rule):
    assert yaml_policy(tmp_path, rule).escalation_ttl_seconds is None
    policy = yaml_policy(tmp_path, {**rule, "escalation_ttl_seconds": 19})
    assert policy.escalation_ttl_seconds == 19


@pytest.mark.parametrize("value", [None, False, 0, -1, 1.5, "17", 2_147_483_648])
def test_yaml_rejects_invalid_escalation_ttl(tmp_path, value):
    rule = {
        "type": "semantic",
        "rule": "Manual review",
        "verdict_ceiling": "ESCALATE",
        "escalation_ttl_seconds": value,
    }
    with pytest.raises(ValueError, match="escalation_ttl_seconds"):
        yaml_policy(tmp_path, rule)


@pytest.mark.asyncio
async def test_multitarget_pending_records_only_reached_checks(tmp_path):
    from limenex.core.policy import DeterministicPolicy

    rules = [
        DeterministicPolicy("spend", "lte", 0, "amount", "ESCALATE"),
        DeterministicPolicy("items", "lte", 100, "quantity", "BLOCK"),
    ]
    store, engine = runtime(tmp_path / "state.db", rules)
    result = await engine.evaluate_and_reserve(
        "charge", "alice", {"amount": 5, "quantity": 2}, idempotency_key="multi"
    )
    record = store.get_pending(result.pending_id)
    assert record.targets == {"spend": 5, "items": 2}
    assert record.proposed_amount is None
    assert record.totals_before == [
        {
            "dimension": "spend",
            "window_seconds": None,
            "metric": "amount",
            "lower": 0,
            "upper": 0,
        }
    ]


@pytest.mark.asyncio
async def test_allow_and_block_never_create_pending_requests(tmp_path):
    from limenex.core.policy import DeterministicPolicy

    path = tmp_path / "state.db"
    _, engine = runtime(
        path,
        [DeterministicPolicy("spend", "lte", 10, "amount", "BLOCK")],
    )
    for key, amount, verdict in (("allow", 5, "ALLOW"), ("block", 10, "BLOCK")):
        result = await engine.evaluate_and_reserve(
            "charge", "alice", {"amount": amount}, idempotency_key=key
        )
        assert result.verdict == verdict
        assert result.pending_id is None
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM pending_requests").fetchone() == (0,)


def runtime(path, policies, *, evaluator=None):
    from types import SimpleNamespace

    from limenex.core.engine import PolicyEngine

    store = SQLiteStateStore(path, clock=lambda: START)
    config = SimpleNamespace(policies=policies)
    engine = PolicyEngine({"charge": config}, store, llm_evaluator=evaluator)
    return store, engine


@pytest.mark.asyncio
async def test_commit_captures_signed_bounds_count_and_original_call(tmp_path):
    from limenex.core.policy import DeterministicPolicy

    path = tmp_path / "state.db"
    amount = DeterministicPolicy(
        "spend",
        "lte",
        100,
        "amount",
        "BLOCK",
        window="1h",
        velocity_count=10,
        velocity_window="1h",
    )
    escalation = DeterministicPolicy(
        "manual",
        "lte",
        0,
        "amount",
        "ESCALATE",
        stateful=False,
        escalation_ttl_seconds=17,
    )
    store, engine = runtime(path, [amount, escalation])
    store.record("alice", "spend", 40)
    for key, value in (("debit", 10), ("credit", -5)):
        hold = store.reserve_many(
            ReservationRequest(
                key,
                "other",
                "alice",
                b"args",
                (HoldTarget("spend", value),),
                checks=(),
            )
        )
        assert hold.may_dispatch

    kwargs = {"amount": 2, "metadata": ARGS}
    advisory = await engine.evaluate("charge", "alice", kwargs)
    assert advisory.verdict == "ESCALATE" and advisory.pending_id is None
    assert store.list_pending() == []

    result = await engine.evaluate_and_reserve(
        "charge", "alice", kwargs, idempotency_key="review"
    )
    assert result.verdict == "ESCALATE" and not result.may_dispatch
    assert result.pending_id and result.reservation_id
    reopened = SQLiteStateStore(path, clock=lambda: START)
    record = reopened.get_pending(result.pending_id)
    assert record.reservation_id == result.reservation_id
    assert record.kwargs == kwargs
    assert record.targets == {"spend": 2}
    assert record.proposed_amount == 2
    assert record.expires_at - record.created_at == timedelta(seconds=17)
    assert record.totals_before == [
        {
            "dimension": "spend",
            "window_seconds": 3600,
            "metric": "amount",
            "lower": 35,
            "upper": 50,
        },
        {
            "dimension": "spend",
            "window_seconds": 3600,
            "metric": "call_count",
            "count": 3,
        },
    ]
    replay = await engine.evaluate_and_reserve(
        "charge", "alice", kwargs, idempotency_key="review"
    )
    assert replay.replayed and replay.pending_id == result.pending_id
    assert reopened.list_pending() == [record]


@pytest.mark.asyncio
async def test_pending_insert_failure_rolls_back_whole_admission(tmp_path, monkeypatch):
    from limenex.core.policy import DeterministicPolicy

    path = tmp_path / "state.db"
    policy = DeterministicPolicy("spend", "lte", 0, "amount", "ESCALATE")
    store, engine = runtime(path, [policy])
    original = store._create_pending

    def fail_after_insert(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("injected after pending insert")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_create_pending", fail_after_insert)
        with pytest.raises(RuntimeError, match="injected after pending insert"):
            await engine.evaluate_and_reserve(
                "charge", "alice", {"amount": 1}, idempotency_key="retry"
            )

    with closing(sqlite3.connect(path)) as db:
        for table in (
            "reservations",
            "targets",
            "events",
            "admission_triggers",
            "pending_requests",
        ):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)

    reopened, engine = runtime(path, [policy])
    retry = await engine.evaluate_and_reserve(
        "charge", "alice", {"amount": 1}, idempotency_key="retry"
    )
    assert not retry.replayed and retry.pending_id
    assert [r.id for r in reopened.list_pending()] == [retry.pending_id]


@pytest.mark.asyncio
async def test_semantic_escalation_without_targets(tmp_path):
    from limenex.core.engine import EscalationRequired
    from limenex.core.policy import SemanticPolicy

    store, engine = runtime(
        tmp_path / "state.db",
        [SemanticPolicy("Manual approval required")],
        evaluator=lambda *_: "ESCALATE",
    )

    async def action(agent_id, args):
        pytest.fail("A pending call must not dispatch.")

    returning = engine.governed("charge", raise_on={"BLOCK"})(action)
    raising = engine.governed("charge")(action)
    with engine.idempotency_key("request"):
        result = await returning("alice", ARGS)
    with engine.idempotency_key("request"), pytest.raises(EscalationRequired) as caught:
        await raising("alice", ARGS)

    assert caught.value.result.replayed
    assert caught.value.result.pending_id == result.pending_id
    record = store.get_pending(result.pending_id)
    assert record.targets == {} and record.proposed_amount is None
    assert record.kwargs == {"agent_id": "alice", "args": ARGS}
    assert record.totals_before == []
    assert record.expires_at - record.created_at == timedelta(days=1)


def test_pending_cutoff_does_not_expire_an_inflight_execution(linked):
    path, clock, store, pending, pid = linked
    active = store.reserve_many(
        ReservationRequest(
            "inflight", "charge", "alice", b"args", (HoldTarget("other", 7),), ()
        )
    ).reservation
    cutoff = active.expires_at + timedelta(seconds=1)
    assert clock[0] == START < pending.expires_at < active.expires_at < cutoff
    assert store.expire_pending(now=cutoff) == 1
    assert statuses(path) == ("expired", "expired")
    assert store.get_pending(pid).status == "expired"
    assert store.expire_pending(now=cutoff) == 0
    store.settle(active.id)
    assert store.get("alice", "other") == 7


@pytest.mark.asyncio
async def test_fractional_bound_survives_reopen(tmp_path):
    from limenex.core.policy import DeterministicPolicy

    path = tmp_path / "state.db"
    store, engine = runtime(
        path, [DeterministicPolicy("spend", "lte", 1, "amount", "ESCALATE")]
    )
    store.record("alice", "spend", 1.0)
    store.reserve_many(
        ReservationRequest(
            "tiny", "other", "alice", b"args", (HoldTarget("spend", 2**-54),), ()
        )
    )
    result = await engine.evaluate_and_reserve(
        "charge", "alice", {"amount": 0}, idempotency_key="review"
    )
    assert result.verdict == "ESCALATE"
    reopened = SQLiteStateStore(path, clock=lambda: START)
    (observation,) = reopened.get_pending(result.pending_id).totals_before
    assert observation["lower"] == 1
    upper = observation["upper"]
    assert isinstance(upper, str)
    assert Fraction(upper) == 1 + Fraction(1, 2**54)


@pytest.fixture
def bound(tmp_path):
    clock = [START]
    path = tmp_path / "resolve.db"
    store = SQLiteStateStore(path, clock=lambda: clock[0])
    req = replace(request(), pending_ttl_seconds=86400)
    decision, _ = store.reserve_ordered(
        req,
        (False,),
        "ESCALATE",
        0,
        "rule",
        binding_id="billing:v1",
        selector="stripe",
        occurrence_id="A",
    )
    return path, clock, store, req, decision.pending_id


def activate(store, pid, req):
    return store._resolve_pending(
        pid, "approve", request=req, expected=(False,), verdict="ALLOW"
    )


def test_approval_claim_has_one_winner_and_protects_capacity(bound):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path, clock, store, req, pid = bound
    barrier = Barrier(2)

    def claim():
        peer = SQLiteStateStore(path, clock=lambda: clock[0])
        barrier.wait(timeout=5)
        try:
            return activate(peer, pid, req).status
        except ReservationTransitionError:
            return "lost"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: claim(), range(2))) == ["approved", "lost"]
    probe = replace(
        req,
        idempotency_key="probe",
        checks=(replace(req.checks[0], threshold=10, breach_verdict="BLOCK"),),
    )
    assert store.reserve_many(probe).verdict == "BLOCK"
    store.settle(store.get_pending(pid).reservation_id)
    assert store.get("alice", "spend") == 10


@pytest.mark.parametrize("drift", ["target", "amount_window", "count_window"])
def test_approval_refuses_unrepresentable_hold(bound, drift):
    path, clock, store, req, pid = bound
    if drift == "target":
        changed = replace(req, targets=req.targets + (HoldTarget("items", 1),))
    else:
        clock[0] += timedelta(hours=1)
        check = replace(req.checks[0], window_seconds=3600)
        if drift == "count_window":
            check = replace(check, metric="call_count", comparison_delta=1, threshold=1)
        changed = replace(req, checks=(check,))
    observed = store._inspect_resolution(store.get_pending(pid), changed.checks)
    with pytest.raises(ReservationTransitionError, match="represent"):
        store._resolve_pending(
            pid, "approve", request=changed, expected=observed, verdict="ALLOW"
        )
    peer = SQLiteStateStore(path, clock=lambda: clock[0])
    assert peer.get_pending(pid).status == "pending"
    check = changed.checks[0]
    if drift == "target":
        check = replace(check, dimension="items", threshold=10)
    elif drift == "amount_window":
        check = replace(check, threshold=10)
    probe = replace(
        req,
        idempotency_key="probe",
        targets=(HoldTarget(check.dimension, 10),),
        checks=(check,),
    )
    assert peer.reserve_many(probe).may_dispatch


@pytest.mark.parametrize("ttl", [30, 172800])
def test_successor_deadline_and_atomic_rollback(bound, monkeypatch, ttl):
    path, clock, store, req, pid = bound
    clock[0] += timedelta(seconds=1)
    kwargs = dict(
        request=replace(req, pending_ttl_seconds=ttl),
        expected=(False,),
        verdict="ESCALATE",
        trigger=1,
        policy="second",
        occurrence_id="B",
        exemptions=("A",),
    )
    create = store._create_pending

    def fail(*args, **kw):
        create(*args, **kw)
        raise RuntimeError("after successor insert")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_create_pending", fail)
        with pytest.raises(RuntimeError, match="after successor"):
            store._resolve_pending(pid, "approve", **kwargs)
    assert [r.id for r in store.list_pending()] == [pid]
    done = store._resolve_pending(pid, "approve", **kwargs)
    successor = store.get_pending(done.successor_id)
    assert successor.approved_exemptions == ("A",)
    assert successor.expires_at == min(
        START + timedelta(days=1), clock[0] + timedelta(seconds=ttl)
    )
    clock[0] = successor.expires_at - timedelta(microseconds=1)
    assert store.get_pending(successor.id).status == "pending"
    clock[0] = successor.expires_at
    with pytest.raises(ReservationTransitionError, match="Expired"):
        store._resolve_pending(successor.id, "reject")
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(
            "SELECT r.status,p.status,r.expires=p.expires FROM reservations r JOIN pending_requests p ON r.id=p.rid WHERE p.id=?",
            (successor.id,),
        ).fetchone() == ("expired", "expired", 1)


def test_binding_and_occurrence_identity():
    from limenex.core._bindings import ExecutorBindings, policy_occurrences

    registry = ExecutorBindings()
    factory, other, executor, changed = (object() for _ in range(4))
    key = ("charge", "billing:v1", "stripe")
    registry.register(*key, factory, executor)
    assert registry.verify(*key, factory, executor) is executor
    with pytest.raises(ValueError):
        registry.register(*key, other, executor)
    with pytest.raises(ValueError):
        registry.verify(*key, factory, changed)
    with pytest.raises(ValueError):
        ExecutorBindings().verify(*key, factory, executor)
    ids = policy_occurrences("charge", ["a", "a", "b"])
    assert len(set(ids)) == 3
    assert set(ids).isdisjoint(policy_occurrences("charge", ["a", "b", "a"]))


def test_v5_upgrade_leaves_unbound_request_rejectable(bound, monkeypatch):
    path, clock, store, req, pid = bound
    # Build a real v5 database with the original DDL and the pending row.
    legacy = path.with_name("legacy.db")
    with closing(sqlite3.connect(legacy)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        for statement in module._SCHEMA_V5:
            db.execute(statement)
        db.execute("ATTACH DATABASE ? AS fresh", (str(path),))
        for table in (
            "reservations",
            "targets",
            "events",
            "admission_triggers",
            "pending_requests",
        ):
            names = ",".join(
                r[1] for r in db.execute(f"PRAGMA main.table_info({table})")
            )
            db.execute(f"INSERT INTO main.{table} SELECT {names} FROM fresh.{table}")
        db.execute(f"PRAGMA application_id={module._APPLICATION_ID}")
        db.execute("PRAGMA user_version=5")
        db.commit()
    with closing(sqlite3.connect(legacy)) as db:
        before = db.execute("PRAGMA table_info(pending_requests)").fetchall()
    with monkeypatch.context() as patch:
        # The second ADD fails only if the first ADD actually succeeded.
        patch.setattr(module, "_RESOLUTION_COLUMNS", ("binding_id", "binding_id"))
        with pytest.raises(sqlite3.OperationalError, match="duplicate column name"):
            SQLiteStateStore(legacy, clock=lambda: clock[0])
    with closing(sqlite3.connect(legacy)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (5,)
        assert db.execute("PRAGMA table_info(pending_requests)").fetchall() == before
        assert db.execute("SELECT id,status FROM pending_requests").fetchall() == [
            (pid, "pending")
        ]
    upgraded = SQLiteStateStore(legacy, clock=lambda: clock[0])
    for op in ("approve", "edit"):
        with pytest.raises(ReservationTransitionError, match="binding"):
            upgraded._resolve_pending(
                pid, op, request=req, expected=(False,), verdict="ALLOW"
            )
    assert upgraded.get_pending(pid).status == "pending"
    rejected = upgraded._resolve_pending(
        pid, "reject", approver="den", reason="old request"
    )
    assert (rejected.status, rejected.approver, rejected.reason) == (
        "rejected",
        "den",
        "old request",
    )
    assert statuses(legacy) == ("released", "rejected")


@pytest.mark.parametrize("verdict", ["BLOCK", "ESCALATE", "ALLOW"])
def test_edited_admission_preserves_original_key(bound, verdict):
    path, clock, store, req, pid = bound
    edited = replace(
        req, idempotency_key="edit", argument_identity=_identity_bytes({"new": 2})
    )
    record = store._resolve_pending(
        pid,
        "edit",
        request=edited,
        expected=(False,),
        verdict=verdict,
        trigger=None if verdict == "ALLOW" else 0,
        policy=None if verdict == "ALLOW" else "rule",
        occurrence_id="A",
    )
    assert record.status == "superseded"
    replay, _ = store.lookup_call("job", "charge", "alice", req.argument_identity)
    assert replay.reservation.status == "released" and not replay.may_dispatch
    new = store.lookup_call("edit", "charge", "alice", edited.argument_identity)
    if verdict == "BLOCK":
        assert new is None and record.replacement_rid is None
    else:
        assert new[0].reservation.id == record.replacement_rid != record.reservation_id
        assert not new[0].may_dispatch
        if verdict == "ESCALATE":
            assert store.get_pending(record.successor_id).approved_exemptions == ()

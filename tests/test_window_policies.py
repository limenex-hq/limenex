from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from limenex.core.engine import LimenexConfigError, PolicyEngine
from limenex.core.policy_store import LocalFilePolicyStore
from limenex.core.sqlite_store import SQLiteStateStore


def test_migration_provenance_through_governance(tmp_path):
    from limenex.core.stores import migrate_json_to_sqlite, recover_migration_provenance

    path, source = tmp_path / "state.db", tmp_path / "state.json"
    source.write_bytes(b'{"spend":{"agent":5}}')
    migrate_json_to_sqlite(source, path)
    with sqlite3.connect(path) as db:
        stamp = db.execute("SELECT imported_at FROM migrations").fetchone()[0]
        db.execute("DROP TABLE pending_requests")
        db.execute("DROP TABLE imported_reservations")
        db.execute("DROP TABLE migration_provenance")
        db.execute("PRAGMA user_version=3")
    now = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=stamp)
    store = SQLiteStateStore(path, clock=lambda: now)
    rule = cap(window="24h", velocity_count=1, velocity_window="1h")

    def make_engine(*rules):
        config = {"migration": {"policies": list(rules)}}
        policy_path = tmp_path / "p.yaml"
        policy_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return PolicyEngine(LocalFilePolicyStore(policy_path), store)

    def inspect(engine, agent="agent", amount=1):
        return asyncio.run(engine.evaluate("migration", agent, {"amount": amount}))

    engine = make_engine(rule)
    assert inspect(engine, "other").verdict == "ALLOW"
    assert inspect(make_engine(cap(value=5), rule)).verdict == "BLOCK"
    assert (
        inspect(make_engine(cap(dimension="other", velocity_count=1))).verdict
        == "ALLOW"
    )
    calls = []

    @engine.governed("migration")
    async def perform(agent_id, amount):
        calls.append(amount)

    with engine.idempotency_key("work"):
        with pytest.raises(ValueError, match="recover_migration_provenance"):
            asyncio.run(perform("agent", 5))
    assert calls == []
    with sqlite3.connect(path) as db:
        assert db.execute(
            "SELECT count(*) FROM reservations WHERE idem_key='work'"
        ).fetchone() == (0,)
        assert db.execute("SELECT state FROM migration_provenance").fetchone() == (
            "unresolved",
        )
    now += timedelta(hours=1)
    assert inspect(engine).verdict == "ALLOW"
    now -= timedelta(hours=1)
    recover_migration_provenance(path, source)
    assert inspect(engine, amount=46).verdict == "BLOCK"
    assert inspect(engine).verdict == "ALLOW"
    with engine.idempotency_key("work"):
        asyncio.run(perform("agent", 5))
        replay = asyncio.run(perform("agent", 5))
    assert replay.replayed and not replay.may_dispatch
    assert calls == [5]
    store = SQLiteStateStore(path, clock=lambda: now)
    assert store.get("agent", "spend") == 10
    assert inspect(make_engine(rule), amount=0).verdict == "BLOCK"


def test_four_hour_boundary_and_lifetime_same_dimension(tmp_path):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = SQLiteStateStore(tmp_path / "state.db", clock=lambda: now)
    store.record("agent", "spend", 50)

    def verdict(**settings):
        engine = PolicyEngine(policies(tmp_path / "p.yaml", cap(**settings)), store)
        return asyncio.run(engine.evaluate("charge", "agent", {"amount": 1})).verdict

    assert verdict(window="4h") == "BLOCK"
    now += timedelta(hours=4) - timedelta(microseconds=1)
    assert verdict(window="4h") == "BLOCK"
    now += timedelta(microseconds=1)
    assert verdict(window="4h") == "ALLOW"
    assert verdict() == "BLOCK"


@pytest.mark.parametrize("mode", ["pending", "released", "settled"])
def test_velocity_counts_pending_and_signed_calls_once(tmp_path, mode):
    store = SQLiteStateStore(tmp_path / "state.db")
    rule = cap(velocity_count=1)
    policies_path = tmp_path / "p.yaml"
    engine = PolicyEngine(
        policies(
            policies_path,
            cap(value=-2, breach_verdict="ESCALATE") if mode == "pending" else rule,
        ),
        store,
    )
    reservation = asyncio.run(
        engine.evaluate_and_reserve("charge", "agent", {"amount": -1})
    )
    if mode == "pending":
        assert reservation.reservation_status == "pending"
    elif mode == "released":
        store.release(reservation.reservation_id)
    else:
        store.settle(reservation.reservation_id)
    probe = PolicyEngine(policies(policies_path, rule), store)
    result = asyncio.run(probe.evaluate("charge", "agent", {"amount": 0}))
    assert result.verdict == ("ALLOW" if mode == "released" else "BLOCK")


@pytest.mark.parametrize("blocks", [True, False])
def test_semantic_verdict_precedes_later_pruned_window(tmp_path, blocks):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = SQLiteStateStore(
        tmp_path / "state.db", clock=lambda: now, retention_seconds={"old": 60}
    )
    store.record("agent", "old", 5)
    now += timedelta(seconds=61)
    store.sweep_expired()
    semantic = {"type": "semantic", "rule": "check intent", "verdict_ceiling": "BLOCK"}
    config = policies(
        tmp_path / "p.yaml", cap(), semantic, cap(dimension="old", window="2h")
    )
    engine = PolicyEngine(
        config, store, llm_evaluator=lambda *_: "BLOCK" if blocks else "ALLOW"
    )
    call = engine.evaluate_and_reserve(
        "charge", "agent", {"amount": 1}, idempotency_key="mixed"
    )
    if blocks:
        result = asyncio.run(call)
        assert result.verdict == "BLOCK" and result.triggered_by.rule == "check intent"
    else:
        with pytest.raises(ValueError, match="pruned"):
            asyncio.run(call)
    with sqlite3.connect(tmp_path / "state.db") as db:
        assert (
            db.execute("SELECT 1 FROM reservations WHERE idem_key='mixed'").fetchone()
            is None
        )


def policies(path, *rules):
    path.write_text(
        yaml.safe_dump({"charge": {"policies": list(rules)}}), encoding="utf-8"
    )
    return LocalFilePolicyStore(path)


def cap(**kwargs):
    return {
        "type": "deterministic",
        "dimension": "spend",
        "operator": "lte",
        "value": 50,
        "param": "amount",
        "breach_verdict": "BLOCK",
        **kwargs,
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"window": "0h"},
        {"window": "1week"},
        {"velocity_count": True},
        {"velocity_window": "1h"},
        {"reservation_ttl_seconds": 0},
        {"stateful": False, "window": None},
    ],
)
def test_invalid_window_configuration(tmp_path, settings):
    with pytest.raises(ValueError, match="charge"):
        policies(tmp_path / "policy.yaml", cap(**settings))


@pytest.mark.parametrize(
    "field", ["window", "velocity_window", "velocity_count", "reservation_ttl_seconds"]
)
def test_semantic_cannot_ignore_window_settings(tmp_path, field):
    with pytest.raises(ValueError, match=field):
        policies(
            tmp_path / "policy.yaml",
            {
                "type": "semantic",
                "rule": "check",
                "verdict_ceiling": "BLOCK",
                field: None,
            },
        )


def test_velocity_and_amount_use_separate_windows(tmp_path):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = SQLiteStateStore(tmp_path / "state.db", clock=lambda: now)
    engine = PolicyEngine(
        policies(
            tmp_path / "p.yaml",
            cap(window="24h", velocity_count=10, velocity_window="1h"),
        ),
        store,
    )

    def admit(amount):
        return asyncio.run(
            engine.evaluate_and_reserve("charge", "agent", {"amount": amount})
        )

    for _ in range(9):
        store.settle(admit(5).reservation_id)
    tenth = admit(0)
    assert tenth.may_dispatch
    assert admit(0).verdict == "BLOCK"
    store.settle(tenth.reservation_id)
    now += timedelta(hours=1)
    assert admit(6).verdict == "BLOCK"
    assert admit(5).may_dispatch


@pytest.mark.parametrize(
    "ttls,seconds", [([None], 300), ([900], 900), ([900, 60], 60), ([60, 900], 60)]
)
def test_stored_execution_and_pending_expiry(tmp_path, ttls, seconds):
    path = tmp_path / "state.db"
    rules = [
        cap(
            **({} if ttl is None else {"reservation_ttl_seconds": ttl}),
            breach_verdict="ESCALATE",
        )
        for ttl in ttls
    ]
    engine = PolicyEngine(policies(tmp_path / "p.yaml", *rules), SQLiteStateStore(path))
    for amount, expected in ((1, seconds), (51, 86400)):
        result = asyncio.run(
            engine.evaluate_and_reserve("charge", "agent", {"amount": amount})
        )
        with sqlite3.connect(path) as db:
            assert db.execute(
                "SELECT expires-created FROM reservations WHERE id=?",
                (result.reservation_id,),
            ).fetchone() == (expected * 1000000,)


@pytest.mark.parametrize("async_store", [False, True])
def test_legacy_reached_capabilities(tmp_path, async_store):
    class Legacy:
        def get(self, agent, dimension):
            reads.append(dimension)
            return 60

        def record(self, *args):
            pytest.fail("must not record")

    class AsyncLegacy(Legacy):
        async def get(self, agent, dimension):
            return super().get(agent, dimension)

        async def record(self, *args):
            pytest.fail("must not record")

    reads = []

    def engine(*rules):
        return PolicyEngine(
            policies(tmp_path / "p.yaml", *rules),
            AsyncLegacy() if async_store else Legacy(),
        )

    def inspect(*rules):
        return asyncio.run(engine(*rules).evaluate("charge", "agent", {"amount": 1}))

    with pytest.raises(LimenexConfigError, match="window"):
        inspect(cap(window="24h"))
    assert not reads
    assert inspect(cap(), cap(window="24h")).verdict == "BLOCK"
    assert inspect(cap(velocity_count=10)).verdict == "BLOCK"
    with pytest.raises(LimenexConfigError, match="call-count"):
        inspect(cap(value=100, velocity_count=10))
    rule = cap(value=100, reservation_ttl_seconds=300)
    assert inspect(rule).verdict == "ALLOW"

    @engine(rule).governed("charge")
    async def dispatch(agent_id, amount):
        pytest.fail("unsupported TTL reached executor")

    with pytest.raises(LimenexConfigError, match="TTL"):
        asyncio.run(dispatch("agent", 1))


@pytest.mark.parametrize("execution", [False, True])
@pytest.mark.parametrize("earlier_blocks", [False, True])
def test_pruned_error_only_when_reached(tmp_path, execution, earlier_blocks):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = SQLiteStateStore(
        tmp_path / "state.db", clock=lambda: now, retention_seconds={"old": 60}
    )
    store.record("agent", "old", 5)
    now += timedelta(seconds=61)
    store.sweep_expired()
    engine = PolicyEngine(
        policies(
            tmp_path / "p.yaml",
            cap(value=0 if earlier_blocks else 50),
            cap(dimension="old", window="2h"),
        ),
        store,
    )
    args = ("charge", "agent", {"amount": 1})
    call = (
        engine.evaluate_and_reserve(*args, idempotency_key="probe")
        if execution
        else engine.evaluate(*args)
    )
    if earlier_blocks:
        result = asyncio.run(call)
        assert result.verdict == "BLOCK" and result.triggered_by.dimension == "spend"
    else:
        with pytest.raises(ValueError, match="pruned"):
            asyncio.run(call)
    with sqlite3.connect(tmp_path / "state.db") as db:
        assert (
            db.execute("SELECT id FROM reservations WHERE idem_key='probe'").fetchall()
            == []
        )


def test_direct_key_binds_each_metric_to_its_window(tmp_path):
    from dataclasses import replace

    from limenex.core.policy import (
        HoldTarget,
        IdempotencyConflictError,
        ReservationCheck,
        ReservationRequest,
    )

    store = SQLiteStateStore(tmp_path / "state.db")
    amount = ReservationCheck("spend", "lte", 10, 5, "BLOCK", 86400)
    count = ReservationCheck("spend", "lte", 10, 1, "BLOCK", 3600, "call_count")
    req = ReservationRequest(
        "key", "charge", "agent", b"args", (HoldTarget("spend", 5),), (amount, count)
    )
    original = store.reserve_many(req)
    replay = store.reserve_many(replace(req, checks=(count, amount)))
    assert replay.replayed and replay.reservation == original.reservation
    with pytest.raises(IdempotencyConflictError):
        store.reserve_many(
            replace(req, checks=(count, amount, replace(amount, window_seconds=3600)))
        )
    replay = store.reserve_many(req)
    assert replay.replayed and replay.reservation == original.reservation
    store.settle(original.reservation.id)
    assert store.get("agent", "spend") == 5


def test_yaml_duration_limits_and_ordered_inspection(tmp_path):
    limit = 2147483647
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = SQLiteStateStore(tmp_path / "state.db", clock=lambda: now)
    path = tmp_path / "p.yaml"
    rule = cap(
        window=f"{limit}s",
        reservation_ttl_seconds=limit,
        velocity_count=1,
        velocity_window=f"{limit}s",
    )
    first = cap(dimension="first", value=0)
    engine = PolicyEngine(policies(path, first, rule), store)
    args = ("charge", "agent", {"amount": 1})
    for evaluate in (engine.evaluate, engine.evaluate_and_reserve):
        assert asyncio.run(evaluate(*args)).triggered_by.dimension == "first"
    engine = PolicyEngine(policies(path, rule), store)
    hold = asyncio.run(engine.evaluate_and_reserve(*args))
    assert hold.may_dispatch
    with sqlite3.connect(tmp_path / "state.db") as db:
        assert db.execute(
            "SELECT expires-created FROM reservations WHERE id=?",
            (hold.reservation_id,),
        ).fetchone() == (limit * 1000000,)
    for field, value in (
        ("window", f"{limit+1}s"),
        ("window", "999999999d"),
        ("velocity_window", f"{limit+1}s"),
        ("reservation_ttl_seconds", limit + 1),
    ):
        with pytest.raises(ValueError, match=field):
            policies(path, {**rule, field: value})


def test_expiry_outside_datetime_range_fails_without_binding(tmp_path):
    path = tmp_path / "state.db"
    store = SQLiteStateStore(
        path, clock=lambda: datetime.max.replace(tzinfo=timezone.utc)
    )
    engine = PolicyEngine(
        policies(tmp_path / "p.yaml", cap(reservation_ttl_seconds=1)), store
    )
    with pytest.raises(ValueError, match="expiry"):
        asyncio.run(
            engine.evaluate_and_reserve(
                "charge", "agent", {"amount": 1}, idempotency_key="late"
            )
        )
    with sqlite3.connect(path) as db:
        assert (
            db.execute("SELECT id FROM reservations WHERE idem_key='late'").fetchone()
            is None
        )


@pytest.mark.parametrize(
    "settings,expected", [({"window": "24h"}, "BLOCK"), ({}, "ALLOW")]
)
def test_default_velocity_window_at_one_hour(tmp_path, settings, expected):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = SQLiteStateStore(tmp_path / "state.db", clock=lambda: now)
    engine = PolicyEngine(
        policies(tmp_path / "p.yaml", cap(velocity_count=1, **settings)), store
    )
    args = ("charge", "agent", {"amount": 0})
    hold = asyncio.run(engine.evaluate_and_reserve(*args))
    store.settle(hold.reservation_id)
    now += timedelta(hours=1) - timedelta(microseconds=1)
    assert asyncio.run(engine.evaluate(*args)).verdict == "BLOCK"
    now += timedelta(microseconds=1)
    assert asyncio.run(engine.evaluate(*args)).verdict == expected


def test_amount_only_atomic_adapter_never_receives_count(tmp_path):
    seen = []

    class Adapter:
        def get(self, *args):
            pytest.fail("must not downgrade")

        def record(self, *args):
            pytest.fail("must not record")

        def inspect_checks(self, agent, checks):
            seen.extend(check.metric for check in checks)
            return (True,) * len(checks)

        def reserve_many(self, request):
            pytest.fail("must not submit an unsupported admission")

    engine = PolicyEngine(
        policies(tmp_path / "p.yaml", cap(velocity_count=1)), Adapter()
    )
    for evaluate in (engine.evaluate, engine.evaluate_and_reserve):
        with pytest.raises(LimenexConfigError, match="call-count"):
            asyncio.run(evaluate("charge", "agent", {"amount": 1}))
    assert seen == ["amount"]

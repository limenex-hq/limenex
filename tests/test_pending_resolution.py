import asyncio
from types import SimpleNamespace

import pytest

from limenex.core.engine import EscalationRequired, PolicyEngine
from limenex.core.policy import (
    DeterministicPolicy,
    IdempotencyConflictError,
    SemanticPolicy,
)
from limenex.core.sqlite_store import SQLiteStateStore
from limenex.skills.web import make_post


def test_edited_payload_is_owned_during_async_evaluation(tmp_path):
    async def scenario():
        seen, sent = [], []
        entered, resume = asyncio.Event(), asyncio.Event()

        async def evaluator(intent, rule):
            if "original" in intent:
                return "ESCALATE"
            seen.append(intent)
            entered.set()
            await resume.wait()
            return "ALLOW"

        store = SQLiteStateStore(tmp_path / "state.db")
        engine = PolicyEngine(
            {"web.post": SimpleNamespace(policies=[SemanticPolicy("content")])},
            store,
            llm_evaluator=evaluator,
        )
        post = make_post(
            engine,
            {"service": lambda payload: sent.append(payload["rows"][0]["value"])},
        )
        with (
            engine.idempotency_key("original-key"),
            pytest.raises(EscalationRequired) as raised,
        ):
            await post("agent", "service", {"rows": [{"value": "original"}]})
        args = dict(
            agent_id="agent",
            destination="service",
            payload={"rows": [{"value": "reviewed"}]},
        )
        task = asyncio.create_task(engine.aedit(raised.value.result.pending_id, args))
        await asyncio.wait_for(entered.wait(), 3)
        args["payload"]["rows"][0]["value"] = "changed"
        resume.set()
        result = await task
        assert len(seen) == 1 and "reviewed" in seen[0] and sent == ["reviewed"]
        assert result.reservation_status == "settled" and not result.may_dispatch
        with engine.idempotency_key(result.idempotency_key):
            replay = await post("agent", "service", {"rows": [{"value": "reviewed"}]})
            assert replay.replayed and replay.reservation_id == result.reservation_id
            with pytest.raises(IdempotencyConflictError):
                await post(**args)
        assert sent == ["reviewed"]

    asyncio.run(scenario())


def test_governed_restart_successor_and_replay(tmp_path):
    path = tmp_path / "state.db"
    calls = []
    policies = [
        DeterministicPolicy("spend", "lte", 0, "amount", "ESCALATE"),
        SemanticPolicy("second"),
    ]

    def start():
        store = SQLiteStateStore(path)
        engine = PolicyEngine(
            {"charge": SimpleNamespace(policies=policies)},
            store,
            llm_evaluator=lambda *_: "ESCALATE",
        )

        @engine.governed("charge", raise_on=())
        def charge(agent_id, amount):
            calls.append(amount)

        engine.register_binding(charge, "account:v1")
        return store, engine, charge

    store, engine, charge = start()
    with engine.idempotency_key("request"):
        initial = charge("alice", 3)
    store, engine, charge = start()
    second = engine.approve(initial.pending_id, approver="one")
    assert second.pending_id != initial.pending_id and not second.may_dispatch
    approved = engine.approve(second.pending_id, approver="two")
    assert (
        approved.reservation_id == initial.reservation_id and not approved.may_dispatch
    )
    assert approved.reservation_status == "settled" and store.get("alice", "spend") == 3
    with engine.idempotency_key("request"):
        replay = charge("alice", 3)
    assert (
        replay.replayed
        and replay.verdict == "ESCALATE"
        and replay.pending_id == second.pending_id
    )
    assert calls == [3]


@pytest.mark.parametrize("bad", ["missing", "selector", "agent", "rebound"])
def test_invalid_edit_never_consumes_request(tmp_path, bad):
    from limenex.skills.finance import make_charge

    sent = []
    store = SQLiteStateStore(tmp_path / "db")
    engine = PolicyEngine(
        {"finance.charge": SimpleNamespace(policies=[SemanticPolicy("check")])},
        store,
        llm_evaluator=lambda *_: "ESCALATE",
    )
    registry = {"stripe": lambda **kw: sent.append(kw)}
    charge = make_charge(engine, registry)
    args = dict(agent_id="a", provider="stripe", amount=3, currency="USD")
    with pytest.raises(EscalationRequired) as caught:
        asyncio.run(charge(**args))
    pending = store.get_pending(caught.value.result.pending_id)
    if bad == "missing":
        del args["currency"]
    elif bad == "selector":
        args["provider"] = "other"
    elif bad == "agent":
        args["agent_id"] = "other"
    else:
        registry["stripe"] = lambda **kw: sent.append("wrong")
    from limenex.core.engine import LimenexConfigError

    with pytest.raises((TypeError, ValueError, LimenexConfigError)):
        engine.edit(pending.id, args)
    assert store.get_pending(pending.id) == pending
    assert sent == []


def test_approved_semantic_rule_can_still_block_and_is_audited(tmp_path):
    import json

    from limenex.core.audit import LocalAuditLogger

    decisions = iter(("ESCALATE", "BLOCK"))
    store = SQLiteStateStore(tmp_path / "db")
    audit = tmp_path / "audit.log"
    engine = PolicyEngine(
        {
            "x": SimpleNamespace(
                policies=[SemanticPolicy("review", verdict_ceiling="BLOCK")]
            )
        },
        store,
        llm_evaluator=lambda *_: next(decisions),
        audit_logger=LocalAuditLogger(audit),
    )

    @engine.governed("x", raise_on=())
    def action(agent_id):
        pytest.fail("must not dispatch")

    first = action("a")
    result = engine.approve(first.pending_id, approver="den")
    assert result.verdict == "BLOCK" and not result.may_dispatch
    record = store.get_pending(first.pending_id)
    assert record.status == "rejected" and record.blocking_policy
    entry = json.loads(audit.read_text().splitlines()[-1])
    assert entry["resolution"]["approver"] == "den" and entry["kwargs"] == {
        "agent_id": "a"
    }


@pytest.mark.parametrize("hook", [False, True])
def test_audit_exception_cannot_change_resolution(tmp_path, capsys, hook):
    seen = []
    calls = []

    class Logger:
        def log(self, result, kwargs):
            if result.resolution:
                seen.append((result.resolution["status"], result.reservation_status))
            raise RuntimeError("audit unavailable")

    class WithHook(Logger):
        def log_rejection(self, record, resolution):
            seen.append((resolution["status"], record.reason))
            raise RuntimeError("rejection hook unavailable")

    store = SQLiteStateStore(tmp_path / "db")
    policy = DeterministicPolicy("usage", "lte", 0, "amount", "ESCALATE")
    engine = PolicyEngine(
        {"x": SimpleNamespace(policies=[policy])},
        store,
        audit_logger=WithHook() if hook else Logger(),
    )

    @engine.governed("x", raise_on=())
    def work(agent_id, amount):
        calls.append(amount)

    first = work("a", 2)
    assert engine.approve(first.pending_id).reservation_status == "settled"
    second = work("a", 3)
    assert engine.reject(second.pending_id, reason="cancel") is None
    assert store.get_pending(second.pending_id).status == "rejected"
    with engine.idempotency_key(second.idempotency_key):
        assert work("a", 3).reservation_status == "released"
    assert seen == [
        ("approved", "active"),
        ("rejected", "cancel" if hook else "released"),
    ]
    assert calls == [2] and store.get("a", "usage") == 2
    err = capsys.readouterr().err
    assert "audit unavailable" in err
    if hook:
        assert "rejection hook unavailable" in err


@pytest.mark.parametrize("changed", [False, True])
def test_edit_round_trips_bound_parameter_map(tmp_path, changed):
    state = ["ESCALATE"]
    calls = []
    store = SQLiteStateStore(tmp_path / "db")
    engine = PolicyEngine(
        {"x": SimpleNamespace(policies=[SemanticPolicy("review")])},
        store,
        llm_evaluator=lambda *_: state[0],
    )

    @engine.governed("x", raise_on=())
    def action(agent_id, /, amount=2, *items, mode="normal", **options):
        calls.append((agent_id, amount, items, mode, options))

    first = action("a", 2, 1, 2, currency="USD")
    args = store.get_pending(first.pending_id).kwargs
    if changed:
        args.update(items=(3, 4), mode="edited", options={"currency": "EUR"})
    state[0] = "ALLOW"
    result = engine.edit(first.pending_id, args)
    expected = ("a", 2, args["items"], args["mode"], args["options"])
    with engine.idempotency_key(result.idempotency_key):
        replay = action("a", 2, *args["items"], mode=args["mode"], **args["options"])
    assert replay.replayed and not replay.may_dispatch
    assert replay.reservation_id == result.reservation_id != first.reservation_id
    assert calls == [expected]


@pytest.mark.parametrize("history_first", [False, True])
def test_edited_policy_order_with_unavailable_history(tmp_path, history_first):
    from datetime import datetime, timedelta, timezone

    from limenex.core.sqlite_store import _UnavailableHistory

    clock = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    store = SQLiteStateStore(
        tmp_path / "db", clock=lambda: clock[0], retention_seconds={"usage": 1}
    )
    store.record("a", "usage", 1)
    clock[0] += timedelta(seconds=3)
    store.sweep_expired()
    rules = [SemanticPolicy("original")]
    engine = PolicyEngine(
        {"x": SimpleNamespace(policies=rules)},
        store,
        llm_evaluator=lambda *_: "ESCALATE",
    )

    @engine.governed("x", raise_on=())
    def action(agent_id, amount):
        pytest.fail("must not dispatch")

    first = action("a", 1)

    def keys():
        with store._transaction(write=False) as db:
            return {row[0] for row in db.execute("SELECT idem_key FROM reservations")}

    original_keys = keys()
    hard = DeterministicPolicy("limit", "lte", 0, "amount", "BLOCK", stateful=False)
    history = DeterministicPolicy("usage", "lte", 10, "amount", "BLOCK", window="1h")
    rules[:] = [history, hard] if history_first else [hard, history]
    args = {"agent_id": "a", "amount": 2}
    if history_first:
        with pytest.raises(_UnavailableHistory):
            engine.edit(first.pending_id, args)
    else:
        result = engine.edit(first.pending_id, args)
        assert result.verdict == "BLOCK" and result.idempotency_key is None
    record = store.get_pending(first.pending_id)
    assert record.status == ("pending" if history_first else "superseded")
    assert record.replacement_rid is None
    with engine.idempotency_key(first.idempotency_key):
        assert action("a", 1).reservation_status == (
            "pending" if history_first else "released"
        )
    assert keys() == original_keys


def test_later_block_beats_unsatisfied_escalation(tmp_path):
    rules = [
        SemanticPolicy("A"),
        SemanticPolicy("B"),
        SemanticPolicy("C", verdict_ceiling="BLOCK"),
    ]
    store = SQLiteStateStore(tmp_path / "db")
    engine = PolicyEngine(
        {"x": SimpleNamespace(policies=rules)},
        store,
        llm_evaluator=lambda _, rule: "BLOCK" if rule == "C" else "ESCALATE",
    )

    @engine.governed("x", raise_on=())
    def work(agent_id):
        pytest.fail("must not dispatch")

    first = work("a")
    result = engine.approve(first.pending_id)
    assert result.verdict == "BLOCK" and result.triggered_by.rule == "C"
    assert not result.may_dispatch and result.pending_id is None
    assert (
        store.get_pending(first.pending_id).status == "rejected"
        and not store.list_pending()
    )


def test_last_velocity_slot_protected_during_approved_execution(tmp_path):
    async def scenario():
        path = tmp_path / "db"
        velocity = DeterministicPolicy(
            "usage",
            "lte",
            100,
            "amount",
            "BLOCK",
            velocity_count=1,
            velocity_window="1h",
        )
        config = {"x": SimpleNamespace(policies=[velocity, SemanticPolicy("review")])}
        store = SQLiteStateStore(path)
        engine = PolicyEngine(config, store, llm_evaluator=lambda *_: "ESCALATE")
        peer = PolicyEngine(
            config, SQLiteStateStore(path), llm_evaluator=lambda *_: "ALLOW"
        )
        probes = []

        @engine.governed("x", raise_on=())
        async def work(agent_id, amount):
            probes.append(
                await peer.evaluate_and_reserve(
                    "x", agent_id, {"amount": 0}, idempotency_key="probe"
                )
            )

        first = await work("a", 2)
        approved = await engine.aapprove(first.pending_id)
        assert (
            approved.reservation_status == "settled"
            and approved.reservation_id == first.reservation_id
        )
        assert (
            len(probes) == 1
            and probes[0].verdict == "BLOCK"
            and probes[0].reservation_id is None
        )
        assert store.get("a", "usage") == 2

    asyncio.run(scenario())

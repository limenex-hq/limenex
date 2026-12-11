from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import pytest

from limenex.core.engine import BlockedError, EscalationRequired, PolicyEngine
from limenex.core.policy import (
    DeterministicPolicy,
    PolicyConfig,
    UnregisteredSkillError,
)
from limenex.skills import UnregisteredExecutorError
from limenex.skills.comms import make_send
from limenex.skills.filesystem import make_delete, make_move, make_write
from limenex.skills.finance import make_charge, make_spend
from limenex.skills.web import make_post


class InMemoryPolicyStore:
    def __init__(self, configs: dict[str, PolicyConfig]) -> None:
        self.configs = configs

    def get(self, skill_id: str) -> PolicyConfig:
        if skill_id not in self.configs:
            raise UnregisteredSkillError(skill_id)
        return self.configs[skill_id]


class SpyStateStore:
    def __init__(self, initial: dict[tuple[str, str], float] | None = None) -> None:
        self._state = dict(initial or {})
        self.get_calls: list[tuple[str, str]] = []
        self.record_calls: list[tuple[str, str, float]] = []

    def get(self, agent_id: str, dimension: str) -> float:
        self.get_calls.append((agent_id, dimension))
        return self._state.get((agent_id, dimension), 0.0)

    def record(self, agent_id: str, dimension: str, value: float) -> None:
        self.record_calls.append((agent_id, dimension, value))
        self._state[(agent_id, dimension)] = (
            self._state.get((agent_id, dimension), 0.0) + value
        )


class CapturingPolicyEngine(PolicyEngine):
    """PolicyEngine subclass that captures kwargs seen by evaluate().

    Used to assert that executor is never present in the kwargs the engine
    receives — regardless of whether it was a call-time parameter or not.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.captured_kwargs: list[dict] = []

    async def evaluate(self, skill_id: str, agent_id: str, kwargs: dict) -> object:
        self.captured_kwargs.append(dict(kwargs))
        return await super().evaluate(skill_id, agent_id, kwargs)


def make_engine(configs: dict[str, PolicyConfig]) -> PolicyEngine:
    return PolicyEngine(
        policy_store=InMemoryPolicyStore(configs),
        state_store=SpyStateStore(),
    )


def make_capturing_engine(configs: dict[str, PolicyConfig]) -> CapturingPolicyEngine:
    return CapturingPolicyEngine(
        policy_store=InMemoryPolicyStore(configs),
        state_store=SpyStateStore(),
    )


# ---------------------------------------------------------------------------
# Finance skills
# ---------------------------------------------------------------------------


async def test_charge_allow_calls_sync_executor_and_returns_value() -> None:
    engine = make_engine(
        {
            "finance.charge": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="4h_spend",
                        operator="lt",
                        value=50.0,
                        param="amount",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = Mock(return_value="charge-ok")
    charge = make_charge(engine, registry={"stripe": executor})

    result = await charge(
        agent_id="agent-1",
        provider="stripe",
        amount=10.0,
        currency="USD",
    )

    assert result == "charge-ok"
    executor.assert_called_once_with(amount=10.0, currency="USD")


async def test_charge_allow_calls_async_executor_and_returns_value() -> None:
    engine = make_engine(
        {
            "finance.charge": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="4h_spend",
                        operator="lt",
                        value=50.0,
                        param="amount",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = AsyncMock(return_value="charge-ok-async")
    charge = make_charge(engine, registry={"stripe": executor})

    result = await charge(
        agent_id="agent-1",
        provider="stripe",
        amount=10.0,
        currency="USD",
    )

    assert result == "charge-ok-async"
    executor.assert_awaited_once_with(amount=10.0, currency="USD")


async def test_charge_block_does_not_call_executor() -> None:
    engine = make_engine(
        {
            "finance.charge": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="4h_spend",
                        operator="lt",
                        value=5.0,
                        param="amount",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = Mock()
    charge = make_charge(engine, registry={"stripe": executor})

    with pytest.raises(BlockedError):
        await charge(
            agent_id="agent-1",
            provider="stripe",
            amount=10.0,
            currency="USD",
        )

    executor.assert_not_called()


async def test_charge_escalate_does_not_call_executor() -> None:
    engine = make_engine(
        {
            "finance.charge": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="4h_spend",
                        operator="lt",
                        value=5.0,
                        param="amount",
                        breach_verdict="ESCALATE",
                    )
                ]
            )
        }
    )
    executor = Mock()
    charge = make_charge(engine, registry={"stripe": executor})

    with pytest.raises(EscalationRequired):
        await charge(
            agent_id="agent-1",
            provider="stripe",
            amount=10.0,
            currency="USD",
        )

    executor.assert_not_called()


async def test_charge_unregistered_provider_raises_before_governance() -> None:
    state_store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "finance.charge": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="4h_spend",
                            operator="lt",
                            value=50.0,
                            param="amount",
                            breach_verdict="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=state_store,
    )
    charge = make_charge(engine, registry={"stripe": Mock()})

    with pytest.raises(UnregisteredExecutorError) as exc_info:
        await charge(
            agent_id="agent-1",
            provider="square",
            amount=10.0,
            currency="USD",
        )

    assert exc_info.value.skill_id == "finance.charge"
    assert exc_info.value.key == "square"
    assert state_store.record_calls == []


async def test_charge_executor_not_in_engine_kwargs() -> None:
    engine = make_capturing_engine(
        {
            "finance.charge": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="4h_spend",
                        operator="lt",
                        value=50.0,
                        param="amount",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = Mock(return_value="ok")
    charge = make_charge(engine, registry={"stripe": executor})

    await charge(agent_id="agent-1", provider="stripe", amount=10.0, currency="USD")

    assert len(engine.captured_kwargs) == 1
    assert "executor" not in engine.captured_kwargs[0]


async def test_spend_allow_calls_sync_executor_and_returns_value() -> None:
    engine = make_engine(
        {
            "finance.spend": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="daily_spend_usd",
                        operator="lt",
                        value=100.0,
                        param="amount_usd",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = Mock(return_value={"ok": True})
    spend = make_spend(engine, registry={"aws": executor})

    result = await spend(
        agent_id="agent-1",
        service="aws",
        amount_usd=25.0,
    )

    assert result == {"ok": True}
    executor.assert_called_once_with(amount_usd=25.0)


async def test_spend_allow_calls_async_executor_and_returns_value() -> None:
    engine = make_engine(
        {
            "finance.spend": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="daily_spend_usd",
                        operator="lt",
                        value=100.0,
                        param="amount_usd",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = AsyncMock(return_value={"ok": True})
    spend = make_spend(engine, registry={"aws": executor})

    result = await spend(
        agent_id="agent-1",
        service="aws",
        amount_usd=25.0,
    )

    assert result == {"ok": True}
    executor.assert_awaited_once_with(amount_usd=25.0)


async def test_spend_block_does_not_call_executor() -> None:
    engine = make_engine(
        {
            "finance.spend": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="daily_spend_usd",
                        operator="lt",
                        value=10.0,
                        param="amount_usd",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = AsyncMock()
    spend = make_spend(engine, registry={"aws": executor})

    with pytest.raises(BlockedError):
        await spend(
            agent_id="agent-1",
            service="aws",
            amount_usd=25.0,
        )

    executor.assert_not_called()


async def test_spend_escalate_does_not_call_executor() -> None:
    engine = make_engine(
        {
            "finance.spend": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="daily_spend_usd",
                        operator="lt",
                        value=10.0,
                        param="amount_usd",
                        breach_verdict="ESCALATE",
                    )
                ]
            )
        }
    )
    executor = AsyncMock()
    spend = make_spend(engine, registry={"openai": executor})

    with pytest.raises(EscalationRequired):
        await spend(
            agent_id="agent-1",
            service="openai",
            amount_usd=25.0,
        )

    executor.assert_not_called()


async def test_spend_unregistered_service_raises_before_governance() -> None:
    state_store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "finance.spend": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="daily_spend_usd",
                            operator="lt",
                            value=100.0,
                            param="amount_usd",
                            breach_verdict="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=state_store,
    )
    spend = make_spend(engine, registry={"aws": AsyncMock()})

    with pytest.raises(UnregisteredExecutorError) as exc_info:
        await spend(
            agent_id="agent-1",
            service="gcp",
            amount_usd=25.0,
        )

    assert exc_info.value.skill_id == "finance.spend"
    assert exc_info.value.key == "gcp"
    assert state_store.record_calls == []


async def test_spend_executor_not_in_engine_kwargs() -> None:
    engine = make_capturing_engine(
        {
            "finance.spend": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="daily_spend_usd",
                        operator="lt",
                        value=100.0,
                        param="amount_usd",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = AsyncMock(return_value={"ok": True})
    spend = make_spend(engine, registry={"aws": executor})

    await spend(agent_id="agent-1", service="aws", amount_usd=25.0)

    assert len(engine.captured_kwargs) == 1
    assert "executor" not in engine.captured_kwargs[0]


# ---------------------------------------------------------------------------
# Filesystem skills
# ---------------------------------------------------------------------------


def test_filesystem_write_allowlist_allows_exact_filepath(tmp_path) -> None:
    allowed_path = tmp_path / "allowed.txt"
    blocked_path = tmp_path / "blocked.txt"

    engine = make_engine(
        {
            "filesystem.write": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="allowed_filepaths",
                        operator="in",
                        values=frozenset({str(allowed_path)}),
                        param="filepath",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    write = make_write(engine)

    write(agent_id="agent-1", filepath=str(allowed_path), content="hello")

    assert allowed_path.read_text(encoding="utf-8") == "hello"
    assert not blocked_path.exists()


def test_filesystem_write_allowlist_blocks_non_member_filepath(tmp_path) -> None:
    allowed_path = tmp_path / "allowed.txt"
    blocked_path = tmp_path / "blocked.txt"

    engine = make_engine(
        {
            "filesystem.write": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="allowed_filepaths",
                        operator="in",
                        values=frozenset({str(allowed_path)}),
                        param="filepath",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    write = make_write(engine)

    with pytest.raises(BlockedError):
        write(agent_id="agent-1", filepath=str(blocked_path), content="nope")

    assert not blocked_path.exists()


def test_filesystem_delete_allowlist_blocks_non_member_filepath(tmp_path) -> None:
    allowed_path = tmp_path / "allowed.txt"
    blocked_path = tmp_path / "blocked.txt"
    blocked_path.write_text("secret", encoding="utf-8")

    engine = make_engine(
        {
            "filesystem.delete": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="allowed_filepaths",
                        operator="in",
                        values=frozenset({str(allowed_path)}),
                        param="filepath",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    delete = make_delete(engine)

    with pytest.raises(BlockedError):
        delete(agent_id="agent-1", filepath=str(blocked_path))

    assert blocked_path.exists()
    assert blocked_path.read_text(encoding="utf-8") == "secret"


def test_filesystem_move_allowlist_allows_exact_src_path(tmp_path) -> None:
    src = tmp_path / "from.txt"
    dst = tmp_path / "to.txt"
    src.write_text("payload", encoding="utf-8")

    engine = make_engine(
        {
            "filesystem.move": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="allowed_move_sources",
                        operator="in",
                        values=frozenset({str(src)}),
                        param="src",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    move = make_move(engine)

    move(agent_id="agent-1", src=str(src), dst=str(dst))

    assert not src.exists()
    assert dst.read_text(encoding="utf-8") == "payload"


# ---------------------------------------------------------------------------
# Comms skills
# ---------------------------------------------------------------------------


async def test_comms_send_allow_calls_sync_executor() -> None:
    engine = make_engine(
        {
            "comms.send": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="daily_messages",
                        operator="lt",
                        value=10.0,
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = Mock(return_value="sent")
    send = make_send(engine, registry={"email": executor})

    result = await send(
        agent_id="agent-1",
        channel="email",
        recipient="alice@example.com",
        text="hello",
    )

    assert result == "sent"
    executor.assert_called_once_with(
        recipient="alice@example.com",
        text="hello",
    )


async def test_comms_send_recipient_blocklist_blocks_exact_match_and_never_calls_executor() -> (
    None
):
    engine = make_engine(
        {
            "comms.send": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="blocked_recipients",
                        operator="not_in",
                        values=frozenset({"alice@baddomain.com"}),
                        param="recipient",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = AsyncMock()
    send = make_send(engine, registry={"email": executor})

    with pytest.raises(BlockedError):
        await send(
            agent_id="agent-1",
            channel="email",
            recipient="alice@baddomain.com",
            text="should not send",
        )

    executor.assert_not_called()


async def test_comms_send_recipient_blocklist_uses_exact_string_not_domain_matching() -> (
    None
):
    engine = make_engine(
        {
            "comms.send": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="blocked_recipients",
                        operator="not_in",
                        values=frozenset({"alice@baddomain.com"}),
                        param="recipient",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = AsyncMock(return_value="sent")
    send = make_send(engine, registry={"email": executor})

    result = await send(
        agent_id="agent-1",
        channel="email",
        recipient="bob@baddomain.com",
        text="allowed because exact recipient is different",
    )

    assert result == "sent"
    executor.assert_awaited_once_with(
        recipient="bob@baddomain.com",
        text="allowed because exact recipient is different",
    )


async def test_comms_send_escalate_does_not_call_executor() -> None:
    engine = make_engine(
        {
            "comms.send": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="daily_messages",
                        operator="lt",
                        value=0.0,
                        breach_verdict="ESCALATE",
                    )
                ]
            )
        }
    )
    executor = AsyncMock()
    send = make_send(engine, registry={"slack": executor})

    with pytest.raises(EscalationRequired):
        await send(
            agent_id="agent-1",
            channel="slack",
            recipient="ops",
            text="check this",
        )

    executor.assert_not_called()


async def test_comms_send_unregistered_channel_raises_before_governance() -> None:
    state_store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "comms.send": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="daily_messages",
                            operator="lt",
                            value=10.0,
                            breach_verdict="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=state_store,
    )
    send = make_send(engine, registry={"email": Mock()})

    with pytest.raises(UnregisteredExecutorError) as exc_info:
        await send(
            agent_id="agent-1",
            channel="whatsapp",
            recipient="+85291234567",
            text="hello",
        )

    assert exc_info.value.skill_id == "comms.send"
    assert exc_info.value.key == "whatsapp"
    assert state_store.record_calls == []


async def test_comms_send_executor_not_in_engine_kwargs() -> None:
    engine = make_capturing_engine(
        {
            "comms.send": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="daily_messages",
                        operator="lt",
                        value=10.0,
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = Mock(return_value="sent")
    send = make_send(engine, registry={"email": executor})

    await send(
        agent_id="agent-1",
        channel="email",
        recipient="alice@example.com",
        text="hello",
    )

    assert len(engine.captured_kwargs) == 1
    assert "executor" not in engine.captured_kwargs[0]


# ---------------------------------------------------------------------------
# Web skills
# NOTE: URL-string governance (DeterministicPolicy param="url") has been
# replaced by named-destination governance (param="destination"). This is a
# deliberate feature replacement — destination allowlists are strictly cleaner
# than URL string matching. The old URL allowlist tests are removed accordingly.
# ---------------------------------------------------------------------------


async def test_web_post_allow_calls_async_executor() -> None:
    engine = make_engine(
        {
            "web.post": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="approved_destinations",
                        operator="in",
                        values=frozenset({"ibkr", "yahoo"}),
                        param="destination",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = AsyncMock(return_value={"status": "ok"})
    post = make_post(engine, registry={"ibkr": executor})

    result = await post(
        agent_id="agent-1",
        destination="ibkr",
        payload={"hello": "world"},
    )

    assert result == {"status": "ok"}
    executor.assert_awaited_once_with(payload={"hello": "world"})


async def test_web_post_allow_calls_sync_executor() -> None:
    engine = make_engine(
        {
            "web.post": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="approved_destinations",
                        operator="in",
                        values=frozenset({"ibkr", "yahoo"}),
                        param="destination",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = Mock(return_value={"status": "ok"})
    post = make_post(engine, registry={"ibkr": executor})

    result = await post(
        agent_id="agent-1",
        destination="ibkr",
        payload={"hello": "world"},
    )

    assert result == {"status": "ok"}
    executor.assert_called_once_with(payload={"hello": "world"})


async def test_web_post_destination_allowlist_blocks_unapproved_destination() -> None:
    engine = make_engine(
        {
            "web.post": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="approved_destinations",
                        operator="in",
                        values=frozenset({"ibkr", "yahoo"}),
                        param="destination",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = AsyncMock()
    post = make_post(engine, registry={"ibkr": executor, "evil": executor})

    with pytest.raises(BlockedError):
        await post(
            agent_id="agent-1",
            destination="evil",
            payload={"hello": "world"},
        )

    executor.assert_not_called()


async def test_web_post_escalate_does_not_call_executor() -> None:
    engine = make_engine(
        {
            "web.post": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="approved_destinations",
                        operator="in",
                        values=frozenset({"ibkr", "yahoo"}),
                        param="destination",
                        breach_verdict="ESCALATE",
                    )
                ]
            )
        }
    )
    executor = AsyncMock()
    post = make_post(engine, registry={"ibkr": executor, "evil": executor})

    with pytest.raises(EscalationRequired):
        await post(
            agent_id="agent-1",
            destination="evil",
            payload={"hello": "world"},
        )

    executor.assert_not_called()


async def test_web_post_unregistered_destination_raises_before_governance() -> None:
    state_store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "web.post": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="approved_destinations",
                            operator="in",
                            values=frozenset({"ibkr", "yahoo"}),
                            param="destination",
                            breach_verdict="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=state_store,
    )
    post = make_post(engine, registry={"ibkr": AsyncMock()})

    with pytest.raises(UnregisteredExecutorError) as exc_info:
        await post(
            agent_id="agent-1",
            destination="yahoo",
            payload={"hello": "world"},
        )

    assert exc_info.value.skill_id == "web.post"
    assert exc_info.value.key == "yahoo"
    assert state_store.record_calls == []


async def test_web_post_executor_not_in_engine_kwargs() -> None:
    engine = make_capturing_engine(
        {
            "web.post": PolicyConfig(
                policies=[
                    DeterministicPolicy(
                        dimension="approved_destinations",
                        operator="in",
                        values=frozenset({"ibkr", "yahoo"}),
                        param="destination",
                        breach_verdict="BLOCK",
                    )
                ]
            )
        }
    )
    executor = AsyncMock(return_value={"status": "ok"})
    post = make_post(engine, registry={"ibkr": executor})

    await post(
        agent_id="agent-1",
        destination="ibkr",
        payload={"hello": "world"},
    )

    assert len(engine.captured_kwargs) == 1
    assert "executor" not in engine.captured_kwargs[0]
    assert "url" not in engine.captured_kwargs[0]
    assert "destination" in engine.captured_kwargs[0]


@pytest.mark.parametrize(
    "factory,skill,selector,params",
    [
        (make_charge, "finance.charge", "provider", {"amount": 2, "currency": "USD"}),
        (make_spend, "finance.spend", "service", {"amount_usd": 2}),
        (make_send, "comms.send", "channel", {"recipient": "alice", "text": "hi"}),
        (make_post, "web.post", "destination", {"payload": {"message": "hi"}}),
    ],
)
def test_registry_execution_and_replay(tmp_path, factory, skill, selector, params):
    import asyncio

    from limenex.core.engine import ConfirmedNonExecution
    from limenex.core.policy import IdempotencyConflictError, ReservationCheck
    from limenex.core.sqlite_store import SQLiteStateStore

    store = SQLiteStateStore(tmp_path / "state.db")
    policy = DeterministicPolicy("calls", "lte", 10, breach_verdict="BLOCK")
    engine = PolicyEngine(InMemoryPolicyStore({skill: PolicyConfig([policy])}), store)
    calls = []
    original = ValueError("provider confirmed rejection")

    class Registry(dict):
        def __contains__(self, value):
            if locked:
                pytest.fail("Registry accessed on replay")
            return super().__contains__(value)

        def __getitem__(self, value):
            if locked:
                pytest.fail("Registry accessed on replay")
            return super().__getitem__(value)

    def executor(**kw):
        assert kw == params
        assert store.get("agent", "calls") == 0
        assert store.inspect_checks(
            "agent", (ReservationCheck("calls", "lte", 0, 0, "BLOCK"),)
        ) == (False,)
        calls.append(kw)
        if len(calls) == 1:
            raise ConfirmedNonExecution() from original
        return "ok"

    registry = Registry()
    locked = False
    action = factory(engine, registry)
    args = dict(agent_id="agent", **{selector: "backend"}, **params)

    async def exercise():
        nonlocal locked
        with engine.idempotency_key("job"):
            with pytest.raises(UnregisteredExecutorError):
                await action(**args)
        registry["backend"] = executor
        with engine.idempotency_key("failed"):
            with pytest.raises(ValueError) as err:
                await action(**args)
            assert err.value is original
            assert (await action(**args)).reservation_status == "released"
        with engine.idempotency_key("job"):
            assert await action(**args) == "ok"
            registry.clear()
            locked = True
            replay = await action(**args)
            assert replay.replayed and replay.reservation_status == "settled"
            with pytest.raises(IdempotencyConflictError):
                await action(**{**args, selector: "unknown"})
        assert len(calls) == 2 and store.get("agent", "calls") == 1

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "factory,skill",
    [
        (make_delete, "filesystem.delete"),
        (make_write, "filesystem.write"),
        (make_move, "filesystem.move"),
    ],
)
def test_filesystem_confirmed_nonexecution_releases(tmp_path, factory, skill):
    from limenex.core.sqlite_store import SQLiteStateStore

    store = SQLiteStateStore(tmp_path / "state.db")
    policy = DeterministicPolicy("calls", "lt", 1, breach_verdict="BLOCK")
    engine = PolicyEngine(InMemoryPolicyStore({skill: PolicyConfig([policy])}), store)
    action = factory(engine)
    missing = str(tmp_path / "absent" / "file")
    args = (missing,) if factory is make_delete else (missing, str(tmp_path / "target"))
    with engine.idempotency_key("job"):
        with pytest.raises(FileNotFoundError):
            action("agent", *args)
        replay = action("agent", *args)
        assert replay.replayed and replay.reservation_status == "released"
    assert store.get("agent", "calls") == 0


@pytest.mark.parametrize("phase", ["open", "write"])
def test_write_permission_error_capacity_depends_on_failure_point(
    tmp_path, monkeypatch, phase
):
    from datetime import datetime, timezone
    from pathlib import Path

    from limenex.core.sqlite_store import SQLiteStateStore

    target = tmp_path / "target.txt"
    target.write_text("original", encoding="utf-8")
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = SQLiteStateStore(tmp_path / "state.db", clock=lambda: now)
    cap = DeterministicPolicy("calls", "lt", 1, breach_verdict="BLOCK")
    engine = PolicyEngine(
        InMemoryPolicyStore({"filesystem.write": PolicyConfig([cap])}), store
    )
    write = make_write(engine)
    original_open = Path.open
    denied = PermissionError("target denied")

    class FailingWriter:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self.stream.close()

        def write(self, content):
            raise denied

    def target_open(path, *args, **kwargs):
        if path != target or not args or args[0] != "w":
            return original_open(path, *args, **kwargs)
        if phase == "open":
            raise denied
        return FailingWriter(original_open(path, *args, **kwargs))

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", target_open)
        with (
            engine.idempotency_key("attempt"),
            pytest.raises(PermissionError) as caught,
        ):
            write("agent", str(target), "replacement")
    assert caught.value is denied
    assert store.get("agent", "calls") == 0

    with engine.idempotency_key("probe"):
        if phase == "open":
            assert target.read_text(encoding="utf-8") == "original"
            write("agent", str(target), "probe")
            assert target.read_text(encoding="utf-8") == "probe"
            assert store.get("agent", "calls") == 1
        else:
            # Opening the existing file already truncated it before write failed.
            assert target.read_bytes() == b""
            with pytest.raises(BlockedError):
                write("agent", str(target), "probe")
            assert target.read_bytes() == b""


def test_dispatched_timeout_holds_until_unknown(tmp_path):
    import asyncio
    from datetime import datetime, timedelta, timezone

    from limenex.core.sqlite_store import SQLiteStateStore

    now = datetime.now(timezone.utc)
    store = SQLiteStateStore(tmp_path / "state.db", clock=lambda: now)
    policy = DeterministicPolicy("calls", "lt", 1, breach_verdict="BLOCK")
    engine = PolicyEngine(
        InMemoryPolicyStore({"finance.charge": PolicyConfig([policy])}), store
    )
    calls = []

    async def executor(**kw):
        calls.append(kw)
        raise TimeoutError("response lost")

    charge = make_charge(engine, {"provider": executor})

    async def exercise():
        nonlocal now
        with engine.idempotency_key("request"):
            with pytest.raises(TimeoutError):
                await charge("agent", "provider", 1, "USD")
            active = await charge("agent", "provider", 1, "USD")
            assert active.reservation_status == "active"
            now += timedelta(minutes=5)
            unknown = await charge("agent", "provider", 1, "USD")
            assert unknown.reservation_status == "unknown"
            assert unknown.reservation_id == active.reservation_id
        assert len(calls) == 1

    asyncio.run(exercise())


def test_concurrent_retry_and_nested_key_isolation(tmp_path):
    import asyncio

    from limenex.core.sqlite_store import SQLiteStateStore

    store = SQLiteStateStore(tmp_path / "state.db")
    config = PolicyConfig(
        [DeterministicPolicy("calls", "lt", 10, breach_verdict="BLOCK")]
    )
    engine = PolicyEngine(
        InMemoryPolicyStore({"outer": config, "inner": config}), store
    )

    async def exercise():
        entered, finish = asyncio.Event(), asyncio.Event()
        calls = []

        @engine.governed("inner")
        async def inner(agent_id):
            calls.append("inner")

        @engine.governed("outer")
        async def outer(agent_id):
            calls.append("outer")
            await inner(agent_id)
            entered.set()
            await finish.wait()
            return 7

        async def attempt():
            with engine.idempotency_key("stable"):
                return await outer("agent")

        task = asyncio.create_task(attempt())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            replay = await attempt()
            assert replay.replayed and replay.reservation_status == "active"
        finally:
            finish.set()
            assert await task == 7
        assert (await attempt()).reservation_status == "settled"
        assert calls == ["outer", "inner"] and store.get("agent", "calls") == 2

    asyncio.run(exercise())


def test_charge_precision_rejection_leaves_key_unbound(tmp_path):
    import asyncio

    from limenex.core.engine import LimenexConfigError
    from limenex.core.sqlite_store import SQLiteStateStore

    store = SQLiteStateStore(tmp_path / "state.db")
    cap = DeterministicPolicy("usage", "lte", 2**54, "amount", "BLOCK")
    engine = PolicyEngine(
        InMemoryPolicyStore({"finance.charge": PolicyConfig([cap])}), store
    )
    calls = []
    charge = make_charge(engine, {"provider": lambda **kw: calls.append(kw["amount"])})

    async def exercise():
        with engine.idempotency_key("job"):
            with pytest.raises(LimenexConfigError, match="exactly representable"):
                await charge("agent", "provider", 2**53 + 1, "USD")
            assert calls == []
            await charge("agent", "provider", 2**53, "USD")
        assert calls == [2**53] and store.get("agent", "usage") == 2**53

    asyncio.run(exercise())


def test_settlement_error_does_not_repeat_successful_executor(tmp_path, monkeypatch):
    import asyncio

    from limenex.core.sqlite_store import SQLiteStateStore

    store = SQLiteStateStore(tmp_path / "state.db")
    cap = DeterministicPolicy("calls", "lt", 1, breach_verdict="BLOCK")
    engine = PolicyEngine(
        InMemoryPolicyStore({"finance.charge": PolicyConfig([cap])}), store
    )
    calls = []
    charge = make_charge(engine, {"provider": lambda **kw: calls.append(kw)})

    def fail(reservation_id):
        raise OSError("storage unavailable")

    monkeypatch.setattr(store, "settle", fail)

    async def exercise():
        with engine.idempotency_key("job"):
            with pytest.raises(RuntimeError, match="Could not settle") as caught:
                await charge("agent", "provider", 2, "USD")
            replay = await charge("agent", "provider", 2, "USD")
        assert replay.reservation_status == "active"
        assert replay.reservation_id in str(caught.value) and len(calls) == 1

    asyncio.run(exercise())


def test_stateless_pending_expiry_preserves_key_without_usage(tmp_path):
    import asyncio
    from datetime import datetime, timedelta, timezone

    from limenex.core.sqlite_store import SQLiteStateStore

    now = datetime.now(timezone.utc)
    path = tmp_path / "state.db"
    cap = DeterministicPolicy("amount", "lte", 0, "amount", "ESCALATE", stateful=False)
    policies = InMemoryPolicyStore({"finance.charge": PolicyConfig([cap])})
    calls = []

    async def exercise():
        nonlocal now
        for status in ("pending", "expired"):
            store = SQLiteStateStore(path, clock=lambda: now)
            engine = PolicyEngine(policies, store)
            charge = make_charge(engine, {"provider": lambda **kw: calls.append(kw)})
            with (
                engine.idempotency_key("job"),
                pytest.raises(EscalationRequired) as caught,
            ):
                await charge("agent", "provider", 1, "USD")
            result = caught.value.result
            assert (
                result.reservation_status == status and result.idempotency_key == "job"
            )
            if status == "pending":
                rid = result.reservation_id
                assert not result.replayed
            else:
                assert result.replayed and result.reservation_id == rid
            assert store.get("agent", "amount") == 0 and not calls
            now += timedelta(days=1)

    asyncio.run(exercise())


@pytest.mark.parametrize("generic", [False, True])
def test_approved_nested_arguments_are_the_ones_dispatched(tmp_path, generic):
    import asyncio

    from limenex.core.policy import IdempotencyConflictError, SemanticPolicy
    from limenex.core.sqlite_store import SQLiteStateStore

    async def exercise():
        entered, resume = asyncio.Event(), asyncio.Event()
        sent = []

        async def evaluator(intent, rule):
            assert "original" in intent
            entered.set()
            await resume.wait()
            return "ALLOW"

        engine = PolicyEngine(
            InMemoryPolicyStore(
                {"web.post": PolicyConfig([SemanticPolicy("inspect")])}
            ),
            SQLiteStateStore(tmp_path / "state.db"),
            evaluator,
        )
        if generic:

            @engine.governed("web.post")
            async def post(agent_id, /, destination, *, payload):
                sent.append(payload["items"][0])

        else:
            post = make_post(
                engine, {"service": lambda payload: sent.append(payload["items"][0])}
            )
        payload = {"items": ["original"]}
        with engine.idempotency_key("job"):
            task = asyncio.create_task(post("agent", "service", payload=payload))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                payload["items"][0] = "changed"
            finally:
                resume.set()
                await task
            assert sent == ["original"]
            assert (
                await post("agent", "service", payload={"items": ["original"]})
            ).replayed
            with pytest.raises(IdempotencyConflictError):
                await post("agent", "service", payload=payload)

    asyncio.run(exercise())


@pytest.mark.parametrize("as_key", [False, True])
def test_surrogate_pair_cannot_replay_scalar(tmp_path, as_key):
    import asyncio

    from limenex.core.engine import LimenexConfigError
    from limenex.core.sqlite_store import SQLiteStateStore

    config = PolicyConfig(
        [DeterministicPolicy("usage", "lt", 10, breach_verdict="BLOCK")]
    )
    engine = PolicyEngine(
        InMemoryPolicyStore({"web.post": config}), SQLiteStateStore(tmp_path / "db")
    )
    calls = []
    post = make_post(engine, {"service": lambda payload: calls.append(payload)})
    scalar, pair = "\U0001f600", "\ud83d\ude00"

    def data(text):
        return {text: 1} if as_key else {"items": [text]}

    async def exercise():
        with engine.idempotency_key("job"):
            await post("agent", "service", data(scalar))
            with pytest.raises(LimenexConfigError, match="Surrogate"):
                await post("agent", "service", data(pair))
            assert (await post("agent", "service", data(scalar))).replayed
        assert calls == [data(scalar)]

    asyncio.run(exercise())


def test_same_key_conflict_resolved_at_final_admission(tmp_path):
    import asyncio
    import sqlite3

    from limenex.core.policy import SemanticPolicy
    from limenex.core.sqlite_store import SQLiteStateStore

    async def exercise():
        path = tmp_path / "db"
        gate = asyncio.Event()
        arrivals, calls = [], []

        async def evaluate(*args):
            arrivals.append(1)
            if len(arrivals) == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), 2)
            return "ALLOW"

        config = PolicyConfig(
            [
                SemanticPolicy("inspect"),
                DeterministicPolicy("calls", "lt", 2, breach_verdict="BLOCK"),
            ]
        )
        engine = PolicyEngine(
            InMemoryPolicyStore({"web.post": config}), SQLiteStateStore(path), evaluate
        )
        post = make_post(engine, {"service": lambda payload: calls.append(payload)})

        async def attempt():
            with engine.idempotency_key("job"):
                return await post("agent", "service", {})

        results = await asyncio.gather(attempt(), attempt())
        assert len(arrivals) == 2 and calls == [{}]
        (replay,) = [r for r in results if r is not None]
        assert replay.replayed and not replay.may_dispatch
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT id,status FROM reservations").fetchall() == [
                (replay.reservation_id, "settled")
            ]
            assert db.execute(
                "SELECT count(*) FROM events WHERE kind='settled'"
            ).fetchone() == (1,)

    asyncio.run(exercise())


@pytest.mark.parametrize("operation", ["write", "delete", "move"])
def test_filesystem_effect_occurs_during_live_hold(tmp_path, monkeypatch, operation):
    import shutil
    import sqlite3
    from pathlib import Path

    from limenex.core.sqlite_store import SQLiteStateStore

    path, source, dest = tmp_path / "db", tmp_path / "source", tmp_path / "dest"
    source.write_text("old")
    config = PolicyConfig(
        [DeterministicPolicy("calls", "lt", 1, breach_verdict="BLOCK")]
    )
    engine = PolicyEngine(
        InMemoryPolicyStore({f"filesystem.{operation}": config}), SQLiteStateStore(path)
    )
    factory, owner, name, args = {
        "delete": (make_delete, Path, "unlink", (str(source),)),
        "write": (make_write, Path, "open", (str(source), "new")),
        "move": (make_move, shutil, "move", (str(source), str(dest))),
    }[operation]
    actual = getattr(owner, name)
    seen = []

    def observe(*a, **kw):
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT status FROM reservations").fetchall() == [
                ("active",)
            ]
            assert db.execute("SELECT kind FROM events").fetchall() == [
                ("reservation",)
            ]
        seen.append(1)
        return actual(*a, **kw)

    with monkeypatch.context() as m:
        m.setattr(owner, name, observe)
        factory(engine)("agent", *args)
    assert seen == [1]
    if operation == "write":
        assert source.read_text() == "new"
    else:
        assert not source.exists()
        if operation == "move":
            assert dest.read_text() == "old"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT status FROM reservations").fetchall() == [
            ("settled",)
        ]
        assert db.execute(
            "SELECT COUNT(*) FROM events WHERE kind='settled'"
        ).fetchone() == (1,)


@pytest.mark.parametrize("blocked", [False, True])
def test_audit_mutation_cannot_change_charge_outcome(tmp_path, blocked):
    import asyncio
    import sqlite3

    from limenex.core.sqlite_store import SQLiteStateStore

    observed = []
    calls = []

    class RedactingLogger:
        def log(self, result, arguments):
            observed.append((result.verdict, result.reservation_id))
            result.reservation_id = "redacted"
            result.verdict = "ALLOW"
            result.may_dispatch = True
            arguments["amount"] = 999

    path = tmp_path / "state.db"
    cap = DeterministicPolicy("usage", "lte", 0 if blocked else 5, "amount", "BLOCK")
    engine = PolicyEngine(
        InMemoryPolicyStore({"finance.charge": PolicyConfig([cap])}),
        SQLiteStateStore(path),
        audit_logger=RedactingLogger(),
    )
    charge = make_charge(engine, {"provider": lambda **kw: calls.append(kw["amount"])})
    if blocked:
        with pytest.raises(BlockedError) as caught:
            asyncio.run(charge("agent", "provider", 5, "USD"))
        assert caught.value.result.verdict == "BLOCK"
        assert observed == [("BLOCK", None)] and calls == []
    else:
        asyncio.run(charge("agent", "provider", 5, "USD"))
        assert len(observed) == 1 and observed[0][0] == "ALLOW" and calls == [5]

    with sqlite3.connect(path) as db:
        assert db.execute("SELECT id, status FROM reservations").fetchall() == (
            [] if blocked else [(observed[0][1], "settled")]
        )
        assert db.execute(
            "SELECT rid, amount FROM events WHERE kind='settled'"
        ).fetchall() == ([] if blocked else [(observed[0][1], 5)])

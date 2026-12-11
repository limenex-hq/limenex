import asyncio
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from limenex.core.engine import EscalationRequired, PolicyEngine
from limenex.core.policy import DeterministicPolicy, ReservationTransitionError
from limenex.core.sqlite_store import SQLiteStateStore
from limenex.skills.filesystem import make_write
from limenex.skills.finance import make_spend


def test_spend_approval_reopens_original_reservation(tmp_path):
    path = tmp_path / "state.db"
    rule = DeterministicPolicy("usage", "lte", 5, "amount_usd", "ESCALATE")
    config = {"finance.spend": SimpleNamespace(policies=[rule])}
    sender, receiver = AsyncMock(), AsyncMock()

    async def exercise():
        first = PolicyEngine(config, SQLiteStateStore(path))
        spend = make_spend(first, {"demo": sender})
        first.register_binding(spend, "billing:v1", selector="demo")
        with first.idempotency_key("order-1"), pytest.raises(EscalationRequired) as exc:
            await spend("agent", "demo", 10)
        initial = exc.value.result
        sender.assert_not_called()

        store = SQLiteStateStore(path)
        reviewer = PolicyEngine(config, store)
        resumed = make_spend(reviewer, {"demo": receiver})
        reviewer.register_binding(resumed, "billing:v1", selector="demo")
        (pending,) = store.list_pending("agent")
        assert pending.id == initial.pending_id and pending.idempotency_key == "order-1"
        assert pending.kwargs == {
            "agent_id": "agent",
            "service": "demo",
            "amount_usd": 10,
        }
        assert store.get("agent", "usage") == 0
        approved = await reviewer.aapprove(pending.id, approver="reviewer")
        assert approved.reservation_id == initial.reservation_id
        assert approved.reservation_status == "settled"
        assert store.get_pending(pending.id).status == "approved"
        with pytest.raises(ReservationTransitionError):
            await reviewer.aapprove(pending.id)
        with (
            reviewer.idempotency_key("order-1"),
            pytest.raises(EscalationRequired) as replay,
        ):
            await resumed("agent", "demo", 10)
        assert replay.value.result.replayed and not replay.value.result.may_dispatch
        receiver.assert_awaited_once_with(amount_usd=10)
        sender.assert_not_called()
        assert store.get("agent", "usage") == 10
        assert store.list_pending("agent") == []

    asyncio.run(exercise())


def test_write_waits_for_durable_approval(tmp_path):
    path = tmp_path / "db"
    target = tmp_path / "reviewed.txt"
    target.write_text("original", encoding="utf-8")
    rule = DeterministicPolicy("writes", "lt", 0, breach_verdict="ESCALATE")
    config = {"filesystem.write": SimpleNamespace(policies=[rule])}
    engine = PolicyEngine(config, SQLiteStateStore(path))
    write = make_write(engine)
    with pytest.raises(EscalationRequired) as exc:
        write("agent", str(target), "approved content")
    peer = SQLiteStateStore(path)
    (pending,) = peer.list_pending("agent")
    assert pending.id == exc.value.result.pending_id
    assert target.read_text(encoding="utf-8") == "original"
    assert peer.get("agent", "writes") == 0
    engine.approve(pending.id)
    assert target.read_text(encoding="utf-8") == "approved content"
    assert peer.get_pending(pending.id).status == "approved"
    assert peer.get("agent", "writes") == 1


def test_worked_example_runs_offline():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "examples.pending_spend"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    lines = result.stdout.splitlines()
    assert lines[0] == "Mock executor: USD 45.00"
    assert lines[1].startswith("Pending: ") and lines[1].endswith(
        "; requested USD 10.00"
    )
    assert lines[2:] == [
        "Settled before approval: USD 45.00",
        "Mock executor: USD 10.00",
        "Settled after approval: USD 55.00",
    ]

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier
from types import SimpleNamespace

import pytest

from limenex.core.engine import ConfirmedNonExecution, PolicyEngine
from limenex.core.policy import DeterministicPolicy, ReservationTransitionError
from limenex.core.sqlite_store import SQLiteStateStore


def runtime(path, clock, execute):
    store = SQLiteStateStore(path, clock=lambda: clock[0])
    rule = DeterministicPolicy("usage", "lte", 0, "amount", "ESCALATE")
    engine = PolicyEngine({"work": SimpleNamespace(policies=[rule])}, store)

    @engine.governed("work", raise_on=())
    def work(agent_id, amount):
        return execute(amount)

    engine.register_binding(work, "worker:v1")
    return store, engine, work


def pending(work, engine):
    with engine.idempotency_key("job"):
        return work("agent", 4)


@pytest.mark.parametrize("confirmed", [False, True])
def test_failed_resolution_never_dispatches_again(tmp_path, confirmed):
    calls = []
    clock = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    path = tmp_path / "state.db"

    def fail(amount):
        calls.append(amount)
        if confirmed:
            raise ConfirmedNonExecution() from ValueError("before send")
        raise TimeoutError("dispatch not confirmed")

    store, engine, work = runtime(path, clock, fail)
    first = pending(work, engine)
    with pytest.raises(ValueError if confirmed else TimeoutError):
        engine.approve(first.pending_id)
    store, engine, work = runtime(path, clock, fail)
    replay = pending(work, engine)
    assert replay.reservation_status == ("released" if confirmed else "active")
    clock[0] += timedelta(seconds=300)
    replay = pending(work, engine)
    assert replay.reservation_status == ("released" if confirmed else "unknown")
    assert replay.replayed and not replay.may_dispatch
    assert replay.reservation_id == first.reservation_id
    assert store.get_pending(first.pending_id).status == "approved"
    with pytest.raises(ReservationTransitionError):
        engine.approve(first.pending_id)
    assert calls == [4] and store.get("agent", "usage") == 0


def test_reopen_after_claim_before_executor_effect(tmp_path):
    clock = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    path = tmp_path / "state.db"
    effects = []
    store, engine, work = runtime(path, clock, effects.append)
    first = pending(work, engine)
    commit = store._resolve_pending

    def stop_after_commit(*args, **kwargs):
        done = commit(*args, **kwargs)
        assert done.status == "approved"
        raise InterruptedError("after claim, before invocation")

    store._resolve_pending = stop_after_commit
    with pytest.raises(InterruptedError):
        engine.approve(first.pending_id)
    store, engine, work = runtime(path, clock, effects.append)
    assert pending(work, engine).reservation_status == "active"
    with pytest.raises(ReservationTransitionError):
        engine.approve(first.pending_id)
    clock[0] += timedelta(seconds=300)
    assert pending(work, engine).reservation_status == "unknown"
    assert effects == [] and store.get("agent", "usage") == 0


def test_approve_reject_race_has_one_external_outcome(tmp_path):
    clock = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    path = tmp_path / "state.db"
    effects = []
    store, engine, work = runtime(path, clock, effects.append)
    first = pending(work, engine)
    barrier = Barrier(2)

    def resolve(operation):
        _, peer, _ = runtime(path, clock, effects.append)
        barrier.wait(timeout=10)
        try:
            getattr(peer, operation)(first.pending_id, approver=operation)
        except ReservationTransitionError:
            return None
        return operation

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = list(pool.map(resolve, ("approve", "reject")))
    assert winners.count(None) == 1
    approved = "approve" in winners
    record = store.get_pending(first.pending_id)
    assert record.approver == ("approve" if approved else "reject")
    assert record.status == ("approved" if approved else "rejected")
    assert effects == ([4] if approved else [])
    assert store.get("agent", "usage") == (4 if approved else 0)
    replay = pending(work, engine)
    assert replay.replayed and not replay.may_dispatch
    assert replay.reservation_status == ("settled" if approved else "released")

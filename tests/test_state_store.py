from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from threading import RLock
from uuid import uuid4

import pytest

from limenex.core.policy import (
    AsyncReservationStateStore,
    AsyncStateStore,
    HoldTarget,
    IdempotencyConflictError,
    Reservation,
    ReservationCheck,
    ReservationDecision,
    ReservationRequest,
    ReservationStateStore,
    ReservationTransitionError,
    StateStore,
)
from limenex.core.sqlite_store import SQLiteStateStore

_LIVE = {"active", "pending"}


@dataclass
class Clock:
    now: datetime = field(
        default_factory=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc)
    )


@dataclass
class Entry:
    request: ReservationRequest
    decision: ReservationDecision


def _identity(request: ReservationRequest) -> tuple:
    targets = frozenset((t.dimension, t.amount) for t in request.targets)
    windows = frozenset((c.dimension, c.window_seconds) for c in request.checks)
    return (
        request.skill_id,
        request.agent_id,
        request.argument_identity,
        targets,
        windows,
    )


class MemoryReservations:
    """Reference backend for the store contract tests."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.lock = RLock()
        self.by_id: dict[str, Entry] = {}
        self.by_key: dict[str, str] = {}
        self.events: list[tuple[str, str, datetime, float]] = []

    def _expire(self) -> None:
        for entry in self.by_id.values():
            r = entry.decision.reservation
            assert r is not None
            if r.status in _LIVE and self.clock.now >= r.expires_at:
                status = "expired" if r.status == "pending" else "unknown"
                self._set_status(entry, status)

    @staticmethod
    def _set_status(entry: Entry, status) -> None:
        r = entry.decision.reservation
        assert r is not None
        entry.decision = replace(
            entry.decision, reservation=replace(r, status=status), replayed=True
        )

    def _in_window(self, timestamp: datetime, seconds: int | None) -> bool:
        if seconds is None:
            return True
        return self.clock.now - timedelta(seconds=seconds) < timestamp <= self.clock.now

    def get(
        self, agent_id: str, dimension: str, window_seconds: int | None = None
    ) -> float:
        with self.lock:
            return sum(
                (
                    amount
                    for agent, dim, timestamp, amount in self.events
                    if agent == agent_id
                    and dim == dimension
                    and self._in_window(timestamp, window_seconds)
                ),
                0.0,
            )

    def _passes(self, agent_id: str, check: ReservationCheck) -> bool:
        base = sum(
            (
                Fraction(amount)
                for agent, dimension, timestamp, amount in self.events
                if agent == agent_id
                and dimension == check.dimension
                and self._in_window(timestamp, check.window_seconds)
            ),
            Fraction(check.comparison_delta),
        )
        lower = upper = base
        for entry in self.by_id.values():
            r = entry.decision.reservation
            assert r is not None
            if (
                r.agent_id == agent_id
                and r.status in _LIVE
                and self._in_window(r.created_at, check.window_seconds)
            ):
                for target in r.targets:
                    if target.dimension != check.dimension:
                        continue
                    lower += min(Fraction(target.amount), 0)
                    upper += max(Fraction(target.amount), 0)

        threshold = Fraction(check.threshold)
        match check.operator:
            case "lt":
                return upper < threshold
            case "lte":
                return upper <= threshold
            case "gt":
                return lower > threshold
            case "gte":
                return lower >= threshold
            case "eq":
                return lower == upper == threshold
            case "neq":
                return upper < threshold or threshold < lower
            case _:
                raise ValueError(f"Unsupported reservation operator: {check.operator}")

    def reserve(self, request: ReservationRequest) -> ReservationDecision:
        if len(request.targets) != 1:
            raise ValueError("reserve requires exactly one target")
        return self.reserve_many(request)

    def reserve_many(self, request: ReservationRequest) -> ReservationDecision:
        with self.lock:
            prior_id = self.by_key.get(request.idempotency_key)
            if prior_id is not None:
                entry = self.by_id[prior_id]
                if _identity(entry.request) != _identity(request):
                    raise IdempotencyConflictError(request.idempotency_key)
                self._expire()
                return replace(entry.decision, replayed=True)

            self._expire()
            verdict = "ALLOW"
            index = None
            for i, check in enumerate(request.checks):
                if not self._passes(request.agent_id, check):
                    verdict = check.breach_verdict
                    index = i
                    break

            if verdict == "BLOCK":
                return ReservationDecision("BLOCK", None, index)

            pending = verdict == "ESCALATE"
            ttl = (
                request.pending_ttl_seconds
                if pending
                else request.execution_ttl_seconds
            )
            r = Reservation(
                id=uuid4().hex,
                idempotency_key=request.idempotency_key,
                agent_id=request.agent_id,
                targets=request.targets,
                created_at=self.clock.now,
                expires_at=self.clock.now + timedelta(seconds=ttl),
                status="pending" if pending else "active",
            )
            decision = ReservationDecision(verdict, r, index)
            self.by_id[r.id] = Entry(request, decision)
            self.by_key[request.idempotency_key] = r.id
            return decision

    def _entry(self, reservation_id: str) -> Entry:
        if reservation_id not in self.by_id:
            raise ReservationTransitionError(reservation_id)
        self._expire()
        return self.by_id[reservation_id]

    def settle(self, reservation_id: str) -> None:
        with self.lock:
            entry = self._entry(reservation_id)
            r = entry.decision.reservation
            assert r is not None
            if r.status == "settled":
                return
            if r.status != "active":
                raise ReservationTransitionError(r.status)
            self.events.extend(
                (r.agent_id, t.dimension, r.created_at, t.amount) for t in r.targets
            )
            self._set_status(entry, "settled")

    def release(self, reservation_id: str) -> None:
        with self.lock:
            entry = self._entry(reservation_id)
            r = entry.decision.reservation
            assert r is not None
            if r.status == "released":
                return
            if r.status not in _LIVE:
                raise ReservationTransitionError(r.status)
            self._set_status(entry, "released")

    def record(self, agent_id: str, dimension: str, value: float) -> None:
        with self.lock:
            request = ReservationRequest(
                uuid4().hex,
                "record",
                agent_id,
                b"",
                (HoldTarget(dimension, value),),
                (),
            )
            decision = self.reserve(request)
            assert decision.reservation is not None
            self.settle(decision.reservation.id)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture(params=["memory", "sqlite"])
def store(request, clock: Clock, tmp_path) -> ReservationStateStore:
    if request.param == "memory":
        return MemoryReservations(clock)
    return SQLiteStateStore(tmp_path / "state.db", clock=lambda: clock.now)


def spend(key: str, amount: float = 10, limit: float = 10) -> ReservationRequest:
    return ReservationRequest(
        idempotency_key=key,
        skill_id="finance.spend",
        agent_id="agent",
        argument_identity=f"amount={amount}".encode(),
        targets=(HoldTarget("spend", amount),),
        checks=(ReservationCheck("spend", "lte", limit, amount, "BLOCK"),),
    )


def pair(key: str) -> ReservationRequest:
    return replace(
        spend(key),
        targets=(HoldTarget("spend", 10), HoldTarget("calls", 1)),
        checks=(
            ReservationCheck("spend", "lte", 10, 10, "BLOCK"),
            ReservationCheck("calls", "lte", 1, 1, "BLOCK"),
        ),
    )


def reservation(decision: ReservationDecision) -> Reservation:
    assert decision.reservation is not None
    return decision.reservation


@pytest.mark.parametrize("method", ["reserve", "reserve_many"])
def test_single_target_admission_and_settlement(store, method):
    req = spend("A")
    fresh = getattr(store, method)(req)
    assert fresh.verdict == "ALLOW" and fresh.may_dispatch
    assert not fresh.replayed
    assert reservation(fresh).status == "active"
    assert store.get("agent", "spend") == 0
    assert store.reserve(spend("B")).verdict == "BLOCK"

    store.settle(reservation(fresh).id)
    store.settle(reservation(fresh).id)
    assert store.get("agent", "spend") == 10
    replay = store.reserve(req)
    assert replay.replayed and not replay.may_dispatch
    assert reservation(replay).id == reservation(fresh).id
    assert reservation(replay).status == "settled"
    with pytest.raises(ReservationTransitionError):
        store.release(reservation(fresh).id)
    assert store.get("agent", "spend") == 10


def test_release_is_idempotent_for_entire_batch(store):
    req = pair("A")
    fresh = store.reserve_many(req)
    rid = reservation(fresh).id
    store.release(rid)
    store.release(rid)
    with pytest.raises(ReservationTransitionError):
        store.settle(rid)
    replay = store.reserve_many(req)
    assert replay.replayed and not replay.may_dispatch
    assert reservation(replay).id == rid
    assert reservation(replay).status == "released"
    assert store.get("agent", "spend") == store.get("agent", "calls") == 0
    assert store.reserve_many(pair("B")).may_dispatch


@pytest.mark.parametrize("operation", ["settle", "release"])
def test_unknown_reservation_id_is_rejected(store, operation):
    with pytest.raises(ReservationTransitionError):
        getattr(store, operation)("missing")


def test_execution_expiry_unbinds_capacity_not_the_original_key(store, clock):
    req = replace(spend("A"), execution_ttl_seconds=7)
    first = store.reserve(req)
    a = reservation(first)
    assert a.expires_at == clock.now + timedelta(seconds=7)

    clock.now = a.expires_at - timedelta(microseconds=1)
    replay = store.reserve(req)
    assert replay.replayed and not replay.may_dispatch
    assert reservation(replay) == a

    b_req = spend("B")
    blocked = store.reserve(b_req)
    assert blocked.verdict == "BLOCK" and blocked.reservation is None
    assert not blocked.replayed and not blocked.may_dispatch

    clock.now = a.expires_at
    b = store.reserve(b_req)
    assert b.verdict == "ALLOW" and b.may_dispatch and not b.replayed
    assert reservation(b).id != a.id

    unknown = store.reserve(req)
    assert unknown.replayed and not unknown.may_dispatch
    assert reservation(unknown).id == a.id
    assert reservation(unknown).status == "unknown"
    with pytest.raises(ReservationTransitionError):
        store.settle(a.id)
    assert store.get("agent", "spend") == 0
    assert reservation(store.reserve(b_req)) == reservation(b)


def _fresh_pending_case(store, req):
    if not isinstance(store, SQLiteStateStore):
        return req, store.reserve_many(req)
    req = replace(req, argument_identity=b'{"amount":10}')
    observations = store.inspect_checks(req.agent_id, req.checks)
    index = observations.index(False)
    check = req.checks[index]
    decision, _ = store.reserve_ordered(
        req, observations, check.breach_verdict, index, check.dimension
    )
    assert decision.pending_id is not None
    return req, decision


def test_pending_expiry_frees_all_targets_without_settlement(store, clock):
    req = pair("P")
    req = replace(
        req,
        checks=(replace(req.checks[0], threshold=0, breach_verdict="ESCALATE"),)
        + req.checks[1:],
        pending_ttl_seconds=11,
    )
    req, pending = _fresh_pending_case(store, req)
    p = reservation(pending)
    assert pending.verdict == "ESCALATE" and not pending.may_dispatch
    assert p.status == "pending"
    assert p.expires_at == clock.now + timedelta(seconds=11)
    with pytest.raises(ReservationTransitionError):
        store.settle(p.id)

    clock.now = p.expires_at - timedelta(microseconds=1)
    for target, check in zip(pair("probe").targets, pair("probe").checks):
        probe = replace(pair("probe"), targets=(target,), checks=(check,))
        assert store.reserve(probe).verdict == "BLOCK"
    assert store.get("agent", "spend") == store.get("agent", "calls") == 0

    clock.now = p.expires_at
    fresh_req = pair("B")
    fresh = store.reserve_many(fresh_req)
    assert fresh.verdict == "ALLOW" and fresh.may_dispatch and not fresh.replayed
    expired = store.reserve_many(req)
    assert expired.replayed and not expired.may_dispatch
    assert reservation(expired).id == p.id
    assert reservation(expired).status == "expired"
    assert store.get("agent", "spend") == store.get("agent", "calls") == 0
    assert reservation(store.reserve_many(fresh_req)) == reservation(fresh)


@pytest.mark.parametrize("first", ["BLOCK", "ESCALATE"])
def test_first_breach_controls_the_whole_batch(store, first):
    req = pair("A")
    block = replace(req.checks[0], threshold=0)
    escalate = replace(req.checks[1], threshold=0, breach_verdict="ESCALATE")
    checks = (block, escalate) if first == "BLOCK" else (escalate, block)
    candidate = replace(req, checks=checks)
    if first == "ESCALATE":
        candidate, result = _fresh_pending_case(store, candidate)
    else:
        result = store.reserve_many(candidate)
    assert result.verdict == first and result.triggered_check_index == 0
    assert not result.replayed and not result.may_dispatch
    assert store.get("agent", "spend") == store.get("agent", "calls") == 0

    if first == "BLOCK":
        assert result.reservation is None
        fresh = store.reserve_many(req)
        assert fresh.may_dispatch and not fresh.replayed
    else:
        p = reservation(result)
        assert p.status == "pending" and p.targets == req.targets
        for target, check in zip(req.targets, req.checks):
            probe = replace(
                req, idempotency_key="probe", targets=(target,), checks=(check,)
            )
            assert store.reserve(probe).verdict == "BLOCK"
        assert reservation(store.reserve_many(candidate)).id == p.id


def test_later_block_leaves_earlier_target_free(store):
    req = pair("A")
    denied = replace(req, checks=(req.checks[0], replace(req.checks[1], threshold=0)))
    result = store.reserve_many(denied)
    assert result.verdict == "BLOCK" and result.triggered_check_index == 1
    assert result.reservation is None
    assert store.reserve_many(pair("B")).may_dispatch


@pytest.mark.parametrize(
    "change", ["arguments", "skill", "agent", "amount", "dimension", "window"]
)
def test_bound_key_conflict_precedes_admission(store, change):
    req = spend("A")
    a = reservation(store.reserve(req))
    modified = {
        "arguments": replace(
            req, argument_identity=b"different recipient; same amount"
        ),
        "skill": replace(req, skill_id="finance.charge"),
        "agent": replace(req, agent_id="other"),
        "amount": replace(req, targets=(HoldTarget("spend", 9),)),
        "dimension": replace(
            req,
            targets=(HoldTarget("other", 10),),
            checks=(replace(req.checks[0], dimension="other"),),
        ),
        "window": replace(req, checks=(replace(req.checks[0], window_seconds=60),)),
    }[change]
    with pytest.raises(IdempotencyConflictError):
        store.reserve(modified)
    assert reservation(store.reserve(req)) == a
    assert store.get("agent", "spend") == 0
    assert store.reserve(spend("B")).verdict == "BLOCK"


def test_reordered_hold_targets_replay_the_same_batch(store):
    req = pair("A")
    a = reservation(store.reserve_many(req))
    replay = store.reserve_many(replace(req, targets=tuple(reversed(req.targets))))
    assert replay.replayed and not replay.may_dispatch
    assert reservation(replay).id == a.id


def test_multiple_checks_settle_each_distinct_target_exactly_once(store):
    req = spend("A", 4)
    req = replace(
        req,
        targets=req.targets + (HoldTarget("calls", 1),),
        checks=req.checks
        + (
            replace(req.checks[0], window_seconds=60),
            ReservationCheck("calls", "lte", 1, 1, "BLOCK"),
        ),
    )
    fresh = store.reserve_many(req)
    assert fresh.may_dispatch
    assert store.reserve(spend("B", 6)).may_dispatch
    rid = reservation(fresh).id
    store.settle(rid)
    store.settle(rid)
    assert store.get("agent", "spend") == 4
    assert store.get("agent", "calls") == 1


@pytest.mark.parametrize(("operator", "threshold"), [("lte", 10), ("lt", 11)])
def test_unconfirmed_credit_cannot_fund_another_spend(store, operator, threshold):
    store.record("agent", "spend", 10)
    credit = store.reserve(spend("credit", -5))
    assert credit.may_dispatch
    req = spend("purchase", 5)
    req = replace(
        req, checks=(replace(req.checks[0], operator=operator, threshold=threshold),)
    )

    assert store.get("agent", "spend") == 10
    assert store.reserve(req).verdict == "BLOCK"
    store.release(reservation(credit).id)
    assert store.get("agent", "spend") == 10
    assert store.reserve(req).verdict == "BLOCK"

    store.record("agent", "spend", -5)
    assert store.get("agent", "spend") == 5
    purchase = store.reserve(req)
    assert purchase.may_dispatch
    store.settle(reservation(purchase).id)
    assert store.get("agent", "spend") == 10


def test_live_credit_does_not_cancel_a_separate_live_debit(store):
    assert store.reserve(spend("debit", 6)).may_dispatch
    assert store.reserve(spend("credit", -5)).may_dispatch
    assert store.reserve(spend("purchase", 5)).verdict == "BLOCK"


@pytest.mark.parametrize(("operator", "threshold"), [("gte", 0), ("gt", -1)])
def test_withdrawal_cannot_rely_on_a_live_deposit(store, operator, threshold):
    deposit = store.reserve(spend("deposit", 5))
    assert deposit.may_dispatch
    req = spend("withdrawal", -5)
    req = replace(
        req, checks=(replace(req.checks[0], operator=operator, threshold=threshold),)
    )

    assert store.reserve(req).verdict == "BLOCK"
    assert store.get("agent", "spend") == 0
    store.settle(reservation(deposit).id)
    assert store.get("agent", "spend") == 5
    withdrawal = store.reserve(req)
    assert withdrawal.may_dispatch

    # A second withdrawal cannot use the same confirmed deposit.
    assert store.reserve(replace(req, idempotency_key="second")).verdict == "BLOCK"
    store.settle(reservation(withdrawal).id)
    assert store.get("agent", "spend") == 0


@pytest.mark.parametrize(
    ("holds", "operator", "threshold", "allowed"),
    [
        ((), "eq", 5, True),
        ((), "eq", 6, False),
        ((0,), "eq", 5, True),
        ((5,), "eq", 10, False),
        ((5, -5), "eq", 5, False),
        ((), "neq", 5, False),
        ((5,), "neq", 5, False),
        ((5,), "neq", 10, False),
        ((5,), "neq", 7, False),
        ((-5, 5), "neq", 0, False),
        ((5,), "neq", 4, True),
        ((5,), "neq", 11, True),
    ],
)
def test_equality_checks_cover_the_whole_live_interval(
    store, holds, operator, threshold, allowed
):
    for i, amount in enumerate(holds):
        assert store.reserve(spend(f"hold-{i}", amount)).may_dispatch
    req = spend("candidate", 5)
    req = replace(
        req, checks=(replace(req.checks[0], operator=operator, threshold=threshold),)
    )
    result = store.reserve(req)
    assert result.verdict == ("ALLOW" if allowed else "BLOCK")
    assert result.may_dispatch is allowed


def test_settlement_does_not_move_usage_into_a_later_window(store, clock):
    req = spend("A")
    req = replace(req, checks=(replace(req.checks[0], window_seconds=60),))
    first = store.reserve(req)
    assert first.may_dispatch
    a = reservation(first)
    other = replace(req, idempotency_key="B")

    clock.now += timedelta(seconds=59)
    assert store.reserve(other).verdict == "BLOCK"
    clock.now += timedelta(seconds=1)
    assert clock.now < a.expires_at
    second = store.reserve(other)
    assert second.may_dispatch

    clock.now += timedelta(seconds=1)
    store.settle(a.id)
    assert store.get("agent", "spend", 60) == 0
    assert store.get("agent", "spend") == 10
    store.settle(reservation(second).id)
    assert store.get("agent", "spend", 60) == 10
    assert store.get("agent", "spend") == 20


def test_nonprojective_count_admits_tenth_call(store):
    store.record("agent", "calls", 9)
    req = replace(
        spend("A"),
        targets=(HoldTarget("calls", 1),),
        checks=(ReservationCheck("calls", "lt", 10, 0, "BLOCK"),),
    )
    tenth = store.reserve(req)
    assert tenth.may_dispatch
    assert store.reserve(replace(req, idempotency_key="B")).verdict == "BLOCK"
    store.settle(reservation(tenth).id)
    assert store.get("agent", "calls") == 10


def test_record_shim_identical_calls_are_independent_and_leave_no_holds(store):
    store.record("agent", "spend", 3)
    assert store.get("agent", "spend") == 3
    store.record("agent", "spend", 3)
    assert store.get("agent", "spend") == 6
    remaining = store.reserve(spend("remaining", 4, limit=10))
    assert remaining.may_dispatch and not remaining.replayed


def test_windowed_get_excludes_lower_boundary_but_preserves_lifetime(store, clock):
    store.record("agent", "spend", 3)
    assert store.get("agent", "spend", 60) == 3
    clock.now += timedelta(seconds=60)
    store.record("agent", "spend", 2)
    assert store.get("agent", "spend", 60) == 2
    assert store.get("agent", "spend") == 5


def test_reserve_rejects_multiple_targets_without_binding_key(store):
    req = pair("A")
    with pytest.raises(ValueError):
        store.reserve(req)
    assert store.reserve_many(req).may_dispatch


def test_legacy_sync_get_record_remains_non_atomic():
    class Legacy:
        def __init__(self):
            self.values = {}

        def get(self, agent_id, dimension):
            return self.values.get((agent_id, dimension), 0.0)

        def record(self, agent_id, dimension, value):
            self.values[agent_id, dimension] = self.get(agent_id, dimension) + value

    legacy = Legacy()
    assert isinstance(legacy, StateStore)
    assert not isinstance(legacy, ReservationStateStore)
    legacy.record("a", "calls", 1)
    assert legacy.get("a", "calls") == 1


async def test_legacy_async_get_record_remains_non_atomic():
    class Legacy:
        def __init__(self):
            self.values = {}

        async def get(self, agent_id, dimension):
            return self.values.get((agent_id, dimension), 0.0)

        async def record(self, agent_id, dimension, value):
            self.values[agent_id, dimension] = (
                await self.get(agent_id, dimension) + value
            )

    legacy = Legacy()
    assert isinstance(legacy, AsyncStateStore)
    assert not isinstance(legacy, AsyncReservationStateStore)
    await legacy.record("a", "calls", 1)
    assert await legacy.get("a", "calls") == 1


@pytest.mark.parametrize("settled", [False, True], ids=["live", "settled"])
def test_lifetime_capacity_survives_backward_clock(store, clock, settled):
    clock.now += timedelta(seconds=10)
    req = spend("first")
    first = store.reserve(req)
    assert first.may_dispatch
    if settled:
        store.settle(reservation(first).id)

    clock.now -= timedelta(seconds=1)
    assert store.get("agent", "spend") == (10 if settled else 0)
    assert store.reserve(spend("second")).verdict == "BLOCK"

    # Finite windows still exclude timestamps later than the sampled clock.
    assert store.get("agent", "spend", 60) == 0
    finite = replace(
        req,
        idempotency_key="windowed",
        checks=(replace(req.checks[0], window_seconds=60),),
    )
    assert store.reserve(finite).may_dispatch


@pytest.mark.parametrize("window", [None, 60], ids=["lifetime", "finite"])
def test_exact_admission_blocks_first_unit_above_full_cap(store, window):
    cap = float(2**53)
    store.record("agent", "spend", cap)
    req = spend("retry", 1.0, cap)
    req = replace(req, checks=(replace(req.checks[0], window_seconds=window),))
    for key in ("retry", "another"):
        denied = store.reserve(replace(req, idempotency_key=key))
        assert denied.verdict == "BLOCK"
        assert denied.reservation is None and not denied.replayed

    store.record("agent", "spend", -1.0)
    admitted = store.reserve(req)
    assert admitted.may_dispatch
    store.settle(reservation(admitted).id)
    assert store.get("agent", "spend", window) == cap


@pytest.mark.parametrize("window", [None, 60], ids=["lifetime", "finite"])
def test_exact_admission_live_hold_consumes_last_unit(store, window):
    cap = float(2**53)
    store.record("agent", "spend", cap - 1)
    first = spend("last-unit", 1.0, cap)
    first = replace(first, checks=(replace(first.checks[0], window_seconds=window),))
    held = store.reserve(first)
    assert held.may_dispatch
    retry = replace(first, idempotency_key="retry")
    denied = store.reserve(retry)
    assert denied.verdict == "BLOCK" and denied.reservation is None
    store.release(reservation(held).id)
    assert store.reserve(retry).may_dispatch


@pytest.mark.parametrize("window", [None, 60], ids=["lifetime", "finite"])
@pytest.mark.parametrize("sign", [1, -1], ids=["upper", "lower"])
@pytest.mark.parametrize("settled", [False, True], ids=["holds", "ledger"])
def test_exact_admission_does_not_round_subtotals(store, window, sign, settled):
    cap = float(2**53)
    for i, amount in enumerate((sign * cap, float(sign))):
        if settled:
            store.record("agent", "spend", amount)
        else:
            unchecked = replace(spend(str(i), amount), checks=())
            assert store.reserve(unchecked).may_dispatch

    # A zero delta isolates loss in the settled subtotal or signed hold sum.
    probe = replace(
        spend("probe", 0.0),
        checks=(
            ReservationCheck(
                "spend",
                "lte" if sign > 0 else "gte",
                sign * cap,
                0.0,
                "BLOCK",
                window_seconds=window,
            ),
        ),
    )
    denied = store.reserve(probe)
    assert denied.verdict == "BLOCK" and denied.reservation is None


@pytest.mark.parametrize("bad", [2**53 + 1, -(2**53 + 1)])
def test_lossy_integer_target_rejected_without_binding_key(store, bad):
    req = spend("same-key", 1.0, 10.0)
    with pytest.raises(ValueError, match="exactly representable"):
        store.reserve(replace(req, targets=(HoldTarget("spend", bad),), checks=()))

    assert store.get("agent", "spend") == 0
    accepted = store.reserve(req)
    assert accepted.may_dispatch and not accepted.replayed


@pytest.mark.parametrize("amount", [2**53 + 2, 2**63])
def test_exact_large_integer_target_counts_live_and_settled(store, amount):
    req = replace(spend("large"), targets=(HoldTarget("spend", amount),), checks=())
    accepted = store.reserve(req)
    assert accepted.may_dispatch
    probe = replace(
        spend("probe", 0.0),
        checks=(ReservationCheck("spend", "lte", amount - 1, 0, "BLOCK"),),
    )
    assert store.reserve(probe).verdict == "BLOCK"
    store.settle(reservation(accepted).id)
    assert store.get("agent", "spend") == amount
    assert store.reserve(probe).verdict == "BLOCK"

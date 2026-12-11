"""
policy.py — Core policy definitions for Limenex.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Callable, Literal, Protocol, get_args, runtime_checkable

__all__ = [
    "Verdict",
    "BreachVerdict",
    "Operator",
    "DeterministicPolicy",
    "SemanticPolicy",
    "PolicyConfig",
    "StateStore",
    "AsyncStateStore",
    "HoldTarget",
    "ReservationCheck",
    "ReservationRequest",
    "Reservation",
    "ReservationStatus",
    "ReservationDecision",
    "IdempotencyConflictError",
    "ReservationTransitionError",
    "ReservationStateStore",
    "AsyncReservationStateStore",
    "PolicyStore",
    "AsyncPolicyStore",
    "UnregisteredSkillError",
    "LimenexConfigWarning",
]

# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


class LimenexConfigWarning(UserWarning):
    """Warnings emitted for Limenex policy configuration issues.

    Filter or suppress independently of other UserWarnings:
        warnings.filterwarnings("ignore", category=LimenexConfigWarning)
    """


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------

Verdict = Literal["ALLOW", "BLOCK", "ESCALATE"]
BreachVerdict = Literal["BLOCK", "ESCALATE"]

_VALID_BREACH_VERDICTS: frozenset[str] = frozenset(get_args(BreachVerdict))

# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------

Operator = Literal["lt", "lte", "gt", "gte", "eq", "neq", "in", "not_in"]

# Private — used internally by engine.py only.
_NUMERIC_OPERATOR_FNS: MappingProxyType[str, Callable[[float, float], bool]] = (
    MappingProxyType(
        {
            "lt": lambda current, val: current < val,
            "lte": lambda current, val: current <= val,
            "gt": lambda current, val: current > val,
            "gte": lambda current, val: current >= val,
            "eq": lambda current, val: current == val,
            "neq": lambda current, val: current != val,
        }
    )
)

_SET_OPERATOR_FNS: MappingProxyType[str, Callable[[str, frozenset[str]], bool]] = (
    MappingProxyType(
        {
            "in": lambda val, allowed: val in allowed,
            "not_in": lambda val, excluded: val not in excluded,
        }
    )
)

if set(get_args(Operator)) != (
    set(_NUMERIC_OPERATOR_FNS.keys()) | set(_SET_OPERATOR_FNS.keys())
):
    raise RuntimeError(
        "Operator Literal and operator function maps are out of sync. "
        "Update _NUMERIC_OPERATOR_FNS, _SET_OPERATOR_FNS, and the Operator "
        "Literal together when adding or removing operators."
    )

if not set(_NUMERIC_OPERATOR_FNS.keys()).isdisjoint(set(_SET_OPERATOR_FNS.keys())):
    raise RuntimeError(
        "_NUMERIC_OPERATOR_FNS and _SET_OPERATOR_FNS share overlapping keys. "
        "Operator names must be unique across both maps."
    )

# Module-level constant — computed once after guards confirm correctness.
_ALL_OPERATORS: frozenset[str] = frozenset(
    _NUMERIC_OPERATOR_FNS.keys() | _SET_OPERATOR_FNS.keys()
)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class UnregisteredSkillError(Exception):
    """Raised when a skill_id is not registered in the PolicyStore.

    Attributes:
        skill_id: The unregistered skill identifier.
    """

    def __init__(self, skill_id: str) -> None:
        self.skill_id = skill_id
        super().__init__(f"Skill '{skill_id}' is not registered in the PolicyStore.")


# ---------------------------------------------------------------------------
# DeterministicPolicy
# ---------------------------------------------------------------------------


_WINDOW_FIELDS = (
    "window",
    "velocity_count",
    "velocity_window",
    "reservation_ttl_seconds",
)


_MAX_POLICY_SECONDS = 2_147_483_647


def _validate_escalation_ttl(seconds: int | None) -> None:
    if seconds is not None and (
        type(seconds) is not int or not 1 <= seconds <= _MAX_POLICY_SECONDS
    ):
        raise ValueError(
            f"escalation_ttl_seconds must be an integer from 1 to {_MAX_POLICY_SECONDS}."
        )


def _duration_seconds(value: str, field: str) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]*[smhd]", value):
        raise ValueError(
            f"{field} requires a positive duration with suffix s, m, h, or d."
        )
    scale = {"s": 1, "m": 60, "h": 3600, "d": 86400}[value[-1]]
    if len(value[:-1]) > 10 or int(value[:-1]) > _MAX_POLICY_SECONDS // scale:
        raise ValueError(f"{field} cannot exceed {_MAX_POLICY_SECONDS} seconds.")
    return int(value[:-1]) * scale


@dataclass
class DeterministicPolicy:
    """A serializable, rule-based governance constraint.

    Supports two operator families:

    **Numeric operators** (lt, lte, gt, gte, eq, neq):
        Evaluates a state dimension from the StateStore against a numeric
        threshold. `value` is required; `values` must be None.

        Behaviour depends on the `stateful` flag:

        **stateful=True** (default, projective cumulative check):
            The engine reads cumulative state from the StateStore, adds the
            proposed value from `param` (if set), and evaluates the sum
            against `value`. After successful execution, the proposed
            value is recorded to the StateStore via record(). When `param`
            is None, the check is non-projective (current state only) and
            record() is called with value=1.0 (count increment).

        **stateful=False** (per-call raw value check):
            The engine evaluates kwargs[param] directly against `value`
            with no StateStore interaction — no read, no write. This is
            appropriate for per-call limits such as "single charge must be
            under $500" where cumulative tracking is not desired. `param`
            is mandatory when stateful=False (a stateless policy with no
            param has no value to evaluate). The `dimension` field serves
            as a human-readable label only — it appears in error messages
            and EvaluationResult.triggered_by but has no storage role.

        eq/neq use exact float comparison — only use with integer-equivalent
        values (e.g. 1.0, 0.0). Use lt/lte/gt/gte for fractional thresholds.

    **Set membership operators** (in, not_in):
        Evaluates whether kwargs[param] is a member of the defined string set.
        `values` is required; `value` must be None; `param` is mandatory.

        Set operators are inherently stateless — they never read from or
        write to the StateStore regardless of configuration. The `stateful`
        flag must not be set to False on set-operator policies; doing so
        raises a ValueError because the flag is meaningless in this context.

        Matching is exact and case-sensitive: "/Workspace" is NOT considered
        in {"/workspace", "/tmp"}. Domain or suffix extraction is out of scope
        for this operator — use exact full strings (e.g. full email addresses,
        full file paths, full URLs).

        `dimension` acts as a human-readable label only for set-operator
        policies. The StateStore is never read or written — there is no state
        accumulation for set membership checks.

        Empty set behaviour is deterministic:
            in     frozenset() → always breaches (nothing satisfies membership)
            not_in frozenset() → always passes (nothing to exclude)
        Both are almost certainly misconfigurations; a LimenexConfigWarning
        is emitted at construction time when `values` is empty.

    Args:
        dimension:      StateStore key (stateful numeric operators) or
                        human-readable label (stateless numeric operators
                        and set operators). User-defined, any string is valid.
                        When stateful=False, dimension has no storage role —
                        it appears in error messages and
                        EvaluationResult.triggered_by only.
        operator:       One of: "lt", "lte", "gt", "gte", "eq", "neq",
                        "in", "not_in".
        value:          Finite numeric threshold. Required for numeric operators;
                        must be None for set operators.
        param:          Function argument name mapped to this dimension.
                        Required for set operators (hard error if absent).
                        Required when stateful=False (hard error if absent).
                        Optional (None) for stateful count-based numeric checks.
        breach_verdict: Verdict when condition is not satisfied.
                        Must be "BLOCK" or "ESCALATE". Default: "ESCALATE".
        stateful:       Whether the engine should read/write StateStore for
                        this policy. Default: True. When False, the engine
                        evaluates kwargs[param] directly against the threshold
                        with no state accumulation — appropriate for per-call
                        limits. Must not be False for set operators (raises
                        ValueError). Must not be False when param is None
                        (raises ValueError).
        values:         Frozenset of exact strings for membership evaluation.
                        Required for set operators; must be None for numeric
                        operators. Must be a frozenset — lists and mutable sets
                        are rejected at construction time.

    Examples:
        DeterministicPolicy(                      # projective spend check
            dimension="4h_finance_spend",
            operator="lt", value=50.0, param="amount",
            breach_verdict="BLOCK",
        )
        DeterministicPolicy(                      # per-call spend cap (stateless)
            dimension="single_charge_limit",
            operator="lt", value=500.0, param="amount",
            breach_verdict="BLOCK",
            stateful=False,
        )
        DeterministicPolicy(                      # count check
            dimension="daily_api_calls",
            operator="lt", value=100,
        )
        DeterministicPolicy(                      # path allowlist
            dimension="allowed_filepaths",
            operator="in",
            values=frozenset({"/workspace", "/tmp"}),
            param="filepath",
            breach_verdict="BLOCK",
        )
        DeterministicPolicy(                      # recipient blocklist
            dimension="blocked_recipients",
            operator="not_in",
            values=frozenset({"alice@baddomain.com", "bob@baddomain.com"}),
            param="recipient",
            breach_verdict="BLOCK",
        )
    """

    dimension: str
    operator: Operator
    value: float | None = None
    param: str | None = None
    breach_verdict: BreachVerdict = "ESCALATE"
    stateful: bool = True
    values: frozenset[str] | None = None
    window: str | None = None
    velocity_count: int | None = None
    velocity_window: str | None = None
    reservation_ttl_seconds: int | None = None
    escalation_ttl_seconds: int | None = None

    def __post_init__(self) -> None:
        _validate_escalation_ttl(self.escalation_ttl_seconds)
        for name in _WINDOW_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            if not self.stateful or self.operator in _SET_OPERATOR_FNS:
                raise ValueError(f"{name} requires a stateful numeric policy.")
            if name in ("window", "velocity_window"):
                _duration_seconds(value, name)
            elif type(value) is not int or value <= 0:
                raise ValueError(f"{name} requires a positive integer.")
            elif name == "reservation_ttl_seconds" and value > _MAX_POLICY_SECONDS:
                raise ValueError(f"{name} cannot exceed {_MAX_POLICY_SECONDS} seconds.")
        if self.velocity_window is not None and self.velocity_count is None:
            raise ValueError("velocity_window requires velocity_count.")

        # --- dimension ---
        self.dimension = self.dimension.strip()
        if not self.dimension:
            raise ValueError("dimension must be a non-empty string.")

        # --- operator ---
        if self.operator not in _ALL_OPERATORS:
            raise ValueError(
                f"Invalid operator '{self.operator}'. "
                f"Must be one of: {sorted(_ALL_OPERATORS)}."
            )

        # --- breach_verdict ---
        if self.breach_verdict not in _VALID_BREACH_VERDICTS:
            raise ValueError(
                f"Invalid breach_verdict '{self.breach_verdict}'. "
                f"Must be one of: {sorted(_VALID_BREACH_VERDICTS)}."
            )

        # --- param (strip and validate if provided; set operators enforce
        #     presence in the family-specific block below) ---
        if self.param is not None:
            self.param = self.param.strip()
            if not self.param:
                raise ValueError("param must be a non-empty string or None.")

        # --- operator-family-specific validation ---
        if self.operator in _NUMERIC_OPERATOR_FNS:
            # Numeric branch
            if self.values is not None:
                raise ValueError(
                    f"Numeric operator '{self.operator}' does not accept 'values'. "
                    f"Provide 'value' (a finite float) and leave 'values' as None."
                )
            if self.value is None:
                raise ValueError(
                    f"Numeric operator '{self.operator}' requires 'value' to be a "
                    f"finite float. Got None."
                )
            if not math.isfinite(self.value):
                raise ValueError(f"value must be a finite number, got {self.value!r}.")
            # Preserve existing eq/neq fractional-float warning
            if self.operator in ("eq", "neq") and self.value != math.floor(self.value):
                warnings.warn(
                    f"operator '{self.operator}' uses exact float comparison. "
                    f"Non-integer value {self.value!r} may be unreliable. "
                    f"Use lt/lte/gt/gte for fractional thresholds.",
                    LimenexConfigWarning,
                    stacklevel=3,
                )

            # --- stateful validation (numeric only) ---
            if not self.stateful and self.param is None:
                raise ValueError(
                    "stateful=False requires 'param' to be set. A stateless "
                    "policy with no param has no value to evaluate — the engine "
                    "would have nothing to check against the threshold."
                )

        else:
            # Set membership branch (in, not_in)
            if self.value is not None:
                raise ValueError(
                    f"Set operator '{self.operator}' does not accept 'value'. "
                    f"Provide 'values' (a frozenset of strings) and leave 'value' as None."
                )
            if self.param is None:
                raise ValueError(
                    f"Set operator '{self.operator}' requires 'param' to be set. "
                    f"'param' identifies the skill argument to evaluate against 'values'."
                )
            if self.values is None:
                raise ValueError(
                    f"Set operator '{self.operator}' requires 'values' to be a "
                    f"frozenset of strings. Got None."
                )
            if not isinstance(self.values, frozenset):
                raise TypeError(
                    f"Set operator '{self.operator}' requires 'values' to be a frozenset. "
                    f"Got {type(self.values).__name__!r}. Wrap your values: "
                    f"frozenset({{...}}) or frozenset(your_iterable)."
                )
            if not all(isinstance(v, str) for v in self.values):
                non_strings = [v for v in self.values if not isinstance(v, str)]
                raise ValueError(
                    f"All items in 'values' must be strings. "
                    f"Got non-string items: {non_strings!r}."
                )
            if len(self.values) == 0:
                warnings.warn(
                    f"DeterministicPolicy for dimension '{self.dimension}' has an "
                    f"empty 'values' set with operator '{self.operator}'. "
                    f"'in' with an empty set always breaches; "
                    f"'not_in' with an empty set always passes. "
                    f"This is almost certainly a misconfiguration.",
                    LimenexConfigWarning,
                    stacklevel=3,
                )

            # --- stateful validation (set operators) ---
            if not self.stateful:
                raise ValueError(
                    f"Set operator '{self.operator}' is inherently stateless — "
                    f"it never reads from or writes to the StateStore. "
                    f"Setting stateful=False is meaningless and not allowed. "
                    f"Remove the stateful=False argument."
                )


# ---------------------------------------------------------------------------
# SemanticPolicy
# ---------------------------------------------------------------------------


@dataclass
class SemanticPolicy:
    """A natural language governance rule evaluated by an LLM.

    The rule is passed to the engine's llm_evaluator alongside the action
    intent. verdict_ceiling caps the maximum verdict this policy can produce —
    if the evaluator returns a more severe verdict, verdict_ceiling is used.
    verdict_ceiling is also used as fallback for unexpected evaluator responses.

    Args:
        rule:            Governance rule in plain language. Be specific.
        verdict_ceiling: Maximum verdict this policy can produce.
                         Must be "BLOCK" or "ESCALATE". Default: "ESCALATE".

    Example:
        SemanticPolicy(
            rule="Do not approve actions that transfer customer PII externally.",
            verdict_ceiling="BLOCK",
        )
    """

    rule: str
    verdict_ceiling: BreachVerdict = "ESCALATE"
    escalation_ttl_seconds: int | None = None

    def __post_init__(self) -> None:
        _validate_escalation_ttl(self.escalation_ttl_seconds)
        self.rule = self.rule.strip()
        if not self.rule:
            raise ValueError("SemanticPolicy.rule must not be empty.")
        if self.verdict_ceiling not in _VALID_BREACH_VERDICTS:
            raise ValueError(
                f"Invalid verdict_ceiling '{self.verdict_ceiling}'. "
                f"Must be one of: {sorted(_VALID_BREACH_VERDICTS)}."
            )


# ---------------------------------------------------------------------------
# PolicyConfig
# ---------------------------------------------------------------------------


@dataclass
class PolicyConfig:
    """All governance policies for a single skill.

    Loaded at runtime by a PolicyStore — not instantiated directly in
    application code.

    policies is a unified ordered list of DeterministicPolicy and/or
    SemanticPolicy entries. The engine evaluates them in sequence and
    short-circuits on the first non-ALLOW verdict. Order is significant —
    place BLOCK policies before ESCALATE policies.

    Args:
        policies: Ordered list of DeterministicPolicy and/or SemanticPolicy.

    Example:
        PolicyConfig(policies=[
            DeterministicPolicy(
                dimension="4h_finance_spend",
                operator="lt", value=50.0, param="amount",
                breach_verdict="BLOCK",
            ),
            SemanticPolicy(
                rule="Do not approve duplicate transactions.",
            ),
        ])
    """

    policies: list[DeterministicPolicy | SemanticPolicy] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.policies, list):
            raise TypeError("policies must be a list.")
        for i, policy in enumerate(self.policies):
            if not isinstance(policy, (DeterministicPolicy, SemanticPolicy)):
                raise TypeError(
                    f"policies[{i}] must be a DeterministicPolicy or "
                    f"SemanticPolicy instance, got {type(policy).__name__}."
                )
        if not self.policies:
            warnings.warn(
                "PolicyConfig has no policies — all actions will be ALLOWED "
                "unconditionally. Add at least one policy.",
                LimenexConfigWarning,
                stacklevel=3,
            )


# ---------------------------------------------------------------------------
# StateStore
# ---------------------------------------------------------------------------


@runtime_checkable
class StateStore(Protocol):
    """Synchronous interface for resolving dimension values at runtime."""

    def get(self, agent_id: str, dimension: str) -> float:
        """Return current value of dimension for agent_id. Returns 0.0 if unset."""
        ...

    def record(self, agent_id: str, dimension: str, value: float) -> None:
        """Persist a completed action value against a dimension.

        A separate get() followed by record() is not atomic admission.
        """
        ...


@runtime_checkable
class AsyncStateStore(Protocol):
    """Asynchronous counterpart to StateStore. The engine accepts either.

    Note: isinstance() checks verify method existence only, not that methods
    are async. Implementors must define all methods as coroutines.
    """

    async def get(self, agent_id: str, dimension: str) -> float:
        """Return current value of dimension for agent_id. Returns 0.0 if unset."""
        ...

    async def record(self, agent_id: str, dimension: str, value: float) -> None:
        """Persist a completed action value against a dimension.

        A separate get() followed by record() is not atomic admission.
        """
        ...


# ---------------------------------------------------------------------------
# Reservations
# ---------------------------------------------------------------------------


ReservationStatus = Literal[
    "active", "pending", "settled", "released", "expired", "unknown"
]


class IdempotencyConflictError(ValueError):
    """A bound key was reused for a different call."""


class ReservationTransitionError(ValueError):
    """The reservation does not exist or cannot make the requested transition."""


def _as_ledger_amount(value: float) -> float:
    """Return a finite binary64 ledger amount without rounding an integer input."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Ledger amounts must be finite numbers.")
    try:
        amount = float(value)
    except OverflowError as exc:
        raise ValueError("Ledger amount is outside the finite binary64 range.") from exc
    if not math.isfinite(amount):
        raise ValueError("Ledger amounts must be finite.")
    if isinstance(value, int) and int(amount) != value:
        raise ValueError(
            "Integer ledger amount is not exactly representable as binary64."
        )
    return amount


@dataclass(frozen=True)
class HoldTarget:
    """Signed ledger increment; live holds may settle or release independently."""

    dimension: str
    amount: float


@dataclass(frozen=True)
class ReservationCheck:
    """A numeric admission condition, in the caller's policy order."""

    dimension: str
    operator: Literal["lt", "lte", "gt", "gte", "eq", "neq"]
    threshold: float
    comparison_delta: float
    breach_verdict: BreachVerdict
    window_seconds: int | None = None
    metric: Literal["amount", "call_count"] = "amount"


@dataclass(frozen=True)
class ReservationRequest:
    """One call and its complete set of checks and distinct hold targets."""

    idempotency_key: str
    skill_id: str
    agent_id: str
    argument_identity: bytes
    targets: tuple[HoldTarget, ...]
    checks: tuple[ReservationCheck, ...]
    execution_ttl_seconds: int = 300
    pending_ttl_seconds: int = 86400

    def __post_init__(self) -> None:
        if not self.idempotency_key or not self.skill_id or not self.agent_id:
            raise ValueError("idempotency_key, skill_id, and agent_id are required.")
        if not isinstance(self.argument_identity, bytes):
            raise TypeError("argument_identity must be bytes.")
        if not isinstance(self.targets, tuple) or not isinstance(self.checks, tuple):
            raise TypeError("targets and checks must be tuples.")

        for ttl in (self.execution_ttl_seconds, self.pending_ttl_seconds):
            if type(ttl) is not int or ttl <= 0:
                raise ValueError("Reservation TTLs must be positive integer seconds.")

        dimensions: set[str] = set()
        for target in self.targets:
            if not target.dimension or target.dimension in dimensions:
                raise ValueError(
                    "Hold targets must have distinct, non-empty dimensions."
                )
            _as_ledger_amount(target.amount)
            dimensions.add(target.dimension)

        for check in self.checks:
            if check.metric not in ("amount", "call_count"):
                raise ValueError("Unknown admission metric.")
            if check.metric == "call_count" and (
                check.window_seconds is None
                or check.operator != "lte"
                or check.comparison_delta != 1
                or type(check.threshold) is not int
                or check.threshold <= 0
            ):
                raise ValueError("Invalid projected call-count check.")
            if check.dimension not in dimensions:
                raise ValueError("Each check must refer to a hold target.")
            if check.operator not in _NUMERIC_OPERATOR_FNS:
                raise ValueError("Reservation checks require a numeric operator.")
            if check.breach_verdict not in _VALID_BREACH_VERDICTS:
                raise ValueError("breach_verdict must be BLOCK or ESCALATE.")
            if not math.isfinite(check.threshold) or not math.isfinite(
                check.comparison_delta
            ):
                raise ValueError("Thresholds and comparison deltas must be finite.")
            window = check.window_seconds
            if window is not None and (type(window) is not int or window <= 0):
                raise ValueError("window_seconds must be positive integer seconds.")


@dataclass(frozen=True)
class Reservation:
    """Snapshot of one call's holds. Timestamps are timezone-aware UTC."""

    id: str
    idempotency_key: str
    agent_id: str
    targets: tuple[HoldTarget, ...]
    created_at: datetime
    expires_at: datetime
    status: ReservationStatus


@dataclass(frozen=True)
class ReservationDecision:
    """Original admission verdict plus the reservation's current state."""

    verdict: Verdict
    reservation: Reservation | None
    triggered_check_index: int | None = None
    replayed: bool = False
    pending_id: str | None = None
    audit_evidence: dict | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.verdict not in ("ALLOW", "BLOCK", "ESCALATE"):
            raise ValueError("Invalid reservation verdict.")
        if (self.verdict == "ALLOW") != (self.triggered_check_index is None):
            raise ValueError("Only a breach identifies a triggering check.")
        if self.triggered_check_index is not None and self.triggered_check_index < 0:
            raise ValueError("triggered_check_index must be non-negative.")
        if self.verdict == "BLOCK":
            if self.reservation is not None or self.replayed:
                raise ValueError("BLOCK neither creates nor replays a reservation.")
        elif self.reservation is None:
            raise ValueError("ALLOW and ESCALATE require a reservation.")
        elif not self.replayed:
            expected = "active" if self.verdict == "ALLOW" else "pending"
            if self.reservation.status != expected:
                raise ValueError(f"A fresh {self.verdict} requires status {expected}.")

    @property
    def may_dispatch(self) -> bool:
        """Only a newly admitted execution may dispatch."""
        return self.verdict == "ALLOW" and not self.replayed


@runtime_checkable
class ReservationStateStore(StateStore, Protocol):
    """Atomic store contract. Legacy get/record stores need not implement it."""

    def get(
        self, agent_id: str, dimension: str, window_seconds: int | None = None
    ) -> float:
        """Return settled totals only; None selects the lifetime total."""
        ...

    def reserve(self, request: ReservationRequest) -> ReservationDecision:
        """Single-target admission; reject requests with other target counts."""
        ...

    def reserve_many(self, request: ReservationRequest) -> ReservationDecision:
        """Resolve the key or admit the complete call in one atomic decision."""
        ...

    def settle(self, reservation_id: str) -> None:
        """Settle once on confirmed success, using admission time for usage windows."""
        ...

    def release(self, reservation_id: str) -> None:
        """Release all holds once after confirmed non-execution."""
        ...


@runtime_checkable
class AsyncReservationStateStore(AsyncStateStore, Protocol):
    """Coroutine counterpart to ReservationStateStore, with identical semantics."""

    async def get(
        self, agent_id: str, dimension: str, window_seconds: int | None = None
    ) -> float: ...

    async def reserve(self, request: ReservationRequest) -> ReservationDecision: ...

    async def reserve_many(
        self, request: ReservationRequest
    ) -> ReservationDecision: ...

    async def settle(self, reservation_id: str) -> None: ...

    async def release(self, reservation_id: str) -> None: ...


# ---------------------------------------------------------------------------
# PolicyStore
# ---------------------------------------------------------------------------


@runtime_checkable
class PolicyStore(Protocol):
    """Synchronous interface for loading PolicyConfig by skill_id at runtime.

    Raises UnregisteredSkillError for unknown skill IDs — never fails open.
    Implementations should warn when a registered skill has an empty PolicyConfig.
    """

    def get(self, skill_id: str) -> PolicyConfig:
        """Return PolicyConfig for skill_id.

        Raises:
            UnregisteredSkillError: If skill_id is not registered.
        """
        ...


@runtime_checkable
class AsyncPolicyStore(Protocol):
    """Asynchronous counterpart to PolicyStore. The engine accepts either.

    Note: isinstance() checks verify method existence only, not that methods
    are async. Implementors must define all methods as coroutines.
    """

    async def get(self, skill_id: str) -> PolicyConfig:
        """Return PolicyConfig for skill_id.

        Raises:
            UnregisteredSkillError: If skill_id is not registered.
        """
        ...

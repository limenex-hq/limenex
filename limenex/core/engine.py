"""
engine.py — Policy evaluation engine for Limenex.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import traceback
import warnings
from collections.abc import Collection
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Protocol, cast, get_args
from uuid import uuid4

from ._bindings import CallRoute, ExecutorBindings, policy_occurrences
from .pending import _decode_kwargs
from .policy import (
    _NUMERIC_OPERATOR_FNS,
    _SET_OPERATOR_FNS,
    AsyncPolicyStore,
    AsyncStateStore,
    BreachVerdict,
    DeterministicPolicy,
    HoldTarget,
    LimenexConfigWarning,
    PolicyStore,
    ReservationCheck,
    ReservationRequest,
    ReservationTransitionError,
    SemanticPolicy,
    StateStore,
    UnregisteredSkillError,
    Verdict,
    _as_ledger_amount,
    _duration_seconds,
)
from .sqlite_store import SQLiteStateStore

__all__ = [
    "AuditLogger",
    "LimenexConfigError",
    "LimenexAsyncError",
    "BlockedError",
    "EscalationRequired",
    "EvaluationResult",
    "ConfirmedNonExecution",
    "PolicyEngine",
    "UnregisteredSkillError",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SQLITE_SETTLE = SQLiteStateStore.settle

_VERDICT_SEVERITY: dict[str, int] = {"ALLOW": 0, "ESCALATE": 1, "BLOCK": 2}

if set(get_args(Verdict)) != set(_VERDICT_SEVERITY.keys()):
    raise RuntimeError(
        "Verdict and _VERDICT_SEVERITY are out of sync. "
        "Update both together when adding or removing verdicts."
    )

# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


class AuditLogger(Protocol):
    """Protocol for audit loggers passed to PolicyEngine.

    Called by @governed after every evaluate(), regardless of verdict.
    The skill never executes before log() is called — audit is always
    written even on BLOCK or ESCALATE.
    """

    def log(self, result: EvaluationResult, kwargs: dict[str, Any]) -> None: ...


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LimenexConfigError(Exception):
    """Raised when a misconfiguration is detected at evaluation time.

    Distinct from UnregisteredSkillError (unknown skill_id) — this covers
    engine-level configuration errors: missing llm_evaluator for a
    SemanticPolicy, param absent from kwargs, non-numeric param value,
    non-string param value for a set operator, or agent_id_param absent
    from decorated skill arguments.
    """


class LimenexAsyncError(LimenexConfigError):
    """Raised when a sync governed skill is called from a running event loop."""


class BlockedError(Exception):
    """Raised by @governed when a skill call is hard-stopped by policy.

    The skill function was never executed.

    Attributes:
        result: The full EvaluationResult, including triggered_by.
    """

    def __init__(self, result: EvaluationResult) -> None:
        self.result = result
        super().__init__(
            f"Skill '{result.skill_id}' blocked by policy: {result.triggered_by}"
        )


class EscalationRequired(Exception):
    """Raised by @governed when a skill call must be routed to a human approver.

    The skill function was never executed.

    Attributes:
        result: The full EvaluationResult, including triggered_by.
    """

    def __init__(self, result: EvaluationResult) -> None:
        self.result = result
        super().__init__(
            f"Skill '{result.skill_id}' requires escalation: {result.triggered_by}"
        )


# ---------------------------------------------------------------------------
# EvaluationResult
# ---------------------------------------------------------------------------


class ConfirmedNonExecution(Exception):
    """Executor confirmation that the external action did not take effect.

    Raise from the original failure to propagate that failure after release.
    Never use this signal for a timeout or other unconfirmed effect.
    """


@dataclass
class EvaluationResult:
    """The outcome of a single policy evaluation pass.

    Attributes:
        verdict:         Final governance verdict for this skill call.
        skill_id:        The skill that was evaluated.
        agent_id:        The agent that initiated the skill call.
        triggered_by:    The policy that caused a non-ALLOW verdict.
                         None when verdict is ALLOW; always set otherwise.
        _record_targets: Internal list of (dimension, value) pairs to be
                         persisted by engine.record() after successful
                         execution. Always empty when verdict is not ALLOW.
                         Set-operator policies never contribute to this list —
                         they carry no state. Stateless numeric policies
                         (stateful=False) also never contribute — they
                         evaluate the raw param value with no accumulation.
                         Underscore-prefixed — not part of the public contract.
    """

    verdict: Verdict
    skill_id: str
    agent_id: str
    triggered_by: DeterministicPolicy | SemanticPolicy | None
    _record_targets: list[tuple[str, float]] = field(default_factory=list)

    reservation_id: str | None = None
    idempotency_key: str | None = None
    reservation_status: str | None = None
    replayed: bool = False
    may_dispatch: bool = False
    pending_id: str | None = None
    resolution: dict[str, Any] | None = None
    _audit_attempt_key: str | None = field(default=None, repr=False, compare=False)
    _audit_evidence: dict | None = field(default=None, repr=False, compare=False)
    _audit_checks: tuple = field(default=(), repr=False, compare=False)
    _audit_policy_id: str | None = field(default=None, repr=False, compare=False)
    _audit_versions: tuple = field(default=(None, None), repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.verdict != "ALLOW" and self.triggered_by is None:
            raise ValueError("triggered_by must be set when verdict is not ALLOW.")
        if self.verdict == "ALLOW" and self.triggered_by is not None:
            raise ValueError("triggered_by must be None when verdict is ALLOW.")
        if self.verdict != "ALLOW" and self._record_targets:
            raise ValueError("_record_targets must be empty when verdict is not ALLOW.")


# ---------------------------------------------------------------------------
# PolicyEngine
# ---------------------------------------------------------------------------


async def _resolved(value):
    return await value if inspect.isawaitable(value) else value


def _legacy_audit_snapshot(arguments):
    """Copy plain audit data without invoking hooks on legacy skill arguments."""
    pending = object()
    memo = {}

    def snapshot(value):
        kind = type(value)
        if (
            value is None
            or kind is bool
            or kind is int
            or kind is float
            or kind is str
            or kind is bytes
        ):
            return value
        if kind is not dict and kind is not list and kind is not tuple:
            raise ValueError("legacy audit snapshot unavailable: unsupported value")

        key = id(value)
        if key in memo:
            if memo[key] is pending:
                raise ValueError("legacy audit snapshot unavailable: cyclic arguments")
            return memo[key]

        memo[key] = pending
        if kind is dict:
            copied = {}
            for name, item in value.items():
                if type(name) is not str:
                    raise ValueError(
                        "legacy audit snapshot unavailable: non-string key"
                    )
                copied[name] = snapshot(item)
        elif kind is list:
            copied = [snapshot(item) for item in value]
        else:
            copied = tuple(snapshot(item) for item in value)
        memo[key] = copied
        return copied

    return snapshot(arguments)


def _identity_bytes(kwargs):
    def valid_string(value):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise LimenexConfigError(
                "Surrogate code points are not supported in call arguments."
            ) from exc
        return value

    def encode(value):
        if type(value) is dict:
            if not all(type(k) is str for k in value):
                raise LimenexConfigError("Argument mapping keys must be strings.")
            return [
                "dict",
                [[valid_string(k), encode(value[k])] for k in sorted(value)],
            ]
        if type(value) in (tuple, list):
            return [type(value).__name__, [encode(v) for v in value]]
        if type(value) is str:
            return valid_string(value)
        if value is None or type(value) in (bool, int, float):
            return value
        raise LimenexConfigError(
            f"Unsupported governed argument: {type(value).__name__}"
        )

    return json.dumps(encode(kwargs), allow_nan=False, separators=(",", ":")).encode(
        "ascii"
    )


def _policy_text(policy):
    if policy is None:
        return None
    fields = asdict(policy)
    if fields.get("values") is not None:
        fields["values"] = sorted(fields["values"])
    return json.dumps(fields, sort_keys=True, allow_nan=False)


def _edited_arguments(signature, edited):
    """Accept the parameter-name mapping exposed by PendingRecord.kwargs."""
    if edited.keys() - signature.parameters.keys():
        raise TypeError(
            "Unknown edited parameter; put extra keywords in the **kwargs mapping."
        )
    values = {}
    for name, param in signature.parameters.items():
        if name in edited:
            value = edited[name]
        elif param.default is not inspect.Parameter.empty:
            value = _decode_kwargs(
                _identity_bytes({name: param.default}).decode("ascii")
            )[name]
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            value = ()
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            value = {}
        else:
            raise TypeError(f"Missing required parameter: {name}")
        if param.kind == inspect.Parameter.VAR_POSITIONAL and type(value) is not tuple:
            raise TypeError(f"{name} must be a tuple of positional arguments.")
        if param.kind == inspect.Parameter.VAR_KEYWORD and type(value) is not dict:
            raise TypeError(f"{name} must be a mapping of keyword arguments.")
        values[name] = value
    call = inspect.BoundArguments(signature, values)
    rebound = signature.bind(*call.args, **call.kwargs)
    rebound.apply_defaults()
    if _identity_bytes(dict(rebound.arguments)) != _identity_bytes(values):
        raise TypeError(
            "Edited arguments do not round-trip through the skill signature."
        )
    return values


def _historical_policy(text):
    if text is None:
        raise LimenexConfigError("Historical triggering policy is unavailable.")
    fields = json.loads(text)
    if "rule" in fields:
        return SemanticPolicy(**fields)
    if fields.get("values") is not None:
        fields["values"] = frozenset(fields["values"])
    return DeterministicPolicy(**fields)


def _result(skill, agent, decision, text):
    policy = _historical_policy(text) if decision.verdict != "ALLOW" else None
    hold = decision.reservation
    return EvaluationResult(
        decision.verdict,
        skill,
        agent,
        policy,
        reservation_id=hold.id if hold else None,
        idempotency_key=hold.idempotency_key if hold else None,
        reservation_status=hold.status if hold else None,
        replayed=decision.replayed,
        may_dispatch=decision.may_dispatch,
        pending_id=getattr(decision, "pending_id", None),
    )


class PolicyEngine:
    """Evaluates skill calls against registered policies.

    Instantiated once at application startup and reused across every skill
    call. Holds policy_store, state_store, and llm_evaluator as configured
    dependencies. Async/sync detection for stores is resolved once at
    instantiation and cached — not re-evaluated per policy or per call.

    evaluate() is always async. The decorator handles the sync surface for
    non-async skill functions.

    Args:
        policy_store:   Sync or async store for fetching PolicyConfig by skill_id.
        state_store:    Sync or async store for reading and recording dimension state.
        llm_evaluator:  Optional callable for SemanticPolicy evaluation.
                        Signature: fn(action_intent: str, rule: str) -> Verdict.
                        Sync and async callables are both supported.
                        Required only when policies include SemanticPolicy entries.
        audit_logger:   Optional logger implementing the AuditLogger protocol.
                        Called after every evaluate(), regardless of verdict.
                        Audit failures never propagate to the skill call.
    """

    def __init__(
        self,
        policy_store: PolicyStore | AsyncPolicyStore,
        state_store: StateStore | AsyncStateStore,
        llm_evaluator: (
            Callable[[str, str], Verdict]
            | Callable[[str, str], Awaitable[Verdict]]
            | None
        ) = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._policy_store = policy_store
        self._state_store = state_store
        self._llm_evaluator = llm_evaluator
        self._audit_logger = audit_logger
        self._capture_audit = (
            getattr(type(audit_logger), "capture_evidence", False) is True
        )
        self._call_key = ContextVar("limenex_call_key", default=None)
        self._legacy_dispatch_args = ContextVar(
            "limenex_legacy_dispatch_args", default=None
        )
        self._legacy_warned = False
        self._routes = {}
        self._registered_routes = {}
        self._bindings = ExecutorBindings()

        # Cached once at instantiation — store types are immutable after init.
        self._policy_store_is_async = asyncio.iscoroutinefunction(policy_store.get)
        self._state_store_get_is_async = asyncio.iscoroutinefunction(state_store.get)
        self._state_store_record_is_async = asyncio.iscoroutinefunction(
            state_store.record
        )

    async def evaluate(
        self,
        skill_id: str,
        agent_id: str,
        kwargs: dict[str, Any],
    ) -> EvaluationResult:
        """Evaluate a skill call against all registered policies.

        Inspect policies in order without changing governance state. SQLite
        includes applicable live holds; get() alone reports settled usage.
        An ALLOW here does not reserve capacity for a later execution.

        Args:
            skill_id:  The registered skill identifier.
            agent_id:  The agent initiating the call, extracted by the decorator.
            kwargs:    The full keyword arguments the skill was called with.

        Returns:
            EvaluationResult with verdict, triggered_by, and _record_targets.

        Raises:
            UnregisteredSkillError:  skill_id not found in policy_store.
            LimenexConfigError:      SemanticPolicy present but llm_evaluator
                                     is None; declared param absent from kwargs;
                                     param value not castable to float (numeric
                                     operators); param value not a string (set
                                     operators); or agent_id is empty.
        """
        if not skill_id:
            raise LimenexConfigError("skill_id must be a non-empty string.")
        if not agent_id:
            raise LimenexConfigError("agent_id must be a non-empty string.")

        if self._policy_store_is_async:
            config = await cast(AsyncPolicyStore, self._policy_store).get(skill_id)
        else:
            config = cast(PolicyStore, self._policy_store).get(skill_id)

        if hasattr(self._state_store, "reserve_many"):
            return await self._atomic(skill_id, agent_id, kwargs, config.policies, None)
        executing = self._legacy_dispatch_args.get() is kwargs
        if not executing:
            return await self._evaluate_legacy(
                skill_id, agent_id, kwargs, config.policies
            )
        token = self._legacy_dispatch_args.set(None)
        try:
            return await self._evaluate_legacy(
                skill_id, agent_id, kwargs, config.policies, executing=True
            )
        finally:
            self._legacy_dispatch_args.reset(token)

    async def lookup_call(self, skill_id, agent_id, kwargs, key):
        lookup = getattr(self._state_store, "lookup_call", None)
        if lookup is None:
            raise LimenexConfigError("Store lacks historical call lookup.")
        found = await _resolved(
            lookup(key, skill_id, agent_id, _identity_bytes(kwargs))
        )
        return None if found is None else _result(skill_id, agent_id, *found)

    async def evaluate_and_reserve(
        self, skill_id, agent_id, kwargs, *, idempotency_key=None
    ):
        """Admit without executing. Dispatch only when the result permits it.

        Direct callers own settlement or release; governed skills handle both.
        """
        _identity_bytes(kwargs)
        owned = deepcopy(kwargs)
        return await self._admit_owned(
            skill_id, agent_id, owned, idempotency_key=idempotency_key
        )

    async def _admit_owned(
        self, skill_id, agent_id, kwargs, *, idempotency_key, binding=None
    ):
        if not skill_id or not agent_id:
            raise LimenexConfigError("Skill and agent identifiers must not be empty.")
        key = uuid4().hex if idempotency_key is None else idempotency_key
        if not isinstance(key, str) or not key:
            raise LimenexConfigError("An idempotency key must be a non-empty string.")
        store = self._state_store
        if not hasattr(store, "reserve_many"):
            raise LimenexConfigError(
                "Atomic admission requires a reservation-capable store."
            )
        if idempotency_key is not None and hasattr(store, "lookup_call"):
            replay = await self.lookup_call(skill_id, agent_id, kwargs, key)
            if replay is not None:
                return replay
        config = await _resolved(self._policy_store.get(skill_id))
        for _ in range(3):
            result = await self._atomic(
                skill_id, agent_id, kwargs, config.policies, key, binding=binding
            )
            if result is not None:
                return result
        raise LimenexConfigError(
            "Admission state changed repeatedly; nothing dispatched."
        )

    async def _atomic(
        self, skill, agent, kwargs, policies, key, *, binding=None, resolution=None
    ):
        store = self._state_store
        numeric = {}
        errors = {}
        for i, policy in enumerate(policies):
            if (
                not isinstance(policy, DeterministicPolicy)
                or not policy.stateful
                or policy.operator in _SET_OPERATOR_FNS
            ):
                continue
            try:
                delta = (
                    _as_ledger_amount(kwargs[policy.param])
                    if policy.param is not None
                    else 0.0
                )
                numeric[i] = (
                    ReservationCheck(
                        policy.dimension,
                        policy.operator,
                        policy.value,
                        delta,
                        policy.breach_verdict,
                        (
                            _duration_seconds(policy.window, "window")
                            if policy.window
                            else None
                        ),
                    ),
                    delta if policy.param is not None else 1.0,
                )
            except (KeyError, ValueError, TypeError) as exc:
                errors[i] = exc
        checks = {}
        unsupported = {}
        for i, (amount_check, _) in numeric.items():
            checks[i] = [amount_check]
            policy = policies[i]
            if policy.velocity_count is not None:
                if getattr(store, "supports_call_count", False) is not True:
                    unsupported[i] = (
                        f"Store lacks call-count support for {policy.dimension!r}."
                    )
                else:
                    checks[i].append(
                        ReservationCheck(
                            policy.dimension,
                            "lte",
                            policy.velocity_count,
                            1,
                            policy.breach_verdict,
                            _duration_seconds(
                                policy.velocity_window or policy.window or "1h",
                                "velocity_window",
                            ),
                            "call_count",
                        )
                    )
        inspect_checks = getattr(store, "inspect_ordered_checks", None) or getattr(
            store, "inspect_checks", None
        )
        ids = ()
        if (
            resolution is not None
            or binding is not None
            or (self._capture_audit and key is not None)
        ):
            ids = policy_occurrences(
                skill, [(type(p).__name__, _policy_text(p)) for p in policies]
            )
        if resolution is not None:
            pending, operation, approver, verified = resolution
            exemptions = (
                set(pending.approved_exemptions) | {pending.occurrence_id}
                if operation == "approve"
                else set()
            )
            exemptions.intersection_update(ids)

            def inspect_checks(agent, checks):
                return store._inspect_resolution(pending, checks)

        ordered = getattr(store, "reserve_ordered", None)
        direct = key is not None and ordered is None
        if direct and len(numeric) + len(errors) != len(policies):
            raise LimenexConfigError("Store lacks ordered mixed-policy admission.")
        if numeric and not direct and inspect_checks is None:
            raise LimenexConfigError("Store lacks hold-aware inspection.")
        outcomes = {}
        if numeric and not direct:
            values = await _resolved(
                inspect_checks(
                    agent, tuple(c for group in checks.values() for c in group)
                )
            )
            if len(values) != sum(map(len, checks.values())):
                raise LimenexConfigError("Incomplete admission snapshot.")
            results = iter(values)
            outcomes = {
                i: [next(results) for _ in group] for i, group in checks.items()
            }
        verdict, trigger = "ALLOW", None
        reached, observed = [], []
        reached_targets = {}
        for i, policy in enumerate(policies):
            if i in errors:
                if direct and reached:
                    raise LimenexConfigError(
                        "Store lacks ordered inspection to resolve an earlier numeric check before invalid input."
                    ) from errors[i]
                raise LimenexConfigError(str(errors[i])) from errors[i]
            if i in numeric:
                check, amount = numeric[i]
                reached_targets.setdefault(check.dimension, amount)
                if direct:
                    if i in unsupported:
                        raise LimenexConfigError(unsupported[i])
                    reached.extend(checks[i])
                    continue
                failed = False
                for candidate, passed in zip(checks[i], outcomes[i]):
                    if isinstance(passed, Exception):
                        raise passed
                    reached.append(candidate)
                    observed.append(passed)
                    if not passed:
                        failed = True
                        if resolution is None or operation == "edit":
                            break
                if not failed:
                    if i in unsupported:
                        raise LimenexConfigError(unsupported[i])
                    continue
                current = policy.breach_verdict
            else:
                current = (
                    await self._evaluate_legacy(skill, agent, kwargs, [policy])
                ).verdict
                if current == "ALLOW":
                    continue
            if resolution is None or operation == "edit":
                verdict, trigger = current, i
                break
            if current == "ESCALATE" and ids[i] in exemptions:
                continue
            if _VERDICT_SEVERITY[current] > _VERDICT_SEVERITY[verdict]:
                verdict, trigger = current, i
        targets = {}
        if verdict == "ALLOW" or (key is not None and verdict == "ESCALATE"):
            if errors:
                raise LimenexConfigError("Invalid hold amount in call.")
            for check, amount in numeric.values():
                if targets.setdefault(check.dimension, amount) != amount:
                    raise LimenexConfigError(
                        "Inconsistent hold amounts for one dimension."
                    )
        policy = policies[trigger] if trigger is not None else None
        if key is None:
            return EvaluationResult(
                verdict,
                skill,
                agent,
                policy,
                list(targets.items()) if verdict == "ALLOW" else [],
            )
        # A blocked request carries comparison targets but never persists them.
        if verdict == "BLOCK":
            targets = reached_targets
        req = ReservationRequest(
            key,
            skill,
            agent,
            _identity_bytes(kwargs),
            tuple(HoldTarget(d, a) for d, a in targets.items()),
            tuple(reached),
            pending_ttl_seconds=(
                policy.escalation_ttl_seconds
                if policy is not None and policy.escalation_ttl_seconds is not None
                else 86400
            ),
            execution_ttl_seconds=min(
                (
                    policies[i].reservation_ttl_seconds
                    for i in numeric
                    if policies[i].reservation_ttl_seconds is not None
                ),
                default=300,
            ),
        )
        audit_options = self._audit_store_options()
        if direct:
            decision = await _resolved(store.reserve_many(req))
            index = decision.triggered_check_index
            text = (
                None
                if index is None or decision.replayed
                else _policy_text(
                    policies[[i for i, group in checks.items() for _ in group][index]]
                )
            )
            result = _result(skill, agent, decision, text)
            if not decision.replayed:
                result._audit_attempt_key = key
                if ids and index is not None:
                    result._audit_policy_id = ids[
                        [i for i, group in checks.items() for _ in group][index]
                    ]
            return result
        if resolution is not None:
            verified()
            done = store._resolve_pending(
                pending.id,
                operation,
                request=req,
                expected=observed,
                verdict=verdict,
                trigger=trigger,
                policy=_policy_text(policy),
                occurrence_id=ids[trigger] if trigger is not None else None,
                exemptions=exemptions,
                approver=approver,
                reason="Blocked by current policy" if verdict == "BLOCK" else None,
                **audit_options,
            )
            if done is None:
                return None
            rid = (
                None
                if verdict == "BLOCK"
                else (done.replacement_rid or done.reservation_id)
            )
            return EvaluationResult(
                verdict,
                skill,
                agent,
                policy,
                reservation_id=rid,
                idempotency_key=key if rid else None,
                _audit_attempt_key=key,
                pending_id=done.successor_id,
                reservation_status={"ALLOW": "active", "ESCALATE": "pending"}.get(
                    verdict
                ),
                resolution=self._resolution_fields(done, operation),
                _audit_evidence=getattr(done, "audit_evidence", None),
                _audit_checks=req.checks,
                _audit_policy_id=ids[trigger] if trigger is not None else None,
            )
        metadata = {}
        if binding is not None and verdict == "ESCALATE":
            metadata = dict(
                binding_id=binding[0], selector=binding[1], occurrence_id=ids[trigger]
            )
        metadata.update(audit_options)
        committed = await _resolved(
            ordered(
                req, tuple(observed), verdict, trigger, _policy_text(policy), **metadata
            )
        )
        if committed is None:
            return None
        result = _result(skill, agent, *committed)
        if not result.replayed:
            result._audit_attempt_key = key
            result._audit_evidence = getattr(committed[0], "audit_evidence", None)
            result._audit_checks = req.checks if audit_options else ()
            result._audit_policy_id = (
                ids[trigger] if ids and trigger is not None else None
            )
        return result

    async def _evaluate_legacy(
        self, skill_id, agent_id, kwargs, policies, *, executing=False
    ):
        record_targets: list[tuple[str, float]] = []
        for policy in policies:

            if isinstance(policy, DeterministicPolicy):

                if policy.operator in _SET_OPERATOR_FNS:
                    # ----------------------------------------------------------
                    # Set membership path (in, not_in)
                    # No state store interaction. No record_targets contribution.
                    # ----------------------------------------------------------
                    if policy.param not in kwargs:
                        raise LimenexConfigError(
                            f"DeterministicPolicy for skill '{skill_id}' uses a set "
                            f"operator and declares param='{policy.param}' but it was "
                            f"not found in kwargs. Ensure the skill function accepts "
                            f"this argument."
                        )
                    param_value = kwargs[policy.param]
                    if not isinstance(param_value, str):
                        raise LimenexConfigError(
                            f"DeterministicPolicy for skill '{skill_id}' uses a set "
                            f"operator but param='{policy.param}' value "
                            f"{param_value!r} is not a string. Set operators require "
                            f"an exact string value for membership evaluation."
                        )
                    if not _SET_OPERATOR_FNS[policy.operator](
                        param_value, policy.values
                    ):
                        return EvaluationResult(
                            verdict=policy.breach_verdict,
                            skill_id=skill_id,
                            agent_id=agent_id,
                            triggered_by=policy,
                        )
                    # Set operators never contribute to record_targets.

                else:
                    # ----------------------------------------------------------
                    # Numeric path (lt, lte, gt, gte, eq, neq)
                    # ----------------------------------------------------------
                    if policy.param is not None and policy.param not in kwargs:
                        raise LimenexConfigError(
                            f"DeterministicPolicy for skill '{skill_id}' declares "
                            f"param='{policy.param}' but it was not found in kwargs. "
                            f"Ensure the skill function accepts this argument."
                        )

                    proposed: float | None = None
                    if policy.param is not None:
                        try:
                            proposed = float(kwargs[policy.param])
                        except (TypeError, ValueError) as exc:
                            raise LimenexConfigError(
                                f"DeterministicPolicy for skill '{skill_id}' declares "
                                f"param='{policy.param}' but its value "
                                f"{kwargs[policy.param]!r} could not be cast to float."
                            ) from exc

                    if policy.stateful:
                        # --------------------------------------------------
                        # Stateful: projective cumulative check.
                        # Read current accumulated state, add proposed value
                        # (if param set), evaluate sum against policy.value.
                        # On pass, record (dimension, value) for persistence.
                        # --------------------------------------------------
                        if policy.window is not None:
                            raise LimenexConfigError(
                                f"Store lacks window {policy.window!r} for {policy.dimension!r}."
                            )
                        if self._state_store_get_is_async:
                            current = await cast(
                                AsyncStateStore, self._state_store
                            ).get(agent_id, policy.dimension)
                        else:
                            current = cast(StateStore, self._state_store).get(
                                agent_id, policy.dimension
                            )

                        check_value = (
                            (current + proposed) if proposed is not None else current
                        )

                        if not _NUMERIC_OPERATOR_FNS[policy.operator](
                            check_value, policy.value
                        ):
                            return EvaluationResult(
                                verdict=policy.breach_verdict,
                                skill_id=skill_id,
                                agent_id=agent_id,
                                triggered_by=policy,
                            )

                        if policy.velocity_count is not None:
                            raise LimenexConfigError(
                                f"Store lacks call-count support for {policy.dimension!r}."
                            )
                        if executing and policy.reservation_ttl_seconds is not None:
                            raise LimenexConfigError(
                                f"Store cannot enforce reservation TTL for {policy.dimension!r}."
                            )
                        record_targets.append(
                            (
                                policy.dimension,
                                proposed if proposed is not None else 1.0,
                            )
                        )

                    else:
                        # --------------------------------------------------
                        # Stateless: per-call raw value check.
                        # Evaluate kwargs[param] directly against
                        # policy.value — no StateStore read, no write.
                        # param is guaranteed non-None by __post_init__,
                        # so proposed is always set at this point.
                        # Does not contribute to record_targets.
                        # --------------------------------------------------
                        assert proposed is not None
                        if not _NUMERIC_OPERATOR_FNS[policy.operator](
                            proposed, policy.value
                        ):
                            return EvaluationResult(
                                verdict=policy.breach_verdict,
                                skill_id=skill_id,
                                agent_id=agent_id,
                                triggered_by=policy,
                            )

            elif isinstance(policy, SemanticPolicy):
                if self._llm_evaluator is None:
                    raise LimenexConfigError(
                        f"SemanticPolicy in skill '{skill_id}' requires an "
                        f"llm_evaluator, but none was provided to PolicyEngine."
                    )

                action_intent = f"Skill: {skill_id}\nArguments: {kwargs}"
                raw = self._llm_evaluator(action_intent, policy.rule)
                if asyncio.iscoroutine(raw):
                    raw = await raw

                if (
                    raw not in _VERDICT_SEVERITY
                    or _VERDICT_SEVERITY[raw]
                    > _VERDICT_SEVERITY[policy.verdict_ceiling]
                ):
                    final_verdict: Verdict = policy.verdict_ceiling
                else:
                    final_verdict = raw  # type: ignore[assignment]

                if final_verdict != "ALLOW":
                    return EvaluationResult(
                        verdict=final_verdict,
                        skill_id=skill_id,
                        agent_id=agent_id,
                        triggered_by=policy,
                    )

        return EvaluationResult(
            verdict="ALLOW",
            skill_id=skill_id,
            agent_id=agent_id,
            triggered_by=None,
            _record_targets=record_targets,
        )

    async def record(self, result: EvaluationResult) -> None:
        """Persist state for all DeterministicPolicy dimensions that passed.

        Called by the decorator after successful skill execution. Never called
        on BLOCK or ESCALATE — the invariants on EvaluationResult enforce this
        structurally (_record_targets is always empty for non-ALLOW results).

        Set-operator policies and stateless numeric policies (stateful=False)
        never contribute to _record_targets and are therefore transparent to
        this method — no special handling required.

        Args:
            result: The EvaluationResult returned by evaluate().
        """
        for dimension, value in result._record_targets:
            if self._state_store_record_is_async:
                await cast(AsyncStateStore, self._state_store).record(
                    result.agent_id, dimension, value
                )
            else:
                cast(StateStore, self._state_store).record(
                    result.agent_id, dimension, value
                )

    @contextmanager
    def idempotency_key(self, key: str):
        """Supply the retry key for the governed invocation in this context."""
        if not isinstance(key, str) or not key:
            raise LimenexConfigError("An idempotency key must be a non-empty string.")
        token = self._call_key.set(key)
        try:
            yield
        finally:
            self._call_key.reset(token)

    def _bind_route(self, fn, skill, agent_param, selector_param, select, invoke):
        route = CallRoute(
            skill, inspect.signature(fn), agent_param, selector_param, select, invoke
        )
        self._routes[fn] = route
        return route

    def register_binding(self, fn, binding_id, *, selector=None):
        """Assert a stable, versioned executor identity for this route after restart."""
        if (
            not isinstance(binding_id, str)
            or not binding_id.strip()
            or binding_id.startswith("local:")
        ):
            raise LimenexConfigError(
                "A durable binding requires a nonlocal, nonempty ID."
            )
        route = self._routes[fn]
        if (route.selector_param is None) != (selector is None):
            raise LimenexConfigError(
                "Binding selector does not match the skill interface."
            )
        executor = route.select(selector)
        self._bindings.register(route.skill, binding_id, selector, route, executor)
        self._registered_routes[route.skill, binding_id, selector] = route
        route.durable_ids[selector] = binding_id

    def _capture_route(self, route, arguments, durable):
        selector = route.selector(arguments)
        executor = route.select(selector)
        binding = None
        if durable:
            binding_id = route.durable_ids.get(selector)
            if binding_id is None:
                local_key = (selector, id(executor))
                binding_id = route.local_ids.get(local_key)
                if binding_id is None:
                    binding_id = route.local_ids.setdefault(
                        local_key, self._bindings.local_id()
                    )
            self._bindings.register(route.skill, binding_id, selector, route, executor)
            self._registered_routes[route.skill, binding_id, selector] = route
            binding = binding_id, selector
        return lambda: route.invoke(executor, arguments), binding

    @staticmethod
    def _resolution_fields(done, operation):
        return dict(
            operation=operation,
            status=done.status,
            pending_id=done.id,
            approver=done.approver,
            reason=done.reason,
            blocking_policy=done.blocking_policy,
            successor_id=done.successor_id,
            replacement_rid=done.replacement_rid,
            original_reservation_id=done.reservation_id,
        )

    def _audit(self, result, arguments, *, rejected=None, legacy=False):
        if self._audit_logger is None:
            return
        try:
            if rejected is not None:
                resolution = self._resolution_fields(rejected, "reject")
                writer = getattr(self._audit_logger, "log_rejection", None)
                if writer is not None:
                    writer(deepcopy(rejected), resolution)
                    return
                result = EvaluationResult(
                    "ESCALATE",
                    rejected.skill_id,
                    rejected.agent_id,
                    _historical_policy(rejected.triggered_by),
                    reservation_id=rejected.reservation_id,
                    idempotency_key=rejected.idempotency_key,
                    reservation_status="released",
                    pending_id=rejected.id,
                    resolution=resolution,
                )
            if self._capture_audit and not result.replayed:
                result._audit_versions = getattr(
                    self._policy_store, "audit_versions", (None, None)
                )
            snapshot = (
                _legacy_audit_snapshot(arguments) if legacy else deepcopy(arguments)
            )
            self._audit_logger.log(deepcopy(result), snapshot)
        except Exception:
            traceback.print_exc()

    def reject(self, id, *, approver=None, reason=None):
        done = self._state_store._resolve_pending(
            id,
            "reject",
            approver=approver,
            reason=reason,
            **self._audit_store_options(),
        )
        self._audit(None, done.kwargs, rejected=done)

    async def areject(self, id, *, approver=None, reason=None):
        await asyncio.to_thread(self.reject, id, approver=approver, reason=reason)

    @staticmethod
    def _run_resolution(method, *args, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(method(*args, **kwargs))
        raise LimenexAsyncError(
            "Use the async resolution method inside a running event loop."
        )

    def approve(self, id, *, approver=None):
        return self._run_resolution(self.aapprove, id, approver=approver)

    def edit(self, id, new_kwargs, *, approver=None):
        return self._run_resolution(self.aedit, id, new_kwargs, approver=approver)

    async def aapprove(self, id, *, approver=None):
        return await self._finish_pending(id, "approve", None, approver)

    async def aedit(self, id, new_kwargs, *, approver=None):
        return await self._finish_pending(id, "edit", new_kwargs, approver)

    async def _finish_pending(self, pid, operation, edited, approver):
        store = self._state_store
        if operation == "edit":
            # Own caller input even before the store invokes its configured clock.
            edited = _decode_kwargs(_identity_bytes(edited).decode("ascii"))
        pending = store.get_pending(pid)
        if pending is None or pending.status != "pending":
            if pending is not None and pending.status == "expired":
                store.expire_pending()
            raise ReservationTransitionError(f"Not a live pending request: {pid}")
        key = (pending.skill_id, pending.binding_id, pending.selector)
        route = self._registered_routes.get(key)
        if route is None:
            raise LimenexConfigError("Missing or mismatched executor binding.")
        if operation == "edit":
            owned = _edited_arguments(route.signature, edited)
        else:
            owned = pending.kwargs
        if (
            owned.get(route.agent_param) != pending.agent_id
            or route.selector(owned) != pending.selector
        ):
            raise LimenexConfigError(
                "A resolution cannot change the agent or executor selector."
            )

        def verified():
            return self._bindings.verify(*key, route, route.select(pending.selector))

        executor = verified()
        attempt = pending.idempotency_key if operation == "approve" else uuid4().hex
        for _ in range(3):
            config = await _resolved(self._policy_store.get(pending.skill_id))
            result = await self._atomic(
                pending.skill_id,
                pending.agent_id,
                owned,
                deepcopy(config.policies),
                attempt,
                resolution=(pending, operation, approver, verified),
            )
            if result is not None:
                break
        else:
            raise LimenexConfigError(
                "Resolution state changed repeatedly; nothing dispatched."
            )
        self._audit(result, owned)
        if result.verdict == "ALLOW":
            audit_arguments = self._settlement_arguments(owned)
            try:
                await _resolved(route.invoke(executor, owned))
            except ConfirmedNonExecution as exc:
                store.release(result.reservation_id)
                if isinstance(exc.__cause__, Exception):
                    raise exc.__cause__ from None
                raise
            await self._settle_execution(result, audit_arguments)
            result.reservation_status = "settled"
        return result

    def _audit_store_options(self):
        store = self._state_store
        if not self._capture_audit or type(store) is not SQLiteStateStore:
            return {}
        # Do not bypass an instance-level replacement of the public transition.
        if getattr(store.settle, "__func__", None) is not _SQLITE_SETTLE:
            return {}
        return {"audit": True}

    def _settlement_arguments(self, arguments):
        if self._capture_audit:
            try:
                return deepcopy(arguments)
            except Exception:
                # Missing audit evidence must not prevent an authorized dispatch.
                traceback.print_exc()
        return None

    async def _settle_execution(self, result, arguments):
        store = self._state_store
        capture = self._capture_audit
        if self._audit_store_options():
            evidence = await _resolved(
                store._settle_with_evidence(result.reservation_id, result._audit_checks)
            )
        else:
            await _resolved(store.settle(result.reservation_id))
            evidence = None
        if capture:
            try:
                settled = deepcopy(result)
                settled.reservation_status = "settled"
                settled._audit_evidence = evidence
                self._audit_logger.log_settlement(settled, arguments)
            except Exception:
                traceback.print_exc()

    async def _execute(
        self, skill, agent, arguments, prepare, raising, *, registry=False, route=None
    ):
        store = self._state_store
        atomic = callable(getattr(store, "reserve_many", None))
        if atomic:
            _identity_bytes(arguments)
            arguments = deepcopy(arguments)
        key = self._call_key.get()
        token = self._call_key.set(None)
        try:
            result = None
            if key is not None:
                if not atomic:
                    raise LimenexConfigError("A durable key requires an atomic store.")
                if hasattr(store, "lookup_call"):
                    result = await self.lookup_call(skill, agent, arguments, key)
                elif registry:
                    raise LimenexConfigError(
                        "Registry retries require historical call lookup."
                    )
            if result is None:
                # Resolve registry selectors before admission, but after historical replay.
                binding = None
                if route is None:
                    invoke = prepare(arguments)
                else:
                    invoke, binding = self._capture_route(
                        route, arguments, hasattr(store, "_resolve_pending")
                    )
                if atomic:
                    if not all(
                        callable(getattr(store, m, None)) for m in ("settle", "release")
                    ):
                        raise LimenexConfigError(
                            "Atomic execution requires settle and release."
                        )
                    result = await self._admit_owned(
                        skill, agent, arguments, idempotency_key=key, binding=binding
                    )
                else:
                    if not self._legacy_warned:
                        warnings.warn(
                            "Legacy state store: execution is non-atomic; no durable replay or pending holds.",
                            LimenexConfigWarning,
                            stacklevel=3,
                        )
                        self._legacy_warned = True
                    token_args = self._legacy_dispatch_args.set(arguments)
                    try:
                        result = await self.evaluate(skill, agent, arguments)
                    finally:
                        self._legacy_dispatch_args.reset(token_args)
            self._audit(result, arguments, legacy=not atomic)
            if result.verdict in raising:
                if result.verdict == "BLOCK":
                    raise BlockedError(result)
                raise EscalationRequired(result)
            if result.verdict != "ALLOW" or (atomic and not result.may_dispatch):
                return result
            audit_arguments = self._settlement_arguments(arguments) if atomic else None
            try:
                value = await _resolved(invoke())
            except ConfirmedNonExecution as exc:
                if atomic:
                    try:
                        await _resolved(store.release(result.reservation_id))
                    except Exception as error:
                        raise RuntimeError(
                            f"Could not release reservation {result.reservation_id}"
                        ) from error
                if isinstance(exc.__cause__, Exception):
                    raise exc.__cause__ from None
                raise
            if atomic:
                try:
                    await self._settle_execution(result, audit_arguments)
                except Exception as error:
                    raise RuntimeError(
                        f"Could not settle reservation {result.reservation_id}"
                    ) from error
            else:
                await self.record(result)
            return value
        finally:
            self._call_key.reset(token)

    def governed(
        self,
        skill_id: str,
        agent_id_param: str = "agent_id",
        *,
        raise_on: Collection[BreachVerdict] = ("BLOCK", "ESCALATE"),
    ) -> Callable:
        """Decorator that intercepts a skill call and evaluates it against policy.

        Fetches the agent_id from the decorated function's arguments at call
        time using agent_id_param. By default, non-ALLOW verdicts raise.
        A non-ALLOW verdict not in raise_on returns its EvaluationResult
        instead. Neither refusal executes the skill. With an atomic store,
        ESCALATE creates a pending reservation. A fresh success returns the
        skill output; replay returns the admission result without dispatch.

        Use an async skill inside a running event loop.

        Usage:
            @engine.governed("charge_card", agent_id_param="agent_id")
            async def charge_card(agent_id: str, amount: float) -> str: ...

        Args:
            skill_id:        The registered skill identifier. Must match a
                             skill_id known to the engine's policy_store.
            agent_id_param:  Name of the function argument that carries the
                             agent identifier. Defaults to "agent_id".
            raise_on:        Non-ALLOW verdicts that raise instead of returning
                             an EvaluationResult. Defaults to both verdicts.

        Raises:
            BlockedError: Verdict is BLOCK and is in raise_on.
            EscalationRequired: Verdict is ESCALATE and is in raise_on.
            LimenexConfigError:     agent_id_param not found in skill arguments.
            LimenexAsyncError:      Sync skill called from a running event loop.
            UnregisteredSkillError: skill_id not registered in policy_store.
        """

        if isinstance(raise_on, str):
            raise LimenexConfigError("raise_on must be a collection, not a string.")
        raising = frozenset(raise_on)
        if not raising.issubset(("BLOCK", "ESCALATE")):
            raise LimenexConfigError("raise_on may contain only BLOCK and ESCALATE.")

        def decorator(
            fn: Callable,
        ) -> Callable[..., Any]:
            sig = inspect.signature(fn)

            async def run(args, kwargs):
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                if agent_id_param not in bound.arguments:
                    raise LimenexConfigError(
                        f"Missing agent_id_param={agent_id_param!r} in {skill_id!r}."
                    )

                return await self._execute(
                    skill_id,
                    bound.arguments[agent_id_param],
                    dict(bound.arguments),
                    None,
                    raising,
                    route=route,
                )

            if asyncio.iscoroutinefunction(fn):

                @functools.wraps(fn)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    return await run(args, kwargs)

                wrapper = async_wrapper
            else:

                @functools.wraps(fn)
                def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                    try:
                        asyncio.get_running_loop()
                    except RuntimeError:
                        pass
                    else:
                        raise LimenexAsyncError(
                            f"Sync @governed skill '{skill_id}' cannot be called "
                            "from a running event loop. Define the skill with "
                            "async def and await it instead."
                        )

                    return asyncio.run(run(args, kwargs))

                wrapper = sync_wrapper

            def invoke(executor, owned):
                call = inspect.BoundArguments(sig, owned)
                return executor(*call.args, **call.kwargs)

            route = self._bind_route(
                wrapper, skill_id, agent_id_param, None, lambda _: fn, invoke
            )
            return wrapper

        return decorator

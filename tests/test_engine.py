import math
import warnings
from typing import Any

import pytest

from limenex.core.engine import EvaluationResult, LimenexConfigError, PolicyEngine
from limenex.core.policy import (
    DeterministicPolicy,
    LimenexConfigWarning,
    PolicyConfig,
    SemanticPolicy,
    UnregisteredSkillError,
)


class InMemoryPolicyStore:
    def __init__(self, configs: dict[str, PolicyConfig]) -> None:
        self.configs = configs

    def get(self, skill_id: str) -> PolicyConfig:
        if skill_id not in self.configs:
            raise UnregisteredSkillError(skill_id)
        return self.configs[skill_id]


class AsyncInMemoryPolicyStore:
    def __init__(self, configs: dict[str, PolicyConfig]) -> None:
        self.configs = configs

    async def get(self, skill_id: str) -> PolicyConfig:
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


class AsyncSpyStateStore:
    def __init__(self, initial: dict[tuple[str, str], float] | None = None) -> None:
        self._state = dict(initial or {})
        self.get_calls: list[tuple[str, str]] = []
        self.record_calls: list[tuple[str, str, float]] = []

    async def get(self, agent_id: str, dimension: str) -> float:
        self.get_calls.append((agent_id, dimension))
        return self._state.get((agent_id, dimension), 0.0)

    async def record(self, agent_id: str, dimension: str, value: float) -> None:
        self.record_calls.append((agent_id, dimension, value))
        self._state[(agent_id, dimension)] = (
            self._state.get((agent_id, dimension), 0.0) + value
        )


# ---------------------------------------------------------------------------
# DeterministicPolicy construction & validation
# ---------------------------------------------------------------------------


def test_deterministic_policy_accepts_set_operator_in() -> None:
    policy = DeterministicPolicy(
        dimension="allowed_filepaths",
        operator="in",
        values=frozenset({"/tmp", "/workspace"}),
        param="filepath",
        breach_verdict="BLOCK",
    )

    assert policy.operator == "in"
    assert policy.values == frozenset({"/tmp", "/workspace"})
    assert policy.value is None
    assert policy.param == "filepath"


def test_deterministic_policy_accepts_set_operator_not_in() -> None:
    policy = DeterministicPolicy(
        dimension="blocked_recipients",
        operator="not_in",
        values=frozenset({"alice@example.com"}),
        param="recipient",
        breach_verdict="ESCALATE",
    )

    assert policy.operator == "not_in"
    assert policy.values == frozenset({"alice@example.com"})
    assert policy.value is None
    assert policy.param == "recipient"


def test_deterministic_policy_rejects_values_on_numeric_operator() -> None:
    with pytest.raises(ValueError, match="does not accept 'values'"):
        DeterministicPolicy(
            dimension="spend",
            operator="lt",
            value=50.0,
            values=frozenset({"oops"}),
            param="amount",
            breach_verdict="BLOCK",
        )


def test_deterministic_policy_rejects_value_on_set_operator() -> None:
    with pytest.raises(ValueError, match="does not accept 'value'"):
        DeterministicPolicy(
            dimension="allowed_filepaths",
            operator="in",
            value=0.0,
            values=frozenset({"/tmp"}),
            param="filepath",
            breach_verdict="BLOCK",
        )


def test_deterministic_policy_rejects_missing_param_for_set_operator() -> None:
    with pytest.raises(ValueError, match="requires 'param' to be set"):
        DeterministicPolicy(
            dimension="allowed_filepaths",
            operator="in",
            values=frozenset({"/tmp"}),
            breach_verdict="BLOCK",
        )


def test_deterministic_policy_rejects_missing_values_for_set_operator() -> None:
    with pytest.raises(ValueError, match="requires 'values'"):
        DeterministicPolicy(
            dimension="allowed_filepaths",
            operator="in",
            param="filepath",
            breach_verdict="BLOCK",
        )


def test_deterministic_policy_rejects_non_frozenset_values() -> None:
    with pytest.raises(TypeError, match="requires 'values' to be a frozenset"):
        DeterministicPolicy(
            dimension="allowed_filepaths",
            operator="in",
            values=["/tmp", "/workspace"],  # type: ignore[arg-type]
            param="filepath",
            breach_verdict="BLOCK",
        )


def test_deterministic_policy_rejects_non_string_items_in_values() -> None:
    with pytest.raises(ValueError, match="All items in 'values' must be strings"):
        DeterministicPolicy(
            dimension="allowed_filepaths",
            operator="in",
            values=frozenset({"/tmp", 42}),  # type: ignore[arg-type]
            param="filepath",
            breach_verdict="BLOCK",
        )


def test_deterministic_policy_warns_on_empty_values_set() -> None:
    with pytest.warns(LimenexConfigWarning, match="empty 'values' set"):
        DeterministicPolicy(
            dimension="allowed_filepaths",
            operator="in",
            values=frozenset(),
            param="filepath",
            breach_verdict="BLOCK",
        )


def test_deterministic_policy_case_sensitive_exact_matching() -> None:
    policy = DeterministicPolicy(
        dimension="allowed_filepaths",
        operator="in",
        values=frozenset({"/workspace"}),
        param="filepath",
        breach_verdict="BLOCK",
    )

    assert "/workspace" in policy.values
    assert "/Workspace" not in policy.values


def test_deterministic_policy_rejects_non_finite_numeric_value() -> None:
    with pytest.raises(ValueError, match="finite number"):
        DeterministicPolicy(
            dimension="spend",
            operator="lt",
            value=math.inf,
            param="amount",
            breach_verdict="BLOCK",
        )


def test_deterministic_policy_warns_on_fractional_eq_value() -> None:
    with pytest.warns(LimenexConfigWarning, match="exact float comparison"):
        DeterministicPolicy(
            dimension="approval_flag",
            operator="eq",
            value=1.5,
            breach_verdict="BLOCK",
        )


# ---------------------------------------------------------------------------
# DeterministicPolicy construction: stateful flag validation
# ---------------------------------------------------------------------------


def test_deterministic_policy_stateful_false_with_param_none_raises_at_construction() -> (
    None
):
    """stateful=False + param=None is a build-time guard, not evaluation-time."""
    with pytest.raises(ValueError, match="stateful=False requires 'param' to be set"):
        DeterministicPolicy(
            dimension="single_charge_limit",
            operator="lt",
            value=500.0,
            param=None,
            breach_verdict="BLOCK",
            stateful=False,
        )


def test_deterministic_policy_stateful_false_on_set_operator_raises_at_construction() -> (
    None
):
    """stateful=False is meaningless on set operators — rejected at construction."""
    with pytest.raises(ValueError, match="inherently stateless"):
        DeterministicPolicy(
            dimension="allowed_filepaths",
            operator="in",
            values=frozenset({"/tmp"}),
            param="filepath",
            breach_verdict="BLOCK",
            stateful=False,
        )


# ---------------------------------------------------------------------------
# Engine: numeric deterministic evaluation
# ---------------------------------------------------------------------------


async def test_engine_allows_when_policy_config_empty() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimenexConfigWarning)
        config = PolicyConfig()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore({"finance.charge": config}),
        state_store=SpyStateStore(),
    )

    result = await engine.evaluate(
        skill_id="finance.charge",
        agent_id="agent-1",
        kwargs={"amount": 10.0},
    )

    assert result.verdict == "ALLOW"
    assert result.triggered_by is None
    assert result._record_targets == []


async def test_engine_projective_numeric_policy_allows_and_prepares_record_target() -> (
    None
):
    store = SpyStateStore({("agent-1", "4h_spend"): 10.0})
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
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="finance.charge",
        agent_id="agent-1",
        kwargs={"amount": 20.0},
    )

    assert result.verdict == "ALLOW"
    assert result.triggered_by is None
    assert result._record_targets == [("4h_spend", 20.0)]
    assert store.get_calls == [("agent-1", "4h_spend")]


async def test_engine_projective_numeric_policy_blocks_on_breach() -> None:
    store = SpyStateStore({("agent-1", "4h_spend"): 40.0})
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
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="finance.charge",
        agent_id="agent-1",
        kwargs={"amount": 15.0},
    )

    assert result.verdict == "BLOCK"
    assert isinstance(result.triggered_by, DeterministicPolicy)
    assert result._record_targets == []
    assert store.get_calls == [("agent-1", "4h_spend")]


async def test_engine_non_projective_numeric_policy_records_count_increment() -> None:
    store = SpyStateStore({("agent-1", "daily_calls"): 4.0})
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "comms.send": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="daily_calls",
                            operator="lt",
                            value=10.0,
                            breach_verdict="ESCALATE",
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="comms.send",
        agent_id="agent-1",
        kwargs={"recipient": "alice@example.com"},
    )

    assert result.verdict == "ALLOW"
    assert result._record_targets == [("daily_calls", 1.0)]


async def test_engine_numeric_policy_missing_param_raises_config_error() -> None:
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
        state_store=SpyStateStore(),
    )

    with pytest.raises(LimenexConfigError, match="param='amount'"):
        await engine.evaluate(
            skill_id="finance.charge",
            agent_id="agent-1",
            kwargs={"currency": "USD"},
        )


async def test_engine_numeric_policy_non_numeric_param_raises_config_error() -> None:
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
        state_store=SpyStateStore(),
    )

    with pytest.raises(LimenexConfigError, match="could not be cast to float"):
        await engine.evaluate(
            skill_id="finance.charge",
            agent_id="agent-1",
            kwargs={"amount": "not-a-number"},
        )


async def test_engine_record_persists_numeric_targets() -> None:
    store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore({}),
        state_store=store,
    )

    result = EvaluationResult(
        verdict="ALLOW",
        skill_id="finance.charge",
        agent_id="agent-1",
        triggered_by=None,
        _record_targets=[("4h_spend", 12.5), ("daily_calls", 1.0)],
    )

    await engine.record(result)

    assert store.record_calls == [
        ("agent-1", "4h_spend", 12.5),
        ("agent-1", "daily_calls", 1.0),
    ]


# ---------------------------------------------------------------------------
# Engine: stateless numeric evaluation
# ---------------------------------------------------------------------------


async def test_engine_stateless_numeric_policy_allows_when_under_threshold() -> None:
    store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "finance.charge": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="single_charge_limit",
                            operator="lt",
                            value=500.0,
                            param="amount",
                            breach_verdict="BLOCK",
                            stateful=False,
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="finance.charge",
        agent_id="agent-1",
        kwargs={"amount": 100.0},
    )

    assert result.verdict == "ALLOW"
    assert result.triggered_by is None


async def test_engine_stateless_numeric_policy_blocks_when_over_threshold() -> None:
    store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "finance.charge": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="single_charge_limit",
                            operator="lt",
                            value=500.0,
                            param="amount",
                            breach_verdict="BLOCK",
                            stateful=False,
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="finance.charge",
        agent_id="agent-1",
        kwargs={"amount": 600.0},
    )

    assert result.verdict == "BLOCK"
    assert isinstance(result.triggered_by, DeterministicPolicy)
    assert result._record_targets == []


async def test_engine_stateless_numeric_policy_produces_no_record_targets() -> None:
    store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "finance.charge": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="single_charge_limit",
                            operator="lt",
                            value=500.0,
                            param="amount",
                            breach_verdict="BLOCK",
                            stateful=False,
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="finance.charge",
        agent_id="agent-1",
        kwargs={"amount": 100.0},
    )

    assert result.verdict == "ALLOW"
    assert result._record_targets == []


async def test_engine_stateless_numeric_policy_never_reads_state_store() -> None:
    store = SpyStateStore({("agent-1", "single_charge_limit"): 9999.0})
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "finance.charge": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="single_charge_limit",
                            operator="lt",
                            value=500.0,
                            param="amount",
                            breach_verdict="BLOCK",
                            stateful=False,
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="finance.charge",
        agent_id="agent-1",
        kwargs={"amount": 100.0},
    )

    assert result.verdict == "ALLOW"
    assert store.get_calls == []


async def test_engine_mixed_stateless_and_stateful_policies_record_only_stateful() -> (
    None
):
    """Realistic scenario: single charge < $500 (stateless) followed by
    cumulative spend < $1000 (stateful). Both pass. Only the stateful
    policy should contribute to _record_targets."""
    store = SpyStateStore({("agent-1", "cumulative_spend"): 200.0})
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "finance.charge": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="single_charge_limit",
                            operator="lt",
                            value=500.0,
                            param="amount",
                            breach_verdict="BLOCK",
                            stateful=False,
                        ),
                        DeterministicPolicy(
                            dimension="cumulative_spend",
                            operator="lt",
                            value=1000.0,
                            param="amount",
                            breach_verdict="BLOCK",
                            stateful=True,
                        ),
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="finance.charge",
        agent_id="agent-1",
        kwargs={"amount": 100.0},
    )

    assert result.verdict == "ALLOW"
    assert result._record_targets == [("cumulative_spend", 100.0)]
    assert ("agent-1", "single_charge_limit") not in [
        (call[0], call[1]) for call in store.get_calls
    ]
    assert store.get_calls == [("agent-1", "cumulative_spend")]


# ---------------------------------------------------------------------------
# Engine: set-operator evaluation
# ---------------------------------------------------------------------------


async def test_engine_set_operator_in_allows_when_value_is_in_set() -> None:
    store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "filesystem.delete": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="allowed_filepaths",
                            operator="in",
                            values=frozenset({"/tmp", "/workspace"}),
                            param="filepath",
                            breach_verdict="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="filesystem.delete",
        agent_id="agent-1",
        kwargs={"filepath": "/tmp"},
    )

    assert result.verdict == "ALLOW"
    assert result.triggered_by is None
    assert result._record_targets == []
    assert store.get_calls == []
    await engine.record(result)
    assert store.record_calls == []


async def test_engine_set_operator_in_blocks_when_value_not_in_set() -> None:
    store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "filesystem.delete": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="allowed_filepaths",
                            operator="in",
                            values=frozenset({"/tmp", "/workspace"}),
                            param="filepath",
                            breach_verdict="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="filesystem.delete",
        agent_id="agent-1",
        kwargs={"filepath": "/etc/passwd"},
    )

    assert result.verdict == "BLOCK"
    assert isinstance(result.triggered_by, DeterministicPolicy)
    assert result._record_targets == []
    assert store.get_calls == []


async def test_engine_set_operator_in_escalates_when_value_not_in_set() -> None:
    store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "filesystem.delete": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="allowed_filepaths",
                            operator="in",
                            values=frozenset({"/tmp", "/workspace"}),
                            param="filepath",
                            breach_verdict="ESCALATE",
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="filesystem.delete",
        agent_id="agent-1",
        kwargs={"filepath": "/etc/passwd"},
    )

    assert result.verdict == "ESCALATE"
    assert isinstance(result.triggered_by, DeterministicPolicy)
    assert result._record_targets == []
    assert store.get_calls == []


async def test_engine_set_operator_not_in_allows_when_value_not_in_excluded_set() -> (
    None
):
    store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "comms.send": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="blocked_recipients",
                            operator="not_in",
                            values=frozenset({"alice@blocked.com"}),
                            param="recipient",
                            breach_verdict="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="comms.send",
        agent_id="agent-1",
        kwargs={"recipient": "bob@example.com"},
    )

    assert result.verdict == "ALLOW"
    assert result.triggered_by is None
    assert result._record_targets == []
    assert store.get_calls == []


async def test_engine_set_operator_not_in_blocks_when_value_is_in_excluded_set() -> (
    None
):
    store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "comms.send": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="blocked_recipients",
                            operator="not_in",
                            values=frozenset({"alice@blocked.com"}),
                            param="recipient",
                            breach_verdict="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="comms.send",
        agent_id="agent-1",
        kwargs={"recipient": "alice@blocked.com"},
    )

    assert result.verdict == "BLOCK"
    assert isinstance(result.triggered_by, DeterministicPolicy)
    assert result._record_targets == []
    assert store.get_calls == []


async def test_engine_set_operator_not_in_escalates_when_value_is_in_excluded_set() -> (
    None
):
    store = SpyStateStore()
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "comms.send": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="blocked_recipients",
                            operator="not_in",
                            values=frozenset({"alice@blocked.com"}),
                            param="recipient",
                            breach_verdict="ESCALATE",
                        )
                    ]
                )
            }
        ),
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="comms.send",
        agent_id="agent-1",
        kwargs={"recipient": "alice@blocked.com"},
    )

    assert result.verdict == "ESCALATE"
    assert isinstance(result.triggered_by, DeterministicPolicy)
    assert result._record_targets == []
    assert store.get_calls == []


async def test_engine_set_operator_missing_param_raises_config_error() -> None:
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "web.post": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="approved_urls",
                            operator="in",
                            values=frozenset({"https://api.example.com"}),
                            param="url",
                            breach_verdict="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=SpyStateStore(),
    )

    with pytest.raises(LimenexConfigError, match="uses a set operator"):
        await engine.evaluate(
            skill_id="web.post",
            agent_id="agent-1",
            kwargs={"payload": {"x": 1}},
        )


async def test_engine_set_operator_non_string_param_raises_config_error() -> None:
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "filesystem.delete": PolicyConfig(
                    policies=[
                        DeterministicPolicy(
                            dimension="allowed_filepaths",
                            operator="in",
                            values=frozenset({"/tmp"}),
                            param="filepath",
                            breach_verdict="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=SpyStateStore(),
    )

    with pytest.raises(LimenexConfigError, match="is not a string"):
        await engine.evaluate(
            skill_id="filesystem.delete",
            agent_id="agent-1",
            kwargs={"filepath": 42},
        )


async def test_engine_empty_values_in_policy_behaves_deterministically_for_in_operator() -> (
    None
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimenexConfigWarning)
        policy = DeterministicPolicy(
            dimension="allowed_filepaths",
            operator="in",
            values=frozenset(),
            param="filepath",
            breach_verdict="BLOCK",
        )
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {"filesystem.delete": PolicyConfig(policies=[policy])}
        ),
        state_store=SpyStateStore(),
    )

    result = await engine.evaluate(
        skill_id="filesystem.delete",
        agent_id="agent-1",
        kwargs={"filepath": "/tmp"},
    )

    assert result.verdict == "BLOCK"


async def test_engine_empty_values_in_policy_behaves_deterministically_for_not_in_operator() -> (
    None
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimenexConfigWarning)
        policy = DeterministicPolicy(
            dimension="blocked_recipients",
            operator="not_in",
            values=frozenset(),
            param="recipient",
            breach_verdict="BLOCK",
        )
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {"comms.send": PolicyConfig(policies=[policy])}
        ),
        state_store=SpyStateStore(),
    )

    result = await engine.evaluate(
        skill_id="comms.send",
        agent_id="agent-1",
        kwargs={"recipient": "alice@example.com"},
    )

    assert result.verdict == "ALLOW"


# ---------------------------------------------------------------------------
# Engine: semantic policies
# ---------------------------------------------------------------------------


async def test_engine_semantic_policy_requires_llm_evaluator() -> None:
    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "web.post": PolicyConfig(
                    policies=[
                        SemanticPolicy(
                            rule="Do not send secrets externally.",
                            verdict_ceiling="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=SpyStateStore(),
        llm_evaluator=None,
    )

    with pytest.raises(LimenexConfigError, match="requires an llm_evaluator"):
        await engine.evaluate(
            skill_id="web.post",
            agent_id="agent-1",
            kwargs={"url": "https://example.com"},
        )


async def test_engine_semantic_policy_allows_when_evaluator_returns_allow() -> None:
    def evaluator(action_intent: str, rule: str) -> str:
        assert "web.post" in action_intent
        assert "Do not send secrets externally." == rule
        return "ALLOW"

    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "web.post": PolicyConfig(
                    policies=[
                        SemanticPolicy(
                            rule="Do not send secrets externally.",
                            verdict_ceiling="BLOCK",
                        )
                    ]
                )
            }
        ),
        state_store=SpyStateStore(),
        llm_evaluator=evaluator,
    )

    result = await engine.evaluate(
        skill_id="web.post",
        agent_id="agent-1",
        kwargs={"url": "https://example.com"},
    )

    assert result.verdict == "ALLOW"


async def test_engine_semantic_policy_applies_verdict_ceiling_to_more_severe_response() -> (
    None
):
    def evaluator(action_intent: str, rule: str) -> str:
        return "BLOCK"

    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "web.post": PolicyConfig(
                    policies=[
                        SemanticPolicy(
                            rule="Escalate suspicious outbound requests.",
                            verdict_ceiling="ESCALATE",
                        )
                    ]
                )
            }
        ),
        state_store=SpyStateStore(),
        llm_evaluator=evaluator,
    )

    result = await engine.evaluate(
        skill_id="web.post",
        agent_id="agent-1",
        kwargs={"url": "https://example.com"},
    )

    assert result.verdict == "ESCALATE"


async def test_engine_semantic_policy_falls_back_to_verdict_ceiling_on_invalid_response() -> (
    None
):
    def evaluator(action_intent: str, rule: str) -> Any:
        return "SOMETHING_INVALID"

    engine = PolicyEngine(
        policy_store=InMemoryPolicyStore(
            {
                "web.post": PolicyConfig(
                    policies=[
                        SemanticPolicy(
                            rule="Escalate suspicious outbound requests.",
                            verdict_ceiling="ESCALATE",
                        )
                    ]
                )
            }
        ),
        state_store=SpyStateStore(),
        llm_evaluator=evaluator,
    )

    result = await engine.evaluate(
        skill_id="web.post",
        agent_id="agent-1",
        kwargs={"url": "https://example.com"},
    )

    assert result.verdict == "ESCALATE"


# ---------------------------------------------------------------------------
# Engine: ordering, short-circuiting, and async stores
# ---------------------------------------------------------------------------


async def test_engine_short_circuits_on_first_non_allow_policy() -> None:
    store = SpyStateStore({("agent-1", "4h_spend"): 60.0})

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
                        ),
                        SemanticPolicy(
                            rule="This should never run.",
                            verdict_ceiling="ESCALATE",
                        ),
                    ]
                )
            }
        ),
        state_store=store,
        llm_evaluator=lambda action_intent, rule: "ALLOW",
    )

    result = await engine.evaluate(
        skill_id="finance.charge",
        agent_id="agent-1",
        kwargs={"amount": 1.0},
    )

    assert result.verdict == "BLOCK"
    assert isinstance(result.triggered_by, DeterministicPolicy)


async def test_engine_supports_async_policy_store_and_async_state_store() -> None:
    store = AsyncSpyStateStore({("agent-1", "4h_spend"): 5.0})
    engine = PolicyEngine(
        policy_store=AsyncInMemoryPolicyStore(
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
        state_store=store,
    )

    result = await engine.evaluate(
        skill_id="finance.charge",
        agent_id="agent-1",
        kwargs={"amount": 10.0},
    )

    assert result.verdict == "ALLOW"
    assert result._record_targets == [("4h_spend", 10.0)]

    await engine.record(result)

    assert store.get_calls == [("agent-1", "4h_spend")]
    assert store.record_calls == [("agent-1", "4h_spend", 10.0)]


# ---------------------------------------------------------------------------
# EvaluationResult invariants
# ---------------------------------------------------------------------------


def test_evaluation_result_requires_triggered_by_when_not_allow() -> None:
    with pytest.raises(ValueError, match="triggered_by must be set"):
        EvaluationResult(
            verdict="BLOCK",
            skill_id="finance.charge",
            agent_id="agent-1",
            triggered_by=None,
        )


def test_evaluation_result_requires_triggered_by_none_when_allow() -> None:
    policy = DeterministicPolicy(
        dimension="4h_spend",
        operator="lt",
        value=50.0,
        param="amount",
        breach_verdict="BLOCK",
    )

    with pytest.raises(ValueError, match="triggered_by must be None"):
        EvaluationResult(
            verdict="ALLOW",
            skill_id="finance.charge",
            agent_id="agent-1",
            triggered_by=policy,
        )


def test_evaluation_result_disallows_record_targets_on_non_allow() -> None:
    policy = DeterministicPolicy(
        dimension="4h_spend",
        operator="lt",
        value=50.0,
        param="amount",
        breach_verdict="BLOCK",
    )

    with pytest.raises(ValueError, match="_record_targets must be empty"):
        EvaluationResult(
            verdict="ESCALATE",
            skill_id="finance.charge",
            agent_id="agent-1",
            triggered_by=policy,
            _record_targets=[("4h_spend", 10.0)],
        )


def test_atomic_inspection_precision_and_retry(tmp_path):
    import asyncio

    from limenex.core.sqlite_store import SQLiteStateStore

    async def exercise():
        store = SQLiteStateStore(tmp_path / "state.db")
        policy = DeterministicPolicy("usage", "lte", 50, "amount", "BLOCK")
        config = PolicyConfig([policy])
        engine = PolicyEngine(InMemoryPolicyStore({"skill": config}), store)
        store.record("agent", "usage", 40)
        held = await engine.evaluate_and_reserve("skill", "agent", {"amount": 10})
        assert held.may_dispatch
        assert (
            await engine.evaluate("skill", "agent", {"amount": 1})
        ).verdict == "BLOCK"
        store.release(held.reservation_id)
        assert (
            await engine.evaluate("skill", "agent", {"amount": 1})
        ).verdict == "ALLOW"
        policy.value = 2**54
        with pytest.raises(LimenexConfigError, match="exactly representable"):
            await engine.evaluate_and_reserve(
                "skill", "agent", {"amount": 2**53 + 1}, idempotency_key="job"
            )
        exact = await engine.evaluate_and_reserve(
            "skill", "agent", {"amount": 2**53}, idempotency_key="job"
        )
        store.settle(exact.reservation_id)
        assert store.get("agent", "usage") == 2**53 + 40

    asyncio.run(exercise())


def test_mixed_admission_preserves_order_and_historical_trigger(tmp_path):
    import asyncio

    from limenex.core.policy import IdempotencyConflictError
    from limenex.core.sqlite_store import SQLiteStateStore

    async def exercise():
        path = tmp_path / "state.db"
        cap = DeterministicPolicy("usage", "lte", 0, "amount", "BLOCK")
        rule = SemanticPolicy("human approval")
        policies = InMemoryPolicyStore({"skill": PolicyConfig([cap, rule])})
        calls = []

        def evaluator(*args):
            calls.append(args)
            return "ESCALATE"

        engine = PolicyEngine(policies, SQLiteStateStore(path), llm_evaluator=evaluator)
        args = {"amount": 1}
        blocked = await engine.evaluate_and_reserve("skill", "agent", args)
        assert (
            blocked.verdict == "BLOCK" and not calls and blocked.reservation_id is None
        )
        policies.configs["skill"] = PolicyConfig([rule, cap])
        first = await engine.evaluate_and_reserve(
            "skill", "agent", args, idempotency_key="request"
        )
        assert (
            first.verdict == "ESCALATE"
            and first.reservation_status == "pending"
            and len(calls) == 1
        )
        policies.configs["skill"] = PolicyConfig([cap, rule])
        reopened = PolicyEngine(policies, SQLiteStateStore(path))
        replay = await reopened.evaluate_and_reserve(
            "skill", "agent", args, idempotency_key="request"
        )
        assert replay.replayed and not replay.may_dispatch
        assert (
            replay.reservation_id == first.reservation_id
            and replay.triggered_by == rule
        )
        with pytest.raises(IdempotencyConflictError):
            await reopened.evaluate_and_reserve(
                "skill", "agent", {"amount": 2}, idempotency_key="request"
            )

    asyncio.run(exercise())


def test_mixed_admission_rechecks_prefix_after_evaluator(tmp_path):
    import asyncio

    from limenex.core.sqlite_store import SQLiteStateStore

    async def exercise():
        store = SQLiteStateStore(tmp_path / "state.db")
        calls = []

        async def evaluator(*args):
            calls.append(args)
            store.record("agent", "usage", 1)
            return "ALLOW"

        cap = DeterministicPolicy("usage", "lte", 1, "amount", "BLOCK")
        config = PolicyConfig([cap, SemanticPolicy("check intent")])
        engine = PolicyEngine(
            InMemoryPolicyStore({"skill": config}), store, llm_evaluator=evaluator
        )
        result = await engine.evaluate_and_reserve("skill", "agent", {"amount": 1})
        assert result.verdict == "BLOCK" and result.triggered_by == cap
        assert result.reservation_id is None and len(calls) == 1

    asyncio.run(exercise())


@pytest.mark.parametrize("async_store", [False, True])
def test_original_atomic_store_never_falls_back_to_record(tmp_path, async_store):
    import asyncio

    from limenex.core.sqlite_store import SQLiteStateStore

    backing = SQLiteStateStore(tmp_path / "state.db")

    class NumericOnly:
        reserve_many = staticmethod(backing.reserve_many)
        get = staticmethod(backing.get)

        def record(self, *args):
            pytest.fail("atomic store downgraded to record")

    class AsyncNumericOnly(NumericOnly):
        async def reserve_many(self, request):
            return backing.reserve_many(request)

        async def get(self, *args):
            return backing.get(*args)

    async def exercise():
        cap = DeterministicPolicy("usage", "lte", 10, "amount", "BLOCK")
        policies = InMemoryPolicyStore({"skill": PolicyConfig([cap])})
        engine = PolicyEngine(
            policies, AsyncNumericOnly() if async_store else NumericOnly()
        )
        args = {"amount": 2}
        allowed = await engine.evaluate_and_reserve("skill", "agent", args)
        assert allowed.may_dispatch
        with pytest.raises(LimenexConfigError, match="hold-aware inspection"):
            await engine.evaluate("skill", "agent", args)
        policies.configs["skill"] = PolicyConfig([cap, SemanticPolicy("review")])
        with pytest.raises(LimenexConfigError, match="mixed-policy"):
            await engine.evaluate_and_reserve("skill", "agent", args)

    asyncio.run(exercise())


@pytest.mark.parametrize("async_adapter", [False, True])
def test_numeric_adapter_does_not_probe_before_later_invalid_input(async_adapter):
    import asyncio

    class NumericOnly(SpyStateStore):
        def reserve_many(self, request):
            pytest.fail("must not reserve a prefix")

    class AsyncNumericOnly(AsyncSpyStateStore):
        async def reserve_many(self, request):
            pytest.fail("must not reserve a prefix")

    config = PolicyConfig(
        [
            DeterministicPolicy("first", "lt", 0, breach_verdict="BLOCK"),
            DeterministicPolicy("second", "lt", 10, "missing", "BLOCK"),
        ]
    )
    store = AsyncNumericOnly() if async_adapter else NumericOnly()
    engine = PolicyEngine(InMemoryPolicyStore({"skill": config}), store)
    with pytest.raises(LimenexConfigError, match="lacks ordered inspection"):
        asyncio.run(engine.evaluate_and_reserve("skill", "agent", {}))
    assert store.get_calls == [] and store.record_calls == []

"""
policy_store.py — Local file-backed implementation of PolicyStore.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

import yaml

from .policy import (
    _SET_OPERATOR_FNS,
    _WINDOW_FIELDS,
    DeterministicPolicy,
    PolicyConfig,
    SemanticPolicy,
    UnregisteredSkillError,
)

__all__ = ["LocalFilePolicyStore"]

_EXTENDS_KEY = "_extends"


class LocalFilePolicyStore:
    """YAML file-backed implementation of the PolicyStore protocol.

    Reads one or more policies.yaml files, resolves single-level inheritance
    via the _extends key, and deserialises into PolicyConfig objects.

    Policies are loaded and cached at instantiation time. Changes to the
    YAML file after startup require a new LocalFilePolicyStore instance.

    Inheritance rules:
        - A child file may declare _extends: <relative or absolute path>
        - Parent policies for a skill are prepended to child policies
        - Skills defined only in parent or only in child are taken as-is
        - Multi-level inheritance is not supported in Phase 1

    Raises UnregisteredSkillError for unknown skill_ids. Emits a warning
    for skills with an empty policies list.

    YAML schema for deterministic policies:

        Numeric operators (lt, lte, gt, gte, eq, neq):
            - type: deterministic
              dimension: <string>
              operator: <lt|lte|gt|gte|eq|neq>
              value: <number>
              param: <string>          # optional (required when stateful is false)
              breach_verdict: <BLOCK|ESCALATE>
              stateful: <bool>         # optional, defaults to true

            When stateful is false, the engine evaluates the raw param value
            directly against `value` with no state accumulation — no
            StateStore read, no write. Appropriate for per-call limits
            (e.g. single charge caps). `param` is mandatory when stateful
            is false. `dimension` serves as a human-readable label only.

        Set membership operators (in, not_in):
            - type: deterministic
              dimension: <string>
              operator: <in|not_in>
              values:
                - <string>
                - <string>
              param: <string>          # required
              breach_verdict: <BLOCK|ESCALATE>

            Set operators are inherently stateless. Do not specify
            stateful: false on set-operator policies — it will raise
            a ValueError.

        Values are taken exactly as parsed from YAML — no trimming,
        normalisation, or case folding is applied. Ensure values match
        the exact runtime strings your skill will receive.

        'value' and 'values' are mutually exclusive and must match the
        declared operator family. Providing the wrong field raises a
        ValueError at load time.

    Args:
        path: Path to the primary (child) policies YAML file.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        if not self._path.exists():
            raise FileNotFoundError(
                f"Policy file not found: '{self._path}'. "
                f"Ensure the file exists before instantiating LocalFilePolicyStore."
            )
        if self._path.is_dir():
            raise ValueError(
                f"Policy store path '{self._path}' is a directory, not a file."
            )
        self._loaded_digests: dict[Path, str] = {}
        self._configs: dict[str, PolicyConfig] = self._load()

    # ------------------------------------------------------------------
    # PolicyStore protocol
    # ------------------------------------------------------------------

    @property
    def audit_versions(self) -> tuple[str, str | None]:
        primary, *parents = self._loaded_digests.values()
        return primary, parents[0] if parents else None

    def get(self, skill_id: str) -> PolicyConfig:
        """Return the PolicyConfig for skill_id.

        Raises:
            UnregisteredSkillError: skill_id not found in loaded configs.
        """
        if skill_id not in self._configs:
            raise UnregisteredSkillError(skill_id)
        return self._configs[skill_id]

    # ------------------------------------------------------------------
    # Internal loading and deserialisation
    # ------------------------------------------------------------------

    def _load(self) -> dict[str, PolicyConfig]:
        """Load, resolve inheritance, and deserialise all skill configs."""
        child_raw = self._read_yaml(self._path)

        # Resolve _extends if present
        parent_raw: dict[str, Any] = {}
        extends_value = child_raw.pop(_EXTENDS_KEY, None)
        if extends_value is not None:
            parent_path = Path(extends_value)
            if not parent_path.is_absolute():
                parent_path = self._path.parent / parent_path
            if not parent_path.exists():
                raise FileNotFoundError(
                    f"Policy file '{self._path}' declares _extends: '{extends_value}' "
                    f"but the referenced file was not found at '{parent_path}'."
                )
            parent_raw = self._read_yaml(parent_path)
            # Disallow chained inheritance in Phase 1
            if _EXTENDS_KEY in parent_raw:
                raise ValueError(
                    f"Multi-level policy inheritance is not supported. "
                    f"'{parent_path}' itself declares _extends. "
                    f"Flatten your policy hierarchy to a single level."
                )

        merged = self._merge(parent_raw, child_raw)
        return {
            skill_id: self._deserialise(skill_id, skill_data)
            for skill_id, skill_data in merged.items()
        }

    def _read_yaml(self, path: Path) -> dict[str, Any]:
        """Read and parse a YAML file. Returns an empty dict for empty files."""
        raw = path.read_bytes()
        data = yaml.safe_load(raw.decode("utf-8"))
        self._loaded_digests[path] = sha256(raw).hexdigest()
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ValueError(
                f"Policy file '{path}' must be a YAML mapping at the top level, "
                f"got {type(data).__name__}."
            )
        return data

    def _merge(
        self,
        parent: dict[str, Any],
        child: dict[str, Any],
    ) -> dict[str, Any]:
        """Merge parent and child skill configs.

        For skills present in both: parent policies prepended to child policies.
        For skills present in only one: taken as-is.
        """
        merged: dict[str, Any] = {}

        all_skills = sorted(set(parent) | set(child))
        for skill_id in all_skills:
            for source_name, source in (("parent", parent), ("child", child)):
                if skill_id in source and not isinstance(source[skill_id], dict):
                    raise ValueError(
                        f"Skill '{skill_id}' in {source_name} policy file must be "
                        f"a YAML mapping, got {type(source[skill_id]).__name__}."
                    )

            if skill_id in parent and skill_id in child:
                parent_policies = parent[skill_id].get("policies", [])
                child_policies = child[skill_id].get("policies", [])
                merged[skill_id] = {"policies": parent_policies + child_policies}
            elif skill_id in parent:
                merged[skill_id] = parent[skill_id]
            else:
                merged[skill_id] = child[skill_id]

        return merged

    def _deserialise(self, skill_id: str, data: dict[str, Any]) -> PolicyConfig:
        """Deserialise a single skill's raw YAML dict into a PolicyConfig."""
        raw_policies = data.get("policies", [])

        if not isinstance(raw_policies, list):
            raise ValueError(
                f"Skill '{skill_id}' must define 'policies' as a YAML list, "
                f"got {type(raw_policies).__name__}."
            )

        policies = []
        for i, raw in enumerate(raw_policies):
            if not isinstance(raw, dict):
                raise ValueError(
                    f"Invalid policy at index {i} for skill '{skill_id}': "
                    f"each policy entry must be a YAML mapping, got "
                    f"{type(raw).__name__}."
                )

            policy_type = raw.get("type")

            for name in _WINDOW_FIELDS:
                if name in raw and (
                    policy_type == "semantic"
                    or raw.get("stateful") is False
                    or raw.get("operator") in _SET_OPERATOR_FNS
                    or raw[name] is None
                ):
                    raise ValueError(
                        f"Invalid {name} at index {i} for skill '{skill_id}'."
                    )
            if (
                "escalation_ttl_seconds" in raw
                and raw["escalation_ttl_seconds"] is None
            ):
                raise ValueError(
                    f"Invalid escalation_ttl_seconds at index {i} for skill '{skill_id}'."
                )
            if policy_type == "deterministic":
                policies.append(self._deserialise_deterministic(skill_id, i, raw))

            elif policy_type == "semantic":
                try:
                    policies.append(
                        SemanticPolicy(
                            rule=raw["rule"],
                            verdict_ceiling=raw["verdict_ceiling"],
                            escalation_ttl_seconds=raw.get("escalation_ttl_seconds"),
                        )
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid semantic policy at index {i} for skill '{skill_id}': {exc}. "
                        f"Required fields: rule, verdict_ceiling."
                    ) from exc

            else:
                raise ValueError(
                    f"Unknown policy type '{policy_type}' in skill '{skill_id}' "
                    f"at index {i}. Expected 'deterministic' or 'semantic'."
                )

        return PolicyConfig(policies=policies)

    def _deserialise_deterministic(
        self,
        skill_id: str,
        index: int,
        raw: dict[str, Any],
    ) -> DeterministicPolicy:
        """Deserialise a single deterministic policy entry from raw YAML.

        Branches on operator family:
          - Set operators (in, not_in): expects 'values' list, no 'value'.
          - Numeric operators (lt, lte, gt, gte, eq, neq): expects 'value'
            float, no 'values'. Optionally accepts 'stateful' (bool,
            defaults to true).

        Raises ValueError with a clear message if the wrong field is
        supplied for the declared operator, if required fields are absent,
        or if 'values' is not a YAML list (guards against silent character-
        iteration from frozenset(string)).

        DeterministicPolicy.__post_init__ handles deeper validation
        (frozenset type, string items, finite float, stateful + param
        interaction, etc.).
        """
        try:
            operator = raw["operator"]
        except KeyError as exc:
            raise ValueError(
                f"Invalid deterministic policy at index {index} for skill "
                f"'{skill_id}': missing required field 'operator'."
            ) from exc

        # Validate stateful is a bool if provided (guards against YAML
        # string "false" which is truthy in Python).
        stateful = raw.get("stateful", True)
        if not isinstance(stateful, bool):
            raise ValueError(
                f"Invalid deterministic policy at index {index} for skill "
                f"'{skill_id}': 'stateful' must be a boolean, got "
                f"{type(stateful).__name__!r}."
            )

        if operator in _SET_OPERATOR_FNS:
            # Set membership path — requires 'values' list, forbids 'value'.
            if "value" in raw:
                raise ValueError(
                    f"Invalid deterministic policy at index {index} for skill "
                    f"'{skill_id}': set operator '{operator}' does not accept "
                    f"'value'. Use 'values' (a YAML list of strings) instead."
                )
            raw_values = raw.get("values")
            if not isinstance(raw_values, list):
                raise ValueError(
                    f"Invalid deterministic policy at index {index} for skill "
                    f"'{skill_id}': 'values' must be a YAML list of strings, "
                    f"got {type(raw_values).__name__!r}. "
                    f"Use a YAML sequence:\n"
                    f"  values:\n"
                    f'    - "/path/one"\n'
                    f'    - "/path/two"'
                )
            try:
                return DeterministicPolicy(
                    dimension=raw["dimension"],
                    operator=operator,
                    values=frozenset(raw_values),
                    param=raw.get("param"),
                    breach_verdict=raw["breach_verdict"],
                    stateful=stateful,
                    escalation_ttl_seconds=raw.get("escalation_ttl_seconds"),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid deterministic policy at index {index} for skill "
                    f"'{skill_id}': {exc}. "
                    f"Set operator '{operator}' requires fields: "
                    f"dimension, operator, values (list of strings), "
                    f"param, breach_verdict."
                ) from exc

        else:
            # Numeric path — requires 'value', forbids 'values'.
            if "values" in raw:
                raise ValueError(
                    f"Invalid deterministic policy at index {index} for skill "
                    f"'{skill_id}': numeric operator '{operator}' does not accept "
                    f"'values'. Use 'value' (a single number) instead."
                )
            try:
                return DeterministicPolicy(
                    dimension=raw["dimension"],
                    operator=operator,
                    value=float(raw["value"]),
                    param=raw.get("param"),
                    breach_verdict=raw["breach_verdict"],
                    stateful=stateful,
                    escalation_ttl_seconds=raw.get("escalation_ttl_seconds"),
                    **{k: raw[k] for k in _WINDOW_FIELDS if k in raw},
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid deterministic policy at index {index} for skill "
                    f"'{skill_id}': {exc}. "
                    f"Required fields: dimension, operator, value, breach_verdict."
                ) from exc

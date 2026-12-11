"""
audit.py — Audit logging for Limenex policy evaluations.
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._audit_chain import VerificationResult, append, verify
from .engine import EvaluationResult
from .policy import DeterministicPolicy, SemanticPolicy

__all__ = ["LocalAuditLogger", "VerificationResult", "verify"]


class LocalAuditLogger:
    """Appends structured JSON audit entries to a local log file (JSONL).

    Each line is a self-contained JSON object:
        {
          "timestamp": "2026-03-25T12:00:00+00:00",
          "agent_id":  "agent_007",
          "skill_id":  "charge_card",
          "kwargs":    {"amount": 120.0, "merchant": "AWS"},
          "verdict":   "ALLOW",
          "triggered_by": null
        }

    For set-operator DeterministicPolicy triggers, triggered_by emits
    "values" (sorted list) instead of "value":
        {
          ...
          "triggered_by": {
            "type": "deterministic",
            "dimension": "allowed_filepaths",
            "operator": "in",
            "values": ["/tmp", "/workspace"],
            "breach_verdict": "BLOCK"
          }
        }

    Non-JSON-serialisable kwargs values are safely repr()-ed rather
    than raising — the audit log must never crash a skill call.

    Args:
        path: Path to the audit log file. Parent directories are created
              automatically. Defaults to .limenex/audit.log.
    """

    def __init__(self, path: str | Path = ".limenex/audit.log") -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.touch()

    @staticmethod
    def _serialise_policy(
        policy: DeterministicPolicy | SemanticPolicy | None,
    ) -> dict | None:
        if policy is None:
            return None
        if isinstance(policy, DeterministicPolicy):
            if policy.values is not None:
                # Set membership operator — emit 'values', not 'value'.
                # sorted() ensures deterministic log output regardless of
                # frozenset iteration order.
                return {
                    "type": "deterministic",
                    "dimension": policy.dimension,
                    "operator": policy.operator,
                    "values": sorted(policy.values),
                    "breach_verdict": policy.breach_verdict,
                }
            # Numeric operator — emit 'value' as before.
            return {
                "type": "deterministic",
                "dimension": policy.dimension,
                "operator": policy.operator,
                "value": policy.value,
                "breach_verdict": policy.breach_verdict,
            }
        return {
            "type": "semantic",
            "rule": policy.rule,
            "verdict_ceiling": policy.verdict_ceiling,
        }

    capture_evidence = True

    def _append(self, entry):
        append(self._path, entry)

    @staticmethod
    def _evidence(value):
        return {
            key: (value or {}).get(key)
            for key in (
                "reached_checks",
                "target_changes",
                "totals_before",
                "totals_after",
            )
        }

    def _write_result(self, result, kwargs, event):
        try:
            resolution = result.resolution or {}
            resolving = bool(resolution)
            primary, parent = result._audit_versions
            rid = (
                resolution.get("original_reservation_id")
                if resolving and event == "resolution"
                else result.reservation_id
            )
            entry = dict(
                timestamp=datetime.now(timezone.utc).isoformat(),
                event=event,
                agent_id=result.agent_id,
                skill_id=result.skill_id,
                kwargs=json.loads(json.dumps(kwargs, default=repr)),
                verdict=result.verdict,
                triggered_by=self._serialise_policy(result.triggered_by),
                policy_version=primary,
                parent_policy_version=parent,
                policy_id=result._audit_policy_id,
                reservation_id=rid,
                pending_id=resolution.get("pending_id", result.pending_id),
                successor_pending_id=resolution.get("successor_id"),
                replacement_reservation_id=resolution.get("replacement_rid"),
                idempotency_key=result._audit_attempt_key or result.idempotency_key,
                **self._evidence(result._audit_evidence),
            )
            if event == "replay":
                # The verdict is historical; this status is observed at lookup.
                entry["reservation_status"] = result.reservation_status
            if resolving:
                entry["resolution"] = resolution
            self._append(entry)
        except Exception:
            traceback.print_exc(file=sys.stderr)

    def log(self, result: EvaluationResult, kwargs: dict[str, Any]) -> None:
        event = (
            "replay"
            if result.replayed
            else "resolution" if result.resolution else "decision"
        )
        self._write_result(result, kwargs, event)

    def log_settlement(self, result, kwargs):
        self._write_result(result, kwargs, "settlement")

    def log_rejection(self, pending, resolution):
        """Record human rejection without calling it a policy BLOCK."""
        try:
            self._append(
                dict(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    event="resolution",
                    skill_id=pending.skill_id,
                    agent_id=pending.agent_id,
                    kwargs=pending.kwargs,
                    verdict="ESCALATE",
                    resolution=resolution,
                    triggered_by=json.loads(pending.triggered_by),
                    policy_id=pending.occurrence_id,
                    policy_version=None,
                    parent_policy_version=None,
                    reservation_id=pending.reservation_id,
                    pending_id=pending.id,
                    successor_pending_id=None,
                    replacement_reservation_id=None,
                    idempotency_key=pending.idempotency_key,
                    **self._evidence(pending.audit_evidence),
                )
            )
        except Exception:
            traceback.print_exc(file=sys.stderr)

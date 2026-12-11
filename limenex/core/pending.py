"""Durable inspection records for calls awaiting approval."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, get_args

PendingStatus = Literal["pending", "approved", "rejected", "expired", "superseded"]
PENDING_STATUSES = frozenset(get_args(PendingStatus))


@dataclass(frozen=True)
class PendingRecord:
    """Admission snapshot for an escalation.

    Amount bounds in totals_before are exact: integers, binary64 floats, or
    'numerator/denominator' strings when a noninteger sum cannot fit binary64.
    Count observations use an integer count instead of bounds.
    """

    id: str
    reservation_id: str
    skill_id: str
    agent_id: str
    kwargs: dict[str, Any]
    proposed_amount: float | None
    targets: dict[str, float]
    totals_before: list[dict[str, Any]]
    triggered_by: str
    created_at: datetime
    expires_at: datetime
    status: PendingStatus
    idempotency_key: str
    approved_exemptions: tuple[str, ...]
    binding_id: str | None = None
    selector: str | None = None
    occurrence_id: str | None = None
    approver: str | None = None
    reason: str | None = None
    blocking_policy: str | None = None
    replacement_rid: str | None = None
    successor_id: str | None = None
    audit_evidence: dict | None = field(default=None, compare=False, repr=False)


def _decode_kwargs(encoded: str) -> dict[str, Any]:
    """Decode the engine's tagged argument identity without losing tuple types."""

    def decode(node):
        if not isinstance(node, list):
            return node
        tag, items = node
        if tag == "dict":
            return {key: decode(value) for key, value in items}
        if tag == "list":
            return [decode(value) for value in items]
        if tag == "tuple":
            return tuple(decode(value) for value in items)
        raise ValueError(f"Unknown argument identity tag: {tag!r}")

    result = decode(json.loads(encoded))
    if not isinstance(result, dict):
        raise ValueError("Pending arguments must decode to a mapping.")
    return result

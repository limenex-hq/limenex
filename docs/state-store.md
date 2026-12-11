# Implementing a state store

Use `ReservationStateStore` or `AsyncReservationStateStore` in
`limenex/core/policy.py` for atomic admission. The legacy `StateStore`
and `AsyncStateStore` protocols support `get` and `record`, not atomic limits.

## Admission

Resolve the idempotency key before checking capacity. For a bound key,
compare skill, agent, exact argument identity, and targets (dimensions,
amounts, and applicable windows). Use deterministic argument identity,
not `repr()`. A match returns the original reservation ID and current
status without extending its expiry. A mismatch raises
`IdempotencyConflictError`. Neither case authorizes dispatch.

For a new key, use one transaction for the ordered checks, key binding,
and all distinct holds. `reserve` takes one target; use `reserve_many` for
a batch. Stop at the first non-`ALLOW` in configured order.

| Verdict | Action |
| --- | --- |
| `ALLOW` | Bind the key and create one active reservation across all targets. Only a fresh `ALLOW` may dispatch. |
| `BLOCK` | Create no hold or binding. A retry is a fresh admission attempt. |
| `ESCALATE` | Bind the key and create one pending reservation covering all targets. Do not dispatch. |

`get()` reports settled usage only. For admission, add applicable live holds
and the check's comparison delta. Multiple checks may share one hold.
For a legacy count rule `current < 10`, compare with delta zero and hold
one: a current count of nine admits the tenth call.

Start both projected endpoints at settled usage plus the candidate's own
comparison delta. For each other applicable active or pending hold, add
`min(amount, 0)` to the lower endpoint and `max(amount, 0)` to the upper.
Do not net live holds first: each may settle or release independently.

| Operator | Pass condition |
| --- | --- |
| `lt`, `lte` | The upper endpoint satisfies the comparison. |
| `gt`, `gte` | The lower endpoint satisfies the comparison. |
| `eq` | Both endpoints equal the threshold. |
| `neq` | The threshold lies strictly outside the closed interval. |

For `neq`, a threshold inside the interval triggers the configured breach
even if no combination of whole holds would reach it exactly. On settlement,
record the signed amount once; on release, record nothing.

Use admission time (`reservation.created_at`) for both live holds and
settled usage. A finite window covers `(now - window, now]`; omit the
window for a lifetime total. A live hold can leave a short window before
its TTL expires. It still counts toward lifetime admission, and settling
it must not move that usage into a newer window. These windows measure
usage by admission time, not external completion time.

## Settlement and expiry

Settle the whole reservation on confirmed success; release it on confirmed
non-execution. Repeating the same successful transition is a no-op. Reject
settlement while pending or after expiry. Raise `ReservationTransitionError`
for unknown IDs or contradictory transitions.

At `now >= expires_at`, free all holds without settlement and retain the key.
Admission and replay must see expiry without waiting for a background sweep.

| Hold at expiry | Same-key retry |
| --- | --- |
| Execution, effect unconfirmed | Original ID, `unknown`, no dispatch. Reconcile externally before using a new key; actual spend may exceed the settled total. |
| Pending, never dispatched | Original ID, `expired`, no dispatch. There was no execution to reconcile. |

## Compatibility

Implement `record()` on a reservation-capable store with a fresh internal
key, one target, no admission checks, and immediate settlement. Two identical
calls record two completed actions; neither leaves a live hold.

A PostgreSQL adapter would need one transaction with suitable isolation;
a Redis adapter could use one atomic Lua script. Neither adapter is provided.
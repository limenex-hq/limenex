# Implementing a state store

Use `ReservationStateStore` or `AsyncReservationStateStore` in
`limenex/core/policy.py` for atomic admission. The legacy `StateStore`
and `AsyncStateStore` protocols support `get` and `record`, not atomic limits.

## Calling a governed skill

Use `await engine.evaluate(...)` to inspect a call. With SQLite it includes
live holds but reserves nothing. Call the governed skill to execute; an
inspection result is not permission to dispatch later.

For retryable work, use the same application request ID on every attempt:

```python
with engine.idempotency_key(request_id):
    result = await charge(agent_id, provider, amount, currency)
```

A fresh success returns the executor's value. A bound retry does not execute
again: inspect `EvaluationResult.reservation_status`, not the original return
value. Refusals still follow `raise_on`. Without a supplied key, a crash can
leave the caller unable to identify the original attempt. Use strings, finite
numbers, booleans, `None`, lists, tuples, or string-keyed dictionaries for
atomic call arguments. Strings and mapping keys must not contain surrogate
code points. Atomic execution snapshots these values before evaluating policy.

If an executor can confirm that no action took effect, raise
`ConfirmedNonExecution` (from `limenex.core.engine`) from the original error.
Limenex releases the hold and propagates that error. After an ambiguous
failure, retry with the **same key**. If the status is `unknown`, check the
provider before starting another attempt: expiry frees capacity, but does
not prove the original action failed.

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

`get()` reports settled usage as a float. Admission compares the exact sums of
the stored binary amounts, not the rounded value returned by `get()`. Integer
hold amounts and imported JSON balances must be exactly representable as
binary64; otherwise they are rejected rather than rounded. For admission, add applicable live holds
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
window for a lifetime total. Lifetime checks count all settled usage and live
holds even if the system clock moves backward. A live hold can leave a short window before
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

## Selecting a local store

Pass `open_local_state_store(".limenex")` from `limenex.core.stores` as
the engine's `state_store`. New setups use `state.db`; JSON-only setups
keep `state.json`. If both exist, SQLite is selected only when its
migration marker matches the JSON path and contents. An invalid database
raises an error rather than falling back to JSON. Use a local disk, not a
network share or sync folder. Atomic admission requires the reservation
API; separate `get()` and `record()` calls are not atomic.

### Migrate or roll back

Stop writers before migration:

```python
from limenex.core.stores import migrate_json_to_sqlite

migrate_json_to_sqlite(".limenex/state.json", ".limenex/state.db")
```

The original stays in place. `state.json.bak` preserves its exact bytes;
a conflicting backup stops the import. Repeating a completed migration
does not overwrite later SQLite activity. Imported balances count in full
from migration time because JSON has no event timestamps.

To roll back before new SQLite activity, stop writers, verify the JSON
against its backup, and explicitly pass
`LocalFileStateStore(".limenex/state.json")` from `limenex.core.stores`
instead of using automatic selection. After new activity, preserve the
database and its WAL files and reconcile balances, holds, and unknown
outcomes first. The backup has no later settlements or retry keys; do not
blindly replay calls against it.

### Limit retained history

`SQLiteStateStore` in `limenex/core/sqlite_store.py` retains settled
history by default. To bound it, set `retention_seconds` by dimension
(e.g. `{"spend": 604800}`) and call `sweep_expired()`. Choose at least
the longest window you need. Pruning keeps lifetime totals and key
bindings; a window reaching into discarded history raises, even after
reopening with a longer retention setting.

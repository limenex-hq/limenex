# Implementing a state store

Use `ReservationStateStore` or `AsyncReservationStateStore` in
`limenex/core/policy.py` for atomic admission. The legacy `StateStore`
and `AsyncStateStore` protocols support `get` and `record`, not atomic limits.

## Inspecting pending escalations

Use `store.get_pending(result.pending_id)` to inspect a SQLite escalation,
or `store.list_pending(agent_id="alice")` to list outstanding requests.
For a raised escalation, use `exc.result.pending_id`. Older holds created
before the pending-record upgrade have no pending ID.

Requests expire after 24 hours unless the triggering policy sets
`escalation_ttl_seconds`. Reads report expiry without writing; call
`store.expire_pending()` to persist it. Async equivalents are `aget_pending`,
`alist_pending`, and `aexpire_pending`. Restrict access to the database:
pending records contain the original call arguments.

## Application usage

See [stateful governance](stateful.md) for governed calls, retries, executor
outcomes, and approvals. See [stateful policy fields](policies.md) for
amount and call limits, windows, and TTL configuration.

## Admission

The table describes a **fresh governed call using SQLite**, not a direct
call to a store primitive. Admission checks policies in order. Checking
capacity, binding the key, and creating all holds for the call are one
atomic decision. A read-only `engine.evaluate()` creates none of these.

| Verdict | Governed execution |
| --- | --- |
| `ALLOW` | Bind the key and reserve the targets. Only a fresh admission permits dispatch. |
| `BLOCK` | Do not dispatch, reserve, or bind the key. A retry is a fresh admission. |
| `ESCALATE` | Bind the key and create the pending request and its reservation together. Return or surface the pending ID without dispatching. |

SQLite's `reserve()` (one target), `reserve_many()` (a batch), and
`reserve_with_policy_history()` are lower-level operations. If a fresh
request triggers `ESCALATE`, they raise `ValueError` before creating a
hold or pending request. Use a governed skill when the application must
later approve, reject, or edit the request.

A matching key already bound by governed admission is different: SQLite
returns the historical decision and current reservation status without
creating another hold. This includes a matching prior escalation; the
fresh-escalation error does not apply. A conflicting request is not a
replay and raises `IdempotencyConflictError`. Store implementations must
compare request identity deterministically, not via `repr()`, and must
not extend a reservation's expiry on replay.

For low-level SQLite requests, identity includes the skill, agent, exact
argument identity, targets (dimensions and amounts), and applicable check
windows. Governed historical lookup matches the original call without
requiring current policy to reproduce its old checks. Atomic calls snapshot
arguments before evaluation: use finite numbers, booleans, `None`, strings,
lists, tuples, or string-keyed dictionaries. Strings and keys must not
contain surrogate code points.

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

The shortest explicit execution TTL among applicable numeric policies
applies; without one, execution holds last 300 seconds. A store must reject
an expiry outside the UTC datetime range. A legacy store cannot enforce an
explicit execution TTL, even if a lifetime inspection returns `ALLOW`.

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

For forward cutover, backup verification, rollback, and legacy audit-log
rotation, follow [migration and rollback](migration-0.2.0.md).

### Recover call counts after an older JSON import

An imported balance contributes its amount but is not a call. New imports
record this distinction. If a count check reports unresolved import history,
open the database directly to upgrade its schema, then verify the import
using the original JSON bytes or a matching backup:

```python
from limenex.core.sqlite_store import SQLiteStateStore
from limenex.core.stores import recover_migration_provenance

store = SQLiteStateStore(".limenex/state.db")
recover_migration_provenance(".limenex/state.db", ".limenex/state.json.bak")
```

Recovery marks the verified import IDs. It does not reimport balances,
change retry keys, or rewrite either JSON file. If the live JSON changed,
a matching backup can recover the database, but `open_local_state_store()`
still refuses automatic selection. Use the explicitly opened `store` if
SQLite is the intended source of truth.

Without matching evidence, amount checks remain usable. A count window that
could include an unidentified import fails closed; do not edit the backup
or discard the database to clear the error.

### Limit retained history

`SQLiteStateStore` in `limenex/core/sqlite_store.py` retains settled
history by default. It also stores recoverable call arguments for admitted
calls, even when JSONL auditing is disabled. Pruning settled history does
not erase those arguments. Protect the database files and their backups
as sensitive data.

To bound settled history, set `retention_seconds` by dimension
(e.g. `{"spend": 604800}`) and call `sweep_expired()`. Choose at least
the longest window you need. Pruning keeps lifetime totals and key
bindings; a window reaching into discarded history raises, even after
reopening with a longer retention setting.

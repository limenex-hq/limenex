# Stateful governance

Use a governed skill for an action that can affect the outside world.
`await engine.evaluate(...)` answers “would this pass now?” without
reserving capacity or creating a pending request. Its answer can be stale
before the next line runs. Do not dispatch an executor on the strength
of that answer.

For a new local setup, pass `open_local_state_store(".limenex")` from
`limenex.core.stores` to `PolicyEngine`. The selector creates SQLite for
a new setup but keeps an existing JSON-only setup on JSON. SQLite's
reservation guarantees require processes to share the same database on
local disk. Do not put it on a network share or in a sync folder.

## Execute and retry

Supply an application request ID **before** dispatch if the job may be
retried. Use the same ID and arguments on its next attempt:

```python
async def submit_spend(engine, spend, request_id):
    with engine.idempotency_key(request_id):
        return await spend("research", "demo", 10)
```

A fresh success returns the executor's value. For a matching bound key,
the engine does not dispatch again: inspect the replayed result's
`reservation_status` rather than expecting the original receipt.
Refusals still follow the skill's `raise_on` behavior. A fresh `BLOCK`
is different: the attempt key can appear in the audit log, but there is
no reservation or key binding. Retrying it is a new admission and can
run if the limit now permits it. Without an application-supplied key, a
crash can leave the caller unable to identify the original attempt.

| What the executor knows | What happens to the execution hold |
| --- | --- |
| The action succeeded. | Limenex settles the reservation on confirmed success. |
| The action provably did not take effect. | Signal `ConfirmedNonExecution` to release the hold and propagate the original error. |
| The effect is uncertain, for example after a timeout following dispatch. | Do not signal non-execution. The hold remains until expiry; the reservation then reports `unknown`. |

For a confirmed failure, raise `ConfirmedNonExecution` from the original
exception. For example, a local validation failure *before* dispatch can
be classified without guessing what a provider did:

```python
from limenex.core.engine import ConfirmedNonExecution


async def pay(*, amount_usd):
    try:
        validate_before_dispatch(amount_usd)
    except ValueError as exc:
        raise ConfirmedNonExecution() from exc
    return await provider.charge(amount_usd)
```

Here `validate_before_dispatch` and `provider` belong to your application.
Keep the provider call outside the handler: its exception alone is not
proof that no charge occurred. Expiry frees capacity, so actual external
spend can exceed the locally settled total. Check the provider before
using a new key after an unknown outcome.

## Resolve an escalation

From the repository root, run `python -m examples.pending_spend`. The
example settles $45, then requests another $10 against a $50 threshold
configured to `ESCALATE`. The executor does not receive the $10 until a
second worker approves it. Settled spend is $45 before approval and $55
afterward. A `BLOCK` threshold would not offer that approval path.

1. When a registry skill raises `EscalationRequired`, take the ID from
   `exc.result.pending_id`. For a governed function configured to return
   `ESCALATE`, use `result.pending_id`. Your application shows that ID to
   the reviewer; Limenex does not send a notification.
2. Inspect the request with `store.get_pending(pending_id)`, or list open
   requests with `store.list_pending(agent_id="research")`. Protect access:
   pending requests contain the original arguments.
3. Choose **one** operation for that pending ID. With an async caller:

```python
async def resolve(reviewer, pending, choice):
    if choice == "approve":
        return await reviewer.aapprove(pending.id, approver="operator")
    if choice == "reject":
        return await reviewer.areject(
            pending.id, approver="operator", reason="Not authorized"
        )
    if choice == "edit":
        edited = dict(pending.kwargs)
        edited["amount_usd"] = 3
        return await reviewer.aedit(pending.id, edited, approver="operator")
    raise ValueError("Expected approve, reject, or edit")
```

Approval rechecks the original call. An approved escalation does not
override a current `BLOCK`, and a different escalation can require a new
pending decision. Rejection releases the hold without dispatch. Editing
supersedes the original request and evaluates the changed arguments
afresh; it is not permission to bypass a policy. An unresolved pending
request expires without execution. That differs from an execution that
was dispatched and whose effect is unknown.

**After restart:** open the same SQLite database, construct the skill
with the intended executor, and register the same versioned binding used
by the submitting worker before approval or edit. If the request was created
without a durable executor binding, a restarted worker can inspect it and
reject it while pending, or let it expire, but cannot approve or edit it.

For the spend example:

```python
from limenex.skills.finance import make_spend


def bind_spend(engine, executor):
    spend = make_spend(engine, {"demo": executor})
    engine.register_binding(spend, "demo-billing:v1", selector="demo")
    return spend
```

Use this setup in both workers. Do not resubmit with a new key or invoke
the executor by hand to complete a pending request.

## Read the audit trail

With `LocalAuditLogger` configured, distinguish four events: `decision`
records admission, `resolution` records a pending decision, `settlement`
follows confirmed settlement, and `replay` reports a historical call.
A decision with verdict `ALLOW` is not proof of settlement.

Use `reservation_id`, `pending_id`, and `idempotency_key` to correlate
records. `reached_checks` describes checks evaluated; `target_changes`
describes holds changed. They need not describe the same dimensions.
For evidence fields, `null` means unavailable; `[]` means known empty.
A replay preserves the historical verdict but reports the reservation
status observed at lookup, not a new verdict or dispatch.

An unconfirmed execution that expires is recorded as `unknown` in
SQLite. Expiry does **not** emit a standalone JSONL event. If the caller
retries with the same bound key, a successful audit append can record a
`replay` with `reservation_status="unknown"`. Its timestamp is the retry
time, not the expiry time. A missing settlement line alone does not tell
you whether the provider performed the action.

Check a quiescent chained log with the library verifier:

```python
from limenex.core.audit import verify


def check_log(path):
    result = verify(path)
    if not result.ok:
        raise ValueError(f"Audit verification failed: line={result.line}, {result.reason}")
```

Verification checks consistency of the retained records, not authorship
or completeness. Tail truncation, missing writes, or a full rewrite with
recomputed hashes can pass. Restrict access: logged arguments can contain
message text, payloads, and other sensitive data. For an older unchained
log, follow the [migration guide](migration-0.2.0.md) before upgrading.

See [stateful policy fields](policies.md) for limit configuration and
[state stores](state-store.md) for store selection and admission semantics.

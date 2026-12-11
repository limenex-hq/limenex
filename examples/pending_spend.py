"""Run from the repo root: python -m examples.pending_spend

In an application, surface the pending ID to the reviewer, not the executor.
Registry skills raise EscalationRequired; a governed function configured to
return ESCALATE instead exposes the same ID on the returned result. Later,
use the engine to approve, reject, or edit the request. A separate worker
must open the same SQLite database and register the same versioned binding
with the intended executor before approving or editing. Do not retry the
skill with a fresh key, invoke the provider directly, or record spend by hand.
"""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from limenex.core.engine import EscalationRequired, PolicyEngine
from limenex.core.policy_store import LocalFilePolicyStore
from limenex.core.sqlite_store import SQLiteStateStore
from limenex.skills.finance import make_spend

POLICY = """\
finance.spend:
  policies:
    - type: deterministic
      dimension: spend_usd
      operator: lte
      value: 50
      param: amount_usd
      breach_verdict: ESCALATE
"""


def open_worker(directory, executor):
    store = SQLiteStateStore(directory / "state.db")
    engine = PolicyEngine(LocalFilePolicyStore(directory / "policies.yaml"), store)
    spend = make_spend(engine, {"demo": executor})
    engine.register_binding(spend, "demo-billing:v1", selector="demo")
    return store, engine, spend


async def demo(directory):
    (directory / "policies.yaml").write_text(POLICY, encoding="utf-8")

    async def mock_billing(*, amount_usd):
        print(f"Mock executor: USD {amount_usd:.2f}")

    store, engine, spend = open_worker(directory, mock_billing)
    with engine.idempotency_key("initial-spend"):
        await spend("research", "demo", 45)
    try:
        with engine.idempotency_key("requested-top-up"):
            await spend("research", "demo", 10)
    except EscalationRequired as exc:
        pending_id = exc.result.pending_id
    else:
        raise RuntimeError("Expected the projected USD 55 total to escalate")

    # A new worker recovers the request rather than resubmitting the spend.
    store, reviewer, _ = open_worker(directory, mock_billing)
    pending = next(p for p in store.list_pending("research") if p.id == pending_id)
    print(f"Pending: {pending.id}; requested USD {pending.kwargs['amount_usd']:.2f}")
    print(f"Settled before approval: USD {store.get('research', 'spend_usd'):.2f}")
    await reviewer.aapprove(pending.id, approver="demo-reviewer")
    print(f"Settled after approval: USD {store.get('research', 'spend_usd'):.2f}")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        asyncio.run(demo(Path(temp)))

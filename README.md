<!-- --8<-- [start:overview] -->
# Limenex

Limenex checks proposed actions against policy before an executor runs. Use it
for cumulative limits on payments, file operations, messages, or your own
governed skills. With the local SQLite store, processes on one machine check
capacity and reserve it in one transaction. Two workers cannot both take the
last available budget.

- `ALLOW`: a freshly admitted call may run. Usage settles on confirmed success.
- `BLOCK`: the call does not run and creates no hold.
- `ESCALATE`: the governed call does not run. SQLite saves a pending request
  and holds capacity while your application obtains a decision.

Policies can use deterministic checks or a semantic evaluator you supply.
Govern the call that reaches the executor: an advisory check alone does not
reserve capacity, and Limenex does not intercept calls made outside the
governed skill.

PyYAML is the only runtime dependency; SQLite support is built in, and
0.2.0 documents the store interface for PostgreSQL and Redis but ships
no adapter for either.

## Quickstart

Install Limenex into your active Python environment:

```bash
python -m pip install limenex
```

In a fresh working directory, save this as `policies.yaml`:

```yaml
finance.spend:
  policies:
    - type: deterministic
      dimension: spend_usd
      operator: lte
      value: 50
      param: amount_usd
      breach_verdict: BLOCK
```

Validate it with `python -m limenex validate policies.yaml`. Save the
following as `demo.py` beside the policy and run `python demo.py`:

```python
import asyncio
from tempfile import TemporaryDirectory
from pathlib import Path

from limenex.core.engine import BlockedError, PolicyEngine
from limenex.core.policy_store import LocalFilePolicyStore
from limenex.core.sqlite_store import SQLiteStateStore
from limenex.skills.finance import make_spend


async def main():
    async def pay(*, amount_usd):
        print(f"Executor: ${amount_usd:.2f}")

    # Use a fresh database on each run of this demo.
    with TemporaryDirectory() as directory:
        store = SQLiteStateStore(Path(directory) / "state.db")
        engine = PolicyEngine(LocalFilePolicyStore("policies.yaml"), store)
        spend = make_spend(engine, {"demo": pay})

        await spend("research", "demo", 45)
        try:
            await spend("research", "demo", 10)
        except BlockedError:
            print("Blocked: $45 + $10 exceeds $50.")

        print(f"Settled: ${store.get('research', 'spend_usd'):.2f}")


asyncio.run(main())
```

Expect one executor call for `$45.00`, a block, and a settled balance of
`$45.00`. For persistent state, use a stable database path on local disk.
If a provider times out after dispatch, expiry frees local capacity but
does not prove the payment failed. Reconcile with the provider before
starting another attempt.

<!-- --8<-- [end:overview] -->

## Developer guides

- [Stateful governance](docs/stateful.md):
  retries, executor outcomes, and pending approvals.
- [Stateful policy fields](docs/policies.md):
  amount limits, rolling windows, and call limits.
- [State stores](docs/state-store.md):
  store selection and the atomic admission contract.
- [Migration and rollback](docs/migration-0.2.0.md): import JSON balances and rotate an old audit log.

For framework integration, see the [LangGraph and CrewAI examples](examples/).

## Contributing

We welcome contributions — see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

Limenex is licensed under the [Apache License 2.0](https://github.com/limenex-hq/limenex/blob/main/LICENSE).

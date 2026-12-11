# Migrate local state and audit logs to 0.2.0

State migration and audit-log rotation are separate procedures. Stop all
writers before either one. Use the actual paths configured by your
application; the examples below use `.limenex` in the working directory.

## Before changing stores

Existing policies without the new fields keep lifetime accounting. The
seven skills and `evaluate()` remain available; `evaluate()` is read-only
and does not reserve capacity. `open_local_state_store()` selects SQLite
for a new directory but keeps JSON for an existing JSON-only directory.
Installing the upgrade does not import an existing balance.

Moving execution to SQLite changes what an application can observe:

- Concurrent workers on one machine cannot both reserve the last available
  capacity. A call that used to pass may now receive `BLOCK` or `ESCALATE`.
- An authorized registry call settles only after executor success, not
  before dispatch. Confirmed non-execution releases the hold. A timeout
  after dispatch is not confirmation: the hold lasts until expiry, then
  reports `unknown`. Reconcile externally before starting a new attempt.
- A governed escalation reserves capacity without settling it. Approve,
  reject, edit, or let the request expire; do not dispatch it by hand.
- Rolling windows and call velocity are opt-in. Finite windows age usage
  out by admission time, not at midnight. Without a window, totals still
  accumulate. Legacy `get()`/`record()` stores do not provide atomic
  admission or durable replay.

## Import JSON balances

Keep the SQLite database on local disk, not a network share or a
Dropbox-style sync folder. With writers stopped, run the following Python
from the directory containing `.limenex`. Substitute your own agent and
dimension for `research` and `spend_usd` in the balance checks.

```python
from pathlib import Path

from limenex.core.sqlite_store import SQLiteStateStore
from limenex.core.stores import migrate_json_to_sqlite, open_local_state_store

root = Path(".limenex")
source = root / "state.json"
backup = root / "state.json.bak"
database = root / "state.db"
original = source.read_bytes()

migrate_json_to_sqlite(source, database)

assert backup.read_bytes() == original
store = open_local_state_store(root)
assert isinstance(store, SQLiteStateStore)
print("SQLite balance:", store.get("research", "spend_usd"))
```

Compare the displayed balance with the original JSON. Keep traffic stopped
while you update every worker that explicitly constructs `LocalFileStateStore`.
Pass `open_local_state_store(root)` as the `state_store` argument to
`PolicyEngine` instead. Use the same migrated directory in every worker.

Before resuming traffic, confirm that each application's actual startup
path selects `SQLiteStateStore` for the migrated database. The check in
the import script verifies only that script. Do not leave a worker writing
`state.json`: a later JSON write can invalidate the migration match.

The original file stays in place. A conflicting backup stops
the import; do not remove it just to make migration proceed. Repeating
the same migration does not add the balance a second time:

```python
migrate_json_to_sqlite(source, database)
print("After repeat import:", open_local_state_store(root).get("research", "spend_usd"))
```

JSON has balances, not event timestamps. An import counts the amount
from migration time, not as historical individual calls. If both files
exist, automatic selection requires the SQLite migration marker to match
the JSON path and contents. An ambiguous pair or invalid database is a
reason to stop and inspect, not to fall back silently.

## Roll back

Before any new SQLite activity, keep writers stopped, verify the original
JSON against its backup, and explicitly select JSON in the application:

```python
from limenex.core.stores import LocalFileStateStore

assert source.read_bytes() == backup.read_bytes()
legacy = LocalFileStateStore(source)
print("Rollback balance:", legacy.get("research", "spend_usd"))
```

Pass `legacy` as the engine's `state_store`; automatic selection would
still choose the verified SQLite migration. If the original is missing
or damaged, preserve it for inspection and recover from a verified
`state.json.bak`, not an unverified copy.

After new SQLite activity, the backup is **not** a current ledger. Stop
writers, preserve the database and its WAL files, and reconcile later
settlements, live holds, unknown outcomes, and retry keys before changing
stores. Do not replay old calls against the backup.

## Rotate an existing audit log

Before starting the first 0.2.0 writer, archive any nonempty pre-0.2.0
unchained audit log at the configured path. For example, with all writers
stopped and the default `.limenex/audit.log` path, rename that file to an
unused archive name and leave the original path available for a new log.
Retain the archive as historical evidence. Do not concatenate it with
the new chain or delete the lock sidecar to force an append.

If the old log is left in place, each attempted append is refused and
reports a traceback on stderr. The existing bytes stay intact; governed
actions and ledger settlement can still succeed without new audit
entries. Rotating later does not backfill those entries.

See [stateful governance](stateful.md) for interpreting a replay and
checking the new chain, and [state stores](state-store.md) for migration
provenance and recovery.

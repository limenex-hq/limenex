"""
stores.py — Local file-backed implementation of StateStore.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
import threading
import warnings
from pathlib import Path

from .policy import HoldTarget, ReservationRequest, _as_ledger_amount
from .sqlite_store import SQLiteStateStore, _identity

__all__ = [
    "LocalFileStateStore",
    "migrate_json_to_sqlite",
    "open_local_state_store",
    "recover_migration_provenance",
]


class LocalFileStateStore:
    """File-backed implementation of the StateStore protocol.

    State is persisted as JSON with the layout:
        { dimension: { agent_id: value } }

    Dimension-first layout means new agents appear automatically as new
    keys under a dimension when first recorded — no pre-registration
    required. Agents are zero-initialised implicitly on first read.

    Thread-safe via an in-process lock. Not safe for concurrent
    multi-process access — use a cloud StateStore for that.

    Args:
        path: Path to the JSON state file. Created automatically if absent.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.exists() and self._path.is_dir():
            raise ValueError(
                f"State store path '{self._path}' is a directory, not a file."
            )
        if not os.path.lexists(self._path):
            try:
                with self._path.open("x", encoding="utf-8") as stream:
                    stream.write("{}")
            except FileExistsError:
                pass

    def _read(self) -> dict[str, dict[str, float]]:
        return _decode_balances(self._path.read_bytes(), self._path)

    def _write(self, data: dict[str, dict[str, float]]) -> None:
        fd, tmp_path = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(data, stream, indent=2, allow_nan=False)
            os.replace(tmp_path, self._path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def get(self, agent_id: str, dimension: str) -> float:
        """Return the current accumulated value for (agent_id, dimension).

        Returns 0.0 if no entry exists.
        """
        with self._lock:
            data = self._read()
            return data.get(dimension, {}).get(agent_id, 0.0)

    def record(self, agent_id: str, dimension: str, value: float) -> None:
        """Increment a balance without replacing valid state on invalid input.

        A separate get() followed by record() is not atomic admission.
        """
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("agent_id must be a nonempty string.")
        if not isinstance(dimension, str) or not dimension:
            raise ValueError("dimension must be a nonempty string.")
        increment = _as_ledger_amount(value)
        with self._lock:
            data = self._read()
            agents = data.setdefault(dimension, {})
            updated = agents.get(agent_id, 0.0) + increment
            if not math.isfinite(updated):
                raise ValueError("Resulting state balance must be finite.")
            agents[agent_id] = updated
            self._write(data)

    # ------------------------------------------------------------------
    # Convenience helpers — not part of the StateStore protocol.
    # Intended for org-managed reset jobs (e.g. end-of-day cron).
    # ------------------------------------------------------------------

    def reset_dimension(self, dimension: str) -> None:
        """Zero all agent values for a given dimension.

        Typical use: end-of-day reset for time-windowed limits
        (e.g. finance.today_spend). Zeros all agents atomically.
        """
        with self._lock:
            data = self._read()
            if dimension not in data:
                warnings.warn(
                    f"reset_dimension called on unknown dimension '{dimension}'. "
                    f"No state was modified.",
                    stacklevel=2,
                )
                return
            data[dimension] = {agent: 0.0 for agent in data[dimension]}
            self._write(data)

    def reset_agent(self, agent_id: str) -> None:
        """Zero all dimension values for a given agent.

        Typical use: decommissioning an agent or resetting a
        specific agent's state across all dimensions.
        """
        with self._lock:
            data = self._read()
            found = any(agent_id in agents for agents in data.values())
            if not found:
                warnings.warn(
                    f"reset_agent called on unknown agent_id '{agent_id}'. "
                    f"No state was modified.",
                    stacklevel=2,
                )
                return
            for dimension in data:
                if agent_id in data[dimension]:
                    data[dimension][agent_id] = 0.0
            self._write(data)


def _decode_balances(raw: bytes, path: Path) -> dict[str, dict[str, float]]:
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys)
        if not isinstance(data, dict):
            raise ValueError("expected an object keyed by dimension")
        balances = {}
        for dimension, agents in data.items():
            if not dimension or not isinstance(agents, dict):
                raise ValueError("expected a nonempty dimension mapped to an object")
            balances[dimension] = {}
            for agent, value in agents.items():
                if not agent or type(value) not in (int, float):
                    raise ValueError(f"invalid balance for {dimension!r}/{agent!r}")
                try:
                    balances[dimension][agent] = _as_ledger_amount(value)
                except ValueError as exc:
                    raise ValueError(f"{dimension!r}/{agent!r}: {exc}") from exc
        return balances
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid state file '{path}': {exc}") from exc


def _preserve_backup(source: Path, raw: bytes) -> None:
    backup = source.with_name(source.name + ".bak")
    if os.path.lexists(backup):
        if backup.read_bytes() != raw:
            raise ValueError(f"Existing backup differs from the source: {backup}")
        return

    fd, name = tempfile.mkstemp(dir=source.parent, prefix=".limenex-backup-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(name, backup)
        except FileExistsError:
            if backup.read_bytes() != raw:
                raise ValueError(f"Existing backup differs from the source: {backup}")
    finally:
        Path(name).unlink(missing_ok=True)


def _source_identity(path: Path) -> str:
    return os.path.normcase(str(path.resolve(strict=True)))


def migrate_json_to_sqlite(json_path: str | Path, sqlite_path: str | Path) -> None:
    """Import an offline JSON snapshot once, preserving its original bytes."""
    source = Path(json_path)
    destination = Path(sqlite_path)
    backup = source.with_name(source.name + ".bak")
    if destination.resolve() in (source.resolve(), backup.resolve()):
        raise ValueError("The database must be separate from the source and backup.")

    raw = source.read_bytes()
    _preserve_backup(source, raw)
    balances = _decode_balances(raw, source)
    SQLiteStateStore(destination)._import_snapshot(
        _source_identity(source), hashlib.sha256(raw).hexdigest(), balances
    )


def open_local_state_store(
    directory: str | Path = ".limenex",
) -> LocalFileStateStore | SQLiteStateStore:
    """Select local state without implicitly migrating or discarding usage."""
    root = Path(directory)
    source = root / "state.json"
    database = root / "state.db"

    if os.path.lexists(database):
        store = SQLiteStateStore(database)
        if os.path.lexists(source) and not store._matches_migration(
            _source_identity(source), hashlib.sha256(source.read_bytes()).hexdigest()
        ):
            raise ValueError(
                f"Ambiguous local state in '{root}': state.db is not a verified "
                "migration of the current state.json. Inspect both before resuming."
            )
        return store
    if os.path.lexists(source):
        legacy = LocalFileStateStore(source)
        legacy._read()
        return legacy
    return SQLiteStateStore(database)


def recover_migration_provenance(
    sqlite_path: str | Path, evidence_path: str | Path
) -> None:
    """Verify historical import IDs without reimporting balances or selecting a store."""
    evidence = Path(evidence_path)
    raw = evidence.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    uri = Path(sqlite_path).absolute().as_uri() + "?mode=rw"
    db = sqlite3.connect(uri, uri=True, isolation_level=None)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        SQLiteStateStore._validate(db, upgrade=False)
        rows = db.execute(
            "SELECT m.source,m.digest,m.imported_at,p.state FROM migrations m "
            "LEFT JOIN migration_provenance p USING(source)"
        ).fetchall()
        if len(rows) != 1:
            raise ValueError("Expected exactly one recorded migration.")
        source, recorded, timestamp, state = rows[0]
        if recorded != digest:
            raise ValueError("Evidence digest differs from the recorded migration.")
        balances = _decode_balances(raw, evidence)
        if state == "verified":
            db.commit()
            return
        if (
            state != "unresolved"
            or db.execute("SELECT 1 FROM imported_reservations LIMIT 1").fetchone()
        ):
            raise ValueError("Inconsistent migration provenance.")
        entries = [
            (d, a, v) for d, agents in balances.items() for a, v in agents.items()
        ]
        prefix = db.execute(
            "SELECT e.rid,e.agent,e.dimension,e.amount,e.usage_at,e.logged_at,"
            "r.agent,r.identity,r.created,r.status,r.verdict,t.ordinal,t.dimension,t.amount,"
            "(SELECT COUNT(*) FROM targets WHERE rid=r.id) "
            "FROM events e JOIN reservations r ON r.id=e.rid "
            "LEFT JOIN targets t ON t.rid=r.id AND t.ordinal=0 "
            "WHERE e.kind='reservation' ORDER BY e.seq LIMIT ?",
            (len(entries),),
        ).fetchall()
        ids = []
        if len(prefix) != len(entries):
            raise ValueError("Incomplete historical import prefix.")
        for (dimension, agent, value), (rid, *fields) in zip(entries, prefix):
            req = ReservationRequest(
                "evidence", "migration", agent, b"", (HoldTarget(dimension, value),), ()
            )
            if fields != [
                agent,
                dimension,
                value,
                timestamp,
                timestamp,
                agent,
                _identity(req),
                timestamp,
                "settled",
                "ALLOW",
                0,
                dimension,
                value,
                1,
            ]:
                raise ValueError(
                    "Historical import prefix does not match the evidence."
                )
            ids.append((rid, source))
        db.executemany("INSERT INTO imported_reservations VALUES (?,?)", ids)
        db.execute(
            "UPDATE migration_provenance SET state='verified' WHERE source=?", (source,)
        )
        db.commit()
    finally:
        db.close()  # An uncommitted transaction is rolled back.

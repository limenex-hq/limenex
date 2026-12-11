"""SQLite-backed reservations and settled usage for local, shared state."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

from .pending import PENDING_STATUSES, PendingRecord, _decode_kwargs
from .policy import (
    HoldTarget,
    IdempotencyConflictError,
    Reservation,
    ReservationCheck,
    ReservationDecision,
    ReservationRequest,
    ReservationTransitionError,
)

__all__ = ["SQLiteStateStore"]

_APPLICATION_ID = 0x4C4D4E58  # LMNX
_VERSION = 6
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SECOND = 1_000_000

_SCHEMA_V2 = (
    """
    CREATE TABLE reservations (
        id TEXT PRIMARY KEY NOT NULL,
        idem_key TEXT NOT NULL UNIQUE,
        agent TEXT NOT NULL,
        identity BLOB NOT NULL,
        verdict TEXT NOT NULL CHECK (verdict IN ('ALLOW', 'ESCALATE')),
        trigger_idx INTEGER,
        created INTEGER NOT NULL,
        expires INTEGER NOT NULL,
        status TEXT NOT NULL CHECK (
            status IN ('active','pending','settled','released','unknown','expired')
        )
    )
    """,
    """
    CREATE TABLE targets (
        rid TEXT NOT NULL REFERENCES reservations(id),
        ordinal INTEGER NOT NULL,
        dimension TEXT NOT NULL,
        amount REAL NOT NULL,
        PRIMARY KEY (rid, dimension),
        UNIQUE (rid, ordinal)
    )
    """,
    """
    CREATE TABLE events (
        seq INTEGER PRIMARY KEY,
        rid TEXT NOT NULL REFERENCES reservations(id),
        agent TEXT NOT NULL,
        dimension TEXT NOT NULL,
        amount REAL NOT NULL,
        kind TEXT NOT NULL CHECK (
            kind IN ('reservation','settled','released','unknown','expired')
        ),
        usage_at INTEGER NOT NULL,
        logged_at INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE rollups (
        agent TEXT NOT NULL,
        dimension TEXT NOT NULL,
        units TEXT NOT NULL,
        PRIMARY KEY (agent, dimension)
    )
    """,
    """
    CREATE TABLE cutoffs (
        dimension TEXT PRIMARY KEY NOT NULL,
        through_us INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE migrations (
        source TEXT PRIMARY KEY NOT NULL,
        digest TEXT NOT NULL,
        imported_at INTEGER NOT NULL
    )
    """,
    "CREATE INDEX events_usage ON events(agent, dimension, kind, usage_at)",
    "CREATE INDEX reservations_live ON reservations(agent, status, created)",
    "CREATE INDEX reservations_expiry ON reservations(status, expires)",
)


# Every finite SQLite REAL is an integer multiple of 2**-1074.
# Hex TEXT carries those integers without SQLite's 64-bit INTEGER limit.
_UNIT_DENOMINATOR = 1 << 1074


_ADDITIONS = (
    "CREATE TABLE admission_triggers (rid TEXT PRIMARY KEY NOT NULL "
    "REFERENCES reservations(id), policy TEXT NOT NULL)",
    "CREATE TABLE unknown_outcomes (rid TEXT PRIMARY KEY NOT NULL "
    "REFERENCES reservations(id), logged_at INTEGER NOT NULL)",
)
_SCHEMA_V3 = _SCHEMA_V2 + _ADDITIONS
_PROVENANCE_DDL = (
    "CREATE TABLE migration_provenance (source TEXT PRIMARY KEY NOT NULL "
    "REFERENCES migrations(source), state TEXT NOT NULL "
    "CHECK(state IN ('verified','unresolved')))",
    "CREATE TABLE imported_reservations (rid TEXT PRIMARY KEY NOT NULL "
    "REFERENCES reservations(id), source TEXT NOT NULL "
    "REFERENCES migration_provenance(source))",
)
_SCHEMA_V4 = _SCHEMA_V3 + _PROVENANCE_DDL
_PENDING_DDL = (
    """CREATE TABLE pending_requests (
        id TEXT PRIMARY KEY NOT NULL,
        rid TEXT NOT NULL REFERENCES reservations(id),
        skill TEXT NOT NULL,
        kwargs_json TEXT NOT NULL,
        proposed_amount REAL,
        totals_json TEXT NOT NULL,
        trigger_policy TEXT NOT NULL,
        created INTEGER NOT NULL,
        expires INTEGER NOT NULL,
        status TEXT NOT NULL CHECK (
            status IN ('pending','approved','rejected','expired','superseded')
        ),
        exemptions_json TEXT NOT NULL
    )""",
    "CREATE UNIQUE INDEX pending_live ON pending_requests(rid) WHERE status='pending'",
    "CREATE INDEX pending_expiry ON pending_requests(status, expires)",
    """CREATE TRIGGER pending_terminal
       BEFORE UPDATE OF status ON pending_requests
       WHEN OLD.status != 'pending' OR NEW.status = 'pending'
       BEGIN SELECT RAISE(ABORT, 'Invalid pending status transition'); END""",
)
_SCHEMA_V5 = _SCHEMA_V4 + _PENDING_DDL
_RESOLUTION_COLUMNS = (
    "binding_id",
    "selector",
    "occurrence_id",
    "approver",
    "reason",
    "blocking_policy",
    "replacement_rid",
    "successor_id",
)
# SQLite appends ADD COLUMN definitions immediately before the final parenthesis.
_PENDING_V6 = (
    _PENDING_DDL[0][:-1]
    + "".join(f", {column} TEXT" for column in _RESOLUTION_COLUMNS)
    + ")"
)
_SCHEMA = _SCHEMA_V4 + (_PENDING_V6,) + _PENDING_DDL[1:]

_PENDING_SELECT = """
    SELECT p.*, r.agent, r.idem_key,
           CASE WHEN p.status='pending' AND p.expires<=?
                THEN 'expired' ELSE p.status END AS effective_status
    FROM pending_requests p JOIN reservations r ON r.id=p.rid
"""


def _units(amount: float) -> int:
    numerator, denominator = amount.as_integer_ratio()
    return numerator << (1075 - denominator.bit_length())


class _ExactSum:
    def __init__(self) -> None:
        self.units = 0

    def step(self, amount: float) -> None:
        self.units += _units(amount)

    def finalize(self) -> str:
        return hex(self.units)


def _add_units(left: str, right: str) -> str:
    return hex(int(left, 16) + int(right, 16))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _micros(value: datetime) -> int:
    if value.utcoffset() is None:
        raise ValueError("The store clock must return a timezone-aware datetime.")
    delta = value.astimezone(timezone.utc) - _EPOCH
    return (delta.days * 86400 + delta.seconds) * _SECOND + delta.microseconds


def _datetime(value: int) -> datetime:
    return _EPOCH + timedelta(microseconds=value)


def _duration(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("Window and retention durations must be positive integers.")
    return value


class _UnavailableHistory(ValueError):
    """The store cannot establish a total for this particular check."""


def _snapshot_amount(units: int) -> int | float | str:
    """Keep ledger endpoints exact, including sums not representable as binary64."""
    value = Fraction(units, _UNIT_DENOMINATOR)
    if value.denominator == 1:
        return value.numerator
    try:
        rounded = float(value)
    except OverflowError:
        return str(value)
    return rounded if rounded == value else str(value)


def _identity(request: ReservationRequest) -> bytes:
    # Integers and equal floats (including signed zero) have the same identity.
    def amount_key(amount: float) -> tuple[int, int]:
        return amount.as_integer_ratio()

    targets = sorted((t.dimension, amount_key(t.amount)) for t in request.targets)
    if any(c.metric == "call_count" for c in request.checks):
        bindings = sorted(
            {(c.metric, c.dimension, c.window_seconds or 0) for c in request.checks}
        )
    else:
        # Preserve identities already persisted by amount-only callers.
        bindings = sorted(
            {(c.dimension, c.window_seconds or 0) for c in request.checks}
        )
    return json.dumps(
        [
            request.skill_id,
            request.agent_id,
            request.argument_identity.hex(),
            targets,
            bindings,
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


class SQLiteStateStore:
    """Atomic state store for processes sharing a database on local disk.

    retention_seconds maps dimensions to retained history lengths. Without
    an explicit entry, sweep_expired() does not prune that dimension.
    clock, when supplied, must return an aware datetime.
    """

    def __init__(
        self,
        path: str | Path = ".limenex/state.db",
        *,
        clock: Callable[[], datetime] = _utcnow,
        retention_seconds: Mapping[str, int] | None = None,
    ) -> None:
        self._path = Path(path).absolute()
        self._clock = clock
        self._retention = {
            key: _duration(value) for key, value in (retention_seconds or {}).items()
        }
        self._uri = self._path.as_uri() + "?mode=rw"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(self._path):
            self._publish_new()

        with self._connection() as db:
            mode = db.execute("PRAGMA journal_mode").fetchone()[0]
            if mode != "wal":
                raise sqlite3.DatabaseError(
                    f"Expected a WAL-mode Limenex database: {self._path}"
                )

            db.execute("BEGIN IMMEDIATE")
            try:
                self._validate(db)
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def _publish_new(self) -> None:
        fd, name = tempfile.mkstemp(
            dir=self._path.parent, prefix=".limenex-init-", suffix=".db"
        )
        os.close(fd)
        try:
            db = sqlite3.connect(name, isolation_level=None)
            try:
                # The private DB has no other openers. Close its last connection
                # before publication so the main file is self-contained.
                if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                    raise sqlite3.DatabaseError("Could not enable SQLite WAL mode.")
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute(f"PRAGMA application_id={_APPLICATION_ID}")
                db.execute(f"PRAGMA user_version={_VERSION}")
                db.commit()
                if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                    raise sqlite3.DatabaseError("Private database checkpoint failed.")
            finally:
                db.close()

            # Unlike replace(), link() never overwrites a competing winner.
            try:
                os.link(name, self._path)
            except FileExistsError:
                pass
            except OSError as exc:
                raise OSError(
                    f"Cannot safely publish a new database at {self._path}: {exc}"
                ) from exc
        finally:
            for suffix in ("", "-wal", "-shm", "-journal"):
                Path(name + suffix).unlink(missing_ok=True)

    @staticmethod
    def _validate(db: sqlite3.Connection, *, upgrade: bool = True) -> None:
        app_id = db.execute("PRAGMA application_id").fetchone()[0]
        if app_id != _APPLICATION_ID:
            raise sqlite3.DatabaseError("Not a recognized Limenex state database.")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (2, 3, 4, 5, _VERSION) or (
            not upgrade and version != _VERSION
        ):
            raise sqlite3.DatabaseError(
                f"Unsupported Limenex schema version {version}."
            )

        # Compare our own versioned DDL, including constraints and indexes.
        schema = {
            2: _SCHEMA_V2,
            3: _SCHEMA_V3,
            4: _SCHEMA_V4,
            5: _SCHEMA_V5,
            6: _SCHEMA,
        }[version]
        expected = {" ".join(s.split()) for s in schema}
        actual = {
            " ".join(row[0].split())
            for row in db.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*'"
            )
        }
        if actual != expected:
            raise sqlite3.DatabaseError("Invalid Limenex state database schema.")

        if version == 2:
            for statement in _ADDITIONS:
                db.execute(statement)
        if version < 4:
            for statement in _PROVENANCE_DDL:
                db.execute(statement)
            db.execute(
                "INSERT INTO migration_provenance SELECT source, 'unresolved' FROM migrations"
            )
        if version < 5:
            for statement in _PENDING_DDL:
                db.execute(statement)
        if version < 6:
            for name in _RESOLUTION_COLUMNS:
                db.execute(f"ALTER TABLE pending_requests ADD COLUMN {name} TEXT")
            db.execute(f"PRAGMA user_version={_VERSION}")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._uri, uri=True, timeout=5.0, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.create_aggregate("exact_units", 1, _ExactSum)
            db.create_function("add_units", 2, _add_units)
            db.execute("PRAGMA foreign_keys=ON")
            # FULL prioritizes durability of an acknowledged reservation.
            db.execute("PRAGMA synchronous=FULL")
            yield db
        finally:
            db.close()

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def _now(self) -> int:
        return _micros(self._clock())

    @staticmethod
    def _events(db: sqlite3.Connection, rid: str, kind: str, logged_at: int) -> None:
        db.execute(
            """
            INSERT INTO events(rid, agent, dimension, amount, kind, usage_at, logged_at)
            SELECT r.id, r.agent, t.dimension, t.amount, ?, r.created, ?
            FROM reservations r JOIN targets t ON t.rid=r.id WHERE r.id=?
            """,
            (kind, logged_at, rid),
        )

    @classmethod
    def _expire(
        cls, db: sqlite3.Connection, now: int, *, pending_only: bool = False
    ) -> int:
        scope = "status='pending'" if pending_only else "status IN ('active','pending')"
        due = db.execute(
            f"SELECT id, status FROM reservations WHERE {scope} AND expires<=?",
            (now,),
        ).fetchall()
        for row in due:
            status = "unknown" if row["status"] == "active" else "expired"
            if status == "unknown":
                db.execute(
                    "INSERT INTO unknown_outcomes VALUES (?,?)", (row["id"], now)
                )
            else:
                db.execute(
                    "UPDATE pending_requests SET status='expired' "
                    "WHERE rid=? AND status='pending'",
                    (row["id"],),
                )
            cls._events(db, row["id"], status, now)
            db.execute(
                "UPDATE reservations SET status=? WHERE id=?", (status, row["id"])
            )
        return len(due)

    @staticmethod
    def _lower(
        db: sqlite3.Connection, dimension: str, now: int, window: int | None
    ) -> int | None:
        if window is None:
            return None
        lower = now - _duration(window) * _SECOND
        row = db.execute(
            "SELECT through_us FROM cutoffs WHERE dimension=?", (dimension,)
        ).fetchone()
        if row is not None and lower < row[0]:
            raise _UnavailableHistory(
                f"Requested window includes pruned history for {dimension!r}."
            )
        return lower

    @staticmethod
    def _settled_units(
        db: sqlite3.Connection, agent: str, dimension: str, now: int, lower: int | None
    ) -> int:
        sql = (
            "SELECT exact_units(amount) FROM events "
            "WHERE agent=? AND dimension=? AND kind='settled'"
        )
        if lower is not None:
            row = db.execute(
                sql + " AND usage_at>? AND usage_at<=?", (agent, dimension, lower, now)
            ).fetchone()
            return int(row[0] or "0", 16)

        rollup = db.execute(
            "SELECT units FROM rollups WHERE agent=? AND dimension=?",
            (agent, dimension),
        ).fetchone()
        retained = db.execute(sql, (agent, dimension)).fetchone()
        return (int(rollup[0], 16) if rollup else 0) + int(retained[0] or "0", 16)

    def get(
        self, agent_id: str, dimension: str, window_seconds: int | None = None
    ) -> float:
        with self._transaction(write=False) as db:
            now = self._now()
            lower = self._lower(db, dimension, now, window_seconds)
            units = self._settled_units(db, agent_id, dimension, now, lower)
            return float(Fraction(units, _UNIT_DENOMINATOR))

    supports_call_count = True

    @staticmethod
    def _count_calls(db, agent, dimension, lower, now, exclude=None):
        # Missing provenance matters only for a matching candidate in this window.
        candidates = db.execute(
            "SELECT r.identity,t.amount FROM migration_provenance p "
            "JOIN migrations m USING(source) JOIN reservations r ON r.created=m.imported_at "
            "JOIN targets t ON t.rid=r.id WHERE p.state='unresolved' "
            "AND r.agent=? AND t.dimension=? AND r.status='settled' "
            "AND r.created>? AND r.created<=?",
            (agent, dimension, lower, now),
        )
        for identity, amount in candidates:
            probe = ReservationRequest(
                "probe", "migration", agent, b"", (HoldTarget(dimension, amount),), ()
            )
            if identity == _identity(probe):
                raise _UnavailableHistory(
                    f"Unresolved call history for {dimension!r}; use recover_migration_provenance()."
                )
        return db.execute(
            "SELECT COUNT(*) FROM targets t JOIN reservations r ON r.id=t.rid "
            "WHERE t.dimension=? AND r.agent=? AND r.created>? AND r.created<=? "
            "AND (r.status='settled' OR (r.status IN ('active','pending') AND r.expires>?)) "
            "AND r.id IS NOT ? "
            "AND NOT EXISTS (SELECT 1 FROM imported_reservations i WHERE i.rid=r.id)",
            (dimension, agent, lower, now, now, exclude),
        ).fetchone()[0]

    def _amount_bounds(self, db, agent, dimension, now, lower, exclude=None):
        base = self._settled_units(db, agent, dimension, now, lower)
        sql = (
            "SELECT exact_units(MIN(t.amount,0.0)), exact_units(MAX(t.amount,0.0)) "
            "FROM reservations r JOIN targets t ON r.id=t.rid "
            "WHERE r.agent=? AND t.dimension=? AND r.status IN ('active','pending')"
        )
        sql += " AND r.expires>? AND r.id IS NOT ?"
        if lower is None:
            neg, pos = db.execute(sql, (agent, dimension, now, exclude)).fetchone()
        else:
            neg, pos = db.execute(
                sql + " AND r.created>? AND r.created<=?",
                (agent, dimension, now, exclude, lower, now),
            ).fetchone()
        lo = base + int(neg or "0", 16)
        hi = base + int(pos or "0", 16)
        return base, lo, hi

    @staticmethod
    def _audit_scopes(checks, dimensions):
        scopes = dict.fromkeys(
            (c.dimension, c.metric, c.window_seconds) for c in checks
        )
        represented = {d for d, metric, _ in scopes if metric == "amount"}
        for dimension in dimensions:
            if dimension not in represented:
                scopes[dimension, "amount", None] = None
        return tuple(scopes)

    def _audit_scope(self, db, agent, scope, now):
        dim, metric, window = scope
        lower = self._lower(db, dim, now, window)
        if metric == "call_count":
            return {"count": self._count_calls(db, agent, dim, lower, now)}
        base, lo, hi = self._amount_bounds(db, agent, dim, now, lower)
        return dict(
            settled=_snapshot_amount(base),
            lower=_snapshot_amount(lo),
            upper=_snapshot_amount(hi),
        )

    @staticmethod
    def _audit_diagnostic(event, reference, scope, exc):
        try:
            print(
                f"Audit snapshot unavailable: {event} {reference} {scope}: {exc}",
                file=sys.stderr,
            )
        except Exception:
            pass  # An unavailable stderr must not interfere with settlement.

    def _audit_totals(self, db, agent, scopes, now, event, reference):
        rows = []
        for dim, metric, window in scopes:
            scope = (dim, metric, window)
            try:
                value = self._audit_scope(db, agent, scope, now)
            except Exception as exc:
                # This read is optional. Required comparisons and writes are outside it.
                value = None
                self._audit_diagnostic(event, reference, scope, exc)
            rows.append(
                dict(dimension=dim, metric=metric, window_seconds=window, value=value)
            )
        return rows

    @staticmethod
    def _audit_checks(checks, observed, expected):
        return [
            dict(
                row,
                operator=c.operator,
                threshold=c.threshold,
                comparison_delta=c.comparison_delta,
                passed=passed,
            )
            for c, row, passed in zip(checks, observed, expected)
        ]

    @staticmethod
    def _audit_changes(rid, targets, old, new):
        return [
            dict(
                reservation_id=rid, dimension=d, amount=a, old_state=old, new_state=new
            )
            for d, a in targets.items()
        ]

    def _passes(
        self,
        db: sqlite3.Connection,
        agent: str,
        check: ReservationCheck,
        now: int,
        *,
        observations=None,
        exclude=None,
    ) -> bool:
        lower = self._lower(db, check.dimension, now, check.window_seconds)
        if check.metric == "call_count":
            count = self._count_calls(db, agent, check.dimension, lower, now, exclude)
            if observations is not None:
                observations.append(
                    {
                        "dimension": check.dimension,
                        "window_seconds": check.window_seconds,
                        "metric": "call_count",
                        "count": count,
                    }
                )
            return count + 1 <= check.threshold
        _, lo, hi = self._amount_bounds(db, agent, check.dimension, now, lower, exclude)
        if observations is not None:
            observations.append(
                {
                    "dimension": check.dimension,
                    "window_seconds": check.window_seconds,
                    "metric": "amount",
                    "lower": _snapshot_amount(lo),
                    "upper": _snapshot_amount(hi),
                }
            )
        delta = _units(check.comparison_delta)
        lo += delta
        hi += delta
        threshold = _units(check.threshold)
        match check.operator:
            case "lt":
                return hi < threshold
            case "lte":
                return hi <= threshold
            case "gt":
                return lo > threshold
            case "gte":
                return lo >= threshold
            case "eq":
                return lo == hi == threshold
            case "neq":
                return hi < threshold or threshold < lo
            case _:
                raise ValueError(f"Unsupported operator: {check.operator}")

    def inspect_checks(
        self, agent_id: str, checks: tuple[ReservationCheck, ...]
    ) -> tuple[bool, ...]:
        """Compare numeric candidates against one read-only admission snapshot."""
        with self._transaction(write=False) as db:
            now = self._now()
            return tuple(self._passes(db, agent_id, check, now) for check in checks)

    def inspect_ordered_checks(self, agent_id, checks):
        """Return observations from one snapshot, deferring only missing history."""
        with self._transaction(write=False) as db:
            now = self._now()
            observations = []
            for check in checks:
                try:
                    observations.append(self._passes(db, agent_id, check, now))
                except _UnavailableHistory as exc:
                    observations.append(exc)
            return tuple(observations)

    @staticmethod
    def _decision(
        db: sqlite3.Connection, rid: str, *, replayed: bool
    ) -> ReservationDecision:
        r = db.execute("SELECT * FROM reservations WHERE id=?", (rid,)).fetchone()
        targets = tuple(
            HoldTarget(row[0], row[1])
            for row in db.execute(
                "SELECT dimension, amount FROM targets WHERE rid=? ORDER BY ordinal",
                (rid,),
            )
        )
        reservation = Reservation(
            rid,
            r["idem_key"],
            r["agent"],
            targets,
            _datetime(r["created"]),
            _datetime(r["expires"]),
            r["status"],
        )
        pending_id = None
        if replayed and r["verdict"] == "ESCALATE":
            row = db.execute(
                "SELECT id FROM pending_requests WHERE rid=? ORDER BY rowid DESC LIMIT 1",
                (rid,),
            ).fetchone()
            if row is not None:
                pending_id = row[0]
        return ReservationDecision(
            r["verdict"], reservation, r["trigger_idx"], replayed, pending_id
        )

    def lookup_call(
        self, key: str, skill_id: str, agent_id: str, argument_identity: bytes
    ) -> tuple[ReservationDecision, str | None] | None:
        """Resolve a historical call without consulting current policies."""
        with self._transaction(write=True) as db:
            row = db.execute(
                "SELECT r.id, r.identity, t.policy FROM reservations r "
                "LEFT JOIN admission_triggers t ON t.rid=r.id WHERE r.idem_key=?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            identity = json.loads(row["identity"])
            if identity[:3] != [skill_id, agent_id, argument_identity.hex()]:
                raise IdempotencyConflictError(key)
            self._expire(db, self._now())
            return self._decision(db, row["id"], replayed=True), row["policy"]

    def reserve(self, request: ReservationRequest) -> ReservationDecision:
        """Reserve one target; use governed admission for fresh escalations."""
        if len(request.targets) != 1:
            raise ValueError("reserve requires exactly one target")
        return self.reserve_many(request)

    def reserve_many(self, request: ReservationRequest) -> ReservationDecision:
        """Reserve numeric targets; use governed admission for fresh escalations."""
        with self._transaction(write=True) as db:
            return self._admit(db, request, self._now())

    def reserve_with_policy_history(
        self, request: ReservationRequest, policies: tuple[str, ...]
    ) -> tuple[ReservationDecision, str | None]:
        """Retain the triggering policy; use governed admission for fresh escalations."""
        if len(policies) != len(request.checks):
            raise ValueError("Each check requires a policy description.")
        with self._transaction(write=True) as db:
            decision = self._admit(db, request, self._now())
            index = decision.triggered_check_index
            if index is None:
                return decision, None
            hold = decision.reservation
            if decision.replayed:
                row = db.execute(
                    "SELECT policy FROM admission_triggers WHERE rid=?", (hold.id,)
                ).fetchone()
                return decision, None if row is None else row[0]
            policy = policies[index]
            if hold is not None:
                db.execute(
                    "INSERT INTO admission_triggers VALUES (?,?)", (hold.id, policy)
                )
            return decision, policy

    def _admit(
        self, db: sqlite3.Connection, request: ReservationRequest, now: int
    ) -> ReservationDecision:
        identity = _identity(request)
        prior = db.execute(
            "SELECT id, identity FROM reservations WHERE idem_key=?",
            (request.idempotency_key,),
        ).fetchone()
        if prior is not None and prior["identity"] != identity:
            raise IdempotencyConflictError(request.idempotency_key)
        self._expire(db, now)
        if prior is not None:
            return self._decision(db, prior["id"], replayed=True)

        verdict, trigger = "ALLOW", None
        for index, check in enumerate(request.checks):
            if not self._passes(db, request.agent_id, check, now):
                verdict, trigger = check.breach_verdict, index
                break
        if verdict == "ESCALATE":
            raise ValueError(
                "Fresh ESCALATE requires governed admission; use a governed "
                "skill if the pending request must support approval or editing."
            )
        return self._insert_decision(db, request, now, identity, verdict, trigger)

    def reserve_ordered(
        self,
        request,
        expected,
        verdict,
        trigger,
        policy,
        *,
        binding_id=None,
        selector=None,
        occurrence_id=None,
        audit=False,
    ):
        """Commit an observed policy prefix, or return None if it changed."""
        if len(expected) != len(request.checks):
            raise ValueError("Every reached numeric check needs an observation.")
        with self._transaction(write=True) as db:
            now = self._now()
            prior = db.execute(
                "SELECT r.id,r.identity,t.policy FROM reservations r LEFT JOIN "
                "admission_triggers t ON t.rid=r.id WHERE r.idem_key=?",
                (request.idempotency_key,),
            ).fetchone()
            self._expire(db, now)
            if prior is not None:
                if (
                    json.loads(prior["identity"])[:3]
                    != json.loads(_identity(request))[:3]
                ):
                    raise IdempotencyConflictError(request.idempotency_key)
                return self._decision(db, prior["id"], replayed=True), prior["policy"]
            observations = [] if audit or verdict == "ESCALATE" else None
            for check, expected_pass in zip(request.checks, expected):
                if observations is None:
                    passed = self._passes(db, request.agent_id, check, now)
                else:
                    passed = self._passes(
                        db, request.agent_id, check, now, observations=observations
                    )
                if passed != expected_pass:
                    return None
            if audit:
                targets = (
                    {t.dimension: t.amount for t in request.targets}
                    if verdict != "BLOCK"
                    else {}
                )
                scopes = self._audit_scopes(request.checks, targets)
                before = self._audit_totals(
                    db, request.agent_id, scopes, now, verdict, request.idempotency_key
                )
            decision = self._insert_decision(
                db, request, now, _identity(request), verdict, trigger
            )
            if decision.reservation is not None and policy is not None:
                db.execute(
                    "INSERT INTO admission_triggers VALUES (?,?)",
                    (decision.reservation.id, policy),
                )
            if verdict == "ESCALATE":
                if policy is None or decision.reservation is None:
                    raise ValueError(
                        "An escalation requires a triggering policy and hold."
                    )
                pending_id = self._create_pending(
                    db,
                    rid=decision.reservation.id,
                    skill_id=request.skill_id,
                    argument_identity=request.argument_identity,
                    proposed_amount=(
                        request.targets[0].amount if len(request.targets) == 1 else None
                    ),
                    totals_before=observations,
                    triggered_by=policy,
                    binding_id=binding_id,
                    selector=selector,
                    occurrence_id=occurrence_id,
                )
                decision = replace(decision, pending_id=pending_id)
            if audit:
                hold = decision.reservation
                evidence = dict(
                    reached_checks=self._audit_checks(
                        request.checks, observations, expected
                    ),
                    totals_before=before,
                    totals_after=self._audit_totals(
                        db,
                        request.agent_id,
                        scopes,
                        now,
                        verdict,
                        hold.id if hold else request.idempotency_key,
                    ),
                    target_changes=(
                        self._audit_changes(hold.id, targets, None, hold.status)
                        if hold
                        else []
                    ),
                )
                decision = replace(decision, audit_evidence=evidence)
            return decision, policy

    def _insert_decision(self, db, request, now, identity, verdict, trigger):
        if verdict == "BLOCK":
            return ReservationDecision("BLOCK", None, trigger)

        pending = verdict == "ESCALATE"
        ttl = request.pending_ttl_seconds if pending else request.execution_ttl_seconds
        expires = now + ttl * _SECOND
        if expires > _micros(datetime.max.replace(tzinfo=timezone.utc)):
            raise ValueError(
                "Reservation expiry exceeds the supported UTC datetime range."
            )
        rid = uuid4().hex
        db.execute(
            "INSERT INTO reservations "
            "(id,idem_key,agent,identity,verdict,trigger_idx,created,expires,status) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (
                rid,
                request.idempotency_key,
                request.agent_id,
                identity,
                verdict,
                trigger,
                now,
                expires,
                "pending" if pending else "active",
            ),
        )
        db.executemany(
            "INSERT INTO targets(rid,ordinal,dimension,amount) VALUES (?,?,?,?)",
            (
                (rid, i, t.dimension, float(t.amount))
                for i, t in enumerate(request.targets)
            ),
        )
        self._events(db, rid, "reservation", now)
        return self._decision(db, rid, replayed=False)

    def _settle_with_evidence(self, rid, checks=()):
        return self._transition(rid, "settled", audit_checks=checks)

    def _transition(self, rid: str, target: str, *, audit_checks=None):
        error = evidence = None
        with self._transaction(write=True) as db:
            now = self._now()
            self._expire(db, now)
            row = db.execute(
                "SELECT status FROM reservations WHERE id=?", (rid,)
            ).fetchone()
            if row is None:
                error = f"Unknown reservation: {rid}"
            elif row[0] != target:
                allowed = ("active",) if target == "settled" else ("active", "pending")
                if row[0] not in allowed:
                    error = f"Cannot mark {rid} {target} from {row[0]}."
                else:
                    if audit_checks is not None:
                        try:
                            agent = db.execute(
                                "SELECT agent FROM reservations WHERE id=?", (rid,)
                            ).fetchone()[0]
                            targets = dict(
                                db.execute(
                                    "SELECT dimension,amount FROM targets WHERE rid=? ORDER BY ordinal",
                                    (rid,),
                                )
                            )
                            scopes = self._audit_scopes(audit_checks, targets)
                            before = self._audit_totals(
                                db, agent, scopes, now, target, rid
                            )
                        except Exception as exc:
                            scopes = targets = before = None
                            self._audit_diagnostic(target, rid, "targets", exc)
                    if row[0] == "pending":
                        db.execute(
                            "UPDATE pending_requests SET status='rejected' "
                            "WHERE rid=? AND status='pending'",
                            (rid,),
                        )
                    self._events(db, rid, target, now)
                    db.execute(
                        "UPDATE reservations SET status=? WHERE id=?", (target, rid)
                    )
                    if audit_checks is not None:
                        evidence = dict(
                            reached_checks=[],
                            totals_before=before,
                            totals_after=(
                                None
                                if scopes is None
                                else self._audit_totals(
                                    db, agent, scopes, now, target, rid
                                )
                            ),
                            target_changes=(
                                None
                                if targets is None
                                else self._audit_changes(rid, targets, row[0], target)
                            ),
                        )
        # Expiry discovered above is durable even when this operation is rejected.
        if error is not None:
            raise ReservationTransitionError(error)
        return evidence

    @staticmethod
    def _create_pending(
        db,
        *,
        rid,
        skill_id,
        argument_identity,
        proposed_amount,
        totals_before,
        triggered_by,
        approved_exemptions=(),
        binding_id=None,
        selector=None,
        occurrence_id=None,
        created=None,
    ) -> str:
        """Insert a request using the admission transaction and its snapshot."""
        hold = db.execute(
            "SELECT created, expires FROM reservations WHERE id=? AND status='pending'",
            (rid,),
        ).fetchone()
        if hold is None:
            raise ReservationTransitionError(f"No pending reservation: {rid}")
        pid = uuid4().hex
        db.execute(
            "INSERT INTO pending_requests "
            "(id,rid,skill,kwargs_json,proposed_amount,totals_json,trigger_policy,"
            "created,expires,status,exemptions_json,binding_id,selector,occurrence_id) "
            "VALUES (?,?,?,?,?,?,?,?,?,'pending',?,?,?,?)",
            (
                pid,
                rid,
                skill_id,
                argument_identity.decode("ascii"),
                proposed_amount,
                json.dumps(totals_before, sort_keys=True, allow_nan=False),
                triggered_by,
                hold["created"] if created is None else created,
                hold["expires"],
                json.dumps(sorted(set(approved_exemptions))),
                binding_id,
                selector,
                occurrence_id,
            ),
        )
        return pid

    @staticmethod
    def _pending_record(db, row) -> PendingRecord:
        targets = dict(
            (item[0], item[1])
            for item in db.execute(
                "SELECT dimension, amount FROM targets WHERE rid=? ORDER BY ordinal",
                (row["rid"],),
            )
        )
        return PendingRecord(
            id=row["id"],
            reservation_id=row["rid"],
            skill_id=row["skill"],
            agent_id=row["agent"],
            kwargs=_decode_kwargs(row["kwargs_json"]),
            proposed_amount=row["proposed_amount"],
            targets=targets,
            totals_before=json.loads(row["totals_json"]),
            triggered_by=row["trigger_policy"],
            created_at=_datetime(row["created"]),
            expires_at=_datetime(row["expires"]),
            status=row["effective_status"],
            idempotency_key=row["idem_key"],
            approved_exemptions=tuple(json.loads(row["exemptions_json"])),
            **{name: row[name] for name in _RESOLUTION_COLUMNS},
        )

    def _inspect_resolution(self, pending, checks):
        with self._transaction(write=False) as db:
            now = self._now()
            observations = []
            for check in checks:
                try:
                    passed = self._passes(
                        db, pending.agent_id, check, now, exclude=pending.reservation_id
                    )
                except _UnavailableHistory as exc:
                    observations.append(exc)
                else:
                    observations.append(passed)
            return tuple(observations)

    def _resolve_pending(
        self,
        pid,
        operation,
        *,
        request=None,
        expected=(),
        verdict=None,
        trigger=None,
        policy=None,
        occurrence_id=None,
        exemptions=(),
        approver=None,
        reason=None,
        audit=False,
    ):
        """Commit once; None means the checked ledger observations changed.

        Return the terminal request snapshot. Its links identify any new work.
        The engine alone prepares and invokes executors, after commit.
        """
        if operation not in ("approve", "edit", "reject"):
            raise ValueError("Invalid pending operation.")
        if operation != "reject" and (
            request is None
            or len(expected) != len(request.checks)
            or verdict not in ("ALLOW", "BLOCK", "ESCALATE")
            or (verdict == "ALLOW") != (policy is None and trigger is None)
            or (verdict != "ALLOW" and (policy is None or trigger is None))
            or (verdict == "ESCALATE" and occurrence_id is None)
        ):
            raise ValueError("Incomplete resolution decision.")
        with self._transaction(write=True) as db:
            now = self._now()
            row = db.execute(_PENDING_SELECT + " WHERE p.id=?", (now, pid)).fetchone()
            if row is None or row["status"] != "pending":
                raise ReservationTransitionError(f"Not a live pending request: {pid}")
            rid = row["rid"]
            hold = db.execute(
                "SELECT * FROM reservations WHERE id=?", (rid,)
            ).fetchone()
            if hold["status"] != "pending" or hold["expires"] != row["expires"]:
                raise ReservationTransitionError("Pending request and hold disagree.")
            if now >= row["expires"]:
                self._events(db, rid, "expired", now)
                db.execute(
                    "UPDATE reservations SET status='expired' WHERE id=?", (rid,)
                )
                db.execute(
                    "UPDATE pending_requests SET status='expired' WHERE id=?", (pid,)
                )
            else:
                record = self._pending_record(db, row)
                observations = []
                if operation != "reject":
                    if not record.binding_id or (
                        request.skill_id,
                        request.agent_id,
                    ) != (record.skill_id, record.agent_id):
                        raise ReservationTransitionError(
                            "Missing or mismatched call binding."
                        )
                    if operation == "approve" and (
                        request.idempotency_key != record.idempotency_key
                        or request.argument_identity
                        != row["kwargs_json"].encode("ascii")
                    ):
                        raise ReservationTransitionError("Approval changed the call.")
                    if (
                        operation == "edit"
                        and request.idempotency_key == record.idempotency_key
                    ):
                        raise IdempotencyConflictError(request.idempotency_key)
                    for check, observed in zip(request.checks, expected):
                        if (
                            self._passes(
                                db,
                                record.agent_id,
                                check,
                                now,
                                observations=observations,
                                exclude=rid,
                            )
                            != observed
                        ):
                            return None
                    if operation == "approve" and verdict != "BLOCK":
                        if record.targets != {
                            t.dimension: t.amount for t in request.targets
                        } or any(
                            not now - c.window_seconds * _SECOND
                            < hold["created"]
                            <= now
                            for c in request.checks
                            if c.window_seconds is not None
                        ):
                            raise ReservationTransitionError(
                                "Original hold cannot represent current checks."
                            )
                if audit:
                    checks = request.checks if request else ()
                    new_targets = (
                        {t.dimension: t.amount for t in request.targets}
                        if operation == "edit" and verdict != "BLOCK"
                        else {}
                    )
                    scopes = self._audit_scopes(checks, (*record.targets, *new_targets))
                    before = self._audit_totals(
                        db, record.agent_id, scopes, now, operation, rid
                    )
                successor = replacement = None
                if operation == "reject" or operation == "edit" or verdict == "BLOCK":
                    self._events(db, rid, "released", now)
                    db.execute(
                        "UPDATE reservations SET status='released' WHERE id=?", (rid,)
                    )
                status = (
                    "superseded"
                    if operation == "edit" or verdict == "ESCALATE"
                    else "approved" if verdict == "ALLOW" else "rejected"
                )
                db.execute(
                    "UPDATE pending_requests SET status=?,approver=?,reason=?,blocking_policy=? WHERE id=?",
                    (
                        status,
                        approver,
                        reason,
                        policy if verdict == "BLOCK" else None,
                        pid,
                    ),
                )
                if operation == "approve" and verdict != "BLOCK":
                    if verdict == "ALLOW":
                        expiry = now + request.execution_ttl_seconds * _SECOND
                        _datetime(expiry)
                        db.execute(
                            "UPDATE reservations SET status='active',expires=? WHERE id=?",
                            (expiry, rid),
                        )
                    else:
                        expiry = min(
                            hold["expires"], now + request.pending_ttl_seconds * _SECOND
                        )
                        db.execute(
                            "UPDATE reservations SET expires=? WHERE id=?",
                            (expiry, rid),
                        )
                if operation == "edit" and verdict != "BLOCK":
                    decision = self._insert_decision(
                        db, request, now, _identity(request), verdict, trigger
                    )
                    replacement = decision.reservation.id
                    if policy is not None:
                        db.execute(
                            "INSERT INTO admission_triggers VALUES (?,?)",
                            (replacement, policy),
                        )
                if verdict == "ESCALATE":
                    successor = self._create_pending(
                        db,
                        rid=replacement or rid,
                        skill_id=record.skill_id,
                        argument_identity=request.argument_identity,
                        proposed_amount=(
                            request.targets[0].amount
                            if len(request.targets) == 1
                            else None
                        ),
                        totals_before=observations,
                        triggered_by=policy,
                        approved_exemptions=() if operation == "edit" else exemptions,
                        binding_id=record.binding_id,
                        selector=record.selector,
                        occurrence_id=occurrence_id,
                        created=now,
                    )
                db.execute(
                    "UPDATE pending_requests SET replacement_rid=?,successor_id=? WHERE id=?",
                    (replacement, successor, pid),
                )
                final = db.execute(
                    _PENDING_SELECT + " WHERE p.id=?", (now, pid)
                ).fetchone()
                done = self._pending_record(db, final)
                if audit:
                    state = (
                        "released"
                        if operation in ("edit", "reject") or verdict == "BLOCK"
                        else "active" if verdict == "ALLOW" else "pending"
                    )
                    changes = (
                        self._audit_changes(rid, record.targets, "pending", state)
                        if state != "pending"
                        else []
                    )
                    if replacement:
                        changes += self._audit_changes(
                            replacement, new_targets, None, decision.reservation.status
                        )
                    done = replace(
                        done,
                        audit_evidence=dict(
                            reached_checks=self._audit_checks(
                                checks, observations, expected
                            ),
                            target_changes=changes,
                            totals_before=before,
                            totals_after=self._audit_totals(
                                db, record.agent_id, scopes, now, operation, rid
                            ),
                        ),
                    )
                return done
        raise ReservationTransitionError(f"Expired pending request: {pid}")

    def get_pending(self, id: str) -> PendingRecord | None:
        with self._transaction(write=False) as db:
            row = db.execute(
                _PENDING_SELECT + " WHERE p.id=?", (self._now(), id)
            ).fetchone()
            return None if row is None else self._pending_record(db, row)

    def list_pending(self, agent_id=None, status="pending") -> list[PendingRecord]:
        if status not in PENDING_STATUSES:
            raise ValueError(f"Unknown pending status: {status!r}")
        with self._transaction(write=False) as db:
            sql = "SELECT * FROM (" + _PENDING_SELECT + ") WHERE effective_status=?"
            args = [self._now(), status]
            if agent_id is not None:
                sql += " AND agent=?"
                args.append(agent_id)
            rows = db.execute(sql + " ORDER BY created, id", args)
            return [self._pending_record(db, row) for row in rows]

    def expire_pending(self, now: datetime | None = None) -> int:
        with self._transaction(write=True) as db:
            at = self._now() if now is None else _micros(now)
            count = db.execute(
                "SELECT COUNT(*) FROM pending_requests WHERE status='pending' AND expires<=?",
                (at,),
            ).fetchone()[0]
            self._expire(db, at, pending_only=True)
            return count

    async def aget_pending(self, id: str) -> PendingRecord | None:
        return await asyncio.to_thread(self.get_pending, id)

    async def alist_pending(
        self, agent_id: str | None = None, status: str = "pending"
    ) -> list[PendingRecord]:
        return await asyncio.to_thread(self.list_pending, agent_id, status)

    async def aexpire_pending(self, now: datetime | None = None) -> int:
        return await asyncio.to_thread(self.expire_pending, now)

    def settle(self, reservation_id: str) -> None:
        self._transition(reservation_id, "settled")

    def release(self, reservation_id: str) -> None:
        self._transition(reservation_id, "released")

    def record(self, agent_id: str, dimension: str, value: float) -> None:
        request = ReservationRequest(
            uuid4().hex, "record", agent_id, b"", (HoldTarget(dimension, value),), ()
        )
        with self._transaction(write=True) as db:
            now = self._now()
            decision = self._admit(db, request, now)
            if not decision.may_dispatch or decision.reservation is None:
                raise RuntimeError("Internal record key was not freshly admitted.")
            rid = decision.reservation.id
            self._events(db, rid, "settled", now)
            db.execute("UPDATE reservations SET status='settled' WHERE id=?", (rid,))

    def _matches_migration(self, source: str, digest: str) -> bool:
        with self._transaction(write=False) as db:
            row = db.execute(
                "SELECT digest FROM migrations WHERE source=?", (source,)
            ).fetchone()
            return row is not None and row[0] == digest

    def _import_snapshot(
        self, source: str, digest: str, balances: dict[str, dict[str, float]]
    ) -> None:
        with self._transaction(write=True) as db:
            prior = db.execute("SELECT source, digest FROM migrations").fetchall()
            if prior:
                if len(prior) == 1 and tuple(prior[0]) == (source, digest):
                    return
                raise ValueError("Database already has a different migration source.")

            # A zero balance does not mean unused: released keys still bind.
            if db.execute("""
                SELECT EXISTS(SELECT 1 FROM reservations)
                    OR EXISTS(SELECT 1 FROM targets)
                    OR EXISTS(SELECT 1 FROM events)
                    OR EXISTS(SELECT 1 FROM rollups)
                    OR EXISTS(SELECT 1 FROM cutoffs)
                """).fetchone()[0]:
                raise ValueError("Migration requires an unused destination database.")

            now = self._now()
            db.execute(
                "INSERT INTO migrations(source,digest,imported_at) VALUES (?,?,?)",
                (source, digest, now),
            )
            db.execute(
                "INSERT INTO migration_provenance VALUES (?, 'verified')", (source,)
            )
            for dimension, agents in balances.items():
                for agent, amount in agents.items():
                    request = ReservationRequest(
                        uuid4().hex,
                        "migration",
                        agent,
                        b"",
                        (HoldTarget(dimension, amount),),
                        (),
                    )
                    decision = self._admit(db, request, now)
                    if not decision.may_dispatch or decision.reservation is None:
                        raise RuntimeError("Migration key was not freshly admitted.")
                    rid = decision.reservation.id
                    self._events(db, rid, "settled", now)
                    db.execute(
                        "UPDATE reservations SET status='settled' WHERE id=?", (rid,)
                    )
                    db.execute(
                        "INSERT INTO imported_reservations VALUES (?,?)", (rid, source)
                    )

    def sweep_expired(self) -> int:
        """Expire due reservations, prune configured dimensions, return expiry count."""
        with self._transaction(write=True) as db:
            now = self._now()
            expired = self._expire(db, now)
            for dimension, seconds in self._retention.items():
                boundary = now - seconds * _SECOND
                last = db.execute(
                    "SELECT MAX(usage_at) FROM events "
                    "WHERE dimension=? AND kind='settled' AND usage_at<=?",
                    (dimension, boundary),
                ).fetchone()[0]
                if last is None:
                    continue
                db.execute(
                    """
                    INSERT INTO rollups(agent, dimension, units)
                    SELECT agent, dimension, exact_units(amount) FROM events
                    WHERE dimension=? AND kind='settled' AND usage_at<=?
                    GROUP BY agent, dimension
                    ON CONFLICT(agent, dimension)
                    DO UPDATE SET units=add_units(rollups.units,excluded.units)
                    """,
                    (dimension, last),
                )
                db.execute(
                    "DELETE FROM events WHERE dimension=? "
                    "AND kind='settled' AND usage_at<=?",
                    (dimension, last),
                )
                db.execute(
                    "INSERT INTO cutoffs(dimension,through_us) VALUES (?,?) "
                    "ON CONFLICT(dimension) DO UPDATE SET "
                    "through_us=MAX(cutoffs.through_us,excluded.through_us)",
                    (dimension, last),
                )
            return expired

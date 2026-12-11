from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import sqlite3
import traceback
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from limenex.core.engine import PolicyEngine
from limenex.core.policy import DeterministicPolicy, PolicyConfig
from limenex.core.sqlite_store import SQLiteStateStore
from limenex.skills.finance import make_charge

_START = datetime(2026, 1, 15, 12, tzinfo=timezone.utc)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_TIMEOUT = 30
_CRASH_EXIT = 73
_SKILL = "finance.charge"
_AGENT = "agent"
_KEY = "original-charge"


class _Policies:
    def get(self, skill_id):
        assert skill_id == _SKILL
        return PolicyConfig(
            [
                DeterministicPolicy(
                    dimension="spend",
                    operator="lte",
                    value=1,
                    param="amount",
                    breach_verdict="BLOCK",
                )
            ]
        )


def _args():
    return {
        "agent_id": _AGENT,
        "provider": "backend",
        "amount": 1,
        "currency": "USD",
    }


def _runtime(path, now, marker, on_dispatch=None):
    store = SQLiteStateStore(path, clock=lambda: now)
    engine = PolicyEngine(_Policies(), store)

    def executor(*, amount, currency):
        with marker.open("a", encoding="ascii") as stream:
            stream.write(f"{amount} {currency}\n")
            stream.flush()
            os.fsync(stream.fileno())
        if on_dispatch is not None:
            on_dispatch()
        return "executed"

    return store, engine, make_charge(engine, {"backend": executor})


def _charge(engine, action):
    with engine.idempotency_key(_KEY):
        return asyncio.run(action(**_args()))


def _probe(engine, key):
    return asyncio.run(
        engine.evaluate_and_reserve(_SKILL, _AGENT, _args(), idempotency_key=key)
    )


def _worker(path, marker, pipe):
    try:

        def wait_after_dispatch():
            pipe.send(("entered", None))
            if not pipe.poll(_TIMEOUT):
                raise TimeoutError("Parent did not request the dispatched worker crash")
            command = pipe.recv()
            assert command == "crash", command
            os._exit(_CRASH_EXIT)

        _, engine, action = _runtime(path, _START, marker, wait_after_dispatch)
        _charge(engine, action)
        raise AssertionError("The charge returned before the simulated crash")
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
        raise
    finally:
        pipe.close()


def _crash_after_dispatch(path, marker):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_worker, args=(path, marker, child))
    try:
        worker.start()
    except BaseException:
        parent.close()
        raise
    finally:
        child.close()

    try:
        assert parent.poll(_TIMEOUT), "Worker did not report executor entry"
        kind, payload = parent.recv()
        assert kind == "entered", payload
        assert marker.read_text(encoding="ascii").splitlines() == ["1 USD"]
        assert worker.is_alive()
        parent.send("crash")
        worker.join(timeout=_TIMEOUT)
        assert not worker.is_alive()
        try:
            message = parent.recv()
        except EOFError:
            pass
        else:
            pytest.fail(f"Worker reported after crash checkpoint: {message!r}")
        assert (
            worker.exitcode == _CRASH_EXIT
        ), f"Expected requested crash exit {_CRASH_EXIT}, got {worker.exitcode}"
    finally:
        parent.close()
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=_TIMEOUT)
        if not worker.is_alive():
            worker.close()


def _assert_unknown_evidence(path, rid):
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(
            "SELECT id,status FROM reservations WHERE idem_key=?", (_KEY,)
        ).fetchall() == [(rid, "unknown")]
        assert db.execute(
            "SELECT rid FROM unknown_outcomes WHERE rid=?", (rid,)
        ).fetchall() == [(rid,)]
        assert db.execute(
            "SELECT kind FROM events WHERE rid=? ORDER BY seq", (rid,)
        ).fetchall() == [("reservation",), ("unknown",)]


@pytest.mark.slow
def test_dispatched_crash_preserves_hold_then_replays_unknown(tmp_path):
    path = tmp_path / "state.db"
    marker = tmp_path / "dispatches.txt"
    _crash_after_dispatch(path, marker)

    with closing(sqlite3.connect(path)) as db:
        rows = db.execute(
            "SELECT id,created,expires,status FROM reservations WHERE idem_key=?",
            (_KEY,),
        ).fetchall()
    assert len(rows) == 1
    rid, created_us, expires_us, status = rows[0]
    assert status == "active"
    assert _EPOCH + timedelta(microseconds=created_us) == _START
    assert expires_us > created_us
    expires = _EPOCH + timedelta(microseconds=expires_us)

    store, engine, action = _runtime(path, expires - timedelta(microseconds=1), marker)
    replay = _charge(engine, action)
    assert replay.replayed and not replay.may_dispatch
    assert (replay.reservation_id, replay.reservation_status) == (rid, "active")
    blocked = _probe(engine, "before-expiry")
    assert blocked.verdict == "BLOCK" and blocked.reservation_id is None
    assert store.get(_AGENT, "spend") == 0

    # First access at expiry records the unknown; reopening must not record it twice.
    for _ in range(2):
        store, engine, action = _runtime(path, expires, marker)
        replay = _charge(engine, action)
        assert replay.replayed and not replay.may_dispatch
        assert (replay.reservation_id, replay.reservation_status) == (rid, "unknown")
        _assert_unknown_evidence(path, rid)
        assert store.get(_AGENT, "spend") == 0
        assert marker.read_text(encoding="ascii").splitlines() == ["1 USD"]

    fresh = _probe(engine, "after-expiry")
    assert fresh.may_dispatch
    assert fresh.reservation_id not in (None, rid)
    store.release(fresh.reservation_id)
    assert store.get(_AGENT, "spend") == 0
    assert marker.read_text(encoding="ascii").splitlines() == ["1 USD"]


def test_corrupt_database_stops_governed_call_before_dispatch(tmp_path):
    path = tmp_path / "state.db"
    marker = tmp_path / "dispatches.txt"
    _, engine, action = _runtime(path, _START, marker)

    # The engine is already configured; this is not a constructor failure.
    path.write_bytes(b"not a sqlite database" * 256)
    with pytest.raises(sqlite3.DatabaseError, match="(?i)(database|malformed)"):
        _charge(engine, action)
    assert not marker.exists()

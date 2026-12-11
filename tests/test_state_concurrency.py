from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import sqlite3
import traceback
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone

import pytest

from limenex.core.engine import PolicyEngine
from limenex.core.policy import DeterministicPolicy, PolicyConfig
from limenex.core.sqlite_store import SQLiteStateStore

_NOW = datetime(2026, 1, 15, 12, tzinfo=timezone.utc)
_TIMEOUT = 30
_CRASH_EXIT = 73
_SKILL = "finance.spend"
_AGENT = "agent"
_KEY = "observed-attempt"


class _Policies:
    def __init__(self, policies):
        self.config = PolicyConfig(policies)

    def get(self, skill_id):
        assert skill_id == _SKILL
        return self.config


def _amount(dimension, limit, **settings):
    return DeterministicPolicy(
        dimension=dimension,
        operator="lte",
        value=limit,
        param="amount",
        breach_verdict="BLOCK",
        **settings,
    )


def _engine(store, policies):
    return PolicyEngine(_Policies(policies), store)


def _admit(engine, key):
    return asyncio.run(
        engine.evaluate_and_reserve(_SKILL, _AGENT, {"amount": 1}, idempotency_key=key)
    )


def _open(path, now=_NOW):
    return SQLiteStateStore(path, clock=lambda: now)


def _race_policies(windowed):
    if windowed:
        return [
            _amount(
                "spend",
                100,
                window="24h",
                velocity_count=2,
                velocity_window="1h",
            )
        ]
    return [_amount("spend", 2)]


def _race_worker(path, key, windowed, barrier, pipe):
    engine = _engine(_open(path), _race_policies(windowed))
    barrier.wait(timeout=_TIMEOUT)
    result = _admit(engine, key)
    pipe.send(("result", (key, result.verdict, result.reservation_id)))


def _child_main(worker, args, pipe):
    try:
        worker(*args, pipe)
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
        raise
    finally:
        pipe.close()


@contextmanager
def _workers():
    ctx = mp.get_context("spawn")
    children = []

    def start(worker, *args):
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_child_main, args=(worker, args, child))
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        children.append((process, parent))
        return process, parent

    try:
        yield ctx, start
    finally:
        for process, _ in children:
            if process.is_alive():
                process.terminate()
        for process, pipe in children:
            try:
                process.join(timeout=_TIMEOUT)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=_TIMEOUT)
                assert not process.is_alive(), f"Worker {process.pid} did not exit"
            finally:
                pipe.close()
                if not process.is_alive():
                    process.close()


def _receive(pipe, expected):
    assert pipe.poll(_TIMEOUT), f"Timed out waiting for {expected!r}"
    try:
        kind, payload = pipe.recv()
    except EOFError:
        pytest.fail(f"Worker exited before sending {expected!r}")
    assert kind != "error", payload
    assert kind == expected, (kind, payload)
    return payload


def _join(process, *, crash_pipe=None):
    process.join(timeout=_TIMEOUT)
    assert not process.is_alive(), f"Worker {process.pid} did not exit"
    if crash_pipe is None:
        assert process.exitcode == 0, process.exitcode
        return

    try:
        message = crash_pipe.recv()
    except EOFError:
        pass
    else:
        pytest.fail(f"Worker reported after crash checkpoint: {message!r}")
    assert (
        process.exitcode == _CRASH_EXIT
    ), f"Expected requested crash exit {_CRASH_EXIT}, got {process.exitcode}"


def _snapshot(path):
    """Read all three tables from one fresh, independent reader snapshot."""
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        return (
            db.execute(
                "SELECT idem_key,id,status FROM reservations ORDER BY idem_key"
            ).fetchall(),
            db.execute(
                "SELECT rid,dimension,amount FROM targets ORDER BY rid,ordinal"
            ).fetchall(),
            db.execute("SELECT rid,dimension,kind FROM events ORDER BY seq").fetchall(),
        )


@pytest.mark.parametrize("windowed", [False, True], ids=["lifetime", "rolling-count"])
@pytest.mark.slow
def test_concurrent_engine_admits_exact_capacity(tmp_path, windowed):
    path = tmp_path / "state.db"
    if windowed:
        # Still inside the amount window, but outside the count window.
        old = _open(path, _NOW - timedelta(hours=2))
        old.record(_AGENT, "spend", 1)
        old.record(_AGENT, "spend", 1)
    store = _open(path)
    initial = store.get(_AGENT, "spend")
    before = _snapshot(path)
    keys = [f"job-{i}" for i in range(4)]

    with _workers() as (ctx, start):
        barrier = ctx.Barrier(len(keys))
        workers = [start(_race_worker, path, k, windowed, barrier) for k in keys]
        results = [_receive(pipe, "result") for _, pipe in workers]
        for process, _ in workers:
            _join(process)

    assert {key for key, _, _ in results} == set(keys)
    assert sorted(verdict for _, verdict, _ in results) == [
        "ALLOW",
        "ALLOW",
        "BLOCK",
        "BLOCK",
    ]
    winners = {key: rid for key, verdict, rid in results if verdict == "ALLOW"}
    assert len(set(winners.values())) == 2 and None not in winners.values()
    assert all(rid is None for _, verdict, rid in results if verdict == "BLOCK")

    reservations, targets, events = _snapshot(path)
    assert set(reservations) - set(before[0]) == {
        (key, rid, "active") for key, rid in winners.items()
    }
    assert set(targets) - set(before[1]) == {
        (rid, "spend", 1.0) for rid in winners.values()
    }
    assert events[len(before[2]) :] == [
        (rid, "spend", "reservation") for rid, _, _ in events[len(before[2]) :]
    ]
    assert sorted(rid for rid, _, _ in events[len(before[2]) :]) == sorted(
        winners.values()
    )
    assert store.get(_AGENT, "spend") == initial
    for rid in winners.values():
        store.settle(rid)
    assert store.get(_AGENT, "spend") == initial + 2


def _pause(pipe, kind, payload):
    pipe.send((kind, payload))
    assert pipe.poll(_TIMEOUT), f"Parent did not respond to {kind!r}"
    command = pipe.recv()
    if command == "crash":
        os._exit(_CRASH_EXIT)
    assert command == "resume", command


class _TargetProbe:
    """Preserve SQLite's executemany; inspect after it consumes the first row."""

    def __init__(self, db, pipe):
        self.db = db
        self.pipe = pipe

    def __getattr__(self, name):
        return getattr(self.db, name)

    def executemany(self, sql, parameters):
        if not sql.lstrip().upper().startswith("INSERT INTO TARGETS"):
            return self.db.executemany(sql, parameters)

        def rows():
            for index, row in enumerate(parameters):
                if index == 1:
                    rid = row[0]
                    assert self.db.in_transaction
                    reservations = self.db.execute(
                        "SELECT id,status FROM reservations WHERE idem_key=?", (_KEY,)
                    ).fetchall()
                    assert [tuple(r) for r in reservations] == [(rid, "active")]
                    targets = self.db.execute(
                        "SELECT ordinal,dimension,amount FROM targets WHERE rid=?",
                        (rid,),
                    ).fetchall()
                    assert [tuple(t) for t in targets] == [(0, "spend", 1.0)]
                    _pause(self.pipe, "partial-write", rid)
                yield row

        return self.db.executemany(sql, rows())


class _ObservedStore(SQLiteStateStore):
    def __init__(self, path, mode, pipe):
        self.mode = mode
        self.pipe = pipe
        self.writer = None
        self.passed_amount = False
        super().__init__(path, clock=lambda: _NOW)

    @contextmanager
    def _transaction(self, *, write):
        with super()._transaction(write=write) as db:
            if not write:
                yield db
                return
            self.writer = db
            try:
                yield _TargetProbe(db, self.pipe) if self.mode == "targets" else db
            finally:
                self.writer = None

    def _passes(self, db, agent, check, now):
        observing = self.mode == "checks" and db is self.writer
        if observing and check.metric == "call_count":
            assert db.in_transaction and self.passed_amount
            _pause(self.pipe, "between-checks", None)
        passed = super()._passes(db, agent, check, now)
        if observing and check.metric == "amount":
            self.passed_amount = passed
        return passed


def _observed_policies(mode):
    if mode == "checks":
        return [
            _amount("spend", 5, window="24h", velocity_count=1, velocity_window="1h")
        ]
    return [_amount("spend", 1), _amount("other", 1)]


def _observed_worker(path, mode, pipe):
    engine = _engine(_ObservedStore(path, mode, pipe), _observed_policies(mode))
    result = _admit(engine, _KEY)
    pipe.send(("result", (result.verdict, result.reservation_id)))


@pytest.mark.parametrize("crash", [False, True], ids=["block", "crash"])
@pytest.mark.slow
def test_count_refusal_never_publishes_partial_decision(tmp_path, crash):
    path = tmp_path / "state.db"
    store = _open(path)
    store.record(_AGENT, "spend", 1)
    before = _snapshot(path)

    with _workers() as (_, start):
        process, pipe = start(_observed_worker, path, "checks")
        _receive(pipe, "between-checks")
        assert _snapshot(path) == before
        if crash:
            pipe.send("crash")
        else:
            pipe.send("resume")
            assert _receive(pipe, "result") == ("BLOCK", None)
        _join(process, crash_pipe=pipe if crash else None)

    assert _snapshot(path) == before
    reopened = _open(path)
    assert reopened.get(_AGENT, "spend") == 1
    # The seed still fills the count window; all four remaining amount
    # units are available under an amount-only cap.
    probe = _engine(reopened, [_amount("spend", 5)])
    result = asyncio.run(
        probe.evaluate_and_reserve(
            _SKILL, _AGENT, {"amount": 4}, idempotency_key="capacity-probe"
        )
    )
    assert result.may_dispatch
    reopened.release(result.reservation_id)


@pytest.mark.parametrize("crash", [False, True], ids=["commit", "crash"])
@pytest.mark.slow
def test_partial_target_write_is_invisible_to_another_process(tmp_path, crash):
    path = tmp_path / "state.db"
    _open(path)
    empty = ([], [], [])
    assert _snapshot(path) == empty

    with _workers() as (_, start):
        process, pipe = start(_observed_worker, path, "targets")
        rid = _receive(pipe, "partial-write")
        assert rid
        assert _snapshot(path) == empty
        if crash:
            pipe.send("crash")
        else:
            pipe.send("resume")
            assert _receive(pipe, "result") == ("ALLOW", rid)
        _join(process, crash_pipe=pipe if crash else None)

    if crash:
        reopened = _open(path)
        assert _snapshot(path) == empty
        engine = _engine(reopened, _observed_policies("targets"))
        fresh = _admit(engine, "fresh")
        assert fresh.may_dispatch
        reopened.release(fresh.reservation_id)
    else:
        reservations, targets, events = _snapshot(path)
        assert reservations == [(_KEY, rid, "active")]
        assert targets == [(rid, "spend", 1.0), (rid, "other", 1.0)]
        assert sorted(events) == [
            (rid, "other", "reservation"),
            (rid, "spend", "reservation"),
        ]


def _fail_after_checkpoint(pipe):
    pipe.send(("checkpoint", None))
    assert pipe.poll(_TIMEOUT)
    assert pipe.recv() == "crash"
    raise RuntimeError("deliberate post-checkpoint failure")


@pytest.mark.slow
def test_worker_exception_is_not_a_requested_crash():
    with _workers() as (_, start):
        process, pipe = start(_fail_after_checkpoint)
        _receive(pipe, "checkpoint")
        pipe.send("crash")
        with pytest.raises(
            pytest.fail.Exception, match="deliberate post-checkpoint failure"
        ):
            _join(process, crash_pipe=pipe)
        assert process.exitcode not in (None, 0, _CRASH_EXIT)

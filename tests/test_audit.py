import json
import multiprocessing
from collections import Counter
from pathlib import Path

import pytest

from limenex.core.audit import LocalAuditLogger, verify
from limenex.core.engine import EvaluationResult, PolicyEngine
from limenex.core.policy import DeterministicPolicy, PolicyConfig
from limenex.core.sqlite_store import SQLiteStateStore


def emit(path, key):
    logger = LocalAuditLogger(path)
    logger.log(
        EvaluationResult("ALLOW", "work", "a", None, idempotency_key=key), {"amount": 5}
    )


def test_chain_and_interior_damage(tmp_path):
    path = tmp_path / "audit.log"
    path.touch()
    assert verify(path).ok
    for key in "abc":
        emit(path, key)
    original = path.read_bytes().splitlines(keepends=True)
    assert len(original) == 3 and verify(path).ok
    path.write_bytes(
        original[0] + original[1].replace(b'"ALLOW"', b'"BLOCK"') + original[2]
    )
    assert verify(path).line == 2
    path.write_bytes(original[0] + original[2])
    assert verify(path).line == 2
    path.write_bytes(original[0] + original[1])
    assert verify(path).ok


@pytest.mark.parametrize("nested", [False, True])
def test_duplicate_keys_are_not_verified(tmp_path, nested):
    path = tmp_path / "audit.log"
    emit(path, "a")
    raw = path.read_bytes()
    token, prefix = (
        (b'"amount":', b'"amount":999,')
        if nested
        else (b'"verdict":', b'"verdict":"BLOCK",')
    )
    altered = raw.replace(token, prefix + token, 1)
    assert altered != raw and json.loads(altered) == json.loads(raw)
    path.write_bytes(altered)
    result = verify(path)
    assert not result.ok and result.line == 1 and "duplicate" in result.reason


def worker(path, start, worker_id):
    if not start.wait(30):
        raise RuntimeError("writer start timed out")
    for i in range(12):
        emit(Path(path), f"{worker_id}:{i}")


@pytest.mark.slow
def test_process_writers_deliver_every_entry_once(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    path = tmp_path / "audit.log"
    workers = [ctx.Process(target=worker, args=(str(path), start, n)) for n in range(4)]
    try:
        for p in workers:
            p.start()
        start.set()
        for p in workers:
            p.join(45)
            assert p.exitcode == 0
    finally:
        for p in workers:
            if p.is_alive():
                p.terminate()
                p.join()
    keys = [
        json.loads(line)["idempotency_key"] for line in path.read_bytes().splitlines()
    ]
    assert len(keys) == 48
    assert Counter(keys) == Counter(f"{n}:{i}" for n in range(4) for i in range(12))
    assert verify(path).ok


def governed(tmp_path, logger, callback):
    store = SQLiteStateStore(tmp_path / "state.db")
    policy = DeterministicPolicy("usage", "lte", 10, "amount", "BLOCK")
    engine = PolicyEngine({"work": PolicyConfig([policy])}, store, audit_logger=logger)

    @engine.governed("work")
    def work(agent_id, amount):
        return callback(amount)

    return work, store


@pytest.mark.parametrize(
    "damage,diagnostic",
    [
        ("digest", "digest"),
        ("legacy", "archive"),
        ("partial", "unterminated"),
        ("malformed", "refusing"),
    ],
)
def test_bad_tail_is_preserved_and_action_completes(
    tmp_path, capsys, damage, diagnostic
):
    path = tmp_path / "audit.log"
    emit(path, "seed")
    raw = path.read_bytes()
    damaged = {
        "digest": raw.replace(b'"ALLOW"', b'"BLOCK"'),
        "legacy": b'{"verdict":"ALLOW"}\n',
        "partial": raw[:-1],
        "malformed": b"not-json\n",
    }[damage]
    path.write_bytes(damaged)
    work, store = governed(tmp_path, LocalAuditLogger(path), lambda amount: amount * 2)
    assert work("a", 5) == 10 and store.get("a", "usage") == 5
    assert path.read_bytes() == damaged and verify(path).line == 1
    assert diagnostic in capsys.readouterr().err


def test_failed_settlement_append_does_not_change_return(tmp_path, monkeypatch, capsys):
    path = tmp_path / "audit.log"
    logger = LocalAuditLogger(path)

    def execute(_):
        def fail(entry):
            raise OSError("audit sink unavailable")

        monkeypatch.setattr(logger, "_append", fail)
        return "receipt"

    work, store = governed(tmp_path, logger, execute)
    assert work("a", 5) == "receipt" and store.get("a", "usage") == 5
    assert [json.loads(line)["event"] for line in path.read_bytes().splitlines()] == [
        "decision"
    ]
    assert verify(path).ok and "audit sink unavailable" in capsys.readouterr().err

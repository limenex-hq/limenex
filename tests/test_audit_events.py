import json
from hashlib import sha256

import pytest

from limenex.core.audit import LocalAuditLogger
from limenex.core.engine import PolicyEngine
from limenex.core.policy import DeterministicPolicy, PolicyConfig
from limenex.core.policy_store import LocalFilePolicyStore
from limenex.core.sqlite_store import SQLiteStateStore, _UnavailableHistory


def runtime(tmp_path, rules, invoke):
    path = tmp_path / "events.jsonl"
    store = SQLiteStateStore(tmp_path / "state.db")
    engine = PolicyEngine(
        {"work": PolicyConfig(rules)}, store, audit_logger=LocalAuditLogger(path)
    )

    @engine.governed("work", raise_on=set())
    def work(agent_id, amount):
        return invoke(amount)

    def entries():
        return [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]

    return engine, store, work, entries


def cap(limit=10, verdict="BLOCK"):
    return DeterministicPolicy("spend", "lte", limit, "amount", verdict)


def test_early_escalation_then_rejection(tmp_path):
    early = DeterministicPolicy(
        "manual", "lte", 0, "amount", "ESCALATE", stateful=False
    )
    engine, store, work, entries = runtime(
        tmp_path, [early, cap()], lambda _: pytest.fail("dispatched")
    )
    first = work("alice", 5)
    engine.reject(first.pending_id, approver="den", reason="cancel")
    admission, rejected = entries()
    for event, old, new in (
        (admission, None, "pending"),
        (rejected, "pending", "released"),
    ):
        assert event["reached_checks"] == []
        assert event["target_changes"] == [
            dict(
                reservation_id=first.reservation_id,
                dimension="spend",
                amount=5,
                old_state=old,
                new_state=new,
            )
        ]
        assert event["pending_id"] == first.pending_id
    assert rejected["event"] == "resolution" and rejected["verdict"] == "ESCALATE"
    assert rejected["totals_after"][0]["value"]["upper"] == 0
    assert store.get("alice", "spend") == 0


def test_approval_and_replay_correlation(tmp_path):
    calls = []
    engine, store, work, entries = runtime(tmp_path, [cap(0, "ESCALATE")], calls.append)
    with engine.idempotency_key("job-A"):
        first = work("alice", 5)
    engine.approve(first.pending_id, approver="den")
    with engine.idempotency_key("job-A"):
        work("alice", 5)
    decision, approved, settled, replay = entries()
    assert [row["event"] for row in (decision, approved, settled, replay)] == [
        "decision",
        "resolution",
        "settlement",
        "replay",
    ]
    for row in (decision, approved, settled):
        assert row["idempotency_key"] == "job-A"
        assert row["pending_id"] == first.pending_id
        assert row["reservation_id"] == first.reservation_id
        assert row["successor_pending_id"] is None
    assert approved["totals_before"][0]["value"]["upper"] == 5
    assert approved["reached_checks"][0]["upper"] == 0
    assert settled["totals_after"][0]["value"]["settled"] == 5
    assert replay["policy_version"] is None and replay["totals_before"] is None
    assert replay["verdict"] == "ESCALATE" and replay["reservation_status"] == "settled"
    assert calls == [5] and store.get("alice", "spend") == 5


def test_block_keeps_attempt_key(tmp_path):
    engine, _, work, entries = runtime(
        tmp_path, [cap(0)], lambda _: pytest.fail("dispatched")
    )
    with engine.idempotency_key("denied"):
        blocked = work("alice", 5)
    assert blocked.idempotency_key is None
    (row,) = entries()
    assert row["idempotency_key"] == "denied" and row["reservation_id"] is None
    assert row["policy_id"] and row["policy_version"] is None
    assert row["target_changes"] == [] and row["totals_before"] == row["totals_after"]


def test_optional_snapshot_failure_after_dispatch(tmp_path, monkeypatch, capsys):
    calls = []

    def execute(amount):
        calls.append(amount)

        def unavailable(*args):
            raise _UnavailableHistory("history missing")

        monkeypatch.setattr(store, "_audit_scope", unavailable)
        return "receipt"

    engine, store, work, entries = runtime(tmp_path, [cap()], execute)
    with engine.idempotency_key("once"):
        assert work("alice", 5) == "receipt"
    assert calls == [5] and store.get("alice", "spend") == 5
    decision, settled = entries()
    assert settled["event"] == "settlement"
    assert settled["totals_before"][0]["value"] is None
    assert settled["totals_after"][0]["value"] is None
    assert decision["reservation_id"] in capsys.readouterr().err


def test_timeout_has_no_settlement_entry(tmp_path):
    def timeout(_):
        raise TimeoutError("provider outcome unknown")

    _, store, work, entries = runtime(tmp_path, [cap()], timeout)
    with pytest.raises(TimeoutError):
        work("alice", 5)
    assert [r["event"] for r in entries()] == ["decision"]
    assert store.get("alice", "spend") == 0


def test_policy_version_hashes_loaded_bytes(tmp_path):
    parent, child = tmp_path / "base.yaml", tmp_path / "policies.yaml"
    parent.write_bytes(b"{}\r\n")
    child.write_bytes(b"_extends: base.yaml\r\n")

    def digest(p):
        return sha256(p.read_bytes()).hexdigest()

    loaded = LocalFilePolicyStore(child)
    original = digest(child), digest(parent)
    assert loaded.audit_versions == original
    parent.write_bytes(b"{}\n")
    assert loaded.audit_versions == original
    assert LocalFilePolicyStore(child).audit_versions == (original[0], digest(parent))
    child.write_bytes(b"_extends: base.yaml\n")
    assert LocalFilePolicyStore(child).audit_versions == (digest(child), digest(parent))


@pytest.mark.parametrize("audited", [False, True])
def test_audit_never_bypasses_public_settlement(tmp_path, audited):
    attempts = []

    class RefusingStore(SQLiteStateStore):
        def settle(self, reservation_id):
            attempts.append(reservation_id)
            raise ValueError("settlement refused")

    path = tmp_path / "audit.log"
    store = RefusingStore(tmp_path / "state.db")
    engine = PolicyEngine(
        {"work": PolicyConfig([cap()])},
        store,
        audit_logger=LocalAuditLogger(path) if audited else None,
    )
    calls = []

    @engine.governed("work")
    def work(agent_id, amount):
        calls.append(amount)

    with pytest.raises(RuntimeError, match="Could not settle") as caught:
        work("alice", 5)
    assert str(caught.value.__cause__) == "settlement refused"
    assert calls == [5] and len(attempts) == 1 and store.get("alice", "spend") == 0
    if audited:
        (row,) = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert row["event"] == "decision" and row["reservation_id"] == attempts[0]
    else:
        assert not path.exists()


@pytest.mark.parametrize("approved", [False, True])
def test_settlement_uses_authorized_nested_arguments(tmp_path, approved):
    path = tmp_path / "audit.log"
    store = SQLiteStateStore(tmp_path / "state.db")
    rules = [cap(0, "ESCALATE")] if approved else [cap()]
    engine = PolicyEngine(
        {"work": PolicyConfig(rules)}, store, audit_logger=LocalAuditLogger(path)
    )
    calls = []

    @engine.governed("work", raise_on=set())
    def work(agent_id, amount, payload):
        payload["items"].append("executor")
        calls.append(list(payload["items"]))
        return "receipt"

    result = work("alice", 5, {"items": ["original"]})
    if approved:
        assert engine.approve(result.pending_id).reservation_status == "settled"
    else:
        assert result == "receipt"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert [r["event"] for r in rows] == (
        ["decision", "resolution", "settlement"]
        if approved
        else ["decision", "settlement"]
    )
    assert calls == [["original", "executor"]] and store.get("alice", "spend") == 5
    assert all(
        r["kwargs"]
        == {"agent_id": "alice", "amount": 5, "payload": {"items": ["original"]}}
        for r in rows
    )
    assert len({r["reservation_id"] for r in rows}) == 1


def test_approval_block_audits_release(tmp_path):
    engine, store, work, entries = runtime(
        tmp_path, [cap(0, "ESCALATE"), cap(4)], lambda _: pytest.fail("dispatched")
    )
    first = work("alice", 5)
    assert engine.approve(first.pending_id).verdict == "BLOCK"
    decision, blocked = entries()
    assert [decision["event"], blocked["event"]] == ["decision", "resolution"]
    assert blocked["verdict"] == "BLOCK" and blocked["pending_id"] == first.pending_id
    assert blocked["reservation_id"] == first.reservation_id
    assert blocked["target_changes"] == [
        dict(
            reservation_id=first.reservation_id,
            dimension="spend",
            amount=5,
            old_state="pending",
            new_state="released",
        )
    ]
    assert blocked["totals_before"][0]["value"]["upper"] == 5
    assert (
        blocked["totals_after"][0]["value"]["upper"] == store.get("alice", "spend") == 0
    )


def test_edit_audits_original_and_replacement(tmp_path):
    calls = []
    engine, store, work, entries = runtime(tmp_path, [cap(3, "ESCALATE")], calls.append)
    first = work("alice", 5)
    edited = engine.edit(first.pending_id, {"agent_id": "alice", "amount": 2})
    decision, resolved, settled = entries()
    original, replacement = first.reservation_id, edited.reservation_id
    assert replacement and original != replacement
    assert decision["reservation_id"] == resolved["reservation_id"] == original
    assert (
        resolved["replacement_reservation_id"]
        == settled["reservation_id"]
        == replacement
    )
    assert resolved["event"] == "resolution" and settled["event"] == "settlement"
    assert resolved["target_changes"] == [
        dict(
            reservation_id=original,
            dimension="spend",
            amount=5,
            old_state="pending",
            new_state="released",
        ),
        dict(
            reservation_id=replacement,
            dimension="spend",
            amount=2,
            old_state=None,
            new_state="active",
        ),
    ]
    assert settled["target_changes"][0]["reservation_id"] == replacement
    assert calls == [2] and store.get("alice", "spend") == 2


def test_unavailable_argument_snapshot_does_not_cancel_dispatch(
    tmp_path, monkeypatch, capsys
):
    import limenex.core.engine as engine_module

    path = tmp_path / "audit.log"
    original_copy = engine_module.deepcopy

    class FaultInjectingLogger(LocalAuditLogger):
        def log(self, result, kwargs):
            super().log(result, kwargs)

            def fail_next_copy(value):
                monkeypatch.setattr(engine_module, "deepcopy", original_copy)
                raise ValueError("argument snapshot unavailable")

            monkeypatch.setattr(engine_module, "deepcopy", fail_next_copy)

    store = SQLiteStateStore(tmp_path / "state.db")
    engine = PolicyEngine(
        {"work": PolicyConfig([cap()])}, store, audit_logger=FaultInjectingLogger(path)
    )
    calls = []

    @engine.governed("work")
    def work(agent_id, amount):
        calls.append(amount)
        return "receipt"

    assert work("alice", 5) == "receipt" and calls == [5]
    assert store.get("alice", "spend") == 5
    decision, settled = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert decision["kwargs"] == {"agent_id": "alice", "amount": 5}
    assert settled["event"] == "settlement" and settled["kwargs"] is None
    assert "argument snapshot unavailable" in capsys.readouterr().err

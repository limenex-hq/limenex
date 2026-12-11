import json

import pytest

from limenex.core.engine import PolicyEngine
from limenex.core.policy import DeterministicPolicy, PolicyConfig
from limenex.core.stores import LocalFileStateStore


def make_work(tmp_path, logger, calls):
    store = LocalFileStateStore(tmp_path / "state.json")
    policy = DeterministicPolicy("spend", "lte", 10, "amount", "BLOCK")
    engine = PolicyEngine({"work": PolicyConfig([policy])}, store, audit_logger=logger)

    @engine.governed("work", raise_on=())
    def work(agent_id, amount, payload):
        calls.append((amount, tuple(payload["items"])))
        return "receipt"

    return work, store


@pytest.mark.parametrize("amount", [5, 11], ids=["allowed", "blocked"])
def test_legacy_audit_mutation_is_isolated(tmp_path, amount):
    observed = []
    calls = []

    class MutatingLogger:
        def log(self, result, kwargs):
            observed.append((result.verdict, kwargs["amount"]))
            kwargs["amount"] = 999
            kwargs["payload"]["items"].append("logger")

    work, store = make_work(tmp_path, MutatingLogger(), calls)
    payload = {"items": ["approved"]}
    result = work("alice", amount, payload)

    balance = store.get("alice", "spend")
    if amount == 5:
        assert observed == [("ALLOW", 5)]
        assert result == "receipt"
        assert (calls, balance) == ([(5, ("approved",))], 5)
    else:
        assert observed == [("BLOCK", 11)]
        assert result.verdict == "BLOCK"
        assert (calls, balance) == ([], 0)
    assert payload == {"items": ["approved"]}


def test_legacy_audit_copy_failure_does_not_cancel_dispatch(tmp_path, capsys):
    logged = []
    calls = []

    class Uncopyable:
        def __deepcopy__(self, memo):
            raise ValueError("legacy audit snapshot unavailable")

    class Logger:
        def log(self, result, kwargs):
            logged.append(kwargs)

    work, store = make_work(tmp_path, Logger(), calls)
    payload = {"items": ["approved"], "opaque": Uncopyable()}

    assert work("alice", 5, payload) == "receipt"
    assert calls == [(5, ("approved",))]
    assert store.get("alice", "spend") == 5
    assert json.loads((tmp_path / "state.json").read_text(encoding="utf-8")) == {
        "spend": {"alice": 5}
    }
    assert logged == []
    assert "legacy audit snapshot unavailable" in capsys.readouterr().err


def test_legacy_audit_skips_self_copying_value(tmp_path, capsys):
    logged, hooks, dispatched = [], [], []

    class Detail:
        def __init__(self):
            self.label = "approved"

        def __deepcopy__(self, memo):
            hooks.append("copy")
            return self

    class Redactor:
        def log(self, result, kwargs):
            logged.append(result.verdict)
            kwargs["payload"]["rows"][0].label = "redacted"

    store = LocalFileStateStore(tmp_path / "state.json")
    policy = DeterministicPolicy("spend", "lte", 10, "amount", "BLOCK")
    engine = PolicyEngine(
        {"work": PolicyConfig([policy])}, store, audit_logger=Redactor()
    )

    @engine.governed("work")
    def work(agent_id, amount, payload):
        dispatched.append((amount, payload["rows"][0].label))
        return "receipt"

    detail = Detail()
    assert work("alice", 5, {"rows": [detail]}) == "receipt"
    assert dispatched == [(5, "approved")]
    assert detail.label == "approved"
    assert store.get("alice", "spend") == 5
    assert logged == []
    assert hooks == []
    assert "legacy audit snapshot unavailable" in capsys.readouterr().err

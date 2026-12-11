import pytest

from limenex.core.policy import HoldTarget, ReservationCheck, ReservationRequest
from limenex.core.sqlite_store import SQLiteStateStore, _UnavailableHistory


def request(checks=()):
    return ReservationRequest(
        "job-1", "work", "a", b'["dict",[]]', (HoldTarget("spend", 5),), checks
    )


def upper(evidence, side):
    return evidence[side][0]["value"]["upper"]


def test_unreached_target_is_held_then_released(tmp_path):
    store = SQLiteStateStore(tmp_path / "state.db")
    admitted, _ = store.reserve_ordered(
        request(), (), "ESCALATE", 0, "review", audit=True
    )
    hold = admitted.reservation.id
    done = store._resolve_pending(admitted.pending_id, "reject", audit=True)
    for ev, old, new, before, after in (
        (admitted.audit_evidence, None, "pending", 0, 5),
        (done.audit_evidence, "pending", "released", 5, 0),
    ):
        assert ev["reached_checks"] == []
        assert ev["target_changes"] == [
            dict(
                reservation_id=hold,
                dimension="spend",
                amount=5,
                old_state=old,
                new_state=new,
            )
        ]
        assert upper(ev, "totals_before") == before
        assert upper(ev, "totals_after") == after


def test_failed_optional_window_read_does_not_prevent_settlement(
    tmp_path, monkeypatch, capsys
):
    store = SQLiteStateStore(tmp_path / "state.db")
    check = ReservationCheck("spend", "lte", 10, 5, "BLOCK", 3600)
    decision, _ = store.reserve_ordered(
        request((check,)), (True,), "ALLOW", None, None, audit=True
    )
    assert decision.audit_evidence["reached_checks"][0]["passed"] is True

    def unavailable(*args):
        raise _UnavailableHistory("window unavailable")

    monkeypatch.setattr(store, "_audit_scope", unavailable)
    ev = store._settle_with_evidence(decision.reservation.id, (check,))
    assert ev["totals_before"][0]["value"] is None
    assert ev["totals_after"][0]["value"] is None
    assert ev["target_changes"][0]["new_state"] == "settled"
    assert store._settle_with_evidence(decision.reservation.id) is None
    assert store.get("a", "spend") == 5
    assert decision.reservation.id in capsys.readouterr().err


def test_approval_excludes_own_hold_only_from_recheck(tmp_path):
    store = SQLiteStateStore(tmp_path / "state.db")
    check = ReservationCheck("spend", "lte", 10, 5, "BLOCK")
    req = request((check,))
    first, _ = store.reserve_ordered(
        req, (True,), "ESCALATE", 1, "review", binding_id="work-v1", audit=True
    )
    done = store._resolve_pending(
        first.pending_id,
        "approve",
        request=req,
        expected=(True,),
        verdict="ALLOW",
        audit=True,
    )
    ev = done.audit_evidence
    assert ev["reached_checks"][0]["upper"] == 0
    assert upper(ev, "totals_before") == upper(ev, "totals_after") == 5
    assert ev["target_changes"][0]["new_state"] == "active"
    settled = store._settle_with_evidence(first.reservation.id, req.checks)
    assert settled["totals_before"][0]["value"] == dict(lower=0, upper=5, settled=0)
    assert settled["totals_after"][0]["value"] == dict(lower=5, upper=5, settled=5)


def test_required_history_failure_is_not_an_audit_warning(tmp_path, monkeypatch):
    store = SQLiteStateStore(tmp_path / "state.db")
    check = ReservationCheck("spend", "lte", 10, 5, "BLOCK", 3600)

    def unavailable(*args):
        raise _UnavailableHistory("required history missing")

    monkeypatch.setattr(store, "_lower", unavailable)
    with pytest.raises(_UnavailableHistory, match="required history"):
        store.reserve_ordered(
            request((check,)), (True,), "ALLOW", None, None, audit=True
        )
    assert store.lookup_call("job-1", "work", "a", request().argument_identity) is None

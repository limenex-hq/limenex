from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from limenex.__main__ import main


def _write_policies(tmp_path: Path, body: str) -> Path:
    policies = tmp_path / ".limenex" / "policies.yaml"
    policies.parent.mkdir(parents=True, exist_ok=True)
    policies.write_text(body)
    return policies


def test_validate_valid_file(tmp_path, capsys):
    policies = _write_policies(
        tmp_path,
        """
finance.spend:
  policies:
    - type: deterministic
      dimension: spend_usd
      operator: lt
      value: 50.0
      param: amount_usd
      breach_verdict: ESCALATE
    - type: semantic
      rule: "Is this payment to a known vendor?"
      verdict_ceiling: ESCALATE
filesystem.write:
  policies:
    - type: deterministic
      dimension: allowed_paths
      operator: in
      values: ["/tmp", "/var/tmp"]
      param: path
      breach_verdict: BLOCK
""",
    )
    assert main(["validate", str(policies)]) == 0
    out = capsys.readouterr().out
    assert "Valid:" in out
    assert "2 skills" in out
    assert "3 policies" in out
    assert "2 deterministic" in out
    assert "1 semantic" in out


def test_validate_missing_file(tmp_path, capsys):
    missing = tmp_path / "does" / "not" / "exist.yaml"
    assert main(["validate", str(missing)]) == 1
    err = capsys.readouterr().err
    assert "Invalid:" in err
    assert "not found" in err
    # The actionable hint should be present so developers know how to fix it.
    assert "python -m limenex validate" in err


def test_validate_invalid_yaml(tmp_path, capsys):
    policies = _write_policies(
        tmp_path,
        """
finance.spend:
  policies:
    - type: semantic
      rule: "Is this a known vendor?"
      verdict_ceiling: ALLOW
""",
    )
    assert main(["validate", str(policies)]) == 1
    err = capsys.readouterr().err
    assert "Invalid:" in err
    assert "verdict_ceiling" in err
    assert "finance.spend" in err


def test_validate_singular_pluralisation(tmp_path, capsys):
    policies = _write_policies(
        tmp_path,
        """
finance.spend:
  policies:
    - type: deterministic
      dimension: spend_usd
      operator: lt
      value: 50.0
      param: amount_usd
      breach_verdict: ESCALATE
""",
    )
    assert main(["validate", str(policies)]) == 0
    out = capsys.readouterr().out
    assert "1 skill," in out
    assert "1 policy" in out
    assert "1 deterministic" in out


def test_validate_uses_default_path(tmp_path, monkeypatch, capsys):
    _write_policies(
        tmp_path,
        """
finance.spend:
  policies:
    - type: semantic
      rule: "Known vendor?"
      verdict_ceiling: ESCALATE
""",
    )
    monkeypatch.chdir(tmp_path)
    assert main(["validate"]) == 0
    out = capsys.readouterr().out
    assert "Valid:" in out


def test_cli_entry_point_requires_subcommand(capsys):
    with pytest.raises(SystemExit):
        main([])


def test_validate_malformed_yaml(tmp_path, capsys):
    """Malformed YAML (syntax errors, not just invalid config) should exit 1 with a clean message."""
    policies = _write_policies(tmp_path, "not: valid: yaml: [unclosed")
    assert main(["validate", str(policies)]) == 1
    err = capsys.readouterr().err
    assert "Invalid:" in err


@pytest.mark.parametrize("valid_policy", [True, False], ids=["valid", "invalid"])
def test_validate_ascii_streams(tmp_path, valid_policy):
    body = (
        "finance.spend:\n"
        "  policies:\n"
        "    - type: semantic\n"
        "      rule: Known vendor?\n"
        "      verdict_ceiling: ESCALATE\n"
        if valid_policy
        else "not: valid: yaml: [unclosed"
    )
    policies = _write_policies(tmp_path, body)
    result = subprocess.run(
        [sys.executable, "-m", "limenex", "validate", str(policies)],
        env={**os.environ, "PYTHONIOENCODING": "ascii:strict"},
        capture_output=True,
        text=True,
        encoding="ascii",
    )

    if valid_policy:
        assert result.returncode == 0, result.stderr
        assert (
            result.stdout.strip()
            == "Valid: 1 skill, 1 policy (0 deterministic, 1 semantic)"
        )
        assert result.stderr == ""
    else:
        assert result.returncode == 1
        assert result.stdout == ""
        assert result.stderr.startswith("Invalid: ")
        assert result.stderr.removeprefix("Invalid: ").strip()
        assert "Traceback" not in result.stderr


@pytest.fixture
def audit_log(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".limenex" / "audit.log"
    path.parent.mkdir()
    with path.open("w", encoding="utf-8") as log:
        for number in range(1, 24):
            verdict = "ALLOW"
            if number in (2, 9, 18, 22):
                verdict = "BLOCK"
            elif number == 21:
                verdict = "ESCALATE"
            entry = {
                "timestamp": f"2026-01-{number:02d}T00:00:00Z",
                "agent_id": "bot" if number in (2, 9, 18, 20, 23) else "bot-extra",
                "skill_id": f"skill-{number}",
                "verdict": verdict,
                "kwargs": {"items": [{"id": number, "active": True}]},
                "triggered_by": None if verdict == "ALLOW" else {"values": [1, 2]},
                "reached_checks": ["ignored evidence"],
                "prev_hash": "ignored predecessor",
                "hash": "ignored hash",
            }
            print(json.dumps(entry), file=log)
    return path


def test_audit_default_tail(audit_log, capsys):
    assert main(["audit"]) == 0
    output = capsys.readouterr()
    assert output.err == ""
    assert "\033" not in output.out
    assert "ignored" not in output.out
    header, *rows = output.out.splitlines()
    columns = [
        "timestamp",
        "agent_id",
        "skill_id",
        "event",
        "verdict",
        "kwargs",
        "triggered_by",
    ]
    assert header.split() == columns
    assert [row.split()[2] for row in rows] == [f"skill-{i}" for i in range(4, 24)]
    for row in rows:
        cells = row.split()
        assert len(cells) == len(columns)
        assert cells[columns.index("event")] == "-"
        for name, value in zip(columns, cells):
            assert row.startswith(value, header.index(name))
    assert rows[-2].endswith('{"items":[{"id":22,"active":true}]}  {"values":[1,2]}')
    assert rows[-1].endswith('{"items":[{"id":23,"active":true}]}  -')


def test_audit_distinguishes_events_for_one_call(audit_log, capsys):
    entry = json.loads(audit_log.read_text(encoding="utf-8").splitlines()[0])
    with audit_log.open("w", encoding="utf-8") as log:
        for event in ("decision", "settlement"):
            print(json.dumps({**entry, "event": event}), file=log)

    assert main(["audit"]) == 0
    header, *rows = capsys.readouterr().out.splitlines()
    index = header.split().index("event")
    assert [row.split()[index] for row in rows] == ["decision", "settlement"]


def test_audit_settlement_with_null_kwargs(audit_log, capsys):
    entry = json.loads(audit_log.read_text(encoding="utf-8").splitlines()[0])
    entry.update(event="settlement", kwargs=None)
    audit_log.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    assert main(["audit"]) == 0
    header, row = capsys.readouterr().out.splitlines()
    assert row.split()[header.split().index("kwargs")] == "-"


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--agent", "bot", "--verdict", "BLOCK", "--tail", "2"], [9, 18]),
        (["--agent", "bot"], [2, 9, 18, 20, 23]),
        (["--verdict", "BLOCK"], [2, 9, 18, 22]),
    ],
)
def test_audit_filters_before_tail(audit_log, capsys, args, expected):
    assert main(["audit", *args]) == 0
    rows = capsys.readouterr().out.splitlines()[1:]
    assert [row.split()[2] for row in rows] == [f"skill-{i}" for i in expected]


def test_audit_terminal_colors_only_padded_verdict(audit_log, monkeypatch, capsys):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert main(["audit", "--tail", "3"]) == 0
    header, escalate, block, allow = capsys.readouterr().out.splitlines()
    assert "\033" not in header
    assert "\033[33mESCALATE\033[0m  {" in escalate
    assert "\033[31mBLOCK   \033[0m  {" in block
    assert "\033[32mALLOW   \033[0m  {" in allow


@pytest.mark.parametrize("args", [["--tail", "0"], ["--agent", "absent"]])
def test_audit_empty_selection(audit_log, capsys, args):
    assert main(["audit", *args]) == 0
    output = capsys.readouterr()
    assert output.out.strip() == "No matching audit entries."
    assert output.err == ""


@pytest.mark.parametrize(
    "args", [["--tail", "-1"], ["--tail", "1.5"], ["--verdict", "allow"]]
)
def test_audit_invalid_arguments(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["audit", *args])
    assert exc.value.code == 2
    assert args[0] in capsys.readouterr().err


@pytest.mark.parametrize("bad_line", [b"{broken", b"[]", b"{}", b"\xff"])
def test_audit_malformed_record(audit_log, capsys, bad_line):
    with audit_log.open("ab") as log:
        log.write(bad_line + b"\n")
    assert main(["audit"]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "audit.log" in output.err
    assert "line 24" in output.err


def test_audit_missing_log_stays_absent(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["audit"]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "audit.log" in output.err
    assert not (tmp_path / ".limenex").exists()

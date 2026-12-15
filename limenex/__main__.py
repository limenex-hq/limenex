"""CLI entry point for `python -m limenex`."""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import yaml

from .core.policy import DeterministicPolicy, PolicyConfig, SemanticPolicy
from .core.policy_store import LocalFilePolicyStore

_DEFAULT_POLICY_PATH = ".limenex/policies.yaml"
_AUDIT_PATH = Path(".limenex/audit.log")
_AUDIT_COLUMNS = (
    "timestamp",
    "agent_id",
    "skill_id",
    "event",
    "verdict",
    "kwargs",
    "triggered_by",
)
_VERDICT_COLORS = {"ALLOW": "\033[32m", "BLOCK": "\033[31m", "ESCALATE": "\033[33m"}


def _count_policies(configs: dict[str, PolicyConfig]) -> tuple[int, int, int]:
    total = deterministic = semantic = 0
    for cfg in configs.values():
        for policy in cfg.policies:
            total += 1
            if isinstance(policy, DeterministicPolicy):
                deterministic += 1
            elif isinstance(policy, SemanticPolicy):
                semantic += 1
    return total, deterministic, semantic


def _cmd_validate(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists():
        print(
            f"Invalid: policy file not found at '{path}'. "
            f"Create the file or pass a path as the first argument "
            f"(e.g. `python -m limenex validate config/policies.yaml`).",
            file=sys.stderr,
        )
        return 1
    try:
        store = LocalFilePolicyStore(path)
    except (FileNotFoundError, ValueError, yaml.YAMLError) as exc:
        print(f"Invalid: {exc}", file=sys.stderr)
        return 1

    skills = store._configs
    total, deterministic, semantic = _count_policies(skills)
    print(
        f"Valid: {len(skills)} skill{'s' if len(skills) != 1 else ''}, "
        f"{total} polic{'ies' if total != 1 else 'y'} "
        f"({deterministic} deterministic, {semantic} semantic)"
    )
    return 0


def _nonnegative_int(value: str) -> int:
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return count


def _parse_audit_record(line: bytes) -> dict:
    record = json.loads(line.decode("utf-8"))
    if not isinstance(record, dict):
        raise ValueError("expected a JSON object")
    for name in ("timestamp", "agent_id", "skill_id", "verdict"):
        if not isinstance(record.get(name), str):
            raise ValueError(f"expected a string for {name}")
    if record["verdict"] not in _VERDICT_COLORS:
        raise ValueError("unknown verdict")
    if "kwargs" not in record or (
        record["kwargs"] is not None and not isinstance(record["kwargs"], dict)
    ):
        raise ValueError("expected an object or null for kwargs")
    if "triggered_by" not in record or (
        record["triggered_by"] is not None
        and not isinstance(record["triggered_by"], dict)
    ):
        raise ValueError("expected an object or null for triggered_by")
    return record


def _audit_cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        return value if value.isprintable() else json.dumps(value)[1:-1]
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _print_audit_table(rows: deque[dict[str, str]]) -> None:
    widths = {name: len(name) for name in _AUDIT_COLUMNS}
    for row in rows:
        for name, value in row.items():
            widths[name] = max(widths[name], len(value))
    color = sys.stdout.isatty()
    print("  ".join(name.ljust(widths[name]) for name in _AUDIT_COLUMNS).rstrip())
    for row in rows:
        cells = {name: row[name].ljust(widths[name]) for name in _AUDIT_COLUMNS}
        if color:
            prefix = _VERDICT_COLORS[row["verdict"]]
            cells["verdict"] = f"{prefix}{cells['verdict']}\033[0m"
        print("  ".join(cells.values()).rstrip())


def _cmd_audit(args: argparse.Namespace) -> int:
    rows: deque[dict[str, str]] = deque(maxlen=min(args.tail, sys.maxsize))
    try:
        with _AUDIT_PATH.open("rb") as log:
            for number, line in enumerate(log, 1):
                try:
                    record = _parse_audit_record(line)
                    if args.agent is not None and record["agent_id"] != args.agent:
                        continue
                    if args.verdict is not None and record["verdict"] != args.verdict:
                        continue
                    rows.append(
                        {name: _audit_cell(record.get(name)) for name in _AUDIT_COLUMNS}
                    )
                except (ValueError, RecursionError) as exc:
                    print(
                        f"Invalid {_AUDIT_PATH} line {number}: {exc}", file=sys.stderr
                    )
                    return 1
    except OSError as exc:
        print(f"Cannot read audit log: {exc}", file=sys.stderr)
        return 1

    if rows:
        _print_audit_table(rows)
    else:
        print("No matching audit entries.")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m limenex",
        description="Limenex CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser(
        "validate",
        help="Validate a policies.yaml file",
        description=(
            "Load the policies file via LocalFilePolicyStore and report "
            "skill and policy counts, or a clear error message pointing "
            "to the exact problem."
        ),
    )
    validate.add_argument(
        "path",
        nargs="?",
        default=_DEFAULT_POLICY_PATH,
        help=f"Path to policies.yaml (default: {_DEFAULT_POLICY_PATH})",
    )
    validate.set_defaults(func=_cmd_validate)

    audit = sub.add_parser("audit", help=f"Show recent entries from {_AUDIT_PATH}")
    audit.add_argument(
        "--tail",
        type=_nonnegative_int,
        default=20,
        help="Show the last N matching entries (default: 20)",
        metavar="N",
    )
    audit.add_argument("--agent", metavar="ID", help="Match this agent ID exactly")
    audit.add_argument(
        "--verdict", choices=tuple(_VERDICT_COLORS), help="Filter by verdict"
    )
    audit.set_defaults(func=_cmd_audit)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

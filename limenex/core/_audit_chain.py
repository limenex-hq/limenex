"""Local JSONL chaining for cooperating writers on the same filesystem."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_GENESIS = "0" * 64
_DIGEST = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    line: int | None = None
    reason: str | None = None


def _pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _not_finite(token):
    raise ValueError(f"non-finite JSON number: {token}")


def _hash(entry):
    body = {k: v for k, v in entry.items() if k != "hash"}
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(
        entry["prev_hash"].encode("ascii") + canonical.encode("utf-8")
    ).hexdigest()


def _checked(raw, previous=None):
    if not raw.endswith(b"\n"):
        raise ValueError("unterminated audit record")
    obj = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_not_finite
    )
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    if "prev_hash" not in obj and "hash" not in obj:
        raise ValueError(
            "unchained record; archive the existing log before starting a fresh log"
        )
    for name in ("prev_hash", "hash"):
        if not isinstance(obj.get(name), str) or not _DIGEST.fullmatch(obj[name]):
            raise ValueError(f"invalid {name}")
    if previous is not None and obj["prev_hash"] != previous:
        raise ValueError("predecessor mismatch")
    if _hash(obj) != obj["hash"]:
        raise ValueError("record digest mismatch")
    return obj["hash"]


def verify(path: str | Path) -> VerificationResult:
    """Check consistency of the retained records; line numbers start at one.

    This unsigned chain does not prove authorship or completeness. Tail removal,
    missing writes, or rewriting the records and recomputing the chain can pass.
    Verify a quiescent file for a stable view.
    """
    previous = _GENESIS
    try:
        with Path(path).open("rb") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    previous = _checked(line, previous)
                except (ValueError, RecursionError) as exc:
                    return VerificationResult(False, number, str(exc))
    except OSError as exc:
        return VerificationResult(False, reason=str(exc))
    return VerificationResult(True)


@contextmanager
def _writer_lock(path):
    # Keep the sidecar: unlinking it while another process waits splits the lock.
    with path.with_name(path.name + ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


def _tail_hash(stream):
    end = stream.seek(0, os.SEEK_END)
    if not end:
        return _GENESIS
    pos = end
    chunks = []
    breaks = 0
    while pos and breaks < 3:
        size = min(pos, 8192)
        pos -= size
        stream.seek(pos)
        chunk = stream.read(size)
        chunks.append(chunk)
        breaks += chunk.count(b"\n")
    data = b"".join(reversed(chunks))
    if not data.endswith(b"\n"):
        raise ValueError("unterminated audit tail")
    lines = data[:-1].rsplit(b"\n", 2)
    if len(lines) == 1:
        return _checked(lines[0] + b"\n", _GENESIS)
    prior = _checked(
        lines[-2] + b"\n", _GENESIS if len(lines) == 2 and pos == 0 else None
    )
    return _checked(lines[-1] + b"\n", prior)


def append(path: Path, entry: dict) -> None:
    with _writer_lock(path), path.open("a+b") as stream:
        try:
            previous = _tail_hash(stream)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"refusing audit append to {path}: {exc}") from exc
        record = dict(entry, prev_hash=previous)
        record["hash"] = _hash(record)
        raw = (
            json.dumps(record, ensure_ascii=True, allow_nan=False).encode("utf-8")
            + b"\n"
        )
        stream.seek(0, os.SEEK_END)
        stream.write(raw)
        stream.flush()

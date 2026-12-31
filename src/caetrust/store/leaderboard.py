"""Append-only JSONL leaderboard with required-key validation."""

from __future__ import annotations

import json
from pathlib import Path

REQUIRED = (
    "run_id",
    "git_sha",
    "dirty",
    "container_digest",
    "dataset",
    "split",
    "seed",
    "model",
    "members",
    "metrics",
    "uq",
    "gate",
)
UQ_KEYS = ("coverage", "width", "spearman", "ause")
GATE_KEYS = ("eps", "delta", "eta", "tau", "accept_rate", "risk", "hours_saved")


def _missing(row: dict) -> list[str]:
    missing = [k for k in REQUIRED if k not in row]
    for parent, keys in (("uq", UQ_KEYS), ("gate", GATE_KEYS)):
        sub = row.get(parent)
        if parent in row and not isinstance(sub, dict):
            missing.extend(f"{parent}.{k}" for k in keys)
        elif isinstance(sub, dict):
            missing.extend(f"{parent}.{k}" for k in keys if k not in sub)
    return missing


def append_row(path: Path, row: dict) -> None:
    missing = _missing(row)
    if missing:
        raise ValueError("missing keys: " + ", ".join(missing))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def read_rows(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

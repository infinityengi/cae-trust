"""Collect run provenance (git state, environment, seed)."""

from __future__ import annotations

import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from caetrust.store import host

PACKAGES = ("numpy", "torch", "hydra-core")


def _git(repo: Path, args: list[str], run) -> str | None:
    try:
        res = run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(res, "returncode", 1) != 0:
        return None
    return res.stdout or ""


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def collect(repo: Path, seed: int, run=subprocess.run) -> dict:
    sha_out = _git(repo, ["rev-parse", "HEAD"], run)
    sha = sha_out.strip() if sha_out and sha_out.strip() else None
    dirty = False
    if sha is not None:
        status = _git(repo, ["status", "--porcelain"], run)
        dirty = bool(status and status.strip())
    return {
        "schema_version": 1,
        "recorded_at": datetime.now(UTC).isoformat(),
        "git_sha": sha,
        "dirty": dirty,
        "python": platform.python_version(),
        "packages": {n: _version(n) for n in PACKAGES},
        "seed": seed,
        "container_digest": os.environ.get("CAETRUST_CONTAINER_DIGEST"),
        "host": host.host_info(),
    }

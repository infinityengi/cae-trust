"""Torch-free training spec: config, resume identity, GPU approval and run guards."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class TrainConfig:
    cache_dir: str
    names_train: list[str]
    ckpt_dir: str
    seed: int = 0
    epochs: int = 398
    lr: float = 1e-3
    batch_size: int = 1
    subsampling: int = 32000
    lambda_surf: float = 1.0
    scheduler: str = "onecycle"
    amp: bool = False
    device: str = "auto"
    ckpt_every: int = 1
    n_layers: int = 8
    n_hidden: int = 256
    n_heads: int = 8
    slice_num: int = 32
    mlp_ratio: float = 1.0
    extra: dict = field(default_factory=dict)


# Fields that change the optimisation trajectory. Paths, device and checkpoint cadence may differ on resume.
IDENTITY_KEYS = (
    "seed",
    "epochs",
    "lr",
    "batch_size",
    "subsampling",
    "lambda_surf",
    "scheduler",
    "amp",
    "n_layers",
    "n_hidden",
    "n_heads",
    "slice_num",
    "mlp_ratio",
)


def _clean(o):
    """Replace home-directory prefixes so no user path is recorded."""
    home = str(Path.home())
    if isinstance(o, str):
        if o == home or o.startswith(home + "/"):
            return "~" + o[len(home) :]
        return "/home/<user>" + o[5:] if o.startswith("/home/") else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def names_sha256(names) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def identity(cfg: dict) -> dict:
    """The resume-relevant part of a config dict (a TrainConfig asdict)."""
    out = {k: cfg.get(k) for k in IDENTITY_KEYS}
    out["n_cases"] = len(cfg["names_train"])
    out["names_sha256"] = names_sha256(cfg["names_train"])
    return out


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(identity(cfg), sort_keys=True).encode()).hexdigest()


def compat_errors(saved_cfg: dict, cfg: dict, saved_epoch: int | None = None) -> list[str]:
    """Reasons a checkpoint written under `saved_cfg` cannot be resumed under `cfg` (empty if compatible)."""
    try:
        old, new = identity(saved_cfg), identity(cfg)
    except (KeyError, TypeError) as exc:
        return [f"checkpoint config unreadable: {exc!r}"]
    errs = [f"{k}: checkpoint {old[k]!r} != requested {new[k]!r}" for k in old if old[k] != new[k]]
    if saved_epoch is not None and saved_epoch > cfg["epochs"]:
        errs.append(f"checkpoint epoch {saved_epoch} exceeds requested epochs {cfg['epochs']}")
    return errs


def member_seed(base_seed: int, member: int) -> int:
    """Same rule as `ensemble.train_ensemble`: seed = base*1000 + member index."""
    return base_seed * 1000 + member


def ssd_percent(path) -> int:
    """Usage percentage as `df` reports it (used / (used + available), rounded up)."""
    st = os.statvfs(path)
    used = (st.f_blocks - st.f_bfree) * st.f_frsize
    avail = st.f_bavail * st.f_frsize
    return math.ceil(100 * used / (used + avail)) if used + avail else 100


def free_gib(path) -> float:
    return shutil.disk_usage(path).free / 2**30


def gpu_temperature_c(index: int) -> float | None:
    """Hottest reading of the one approved device; only called inside an approved GPU window."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits", "-i", str(index)],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.split()
        return float(out[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def check_approval(approval: dict, job: str, now: datetime, reserve_s: float) -> tuple[float, list[str]]:
    """Validate an owner-written GPU approval; return (hard stop as epoch seconds, errors)."""
    errs: list[str] = []
    for key in ("device", "cuda_index", "job", "start", "end"):
        if key not in approval:
            errs.append(f"approval lacks {key!r}")
    if errs:
        return 0.0, errs
    if approval["job"] != job:
        errs.append(f"approval is for job {approval['job']!r}, not {job!r}")
    try:
        start, end = datetime.fromisoformat(approval["start"]), datetime.fromisoformat(approval["end"])
    except ValueError:
        return 0.0, [*errs, "approval start/end are not ISO-8601 timestamps"]
    if start.tzinfo is None or end.tzinfo is None:
        errs.append("approval times need a UTC offset")
        return 0.0, errs
    if not start <= now < end:
        errs.append(
            f"now {now.isoformat()} is outside the approved window {start.isoformat()}..{end.isoformat()}"
        )
    if not isinstance(approval["cuda_index"], int) or approval["cuda_index"] < 0:
        errs.append("approval cuda_index must be a non-negative integer")
    hard_stop = end.timestamp() - reserve_s
    if hard_stop <= now.timestamp():
        errs.append("approved window is shorter than the final-checkpoint reserve")
    return hard_stop, errs


@dataclass
class Guards:
    """Per-epoch stop conditions. Called as guards(epoch, epoch_seconds) before each epoch."""

    stop_file: Path
    hdd: Path
    ssd: Path
    est_epoch_s: float
    hard_stop: float | None = None
    reserve_s: float = 300.0
    min_hdd_free_gib: float = 10.0
    max_ssd_percent: int = 96
    temp_limit_c: float | None = None
    gpu_index: int | None = None
    clock: Callable[[], float] = time.time
    disk_free: Callable[[Path], float] = free_gib
    ssd_pct: Callable[[Path], int] = ssd_percent
    gpu_temp: Callable[[int], float | None] = gpu_temperature_c
    signalled: list = field(default_factory=list)

    def __call__(self, epoch: int, secs: list[float]) -> str | None:
        if self.signalled:
            return f"signal {self.signalled[0]}"
        if self.stop_file.exists():
            return "stop file present"
        if self.hard_stop is not None:
            nxt = max(secs[-3:]) if secs else self.est_epoch_s
            if self.clock() + nxt + self.reserve_s > self.hard_stop:
                return "deadline: next epoch plus final-checkpoint reserve would pass the hard stop"
        free = self.disk_free(self.hdd)
        if free < self.min_hdd_free_gib:
            return f"HDD free {free:.1f} GiB below {self.min_hdd_free_gib:g} GiB"
        pct = self.ssd_pct(self.ssd)
        if pct >= self.max_ssd_percent:
            return f"SSD at {pct}% (hold growth at {self.max_ssd_percent}%)"
        if self.temp_limit_c is not None and self.gpu_index is not None:
            temp = self.gpu_temp(self.gpu_index)
            if temp is None:
                return "GPU temperature unreadable"
            if temp >= self.temp_limit_c:
                return f"GPU temperature {temp:g} C at or above {self.temp_limit_c:g} C"
        return None


def verify_cache(cache_dir, names, data_dir=None, spot: int = 3) -> list[str]:
    """Problems with a tensor cache: name set, shapes, dtypes, finiteness and a few raw round trips."""
    import numpy as np

    from caetrust.data.airfrans_tensors import FEATURES, TARGETS, read_cache

    cache_dir = Path(cache_dir)
    meta_path = cache_dir / "cache.json"
    if not meta_path.exists():
        return ["cache.json missing"]
    meta = json.loads(meta_path.read_text())
    errs: list[str] = []
    if meta.get("names") != list(names):
        errs.append("cache.json names differ from the requested training names")
    if meta.get("features") != list(FEATURES) or meta.get("targets") != list(TARGETS):
        errs.append("cache.json feature/target layout differs")
    for nm in names:
        try:
            x, y, s = read_cache(cache_dir, nm)
        except (OSError, KeyError, ValueError) as exc:
            errs.append(f"{nm}: unreadable ({exc!r})")
            continue
        if x.dtype != np.float32 or y.dtype != np.float32 or s.dtype != np.bool_:
            errs.append(f"{nm}: dtypes {x.dtype}/{y.dtype}/{s.dtype}, expected float32/float32/bool")
        if x.shape != (len(s), len(FEATURES)) or y.shape != (len(s), len(TARGETS)):
            errs.append(f"{nm}: shapes {x.shape}/{y.shape}/{s.shape}")
        elif not (np.isfinite(x).all() and np.isfinite(y).all()):
            errs.append(f"{nm}: non-finite values")
        elif not s.any():
            errs.append(f"{nm}: no surface points")
    if data_dir is not None and not errs:
        from caetrust.data.airfrans_tensors import case_arrays

        for nm in list(names)[:: max(1, len(names) // spot)][:spot]:
            raw = case_arrays(Path(data_dir), nm)
            got = read_cache(cache_dir, nm)
            if any(not np.array_equal(a, b) for a, b in zip(raw, got, strict=True)):
                errs.append(f"{nm}: cache differs from a fresh read of the raw case")
    return errs

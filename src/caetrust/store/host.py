"""Host and resource record for run provenance.

Never records the hostname, user name or paths under $HOME: ``host_id`` is a
truncated hash of the hostname.
"""

from __future__ import annotations

import functools
import hashlib
import os
import platform
import re
import resource
import socket
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path


def parse_cpuinfo(text: str) -> tuple[str | None, int | None]:
    """First 'model name' and the number of unique (physical id, core id) pairs."""
    model: str | None = None
    pairs: set[tuple[str, str]] = set()
    phys: str | None = None
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if not sep:
            continue
        key, val = key.strip(), val.strip()
        if key == "model name" and model is None:
            model = val
        elif key == "physical id":
            phys = val
        elif key == "core id" and phys is not None:
            pairs.add((phys, val))
    return model, (len(pairs) or None)


def parse_meminfo(text: str) -> float | None:
    """MemTotal in GiB, rounded to 1 decimal."""
    m = re.search(r"^MemTotal:\s+(\d+)\s*kB", text, re.MULTILINE)
    if not m:
        return None
    return round(int(m.group(1)) / 1024**2, 1)


def parse_nvidia_smi(text: str) -> list[dict]:
    """Lines 'name, memory.total MiB, driver_version'."""
    gpus: list[dict] = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0]:
            continue
        try:
            mem = round(float(parts[1]) / 1024, 1)
        except ValueError:
            continue
        gpus.append({"name": parts[0], "memory_gb": mem, "driver": parts[2]})
    return gpus


def _out(cmd: list[str]) -> str | None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        if res.returncode != 0:
            return None
        return res.stdout or ""
    except Exception:
        return None


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text()
    except Exception:
        return None


def _machine() -> str:
    env = os.environ
    if env.get("CAETRUST_MACHINE"):
        return env["CAETRUST_MACHINE"]
    if env.get("SLURM_CLUSTER_NAME"):
        return "slurm:" + env["SLURM_CLUSTER_NAME"]
    if env.get("COLAB_RELEASE_TAG"):
        return "colab"
    return "unknown"


def _int(v: str | None) -> int | None:
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def _docker() -> dict | None:
    out = _out(["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}}"])
    if not out:
        return None
    try:
        ncpu, mem = out.split()[:2]
        return {"ncpu": int(ncpu), "mem_gb": round(int(mem) / 1024**3, 1)}
    except Exception:
        return None


def _slurm() -> dict | None:
    env = os.environ
    if not env.get("SLURM_JOB_ID"):
        return None
    return {
        "job_id": env["SLURM_JOB_ID"],
        "cpus_per_task": _int(env.get("SLURM_CPUS_PER_TASK")),
        "partition": env.get("SLURM_JOB_PARTITION"),
    }


def _affinity() -> int | None:
    try:
        return len(os.sched_getaffinity(0)) or None
    except Exception:
        return None


@functools.cache
def host_info() -> dict:
    """Best-effort description of the machine; never raises."""
    cpu_model, cpu_physical = parse_cpuinfo(_read("/proc/cpuinfo") or "")
    mem = _read("/proc/meminfo")
    gpu_out = _out(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    return {
        "machine": _machine(),
        "host_id": hashlib.sha256(socket.gethostname().encode()).hexdigest()[:12],
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": cpu_model,
        "cpu_physical": cpu_physical,
        "cpu_logical": os.cpu_count(),
        "cpu_affinity": _affinity(),
        "ram_gb": parse_meminfo(mem) if mem else None,
        "gpus": parse_nvidia_smi(gpu_out) if gpu_out else [],
        "docker": _docker(),
        "slurm": _slurm(),
    }


class ResourceMeter:
    """Context manager recording wall time, CPU time and peak memory.

    Processes inside Docker containers are not children of this process, so
    container solvers must also record the ranks or workers they used; their
    CPU time is not measured here.
    """

    def __init__(self) -> None:
        self.wall_s: float | None = None
        self.cpu_user_s: float | None = None
        self.cpu_sys_s: float | None = None
        self.max_rss_mb: float | None = None
        self.started_at: str | None = None
        self.ended_at: str | None = None

    def __enter__(self) -> ResourceMeter:
        self._t0 = time.perf_counter()
        self._r0 = (
            resource.getrusage(resource.RUSAGE_SELF),
            resource.getrusage(resource.RUSAGE_CHILDREN),
        )
        self.started_at = datetime.now(UTC).isoformat()
        return self

    def __exit__(self, *exc) -> None:
        self.wall_s = time.perf_counter() - self._t0
        self.ended_at = datetime.now(UTC).isoformat()
        s = resource.getrusage(resource.RUSAGE_SELF)
        c = resource.getrusage(resource.RUSAGE_CHILDREN)
        s0, c0 = self._r0
        self.cpu_user_s = (s.ru_utime - s0.ru_utime) + (c.ru_utime - c0.ru_utime)
        self.cpu_sys_s = (s.ru_stime - s0.ru_stime) + (c.ru_stime - c0.ru_stime)
        self.max_rss_mb = max(s.ru_maxrss, c.ru_maxrss) / 1024

    def as_dict(self) -> dict:
        return {
            "wall_s": self.wall_s,
            "cpu_user_s": self.cpu_user_s,
            "cpu_sys_s": self.cpu_sys_s,
            "max_rss_mb": self.max_rss_mb,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
        }

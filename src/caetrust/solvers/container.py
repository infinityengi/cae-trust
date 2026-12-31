"""Run commands in the solver container image through `docker run`."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

IMAGE = os.environ.get("CAETRUST_CCX_IMAGE", "caetrust-calculix:dev")


class SolverError(RuntimeError):
    pass


def scratch_root() -> Path:
    env = os.environ.get("CAETRUST_SCRATCH")
    root = Path(env) if env else Path(__file__).resolve().parents[3] / ".local" / "scratch"
    root.mkdir(parents=True, exist_ok=True)
    return root


def engine() -> str:
    eng = os.environ.get("CAETRUST_CONTAINER_ENGINE", "docker") or "docker"
    if eng not in ("docker", "apptainer"):
        raise ValueError(f"CAETRUST_CONTAINER_ENGINE must be 'docker' or 'apptainer', got {eng!r}")
    return eng


def sif_path(image: str) -> Path:
    d = os.environ.get("CAETRUST_SIF_DIR")
    if not d:
        raise SolverError("CAETRUST_SIF_DIR is not set (needed for the apptainer engine)")
    return Path(d) / (image.replace(":", "_").replace("/", "_") + ".sif")


def image_available(image: str = IMAGE) -> bool:
    if engine() == "apptainer":
        return sif_path(image).is_file()
    try:
        r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def image_digest(image: str = IMAGE) -> str:
    if engine() == "apptainer":
        sif = sif_path(image)
        h = hashlib.sha256()
        try:
            with open(sif, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        except OSError as e:
            raise SolverError(f"cannot read {sif}: {e}") from e
        return "sha256:" + h.hexdigest()
    r = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if r.returncode != 0:
        raise SolverError(f"docker image inspect failed: {r.stderr.strip()[-500:]}")
    return r.stdout.strip()


def image_source(image: str = IMAGE) -> str | None:
    """Docker image id a sif was built from (sidecar `<name>.source.json`); None under docker."""
    if engine() != "apptainer":
        return None
    sif = sif_path(image)
    side = sif.with_name(sif.name[: -len(".sif")] + ".source.json")
    try:
        return json.loads(side.read_text()).get("docker_image_id")
    except (OSError, ValueError, AttributeError):
        return None


def _tail(text: str, n: int = 20) -> str:
    return "\n".join(text.splitlines()[-n:])


def docker_run(
    argv: list[str],
    workdir: Path,
    image: str = IMAGE,
    timeout_s: float = 600.0,
    *,
    extra_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> str:
    eng = engine()
    wd = Path(workdir).resolve()
    if eng == "apptainer":
        return _apptainer_run(argv, wd, image, timeout_s, env)
    if not wd.is_relative_to(Path.home().resolve()):
        raise ValueError(f"workdir {wd} must be under {Path.home()} (Docker Desktop mounts /home only)")
    name = f"caetrust-{uuid.uuid4().hex}"
    cmd = [
        "docker", "run", "--rm", "--name", name,
        "-u", f"{os.getuid()}:{os.getgid()}",
        "-e", "HOME=/tmp",
        "-e", "OMP_NUM_THREADS=1",
        "-v", f"{wd}:/case",
        "-w", "/case",
        *[a for k, v in (env or {}).items() for a in ("-e", f"{k}={v}")],
        *extra_args,
        image, *argv,
    ]  # fmt: skip
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        try:  # subprocess.run kills only the docker CLI; stop the container itself
            subprocess.run(["docker", "kill", name], capture_output=True, check=False, timeout=30)
        except Exception:
            pass
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        raise SolverError(f"timeout after {timeout_s}s\n{_tail(out)}") from e
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0:
        raise SolverError(f"{argv[0]} exited {r.returncode}\n{_tail(out)}")
    return out


def _apptainer_run(
    argv: list[str], wd: Path, image: str, timeout_s: float, env: Mapping[str, str] | None
) -> str:
    sif = sif_path(image)
    envs = ",".join(["HOME=/tmp", "OMP_NUM_THREADS=1", *(f"{k}={v}" for k, v in (env or {}).items())])
    cmd = [
        "apptainer", "exec", "--cleanenv", "--no-home",
        "--bind", f"{wd}:/case",
        "--pwd", "/case",
        "--env", envs,
        str(sif), *argv,
    ]  # fmt: skip
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out = ""
        raise SolverError(f"timeout after {timeout_s}s\n{_tail(out or '')}") from None
    out = out or ""
    if proc.returncode != 0:
        raise SolverError(f"{argv[0]} exited {proc.returncode}\n{_tail(out)}")
    return out

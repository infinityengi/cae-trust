"""Apptainer engine of the solver container runner (fake `apptainer` on PATH)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from pathlib import Path

import pytest

FAKE = """#!/bin/sh
printf '%s\\n' "$@" > "$FAKE_ARGV"
bind=""
prev=""
for a in "$@"; do
  if [ "$prev" = "--bind" ]; then bind="$a"; fi
  prev="$a"
done
echo done > "${bind%%:*}/fake_out.txt"
if [ -n "$FAKE_SLEEP" ]; then
  sleep 300 &
  echo $! > "$FAKE_PID"
  wait
fi
echo fake-stdout
exit "${FAKE_EXIT:-0}"
"""


@pytest.fixture
def env(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "apptainer"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    sifdir = tmp_path / "sif"
    sifdir.mkdir()
    monkeypatch.setenv("CAETRUST_CONTAINER_ENGINE", "apptainer")
    monkeypatch.setenv("CAETRUST_SIF_DIR", str(sifdir))
    monkeypatch.setenv("FAKE_ARGV", str(tmp_path / "argv.txt"))
    monkeypatch.setenv("FAKE_PID", str(tmp_path / "pid.txt"))
    work = tmp_path / "work"
    work.mkdir()
    return tmp_path, sifdir, work


def test_argv_shape_env_and_extra_args(env):
    from caetrust.solvers.container import docker_run

    tmp, sifdir, work = env
    out = docker_run(
        ["echo", "hi"],
        work,
        image="caetrust-openfoam:dev",
        extra_args=["--shm-size", "1g"],
        env={"K": "V"},
    )
    assert "fake-stdout" in out
    assert (work / "fake_out.txt").exists()
    argv = (tmp / "argv.txt").read_text().splitlines()
    sif = str(sifdir / "caetrust-openfoam_dev.sif")
    assert argv == [
        "exec",
        "--cleanenv",
        "--no-home",
        "--bind",
        f"{work.resolve()}:/case",
        "--pwd",
        "/case",
        "--env",
        "HOME=/tmp,OMP_NUM_THREADS=1,K=V",
        sif,
        "echo",
        "hi",
    ]


def test_workdir_outside_home_ok_for_apptainer_rejected_for_docker(env, monkeypatch):
    from caetrust.solvers.container import docker_run

    tmp, _, work = env
    monkeypatch.setenv("HOME", str(tmp / "fakehome"))
    docker_run(["true"], work, image="a/b:c")
    monkeypatch.setenv("CAETRUST_CONTAINER_ENGINE", "docker")
    with pytest.raises(ValueError):
        docker_run(["true"], work, image="a/b:c")


def test_unknown_engine_raises(env, monkeypatch):
    from caetrust.solvers.container import docker_run

    _, _, work = env
    monkeypatch.setenv("CAETRUST_CONTAINER_ENGINE", "podman")
    with pytest.raises(ValueError):
        docker_run(["true"], work)


def test_missing_sif_dir_raises(env, monkeypatch):
    from caetrust.solvers.container import SolverError, docker_run

    _, _, work = env
    monkeypatch.delenv("CAETRUST_SIF_DIR")
    with pytest.raises(SolverError):
        docker_run(["true"], work)


def test_nonzero_exit_raises_with_tail(env, monkeypatch):
    from caetrust.solvers.container import SolverError, docker_run

    _, _, work = env
    monkeypatch.setenv("FAKE_EXIT", "3")
    with pytest.raises(SolverError, match="exited 3"):
        docker_run(["true"], work, image="x:y")


def test_digest_available_and_source(env):
    from caetrust.solvers.container import image_available, image_digest, image_source

    _, sifdir, _ = env
    img = "caetrust-openfoam:dev"
    assert not image_available(img)
    sif = sifdir / "caetrust-openfoam_dev.sif"
    sif.write_bytes(b"dummy sif")
    assert image_available(img)
    assert image_digest(img) == "sha256:" + hashlib.sha256(b"dummy sif").hexdigest()
    assert image_source(img) is None
    (sifdir / "caetrust-openfoam_dev.source.json").write_text(json.dumps({"docker_image_id": "sha256:abc"}))
    assert image_source(img) == "sha256:abc"


def test_image_source_none_for_docker(env, monkeypatch):
    from caetrust.solvers.container import image_source

    monkeypatch.setenv("CAETRUST_CONTAINER_ENGINE", "docker")
    assert image_source("whatever:dev") is None


def test_timeout_kills_process_group(env, monkeypatch):
    from caetrust.solvers.container import SolverError, docker_run

    tmp, _, work = env
    monkeypatch.setenv("FAKE_SLEEP", "1")
    with pytest.raises(SolverError, match="timeout"):
        docker_run(["true"], work, image="x:y", timeout_s=1.5)
    pid = int((tmp / "pid.txt").read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert isinstance(work, Path)

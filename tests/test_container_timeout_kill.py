"""docker_run kills the named container on timeout (offline, subprocess.run patched)."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from caetrust.solvers import container as C


def _patch(monkeypatch, run_result):
    monkeypatch.setenv("CAETRUST_CONTAINER_ENGINE", "docker")
    calls: list[list[str]] = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        if cmd[:2] == ["docker", "run"]:
            if isinstance(run_result, Exception):
                raise run_result
            return run_result
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(C.subprocess, "run", fake_run)
    return calls


def _kills(calls):
    return [c for c in calls if c[:2] == ["docker", "kill"]]


def test_timeout_kills_named_container(monkeypatch, tmp_path):
    calls = _patch(monkeypatch, subprocess.TimeoutExpired(["docker"], 1, output=b"x"))
    with pytest.raises(C.SolverError, match="timeout after 1.0s"):
        C.docker_run(["ccx"], C.Path.home() / ".cache", timeout_s=1.0)
    run = calls[0]
    name = run[run.index("--name") + 1]
    assert name.startswith("caetrust-")
    assert _kills(calls) == [["docker", "kill", name]]


def test_normal_exit_no_kill(monkeypatch):
    calls = _patch(monkeypatch, SimpleNamespace(returncode=0, stdout="ok", stderr=""))
    assert C.docker_run(["ccx"], C.Path.home()) == "ok"
    assert _kills(calls) == []


def test_nonzero_exit_no_kill(monkeypatch):
    calls = _patch(monkeypatch, SimpleNamespace(returncode=2, stdout="", stderr="bad"))
    with pytest.raises(C.SolverError, match="exited 2"):
        C.docker_run(["ccx"], C.Path.home())
    assert _kills(calls) == []

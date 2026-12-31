"""--timeout plumbing: CLI -> build_dataset -> _work -> solve_design; manifest records it."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from caetrust.data import bracket as B
from caetrust.geometry.bracket import RANGES_IN, midpoint


def _patch(monkeypatch, seen):
    def fake_solve(p, workdir, mesh_size=None, image=None, keep=False, timeout_s=600.0, **kw):
        seen.append(timeout_s)
        return {"sigma_vm_max": 1.0, "u_max": 2.0, "n_nodes": 3, "n_elems": 4, "wall_s": 0.1}

    monkeypatch.setattr(B, "solve_design", fake_solve)
    monkeypatch.setattr(B, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(B, "ccx_version", lambda i: "x")
    monkeypatch.setattr(B, "gmsh_version", lambda i: "x")
    monkeypatch.setattr(B, "image_digest", lambda i: "x")
    monkeypatch.setattr(B, "collect", lambda *a, **k: {"git_sha": "x"})


@pytest.mark.parametrize("kw,want", [({}, 600.0), ({"timeout_s": 900.0}, 900.0)])
def test_timeout_reaches_solve_and_manifest(monkeypatch, tmp_path, kw, want):
    seen: list = []
    _patch(monkeypatch, seen)
    B.build_dataset([("a", "in", midpoint(RANGES_IN))], tmp_path, workers=1, **kw)
    assert seen == [want]
    assert json.loads((tmp_path / "manifest.json").read_text())["timeout_s"] == want


def test_cli_timeout_flag(monkeypatch, tmp_path):
    got: dict = {}

    def fake_build(designs, out, workers=8, **kw):
        got.update(kw)
        (out).mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps({"failed_ids": []}))
        return out / "results.jsonl"

    monkeypatch.setattr(B, "build_dataset", fake_build)
    monkeypatch.setattr(B, "designs_m2", lambda: [])
    B.main(["build", "--out", str(tmp_path / "o1")])
    assert "timeout_s" not in got  # default 600.0 comes from build_dataset
    B.main(["build", "--out", str(tmp_path / "o2"), "--timeout", "1200"])
    assert got["timeout_s"] == 1200.0

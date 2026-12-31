"""Default mesh t/3, mesh-aware resume, pilot mesh study sizes, _emit mkdir (no docker)."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor

import pytest

from caetrust.data import bracket as B
from caetrust.geometry.bracket import RANGES_IN, midpoint


@pytest.fixture
def nominal():
    return midpoint(RANGES_IN)


def test_default_mesh_size(nominal):
    assert B.MESH_FRAC == 3.0
    assert B.default_mesh_size(nominal) == pytest.approx(nominal.t / 3.0)


def test_mesh_design_passes_t_over_3(monkeypatch, tmp_path, nominal):
    seen = {}

    def fake_geo(p, h):
        seen["h"] = h
        return "geo"

    monkeypatch.setattr(B, "bracket_geo", fake_geo)
    monkeypatch.setattr(B, "mesh_geo", lambda *a, **k: tmp_path / "m.msh")
    monkeypatch.setattr(B, "read_msh22", lambda p: "mesh")
    assert B.mesh_design(nominal, tmp_path) == "mesh"
    assert seen["h"] == pytest.approx(nominal.t / 3)
    B.mesh_design(nominal, tmp_path, mesh_size=0.001)
    assert seen["h"] == 0.001


def _patch_build(monkeypatch, calls):
    def fake_solve(p, workdir, mesh_size=None, image=None, keep=False):
        calls.append(mesh_size)
        return {"sigma_vm_max": 1.0, "u_max": 2.0, "n_nodes": 3, "n_elems": 4, "wall_s": 0.1}

    monkeypatch.setattr(B, "solve_design", fake_solve)
    monkeypatch.setattr(B, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(B, "ccx_version", lambda i: "x")
    monkeypatch.setattr(B, "gmsh_version", lambda i: "x")
    monkeypatch.setattr(B, "image_digest", lambda i: "x")
    monkeypatch.setattr(B, "collect", lambda *a, **k: {"git_sha": "x"})


def test_resume_is_mesh_aware(monkeypatch, tmp_path, nominal):
    calls: list = []
    _patch_build(monkeypatch, calls)
    h = B.default_mesh_size(nominal)
    designs = [("a", "in", nominal), ("b", "in", nominal), ("c", "in", nominal), ("d", "in", nominal)]
    params = {n: float(getattr(nominal, n)) for n in B.PARAM_NAMES}

    def row(i, **kw):
        return {
            "id": i,
            "kind": "in",
            "params": params,
            "sigma_vm_max": 1.0,
            "u_max": 1.0,
            "n_nodes": 1,
            "n_elems": 1,
            "wall_s": 1.0,
            "error": None,
            **kw,
        }

    rows = [
        row("a", mesh_size=h * (1 + 1e-12)),  # matches
        row("b", mesh_size=nominal.t / 2),  # other size
        row("c"),  # no mesh_size
        row("d", mesh_size=h, error="boom"),  # error row
    ]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    B.build_dataset(designs, tmp_path, workers=1)
    assert len(calls) == 3  # b, c, d re-solved; a skipped
    new = [json.loads(ln) for ln in (tmp_path / "results.jsonl").read_text().splitlines()][4:]
    assert [r["id"] for r in new] == ["b", "c", "d"]
    assert all(math.isclose(r["mesh_size"], h, rel_tol=1e-9) for r in new)
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["mesh_frac"] == 3.0


def test_explicit_mesh_size_recorded_and_manifest_null(monkeypatch, tmp_path, nominal):
    calls: list = []
    _patch_build(monkeypatch, calls)
    B.build_dataset([("a", "in", nominal)], tmp_path, workers=1, mesh_size=0.002)
    r = json.loads((tmp_path / "results.jsonl").read_text().splitlines()[0])
    assert r["mesh_size"] == 0.002 and calls == [0.002]
    assert json.loads((tmp_path / "manifest.json").read_text())["mesh_frac"] is None
    B.build_dataset([("a", "in", nominal)], tmp_path, workers=1, mesh_size=0.002)
    assert calls == [0.002]  # resumed: nothing re-solved


def test_error_row_records_mesh_size(monkeypatch, tmp_path, nominal):
    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(B, "solve_design", boom)
    params = {n: float(getattr(nominal, n)) for n in B.PARAM_NAMES}
    row = B._work(("a", "in", params, str(tmp_path / "c"), None, "img"))
    assert row["error"] and math.isclose(row["mesh_size"], nominal.t / 3)


def test_pilot_sizes_and_rel(monkeypatch, tmp_path, nominal):
    monkeypatch.setattr(B, "build_dataset", lambda *a, **k: tmp_path / "results.jsonl")
    monkeypatch.setattr(B, "_read_rows", lambda p: [])
    sizes_seen = []
    vals = iter([(110.0, 4.0), (105.0, 3.9), (100.0, 4.0 / 1.1)])

    def fake_solve(p, workdir, mesh_size=None, image=None, keep=False):
        sizes_seen.append(mesh_size)
        s, u = next(vals)
        return {"sigma_vm_max": s, "u_max": u, "n_nodes": 10}

    monkeypatch.setattr(B, "solve_design", fake_solve)
    out = B.run_pilot(tmp_path)
    t = nominal.t
    assert out["mesh_sizes"] == pytest.approx([t / 3, t / 4, t / 6])
    assert sizes_seen == pytest.approx([t / 3, t / 4, t / 6])
    assert out["default_mesh_size"] == pytest.approx(t / 3)
    assert out["rel_svm_default_vs_finest"] == pytest.approx(0.1)
    assert out["rel_u_default_vs_finest"] == pytest.approx(abs(4.0 - 4.0 / 1.1) / (4.0 / 1.1))


def test_emit_creates_parent_dir(tmp_path, capsys):
    path = tmp_path / "a" / "b" / "s.json"
    B._emit({"k": 1}, str(path))
    assert json.loads(path.read_text()) == {"k": 1}

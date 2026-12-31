"""Opt-in local fillet/hole refinement (M2-T8b, I5)."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor

import pytest

from caetrust.data import bracket as B
from caetrust.geometry.bracket import RANGES_IN, bracket_geo, midpoint


@pytest.fixture
def p():
    return midpoint(RANGES_IN)


def test_geo_default_unchanged_and_fields(p):
    base = bracket_geo(p, p.t / 3)
    assert bracket_geo(p, p.t / 3, None) == base
    assert "Field" not in base and "Background" not in base
    h = p.t / 3
    g = bracket_geo(p, h, h / 3)
    assert g.startswith(
        base.replace(f"Mesh.MeshSizeMin = {h / 2!r};\n", "").split("Mesh.MeshSizeMin")[0][:200]
    )
    assert f"Mesh.MeshSizeMin = {h / 3 / 2!r};" in g
    for s in (
        "Field[1] = Box;",
        "Field[2] = Box;",
        "Field[3] = Min;",
        "Field[3].FieldsList = {1, 2};",
        "Background Field = 3;",
    ):
        assert s in g
    b = p.t / 4
    assert f"Field[1].XMin = {p.t - b!r};" in g
    assert f"Field[1].Thickness = {2 * h!r};" in g
    assert "Field[2].ZMax = 1;" in g


@pytest.mark.parametrize("rs", [0.0, -1.0, 1.0])
def test_geo_bad_refine(p, rs):
    with pytest.raises(ValueError):
        bracket_geo(p, p.t / 3, rs)


def test_default_refine_size(p):
    assert B.REFINE_FRAC == 7.0
    assert B.default_refine_size(p) == pytest.approx(0.642857e-3, rel=1e-5)


def test_mesh_design_forwarding(monkeypatch, tmp_path, p):
    calls = []

    def fake_geo(*a):
        calls.append(a)
        return "geo"

    monkeypatch.setattr(B, "bracket_geo", fake_geo)
    monkeypatch.setattr(B, "mesh_geo", lambda *a, **k: tmp_path / "m.msh")
    monkeypatch.setattr(B, "read_msh22", lambda q: "mesh")
    B.mesh_design(p, tmp_path)
    B.mesh_design(p, tmp_path, 0.002, refine_size=0.001)
    assert len(calls[0]) == 2 and len(calls[1]) == 3 and calls[1][2] == 0.001


def _patch_build(monkeypatch, calls):
    def fake_solve(q, workdir, mesh_size=None, image=None, keep=False, **kw):
        calls.append(kw)
        r = {"sigma_vm_max": 1.0, "u_max": 1.0, "n_nodes": 1, "n_elems": 1, "wall_s": 1.0}
        if "refine_size" in kw:
            r["refine_size"] = kw["refine_size"]
        return r

    monkeypatch.setattr(B, "solve_design", fake_solve)
    monkeypatch.setattr(B, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(B, "ccx_version", lambda i: "x")
    monkeypatch.setattr(B, "gmsh_version", lambda i: "x")
    monkeypatch.setattr(B, "image_digest", lambda i: "x")
    monkeypatch.setattr(B, "collect", lambda *a, **k: {"git_sha": "x"})


def test_build_forwarding_and_resume(monkeypatch, tmp_path, p):
    calls: list = []
    _patch_build(monkeypatch, calls)
    ds = [("a", "in", p)]
    B.build_dataset(ds, tmp_path)
    assert calls == [{}]
    B.build_dataset(ds, tmp_path)  # unrefined row is done
    assert len(calls) == 1
    B.build_dataset(ds, tmp_path, refine=True, solver="ITERATIVE CHOLESKY")
    assert calls[1] == {"refine_size": B.default_refine_size(p), "solver": "ITERATIVE CHOLESKY"}
    B.build_dataset(ds, tmp_path, refine=True)  # refined row is done
    assert len(calls) == 2
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["refine"] is True and man["solver"] is None
    B.build_dataset(ds, tmp_path)  # unrefined row still present
    assert len(calls) == 2


def test_resume_missing_key_is_none(monkeypatch, tmp_path, p):
    calls: list = []
    _patch_build(monkeypatch, calls)
    row = {"id": "a", "kind": "in", "params": {}, "mesh_size": p.t / 3, "error": None}
    (tmp_path / "results.jsonl").write_text(json.dumps(row) + "\n")
    B.build_dataset([("a", "in", p)], tmp_path, refine=True)
    assert len(calls) == 1


def _patch_pilot(monkeypatch, study_svm, calls):
    row = {"id": "pilot-nominal", "error": None, "wall_s": 1.0, "n_nodes": 5, "sigma_vm_max": study_svm[0]}
    bd = []

    def fake_build(designs, out, workers=8, image=None, **kw):
        bd.append(kw)
        return out

    monkeypatch.setattr(B, "build_dataset", fake_build)
    monkeypatch.setattr(B, "_read_rows", lambda res: [row])
    vals = iter(study_svm)

    def fake_solve(q, workdir, mesh_size=None, image=None, keep=False, **kw):
        calls.append((mesh_size, kw))
        return {"sigma_vm_max": next(vals), "u_max": 1.0, "n_nodes": 9}

    monkeypatch.setattr(B, "solve_design", fake_solve)
    return bd


def test_pilot_refine_order(monkeypatch, tmp_path, p):
    calls: list = []
    bd = _patch_pilot(monkeypatch, [85.22, 86.66, 87.82], calls)
    out = B.run_pilot(tmp_path, refine=True, solver="SPOOLES", study_solver="ITERATIVE CHOLESKY")
    assert bd == [{"refine": True, "solver": "SPOOLES"}]
    hf = B.default_refine_size(p)
    h = p.t / 3
    assert [c[0] for c in calls] == [h, h, h]
    assert [c[1]["refine_size"] for c in calls] == pytest.approx([hf, hf / math.sqrt(2), hf / 2])
    assert all(c[1]["solver"] == "ITERATIVE CHOLESKY" for c in calls)
    assert out["refine"] is True and out["mesh_sizes"] == [h, h, h]
    q = (87.82 - 86.66) / (86.66 - 85.22)
    assert q == pytest.approx(0.806, abs=1e-3)
    assert out["observed_order"] == pytest.approx(0.62, abs=0.01)
    assert out["svm_extrapolated"] == pytest.approx(92.6, abs=0.1)
    assert out["rel_svm_default_vs_next"] == pytest.approx(abs(85.22 - 86.66) / 86.66)
    assert out["rel_svm_study_vs_pilot"] == pytest.approx(0.0)
    assert out["rel_svm_default_vs_extrapolated"] is not None


def test_pilot_refine_null_branch(monkeypatch, tmp_path):
    calls: list = []
    _patch_pilot(monkeypatch, [90.0, 89.0, 89.5], calls)  # q < 0
    out = B.run_pilot(tmp_path, refine=True)
    assert out["observed_order"] is None and out["svm_extrapolated"] is None
    assert out["rel_svm_default_vs_extrapolated"] is None
    assert (tmp_path / "pilot.json").exists()


def test_pilot_no_refine_unchanged(monkeypatch, tmp_path):
    calls: list = []
    bd = _patch_pilot(monkeypatch, [1.0, 1.0, 1.0], calls)
    out = B.run_pilot(tmp_path)
    assert bd == [{}] and all(c[1] == {} for c in calls)
    assert "refine" not in out


def test_cli_forwarding(monkeypatch, tmp_path):
    got = []
    monkeypatch.setattr(B, "run_pilot", lambda out, workers, **kw: got.append(kw) or {})
    monkeypatch.setattr(B, "_emit", lambda *a, **k: None)
    B.main(["pilot", "--out", str(tmp_path)])
    B.main(["pilot", "--out", str(tmp_path), "--refine", "--solver", "X"])
    assert got[0] == {"study_solver": None, "study_timeout_s": 600.0}
    assert got[1] == {"study_solver": None, "study_timeout_s": 600.0, "refine": True, "solver": "X"}


def test_cli_build_forwarding(monkeypatch, tmp_path):
    got = []

    def fake_build(designs, out, workers=8, **kw):
        got.append(kw)
        (out / "manifest.json").write_text('{"failed_ids": []}')
        return out / "results.jsonl"

    monkeypatch.setattr(B, "build_dataset", fake_build)
    monkeypatch.setattr(B, "_emit", lambda *a, **k: None)
    B.main(["build", "--out", str(tmp_path)])
    B.main(["build", "--out", str(tmp_path), "--refine"])
    assert got == [{}, {"refine": True, "solver": None}]


def test_refined_solve_real(solver_image, solver_workdir, p):
    plain = B.solve_design(p, solver_workdir / "a", mesh_size=p.t)
    ref = B.solve_design(p, solver_workdir / "b", mesh_size=p.t, refine_size=p.t / 3)
    assert ref["n_nodes"] > plain["n_nodes"]
    assert ref["refine_size"] == p.t / 3
    m = B.mesh_design(p, solver_workdir / "c", p.t, refine_size=p.t / 3)
    assert len(m.node_sets["fixed"]) > 0 and len(m.node_sets["load"]) > 0
    assert 1e6 < ref["sigma_vm_max"] < 2e9

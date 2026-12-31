"""Study solver option (M2-T8a, I4). No docker."""

import json

import numpy as np
import pytest

from caetrust.data import bracket as B
from caetrust.data.bracket import RANGES_IN, midpoint
from caetrust.fem.mesh import TetMesh
from caetrust.solvers import calculix as C


def _mesh():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    return TetMesh(nodes=nodes, elems=np.array([[0, 1, 2, 3]]))


def _deck(tmp_path, name, **kw):
    f = np.zeros((4, 3))
    f[3, 2] = -1.0
    path = tmp_path / name
    C.write_deck(path, _mesh(), 210e9, 0.3, np.array([0]), f, **kw)
    return path.read_text()


def test_deck_solver_line(tmp_path):
    txt = _deck(tmp_path, "a.inp", solver="ITERATIVE CHOLESKY")
    assert "*STATIC, SOLVER=ITERATIVE CHOLESKY\n" in txt
    assert "*STATIC\n" not in txt


def test_deck_default_byte_identical(tmp_path):
    base = _deck(tmp_path, "a.inp")
    assert _deck(tmp_path, "b.inp", solver=None) == base
    assert "*STEP\n*STATIC\n*CLOAD" in base
    alt = _deck(tmp_path, "c.inp", solver="X")
    assert alt.replace("*STATIC, SOLVER=X", "*STATIC") == base


def test_solve_design_forwards(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(B, "mesh_design", lambda p, w, h, i: _mesh())
    monkeypatch.setattr(B, "design_loads", lambda m, p: (np.array([0]), np.zeros((4, 3))))

    def fake_deck(path, mesh, E, nu, fixed, forces, solver=None):
        seen["solver"] = solver

    def fake_ccx(workdir, job, image, timeout_s=None):
        seen["timeout"] = timeout_s
        raise RuntimeError("stop")

    monkeypatch.setattr(B, "write_deck", fake_deck)
    monkeypatch.setattr(B, "run_ccx", fake_ccx)
    with pytest.raises(RuntimeError):
        B.solve_design(midpoint(RANGES_IN), tmp_path, solver="ITERATIVE CHOLESKY", timeout_s=1800.0)
    assert seen == {"solver": "ITERATIVE CHOLESKY", "timeout": 1800.0}


def _patch_pilot(monkeypatch, nominal_svm, study_svm, calls, raise_at=None):
    row = {"id": "pilot-nominal", "error": None, "wall_s": 1.0, "n_nodes": 5, "sigma_vm_max": nominal_svm}
    bd_calls = []

    def fake_build(designs, out, workers=8, image=None, **kw):
        bd_calls.append(kw)
        return out

    monkeypatch.setattr(B, "build_dataset", fake_build)
    monkeypatch.setattr(B, "_read_rows", lambda res: [row])
    vals = iter(study_svm)

    def fake_solve(p, workdir, mesh_size=None, image=None, keep=False, **kw):
        calls.append(kw)
        if raise_at is not None and len(calls) > raise_at:
            raise RuntimeError("boom")
        return {"sigma_vm_max": next(vals), "u_max": 1.0, "n_nodes": 9}

    monkeypatch.setattr(B, "solve_design", fake_solve)
    return bd_calls


def test_pilot_study_only_and_rel(monkeypatch, tmp_path):
    calls: list = []
    bd = _patch_pilot(monkeypatch, 100.0, [100.5, 100.2, 100.1], calls)
    out = B.run_pilot(tmp_path, study_solver="ITERATIVE CHOLESKY", study_timeout_s=1800.0)
    assert len(calls) == 3
    assert all(c == {"solver": "ITERATIVE CHOLESKY", "timeout_s": 1800.0} for c in calls)
    assert bd == [{}]
    assert out["study_solver"] == "ITERATIVE CHOLESKY"
    assert out["rel_svm_study_vs_pilot"] == pytest.approx(0.005)
    assert out["n_ok"] == 1


def test_pilot_default_solver_label(monkeypatch, tmp_path):
    calls: list = []
    _patch_pilot(monkeypatch, 100.0, [100.0, 100.0, 100.0], calls)
    out = B.run_pilot(tmp_path)
    assert out["study_solver"] == "SPOOLES"
    assert out["rel_svm_study_vs_pilot"] == pytest.approx(0.0)


def test_pilot_json_before_study(monkeypatch, tmp_path):
    calls: list = []
    _patch_pilot(monkeypatch, 100.0, [100.0], calls, raise_at=0)
    with pytest.raises(RuntimeError):
        B.run_pilot(tmp_path)
    d = json.loads((tmp_path / "pilot.json").read_text())
    assert set(d) == {"n_ok", "failed_ids", "median_wall_s", "max_wall_s", "max_n_nodes"}
    assert d["n_ok"] == 1


def test_cli_flags(monkeypatch, tmp_path):
    got = {}

    def fake_pilot(out, workers, study_solver=None, study_timeout_s=600.0):
        got.update(solver=study_solver, timeout=study_timeout_s)
        return {}

    monkeypatch.setattr(B, "run_pilot", fake_pilot)
    monkeypatch.setattr(B, "_emit", lambda *a, **k: None)
    argv = ["pilot", "--out", str(tmp_path), "--study-solver", "ITERATIVE CHOLESKY"]
    B.main(argv + ["--study-timeout", "1800"])
    assert got == {"solver": "ITERATIVE CHOLESKY", "timeout": 1800.0}

"""Bracket case pipeline, resumable dataset builder (docker tests use the solver fixtures)."""

import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def test_designs_m2_counts_and_ids():
    from caetrust.data.bracket import designs_m2
    from caetrust.geometry.bracket import RANGES_THIN

    ds = designs_m2()
    assert len(ds) == 450
    ids = [d[0] for d in ds]
    assert len(set(ids)) == 450
    kinds = [d[1] for d in ds]
    assert kinds.count("in") == 400 and kinds.count("thin") == 25 and kinds.count("rotated") == 25
    assert ids[0] == "in-000" and "in-399" in ids and "thin-24" in ids and "rot-24" in ids
    lo, hi = RANGES_THIN["t"]
    assert all(lo <= d[2].t <= hi for d in ds if d[1] == "thin")


def test_pilot_designs():
    from caetrust.data.bracket import pilot_designs

    ds = pilot_designs()
    assert len(ds) == 10 and len({d[0] for d in ds}) == 10
    by = {d[0]: d[2] for d in ds}
    assert by["pilot-thin"].t == 0.0025 and by["pilot-rot"].theta_deg == 45


def test_mesh_design_boundary_sets(solver_image, solver_workdir):
    from caetrust.data.bracket import design_loads, mesh_design
    from caetrust.fem.mesh import mesh_volume
    from caetrust.geometry.bracket import RANGES_IN, midpoint, volume

    p = midpoint(RANGES_IN)
    m = mesh_design(p, solver_workdir, mesh_size=p.t, image=solver_image)
    assert abs(mesh_volume(m) - volume(p)) / volume(p) < 0.01
    assert np.abs(m.nodes[m.node_sets["fixed"]][:, 0]).max() < 1e-9
    assert np.abs(m.nodes[m.node_sets["load"]][:, 0] - p.L).max() < 1e-9
    fixed, forces = design_loads(m, p)
    assert len(fixed) > 0 and forces.shape == (len(m.nodes), 3)


def test_solve_design_cleans_up(solver_image, solver_workdir):
    from caetrust.data.bracket import solve_design
    from caetrust.geometry.bracket import RANGES_IN, midpoint

    p = midpoint(RANGES_IN)
    r = solve_design(p, solver_workdir, mesh_size=p.t, image=solver_image)
    assert np.isfinite(r["sigma_vm_max"]) and 1e6 < r["sigma_vm_max"] < 2e9
    assert 1e-7 < r["u_max"] < 1e-2
    for k in ("n_nodes", "n_elems", "mesh_volume", "mesh_s", "solve_s", "wall_s"):
        assert k in r
    left = {f.suffix for f in solver_workdir.iterdir()}
    assert not left & {".msh", ".inp", ".dat", ".frd"}


def test_build_dataset_resumable(solver_image, solver_workdir):
    from caetrust.data.bracket import build_dataset, load_dataset
    from caetrust.geometry.bracket import RANGES_IN, sample_designs

    ds = [(f"t-{i}", "in", p) for i, p in enumerate(sample_designs(3, RANGES_IN, 5))]
    res = build_dataset(ds, solver_workdir, workers=2, mesh_size=0.006, image=solver_image)
    rows = [json.loads(ln) for ln in res.read_text().splitlines()]
    assert len(rows) == 3 and all(r["error"] is None for r in rows)
    man = json.loads((solver_workdir / "manifest.json").read_text())
    assert man["n_ok"] == 3 and man["n_failed"] == 0 and man["n"] == 3
    before = res.read_bytes()
    build_dataset(ds, solver_workdir, workers=2, mesh_size=0.006, image=solver_image)
    assert res.read_bytes() == before
    d = load_dataset(res)
    assert d["X"].shape == (3, 7) and d["Y"].shape == (3, 2) and d["wall_s"].shape == (3,)
    assert d["ids"] == [f"t-{i}" for i in range(3)] or set(d["ids"]) == {"t-0", "t-1", "t-2"}


def test_rehearse_script(solver_image):
    r = subprocess.run(
        ["bash", str(ROOT / "scripts" / "rehearse.sh")], capture_output=True, text=True, cwd=ROOT, timeout=300
    )
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    assert "REHEARSE OK bracket" in r.stdout

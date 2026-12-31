"""foamToVTK -> AirfRANS dataset format (synthetic tree, no solver)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

NAME = "airFoil2D_SST_25.0_2.0_2.0_4.0_12.0"
N_WALL = 80
BOX = (-2.0, 4.0, -1.5, 1.5, 0.0, 1.0)


def _extrude(tmp_path: Path):
    import pyvista as pv

    from caetrust.data.airfrans import load_case
    from caetrust.data.airfrans_fixture import write_case

    write_case(tmp_path / "fx", NAME, n_wall=N_WALL, outer=6.0)
    internal, aero = load_case(tmp_path / "fx", NAME)
    n = internal.n_points
    xy = np.asarray(internal.points)[:, :2]
    pts = np.vstack([np.column_stack([xy, np.zeros(n)]), np.column_stack([xy, np.ones(n)])])
    cells = []
    for c in range(internal.n_cells):
        q = np.asarray(internal.get_cell(c).point_ids)
        cells.append(np.concatenate([[8], q, q + n]))
    ctype = np.full(internal.n_cells, pv.CellType.HEXAHEDRON, dtype=np.uint8)
    grid = pv.UnstructuredGrid(np.concatenate(cells).astype(np.int64), ctype, pts)
    for k in ("p", "U", "nut"):
        a = np.asarray(internal.point_data[k])
        grid.point_data[k] = np.concatenate([a, a])
    grid.point_data["extra"] = np.zeros(2 * n, dtype=np.float32)
    grid.cell_data["junk"] = np.zeros(grid.n_cells)

    def patch(ring, reverse):
        m = len(ring)
        i = np.arange(m)
        j = (i + 1) % m
        if reverse:  # normal into the body (left of the CCW loop)
            q = np.column_stack([np.full(m, 4), ring[i], ring[i] + n, ring[j] + n, ring[j]])
        else:  # normal away from the body
            q = np.column_stack([np.full(m, 4), ring[i], ring[j], ring[j] + n, ring[i] + n])
        poly = pv.PolyData(pts, faces=q.astype(np.int64).ravel())
        for k in ("p", "U", "nut"):
            poly.point_data[k] = np.asarray(grid.point_data[k])
        return poly.clean(), poly

    aero_poly = patch(np.arange(N_WALL), True)[1]
    free_poly = patch(np.arange(n - N_WALL, n), False)[1]
    vtk = tmp_path / "VTK"
    for t in ("case_20000", "case_10"):
        (vtk / t / "boundary").mkdir(parents=True)
        grid.save(vtk / t / "internal.vtu")
        aero_poly.save(vtk / t / "boundary" / "aerofoil.vtp")
        free_poly.save(vtk / t / "boundary" / "freestream.vtp")
    # the older time dir carries a different (wrong) mesh scale to prove it is ignored
    old = grid.copy()
    old.points = np.asarray(old.points) * 0.5
    old.save(vtk / "case_10" / "internal.vtu")
    return vtk, internal, aero


@pytest.fixture
def built(tmp_path):
    from caetrust.solvers.openfoam_post import to_dataset_format

    vtk, internal, aero = _extrude(tmp_path)
    out = tmp_path / "out"
    paths = to_dataset_format(vtk, out, NAME)
    return paths, internal, aero, vtk, out


def test_files_and_fields(built):
    import pyvista as pv

    from caetrust.data.airfrans import case_paths

    paths, internal, _, _, out = built
    assert paths == case_paths(out, NAME)
    assert all(p.exists() for p in paths.values())
    m = pv.read(paths["internal"])
    assert np.all(np.asarray(m.points)[:, 2] == 0.5)
    assert set(m.point_data.keys()) == {"p", "U", "nut", "implicit_distance"}
    assert set(pv.read(paths["freestream"]).point_data.keys()) == {"p", "U", "nut"}
    assert set(pv.read(paths["aerofoil"]).point_data.keys()) == {"p", "U", "nut", "Normals"}
    assert m.n_points < internal.n_points


def test_crop(built):
    import pyvista as pv

    paths, *_ = built
    m = pv.read(paths["internal"])
    pts = np.asarray(m.points)[:, :2]
    lo, hi = np.array([BOX[0], BOX[2]]), np.array([BOX[1], BOX[3]])
    for c in range(m.n_cells):
        xy = pts[np.asarray(m.get_cell(c).point_ids)]
        assert np.all(xy.max(axis=0) >= lo) and np.all(xy.min(axis=0) <= hi)


def test_normals_and_forces(built):
    import pyvista as pv

    from caetrust.data.airfrans_forces import force_coefficients

    paths, internal, aero, *_ = built
    out_aero = pv.read(paths["aerofoil"])
    nrm = np.asarray(out_aero.point_data["Normals"], dtype=np.float64)
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-6)
    ref = np.asarray(aero.point_data["Normals"], dtype=np.float64)
    ref_xy = {tuple(p): i for i, p in enumerate(np.asarray(aero.points)[:, :2].tolist())}
    order = [ref_xy[tuple(p)] for p in np.asarray(out_aero.points)[:, :2].tolist()]
    r = ref[order]
    cosang = np.clip(np.einsum("ij,ij->i", nrm, r), -1.0, 1.0)
    # geometric (pyvista) vs force-closed fixture normals differ by < 1.5 degrees
    assert np.degrees(np.arccos(cosang)).max() < 1.5
    # into the body: towards the wall centroid
    pts = np.asarray(out_aero.points)
    inward = pts.mean(axis=0) - pts
    assert np.mean(np.einsum("ij,ij->i", nrm, inward) > 0) > 0.95
    m = pv.read(paths["internal"])
    got = force_coefficients(m, out_aero, 25.0, 2.0)
    want = force_coefficients(internal, aero, 25.0, 2.0)
    assert abs(got["cl"] - want["cl"]) <= 0.005
    assert abs(got["cd"] - want["cd"]) / abs(want["cd"]) <= 0.02


def test_missing_patch_raises(tmp_path):
    from caetrust.solvers.openfoam_post import to_dataset_format

    vtk, *_ = _extrude(tmp_path)
    (vtk / "case_20000" / "boundary" / "aerofoil.vtp").unlink()
    with pytest.raises(ValueError, match="aerofoil"):
        to_dataset_format(vtk, tmp_path / "o", NAME)

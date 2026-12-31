"""Force coefficients vs the airfrans library on synthetic NACA fixture cases."""

import numpy as np
import pytest

from caetrust.data.airfrans import NU, RHO, case_paths

N0012_0 = ("airFoil2D_SST_40.0_0.0_0.0_0.0_12.0", 40.0, 0.0)
N2412_6 = ("airFoil2D_SST_50.0_6.0_2.0_4.0_12.0", 50.0, 6.0)
N0012_4 = ("airFoil2D_SST_30.0_4.0_0.0_0.0_12.0", 30.0, 4.0)
KEYS = ("cd", "cdp", "cdv", "cl", "clp", "clv")


def _load(tmp_path, name, **kw):
    import pyvista as pv

    from caetrust.data.airfrans_fixture import write_case

    write_case(tmp_path, name, **kw)
    p = case_paths(tmp_path, name)
    return pv.read(p["internal"]), pv.read(p["aerofoil"])


@pytest.mark.parametrize(
    "case,field",
    [(N0012_0, "flow"), (N2412_6, "flow"), (N0012_4, "linear_p")],
)
def test_matches_airfrans(tmp_path, case, field):
    import airfrans

    from caetrust.data.airfrans_forces import force_coefficients

    name, u, aoa = case
    internal, aerofoil = _load(tmp_path, name, field=field)
    ours = force_coefficients(internal, aerofoil, u, aoa)
    (cd, cdp, cdv), (cl, clp, clv) = airfrans.Simulation(root=str(tmp_path), name=name).force_coefficient(
        reference=True
    )
    ref = dict(zip(KEYS, (cd, cdp, cdv, cl, clp, clv), strict=True))
    assert set(ours) == set(KEYS)
    for k in KEYS:
        assert isinstance(ours[k], float)
        assert ours[k] == pytest.approx(float(ref[k]), rel=1e-9, abs=1e-12)
    assert abs(ours["cdv"]) + abs(ours["clv"]) > 0


def test_uniform_pressure_no_force(tmp_path):
    from caetrust.data.airfrans_forces import force_coefficients

    name, u, aoa = N2412_6
    internal, aerofoil = _load(tmp_path, name, field="uniform_p")
    c = force_coefficients(internal, aerofoil, u, aoa)
    scale = 1000.0 / (0.5 * RHO * u**2)
    assert abs(c["cdp"]) < 1e-9 * scale
    assert abs(c["clp"]) < 1e-9 * scale


def test_linear_pressure_buoyancy(tmp_path):
    from caetrust.data.airfrans_forces import force_coefficients

    name, u, aoa = N0012_0[0], 40.0, 0.0
    internal, aerofoil = _load(tmp_path, name, field="linear_p")
    c = force_coefficients(internal, aerofoil, u, aoa)
    xy = np.asarray(aerofoil.points)[:, :2]
    x, y = xy[:, 0], xy[:, 1]
    area = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    q = 0.5 * RHO * u**2
    assert c["clp"] < 0
    assert c["clp"] * q == pytest.approx(-RHO * 1000.0 * area, rel=0.01)
    assert abs(c["cdp"] * q) < 0.01 * RHO * 1000.0 * area


def test_moved_aerofoil_point_raises(tmp_path):
    from caetrust.data.airfrans_forces import force_coefficients

    name, u, aoa = N0012_0
    internal, aerofoil = _load(tmp_path, name)
    pts = np.array(aerofoil.points)
    pts[10, 0] += 1e-6
    aerofoil.points = pts
    with pytest.raises(ValueError):
        force_coefficients(internal, aerofoil, u, aoa)


def test_fixture_layout_and_positive_areas(tmp_path):
    import json

    import pyvista as pv

    from caetrust.data.airfrans_fixture import write_manifest

    name = N2412_6[0]
    internal, aerofoil = _load(tmp_path, name, n_wall=80, n_layers=12)
    sizes = internal.compute_cell_sizes(length=False, area=True, volume=False)
    assert (np.asarray(sizes.cell_data["Area"]) > 0).all()
    ux = np.asarray(internal.point_data["U"])
    wall = ux[:, 0] == 0
    assert wall.sum() == aerofoil.n_points == 80
    assert (ux[~wall, 0] != 0).all()
    assert np.allclose(aerofoil.point_data["U"], 0)
    nrm = np.asarray(aerofoil.point_data["Normals"])
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1) and np.all(nrm[:, 2] == 0)
    assert np.allclose(np.asarray(aerofoil.points)[:, 2], 0.5)
    fs = pv.read(case_paths(tmp_path, name)["freestream"])
    assert fs.n_points > 0 and "U" in fs.point_data
    for f in case_paths(tmp_path, name).values():
        assert f.stat().st_size < 0.5e6
    write_manifest(tmp_path, {"full_train": [name], "full_test": []})
    assert json.loads((tmp_path / "manifest.json").read_text())["full_train"] == [name]
    assert NU > 0

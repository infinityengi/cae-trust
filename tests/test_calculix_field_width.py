"""ccx reads numeric deck fields as f20.0: every float must fit in 20 characters (I7)."""

import math

import numpy as np
import pytest

VALUES = [
    9.809802566375414e-05,
    -9.809802566375414e-05,
    0.0001961960513275083,
    0.005882806414771812,
    -0.04710380905158111,
    210e9,
    0.3,
    1.2345678901234567e-05,
    1e-300,
    -1.234567890123456e-300,
    -1.7976931348623157e308,
    0.0,
    -0.0,
]

I7_NODES = [
    [0.005765612829543625, 0.0, 0.04711186631195539],
    [0.006, 0.0, 0.04725198757946292],
    [0.006, 0.0, 0.04693802835887093],
    [0.006, 0.0001961960513275083, 0.04709575179120683],
    [0.005882806414771815, 0.0, 0.04718192694570916],
    [0.006, 0.0, 0.04709500796916692],
    [0.005882806414771815, 0.0, 0.04702494733541316],
    [0.005882806414771812, 9.809802566375414e-05, 0.04710380905158111],
    [0.006, 9.809802566375414e-05, 0.04717386968533488],
    [0.006, 9.809802566375414e-05, 0.04701689007503888],
]


def _mesh():
    from caetrust.fem.mesh import TetMesh

    return TetMesh(
        nodes=np.array(I7_NODES, dtype=np.float64),
        elems=np.arange(10, dtype=np.int64)[None, :],
    )


@pytest.mark.parametrize("v", VALUES)
def test_ccx_float_fits_field(v):
    from caetrust.solvers.calculix import ccx_float

    s = ccx_float(v)
    assert len(s) <= 20
    got = float(s[:20])
    if v == 0:
        assert got == 0
    else:
        assert math.isclose(got, v, rel_tol=1e-12)


@pytest.mark.parametrize("v", [float("nan"), float("inf"), float("-inf")])
def test_ccx_float_rejects_nonfinite(v):
    from caetrust.solvers.calculix import ccx_float

    with pytest.raises(ValueError):
        ccx_float(v)


def test_write_deck_fields_within_20(tmp_path):
    from caetrust.solvers.calculix import write_deck

    m = _mesh()
    forces = np.zeros((10, 3))
    forces[3] = [1.2345678901234567e-05, 0.0, -1.0]
    p = tmp_path / "job.inp"
    write_deck(p, m, 210e9, 0.3, np.array([0, 1, 2]), forces)
    lines = p.read_text().splitlines()
    section = None
    coords = []
    for ln in lines:
        if ln.startswith("*"):
            section = ln.split(",")[0].upper()
            continue
        if section == "*NODE":
            fields = [t.strip() for t in ln.split(",")]
            assert all(len(t) <= 20 for t in fields)
            coords.append([float(t[:20]) for t in fields[1:]])
        elif section in ("*ELASTIC", "*CLOAD"):
            assert all(len(t.strip()) <= 20 for t in ln.split(","))
    assert len(coords) == 10
    for got, want in zip(coords, I7_NODES, strict=True):
        for g, w in zip(got, want, strict=True):
            if w == 0:
                assert abs(g) <= 1e-18
            else:
                assert math.isclose(g, w, rel_tol=1e-12)


def test_i7_element_solves(solver_workdir, solver_image):
    from caetrust.solvers.calculix import parse_dat, run_ccx, write_deck

    m = _mesh()
    forces = np.zeros((10, 3))
    forces[3, 2] = -1.0
    write_deck(solver_workdir / "job.inp", m, 210e9, 0.3, np.array([0, 1, 2]), forces)
    run_ccx(solver_workdir, image=solver_image)
    u, _ = parse_dat(solver_workdir / "job.dat", 10, 1)
    assert np.all(np.isfinite(u))

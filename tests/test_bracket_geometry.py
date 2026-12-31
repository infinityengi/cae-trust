import math
import warnings

import numpy as np
import pytest

P = dict(L=0.08, H=0.06, W=0.03, t=0.006, r=0.005, d=0.008, theta_deg=5.0)


def _mk():
    from caetrust.geometry.bracket import BracketParams

    return BracketParams(**P)


def test_array_round_trip():
    from caetrust.geometry.bracket import PARAM_NAMES, BracketParams

    p = _mk()
    a = p.to_array()
    assert a.shape == (7,) and a.dtype == np.float64
    assert list(a) == [P[n] for n in PARAM_NAMES]
    assert BracketParams.from_array(a) == p


def test_volume_hand_value():
    from caetrust.geometry.bracket import volume

    expected = 0.03 * (0.08 * 0.006 + 0.054 * 0.006 + 0.005**2 * (1 - math.pi / 4))
    expected -= math.pi * 0.008**2 / 4 * 0.006
    assert volume(_mk()) == pytest.approx(expected, rel=1e-12)


def test_check_rejects():
    from caetrust.geometry.bracket import BracketParams, check

    check(_mk())
    with pytest.raises(ValueError):
        check(BracketParams(**{**P, "d": 0.03 - 0.008 + 0.001}))
    with pytest.raises(ValueError):
        check(BracketParams(**{**P, "L": 0.006 + 0.005 + 0.008 + 0.008 - 0.001}))
    with pytest.raises(ValueError):
        check(BracketParams(**{**P, "t": -0.001}))
    with pytest.raises(ValueError):
        check(BracketParams(**{**P, "theta_deg": 91.0}))


@pytest.mark.parametrize("name,n", [("RANGES_IN", 400), ("RANGES_THIN", 25), ("RANGES_ROTATED", 25)])
def test_sample_designs(name, n):
    from caetrust.geometry import bracket as b

    ranges = getattr(b, name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds = b.sample_designs(n, ranges, 0)
        ds2 = b.sample_designs(n, ranges, 0)
        ds3 = b.sample_designs(n, ranges, 1)
    assert len(ds) == n
    assert ds == ds2
    assert ds != ds3
    for p in ds:
        b.check(p)
        for k, v in zip(b.PARAM_NAMES, p.to_array(), strict=True):
            lo, hi = ranges[k]
            assert lo <= v <= hi


def test_ranges_and_midpoint():
    from caetrust.geometry import bracket as b

    assert b.RANGES_THIN["t"] == (0.0025, 0.0035)
    assert b.RANGES_ROTATED["theta_deg"] == (30, 45)
    m = b.midpoint(b.RANGES_IN)
    assert m.L == pytest.approx(0.08)
    b.check(m)


def test_load_vector():
    from caetrust.geometry.bracket import load_vector

    assert np.allclose(load_vector(0.0), [0, 0, -200])
    for th in (-15, 7, 45, 90):
        assert np.linalg.norm(load_vector(th)) == pytest.approx(200.0)


def test_bracket_geo():
    from caetrust.geometry.bracket import bracket_geo

    g = bracket_geo(_mk())
    for s in (
        'SetFactory("OpenCASCADE")',
        'Physical Volume("solid")',
        'Physical Surface("fixed")',
        'Physical Surface("load")',
        "Mesh.ElementOrder = 2",
        "Mesh.MshFileVersion = 2.2",
        "BooleanDifference",
        "Extrude",
        f"Mesh.MeshSizeMax = {0.006 / 2!r}",
    ):
        assert s in g
    assert f"Mesh.MeshSizeMax = {0.004!r}" in bracket_geo(_mk(), mesh_size=0.004)

"""AirfRANS point-cloud tensors: features, targets, normaliser, subsample, cache."""

from __future__ import annotations

import numpy as np
import pytest

A = "airFoil2D_SST_50.0_2.0_2.0_4.0_12.0"
B = "airFoil2D_SST_60.0_-3.0_0.0_0.0_10.0"
N_WALL = 40


@pytest.fixture()
def data_dir(tmp_path):
    from caetrust.data.airfrans_fixture import write_case, write_manifest

    d = tmp_path / "data"
    for nm in (A, B):
        write_case(d, nm, n_wall=N_WALL, n_layers=6)
    write_manifest(d, {"full_train": [A, B]})
    return d


def test_shapes_dtypes(data_dir):
    from caetrust.data.airfrans_tensors import FEATURES, TARGETS, case_arrays

    for nm in (A, B):
        X, Y, s = case_arrays(data_dir, nm)
        n = N_WALL * 7
        assert X.shape == (n, len(FEATURES)) and X.dtype == np.float32
        assert Y.shape == (n, len(TARGETS)) and Y.dtype == np.float32
        assert s.shape == (n,) and s.dtype == bool
        assert s.sum() == N_WALL
        assert np.allclose(np.hypot(X[s, 5], X[s, 6]), 1.0, atol=1e-5)
        assert np.all(X[~s, 5:] == 0)
    X, _, _ = case_arrays(data_dir, A)
    assert np.allclose(X[:, 2], 50.0 * np.cos(np.deg2rad(2.0)), rtol=1e-6)
    assert np.allclose(X[:, 3], 50.0 * np.sin(np.deg2rad(2.0)), rtol=1e-6)


def test_normalizer_round_trip_and_train_only(data_dir):
    from caetrust.data.airfrans_tensors import Normalizer, case_arrays

    xa, ya, _ = case_arrays(data_dir, A)
    xb, yb, _ = case_arrays(data_dir, B)
    nz = Normalizer().fit([(xa, ya)])
    assert nz.mean_x.dtype == np.float64
    ref = Normalizer().fit([(xa, ya)])
    np.testing.assert_array_equal(nz.apply_x(xb), ref.apply_x(xb))
    assert not np.allclose(nz.mean_y, Normalizer().fit([(xb, yb)]).mean_y)
    np.testing.assert_allclose(nz.invert_y(nz.apply_y(yb)), yb, atol=1e-5)
    n2 = Normalizer.from_dict(nz.to_dict())
    np.testing.assert_array_equal(n2.std_y, nz.std_y)
    import json

    json.dumps(nz.to_dict())


def test_subsample(data_dir):
    from caetrust.data.airfrans_tensors import case_arrays, subsample

    _, _, s = case_arrays(data_dir, A)
    i1 = subsample(100, 3, s)
    i2 = subsample(100, 3, s)
    i3 = subsample(100, 4, s)
    np.testing.assert_array_equal(i1, i2)
    assert not np.array_equal(i1, i3)
    assert len(i1) == 100 and len(np.unique(i1)) == 100
    assert s[i1].sum() == s.sum()
    assert s[i3].sum() == s.sum()


def test_cache_round_trip(data_dir, tmp_path):
    from caetrust.data.airfrans_tensors import case_arrays, read_cache, write_cache

    out = tmp_path / "cache"
    write_cache(data_dir, [A, B], out)
    assert (out / "cache.json").exists()
    for nm in (A, B):
        got = read_cache(out, nm)
        want = case_arrays(data_dir, nm)
        for g, w in zip(got, want, strict=True):
            assert g.dtype == w.dtype
            np.testing.assert_array_equal(g, w)

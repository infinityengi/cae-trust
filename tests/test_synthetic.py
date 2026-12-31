import numpy as np


def test_shapes_dtypes():
    from caetrust.data.synthetic import make_regression

    ds = make_regression(100, d=4, seed=1)
    assert ds.X.shape == (100, 4) and ds.X.dtype == np.float64
    assert ds.y.shape == (100,) and ds.y.dtype == np.float64
    assert ds.groups.shape == (100,) and np.issubdtype(ds.groups.dtype, np.integer)
    assert ds.groups.min() >= 0 and ds.groups.max() <= 9
    assert ds.noise_std.shape == (100,)


def test_same_seed_identical():
    from caetrust.data.synthetic import make_regression

    a, b = make_regression(50, seed=3), make_regression(50, seed=3)
    assert np.array_equal(a.X, b.X) and np.array_equal(a.y, b.y)


def test_shift_range():
    from caetrust.data.synthetic import make_regression

    ds = make_regression(2000, shift=0.5, seed=0)
    assert ds.X[:, 0].min() >= -0.5 and ds.X[:, 0].max() <= 1.5


def test_noise_formula():
    from caetrust.data.synthetic import make_regression

    ds = make_regression(100, seed=2)
    assert np.allclose(ds.noise_std, 0.1 + 0.4 * np.abs(ds.X[:, 0]))


def test_small_d():
    from caetrust.data.synthetic import make_regression

    ds = make_regression(10, d=2)
    assert ds.X.shape == (10, 2) and np.all(np.isfinite(ds.y))


def test_split_by_group():
    from caetrust.data.synthetic import make_regression, split_by_group

    ds = make_regression(500, seed=4)
    parts = split_by_group(ds.groups, seed=1)
    assert len(parts) == 3
    allidx = np.concatenate(parts)
    assert np.array_equal(np.sort(allidx), np.arange(500))
    sets = [set(ds.groups[p].tolist()) for p in parts]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])

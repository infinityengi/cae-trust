import numpy as np


def _factory(seed):
    from caetrust.models.rff import RFFRidge

    return RFFRidge(n_features=100, seed=seed)


def test_rff_r2():
    from caetrust.data.synthetic import make_regression
    from caetrust.models.rff import RFFRidge

    tr, te = make_regression(2000, seed=0), make_regression(5000, seed=1)
    pred = RFFRidge().fit(tr.X, tr.y).predict(te.X)
    r2 = 1 - np.sum((te.y - pred) ** 2) / np.sum((te.y - te.y.mean()) ** 2)
    assert r2 > 0.8


def test_predict_members_shape():
    from caetrust.data.synthetic import make_regression
    from caetrust.uq.ensemble import fit_bootstrap_ensemble, predict_members

    ds = make_regression(300, seed=0)
    models = fit_bootstrap_ensemble(_factory, ds.X, ds.y, members=4, seed=0)
    assert len(models) == 4
    assert predict_members(models, ds.X[:50]).shape == (4, 50)


def test_aggregate_matches_numpy():
    from caetrust.uq.ensemble import aggregate

    p = np.random.default_rng(0).normal(size=(5, 7))
    m, s = aggregate(p)
    np.testing.assert_allclose(m, p.mean(axis=0))
    np.testing.assert_allclose(s, p.std(axis=0, ddof=1))


def test_single_member_zero_std():
    from caetrust.uq.ensemble import aggregate

    m, s = aggregate(np.ones((1, 6)))
    assert m.shape == (6,)
    assert np.all(s == 0.0) and s.shape == (6,)


def test_propagate_differs_from_mean_field_sum():
    from caetrust.uq.ensemble import aggregate, propagate

    # anti-correlated members: pointwise std is nonzero but the sum is constant
    fields = np.array([[1.0, -1.0, 2.0], [-1.0, 1.0, 2.0]])
    _, std_field = aggregate(fields)
    naive = np.sum(std_field)
    mean, std = propagate(fields, np.sum)
    assert np.isclose(std, 0.0)
    assert naive > 1.0
    assert not np.isclose(std, naive)
    assert np.isclose(mean, 2.0)


def test_same_seed_reproduces():
    from caetrust.data.synthetic import make_regression
    from caetrust.uq.ensemble import fit_bootstrap_ensemble, predict_members

    ds = make_regression(300, seed=0)
    a = predict_members(fit_bootstrap_ensemble(_factory, ds.X, ds.y, 3, seed=2), ds.X)
    b = predict_members(fit_bootstrap_ensemble(_factory, ds.X, ds.y, 3, seed=2), ds.X)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a[0], a[1])

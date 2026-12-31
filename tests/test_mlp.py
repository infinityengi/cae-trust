import numpy as np


def _f(X):
    return np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.5 * X[:, 2] * X[:, 3] - 0.3 * X[:, 4] + 0.1 * X[:, 5]


def _data():
    rng = np.random.default_rng(0)
    Xtr = rng.uniform(0, 1, (200, 7))
    Xte = rng.uniform(0, 1, (2000, 7))
    return Xtr, _f(Xtr), Xte, _f(Xte)


def test_r2():
    from caetrust.models.mlp import MLPRegressor

    Xtr, ytr, Xte, yte = _data()
    p = MLPRegressor().fit(Xtr, ytr).predict(Xte)
    assert p.shape == (2000,) and p.dtype == np.float64
    r2 = 1 - ((p - yte) ** 2).sum() / ((yte - yte.mean()) ** 2).sum()
    assert r2 > 0.9


def test_two_outputs():
    from caetrust.models.mlp import MLPRegressor

    Xtr, ytr, Xte, _ = _data()
    Y = np.stack([ytr, -ytr], axis=1)
    p = MLPRegressor(epochs=200).fit(Xtr, Y).predict(Xte)
    assert p.shape == (2000, 2)


def test_seed():
    from caetrust.models.mlp import MLPRegressor

    Xtr, ytr, Xte, _ = _data()
    a = MLPRegressor(epochs=100, seed=1).fit(Xtr, ytr).predict(Xte)
    b = MLPRegressor(epochs=100, seed=1).fit(Xtr, ytr).predict(Xte)
    c = MLPRegressor(epochs=100, seed=2).fit(Xtr, ytr).predict(Xte)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_ensemble_uncertainty():
    from caetrust.models.mlp import fit_deep_ensemble
    from caetrust.uq.ensemble import aggregate, predict_members

    Xtr, ytr, Xte, _ = _data()
    ms = fit_deep_ensemble(Xtr, ytr, members=3, epochs=1000)
    mean, std = aggregate(predict_members(ms, Xte))
    assert mean.shape == (2000,) and (std > 0).all()
    Xfar = np.random.default_rng(1).uniform(1.5, 2.5, (2000, 7))
    _, sfar = aggregate(predict_members(ms, Xfar))
    assert sfar.mean() > std.mean()

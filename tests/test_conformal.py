import numpy as np
import pytest


def _factory(seed):
    from caetrust.models.rff import RFFRidge

    return RFFRidge(n_features=100, seed=seed)


def _setup(s):
    from caetrust.data.synthetic import make_regression
    from caetrust.uq.ensemble import aggregate, fit_bootstrap_ensemble, predict_members

    tr = make_regression(2000, seed=s)
    ca = make_regression(2000, seed=s + 100)
    te = make_regression(20000, seed=s + 200)
    models = fit_bootstrap_ensemble(_factory, tr.X, tr.y, members=5, seed=s)
    out = [aggregate(predict_members(models, d.X)) for d in (ca, te)]
    return ca, te, out[0], out[1]


def test_quantile_values():
    from caetrust.calib.conformal import conformal_quantile

    assert conformal_quantile(np.arange(1, 10), 0.1) == 9
    assert conformal_quantile(np.arange(1, 6), 0.1) == np.inf
    assert conformal_quantile(np.arange(1, 100), 0.1) == 90


def test_unknown_score():
    from caetrust.calib.conformal import SplitConformal

    with pytest.raises(ValueError):
        SplitConformal(score="bogus")


@pytest.mark.parametrize("score", ["absolute", "normalized"])
@pytest.mark.parametrize("s", [0, 1, 2])
def test_split_coverage(s, score):
    from caetrust.calib.conformal import SplitConformal

    ca, te, (mc, sc), (mt, st) = _setup(s)
    sp = SplitConformal(score=score, alpha=0.1).fit(ca.y, mc, sc)
    lo, hi = sp.predict_interval(mt, st)
    cov = np.mean((te.y >= lo) & (te.y <= hi))
    assert abs(cov - 0.90) < 0.02


def test_normalized_narrower_low_noise():
    from caetrust.calib.conformal import SplitConformal

    widths = {}
    for score in ("absolute", "normalized"):
        w = []
        for s in (0, 1, 2):
            ca, te, (mc, sc), (mt, st) = _setup(s)
            # ensemble std is epistemic and only weakly tracks noise, so use the
            # known noise_std as sigma to test the normalized-score mechanics
            sp = SplitConformal(score=score).fit(ca.y, mc, ca.noise_std)
            lo, hi = sp.predict_interval(mt, te.noise_std)
            m = te.noise_std <= np.quantile(te.noise_std, 0.1)
            w.append(np.mean((hi - lo)[m]))
        widths[score] = np.mean(w)
    assert widths["normalized"] < widths["absolute"]


@pytest.mark.parametrize("s", [0, 1, 2])
def test_cqr_coverage(s):
    from caetrust.calib.conformal import CQR

    ca, te, (mc, sc), (mt, st) = _setup(s)
    cq = CQR(alpha=0.1).fit(ca.y, mc - sc, mc + sc)
    lo, hi = cq.predict_interval(mt - st, mt + st)
    cov = np.mean((te.y >= lo) & (te.y <= hi))
    assert abs(cov - 0.90) < 0.02

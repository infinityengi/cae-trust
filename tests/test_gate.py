import numpy as np


def test_cp_zero_successes():
    from caetrust.gate import clopper_pearson_upper

    assert abs(clopper_pearson_upper(0, 10, 0.95) - (1 - 0.05 ** (1 / 10))) < 1e-6


def test_cp_monotone_and_edges():
    from caetrust.gate import clopper_pearson_upper

    ub = [clopper_pearson_upper(k, 20, 0.9) for k in range(21)]
    assert all(b >= a for a, b in zip(ub, ub[1:], strict=False))
    assert clopper_pearson_upper(20, 20, 0.9) == 1.0
    assert clopper_pearson_upper(0, 0, 0.9) == 1.0


def test_select_threshold_constructed():
    from caetrust.gate import select_threshold

    scores = np.linspace(0.0, 1.0, 1001)
    losses = (scores > 0.5).astype(float)
    t = select_threshold(scores, losses, delta=0.1, eta=0.1)
    assert t <= 0.5
    assert t > 0.0


def test_select_threshold_none():
    from caetrust.gate import select_threshold

    t = select_threshold(np.array([0.1, 0.2]), np.array([1.0, 1.0]), 0.1, 0.1)
    assert t == -np.inf


def test_crc_and_gate():
    from caetrust.gate import Gate, crc_threshold

    scores = np.linspace(0.0, 1.0, 1001)
    losses = (scores > 0.5).astype(float)
    t = crc_threshold(scores, losses, 0.1)
    assert 0.5 <= t <= 0.6
    assert crc_threshold(np.array([0.1]), np.array([1.0]), 0.1) == -np.inf
    m = Gate(0.3).accept(scores)
    assert m.dtype == bool and m.sum() == np.sum(scores <= 0.3)


def test_synthetic_guarantee():
    from caetrust.calib.conformal import SplitConformal
    from caetrust.data.synthetic import make_regression
    from caetrust.gate import Gate, select_threshold
    from caetrust.models.rff import RFFRidge
    from caetrust.uq.ensemble import aggregate, fit_bootstrap_ensemble, predict_members

    def factory(seed):
        return RFFRidge(seed=seed)

    ok = 0
    in_rate, sh_rate = [], []
    for s in range(5):
        tr = make_regression(2000, seed=s, noise=0.25)
        ca = make_regression(2000, seed=s + 100, noise=0.25)
        a = make_regression(10000, seed=s + 200, noise=0.25)
        b = make_regression(10000, shift=0.5, seed=s + 300, noise=0.25)
        models = fit_bootstrap_ensemble(factory, tr.X, tr.y, members=5, seed=s)
        mc, sc = aggregate(predict_members(models, ca.X))
        sp = SplitConformal(score="normalized", alpha=0.1).fit(ca.y, mc, sc)

        def score_loss(mu, sig, y, sp=sp):
            lo, hi = sp.predict_interval(mu, sig)
            return (hi - lo) / 2, (np.abs(y - mu) > 0.2).astype(float)

        sc_ca, l_ca = score_loss(mc, sc, ca.y)
        tau = select_threshold(sc_ca, l_ca, delta=0.1, eta=0.05)
        g = Gate(tau)
        mu_t, sg_t = [], []
        for d in (a, b):
            m, sg = aggregate(predict_members(models, d.X))
            mu_t.append(m)
            sg_t.append(sg)
        mu, sg = np.concatenate(mu_t), np.concatenate(sg_t)
        y = np.concatenate([a.y, b.y])
        st, lt = score_loss(mu, sg, y)
        acc = g.accept(st)
        assert acc.mean() > 0
        if lt[acc].mean() <= 0.1:
            ok += 1
        n_in = len(a.y)
        in_rate.append(acc[:n_in].mean())
        sh_rate.append(acc[n_in:].mean())
    assert ok >= 4
    assert np.mean(in_rate) > np.mean(sh_rate)

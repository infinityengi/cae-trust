import math

import numpy as np


def test_min_accept_count_values():
    from caetrust.gate import min_accept_count

    assert min_accept_count(0.1, 0.05) == 29
    assert min_accept_count(0.05, 0.05) == 59


def test_all_zero_losses_accepts_all():
    from caetrust.gate import select_threshold

    scores = np.arange(100, dtype=float)
    losses = np.zeros(100)
    assert select_threshold(scores, losses, 0.1, 0.05) == 99.0
    assert select_threshold(scores, losses, 0.1, 0.05, min_accept=1) == -math.inf


def test_half_losses_threshold_bounds():
    from caetrust.gate import select_threshold

    scores = np.arange(100, dtype=float)
    losses = (scores >= 50).astype(float)
    t = select_threshold(scores, losses, 0.1, 0.05)
    n_acc = int((scores <= t).sum())
    assert 30 <= n_acc <= 50


def test_large_n_unchanged():
    from caetrust.gate import select_threshold

    rng = np.random.default_rng(0)
    s = rng.uniform(size=2000)
    loss = (rng.uniform(size=2000) < 0.3 * s).astype(float)
    assert select_threshold(s, loss, 0.1, 0.05) == select_threshold(s, loss, 0.1, 0.05, min_accept=1)


def test_validity_by_simulation():
    from caetrust.gate import select_threshold

    rng = np.random.default_rng(1)
    bad = 0
    trials = 500
    for _ in range(trials):
        s = rng.uniform(size=100)
        loss = (rng.uniform(size=100) < 0.3 * s).astype(float)
        if select_threshold(s, loss, 0.1, 0.05) > 2 / 3:
            bad += 1
    assert bad / trials <= 0.08

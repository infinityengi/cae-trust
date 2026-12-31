import numpy as np
import pytest


def test_coverage_and_width():
    from caetrust.metrics import coverage, mean_width

    y = np.array([1.0, 2.0, 3.0, 4.0])
    lo = np.array([0.0, 2.5, 2.0, 4.5])
    hi = np.array([2.0, 3.0, 4.0, 5.0])
    assert coverage(y, lo, hi) == 0.5
    assert mean_width(lo, hi) == pytest.approx((2 + 0.5 + 2 + 0.5) / 4)


def test_spearman():
    from caetrust.metrics import spearman

    x = np.array([1.0, 5.0, 2.0, 9.0])
    assert spearman(x, 2 * x) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)
    assert spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(4.5 / np.sqrt(22.5))
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))


def test_sparsification_and_ause():
    from caetrust.metrics import ause, sparsification

    err = np.arange(1.0, 21.0)
    fr, by_unc, oracle = sparsification(err, err, n_points=20)
    assert fr[0] == 0.0 and fr[-1] == pytest.approx(0.95)
    assert by_unc[0] == pytest.approx(err.mean())
    np.testing.assert_allclose(by_unc, oracle)
    assert ause(err, err) == pytest.approx(0.0)
    assert ause(err, -err) > 0


def test_risk_coverage_aurc():
    from caetrust.metrics import aurc, risk_coverage

    cov, risk = risk_coverage([0, 1, 0, 1], [1, 4, 2, 3])
    np.testing.assert_allclose(cov, [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(risk, [0, 0, 1 / 3, 1 / 2])
    assert aurc([0, 1, 0, 1], [1, 4, 2, 3]) == pytest.approx((1 / 3 + 1 / 2) / 4)


def test_ood_auroc():
    from caetrust.metrics import ood_auroc

    assert ood_auroc([0, 1], [2, 3]) == 1.0
    assert ood_auroc([1, 2, 3], [1, 2, 3]) == 0.5
    assert ood_auroc([2, 3], [0, 1]) == 0.0

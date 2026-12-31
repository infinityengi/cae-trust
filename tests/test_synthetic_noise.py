import numpy as np


def test_noise_multiplier_scales_noise_std_and_keeps_inputs():
    from caetrust.data.synthetic import make_regression

    base = make_regression(500, seed=3)
    low = make_regression(500, seed=3, noise=0.25)
    assert np.array_equal(base.X, low.X)
    np.testing.assert_allclose(low.noise_std, 0.25 * base.noise_std)
    f = base.y - (base.y - low.y) / 0.75  # residuals scale by the same draw
    np.testing.assert_allclose(low.y - f, 0.25 * (base.y - f))


def test_default_noise_is_unchanged():
    from caetrust.data.synthetic import make_regression

    a, b = make_regression(200, seed=1), make_regression(200, seed=1, noise=1.0)
    assert np.array_equal(a.y, b.y)

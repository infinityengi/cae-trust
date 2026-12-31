import numpy as np
import pytest


def test_naca0012():
    from caetrust.geometry.naca import naca4

    p = naca4("0012", n=200)
    assert p.shape == (399, 2)
    upper, lower = p[:200], p[199:]
    assert (upper[:, 1].max() - lower[:, 1].min()) == pytest.approx(0.12, abs=2e-3)
    # symmetry
    assert np.allclose(upper[::-1, 1], -lower[:, 1], atol=1e-9)
    assert np.allclose(upper[::-1, 0], lower[:, 0], atol=1e-9)


def test_naca2412_camber():
    from caetrust.geometry.naca import naca4

    p = naca4("2412")
    assert ((p[:200, 1][::-1] + p[199:, 1]) / 2).mean() > 0


@pytest.mark.parametrize("code", ["12", "abcd", "00123", ""])
def test_invalid(code):
    from caetrust.geometry.naca import naca4

    with pytest.raises(ValueError):
        naca4(code)

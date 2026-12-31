import json
from pathlib import Path

import numpy as np
import pytest

from caetrust.airfrans_regression import GP, check_training_names, member_predictions, shape_features
from caetrust.geometry.naca import naca4

ROOT = Path(__file__).resolve().parents[1]


def _designs(n, seed):
    x = np.random.default_rng(seed).uniform(-1, 1, (n, 3))
    return x, np.column_stack([2 * x[:, 0] + 0.3 * np.sin(3 * x[:, 1]), np.exp(-4 + 0.3 * x[:, 0] ** 2)])


def test_gp_beats_a_linear_fit_on_a_curved_function():
    x, y = _designs(150, 0)
    xn, yn = _designs(80, 1)
    err = np.abs(GP().fit(x, y[:, 0]).predict(xn) - yn[:, 0]).max()
    a = np.column_stack([x, np.ones(len(x))])
    lin = np.column_stack([xn, np.ones(len(xn))]) @ np.linalg.lstsq(a, y[:, 0], rcond=None)[0]
    assert err < 0.02 < np.abs(lin - yn[:, 0]).max()


def test_shape_features_recover_naca_camber_and_thickness():
    xy = naca4("2412", 400)
    upper = np.arange(len(xy)) < 400
    f = shape_features(xy, np.where(upper, 1.0, -1.0))
    assert f[-1] == pytest.approx(0.12, abs=2e-3)
    assert f[2] == pytest.approx(0.02 / 0.36 * (0.2 + 0.8 * 0.5 - 0.25), abs=1e-3)
    flipped = shape_features(xy * [1, -1], np.where(upper, -1.0, 1.0))
    assert np.allclose(flipped[:-1], -np.array(f[:-1])) and flipped[-1] == pytest.approx(f[-1])


def test_members_differ_and_spread_grows_outside_the_training_range():
    x, y = _designs(80, 0)
    inside, outside = np.zeros((1, 3)), np.array([[0.0, 4.0, 4.0]])
    p = member_predictions(x, y, np.vstack([inside, outside]), seeds=1, members=3)
    assert p.shape == (1, 3, 2, 2) and (p[..., 1] > 0).all()
    spread = p[0, :, :, 0].std(axis=0, ddof=1)
    assert 0 < spread[0] < spread[1]


def test_training_list_must_be_the_recorded_one_without_shared_airfoils():
    train = json.loads((ROOT / "manifests" / "airfrans-m5-train.json").read_text())
    splits = json.loads((ROOT / "manifests" / "airfrans-m5-splits.json").read_text())
    held_out = splits["101"]["test"] + splits["101"]["calib"]
    check_training_names(train, held_out)
    with pytest.raises(ValueError, match="recorded"):
        check_training_names(train[:-1], held_out)
    speed, angle, *digits = train[0].removeprefix("airFoil2D_SST_").split("_")
    same_airfoil = "_".join(["airFoil2D_SST", str(float(speed) + 1), angle, *digits])
    with pytest.raises(ValueError, match="airfoil"):
        check_training_names(train, [*held_out, same_airfoil])

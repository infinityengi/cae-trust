"""AirfRANS metrics on synthetic fixture cases (CPU, no dataset)."""

import numpy as np

NAMES = [
    "airFoil2D_SST_40.0_0.0_0.0_0.0_12.0",
    "airFoil2D_SST_50.0_6.0_2.0_4.0_12.0",
    "airFoil2D_SST_30.0_4.0_0.0_0.0_12.0",
    "airFoil2D_SST_45.0_-3.0_0.0_0.0_9.0",
]


def _setup(tmp_path):
    from caetrust.data.airfrans_fixture import write_case, write_manifest
    from caetrust.data.airfrans_tensors import Normalizer, case_arrays

    for n in NAMES:
        write_case(tmp_path, n)
    write_manifest(tmp_path, {"full_train": NAMES})
    arrs = [case_arrays(tmp_path, n) for n in NAMES]
    norm = Normalizer().fit([(x, y) for x, y, _ in arrs])
    return norm, arrs


def _cycling(values):
    state = {"i": 0}

    def fn(x):
        out = values[state["i"] % len(values)]
        state["i"] += 1
        return out

    return fn


def test_perfect_prediction(tmp_path):
    from caetrust.train.airfrans_eval import evaluate

    norm, arrs = _setup(tmp_path)
    yn = [(y.astype(np.float64) - norm.mean_y) / norm.std_y for _, y, _ in arrs]
    res = evaluate(_cycling(yn), norm, tmp_path, NAMES)
    assert res["volume"] < 1e-12 and res["surface"] < 1e-12
    assert abs(res["rho_l"] - 1.0) < 1e-9
    assert res["cl_rel_err"] < 1e-9
    assert len(res["cl_pred"]) == len(res["cl_true"]) == len(res["cd_pred"]) == 4


def test_noisy_prediction(tmp_path):
    from caetrust.train.airfrans_eval import evaluate

    norm, arrs = _setup(tmp_path)
    rng = np.random.default_rng(0)
    yn = [
        ((y.astype(np.float64) - norm.mean_y) / norm.std_y + 0.1 * rng.standard_normal(y.shape))
        for _, y, _ in arrs
    ]
    res = evaluate(_cycling(yn), norm, tmp_path, NAMES)
    assert 0.005 < res["volume"] < 0.02


def test_field_mse_separates_surface():
    from caetrust.train.airfrans_eval import field_mse

    surface = np.array([True, True, False, False, False])
    true = np.zeros((5, 4))
    pred = true.copy()
    pred[0, 0] = 2.0
    r = field_mse(pred, true, surface)
    assert r["volume"] == 0.0
    assert abs(r["surface"] - 4.0 / 8) < 1e-12

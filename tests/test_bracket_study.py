import json

import numpy as np
import pytest

from caetrust import bracket_study as bs


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    from caetrust.bracket_demo import synthetic_bracket_dataset

    d = tmp_path_factory.mktemp("bs")
    synthetic_bracket_dataset(d, n_in=240, n_thin=15, n_rot=15)
    return bs.run_study(d, seeds=2, splits=2, epochs=400, B=100)


def test_json_is_strict_and_has_every_run(study):
    json.dumps(study, allow_nan=False)
    assert {(r["training_seed"], r["split_seed"]) for r in study["runs"]} == {(0, 0), (1, 0), (0, 1), (1, 1)}


def test_baselines_bound_the_gate(study):
    s = study["summary"]
    assert s["always_solve"]["accept_rate_all"]["mean"] == 0
    assert s["always_solve"]["hours_saved"]["k1"]["mean"] == 0
    assert s["never_solve"]["accept_rate_all"]["mean"] == 1
    assert s["never_solve"]["final_violation_rate"]["mean"] >= s["ensemble"]["final_violation_rate"]["mean"]


def test_constant_score_gate_is_all_or_nothing(study):
    for r in study["runs"]:
        for name in ("single", "ensemble_absolute"):
            assert r["methods"][name]["all"]["accept_rate"] in (0.0, 1.0)


def test_threshold_ignores_evaluation_designs():
    rng = np.random.default_rng(0)
    ylog = rng.normal(size=100)
    sd = rng.uniform(0.002, 0.05, 100)
    mu = ylog + sd * rng.normal(size=100)
    a = bs.gate(ylog, np.exp(ylog), mu, sd, mu[:5], sd[:5])
    b = bs.gate(ylog, np.exp(ylog), mu, sd, mu[:5] + 9, sd[:5] * 50)
    assert a["tau"] == b["tau"] and np.isfinite(a["tau"])
    assert not b["accept"].any()


def test_bootstrap_shares_draws_between_runs():
    idx = np.arange(40)
    run = (idx, idx < 20, np.zeros(40, bool), {"test": idx})
    one = bs._bootstrap({"m": [run]}, 40, [idx], 200, 0)["m"]["accept_rate_test"]
    same = bs._bootstrap({"m": [run] * 5}, 40, [idx], 200, 0)["m"]["accept_rate_test"]
    assert one == pytest.approx(same)  # repeating a run adds no information
    assert one[0] < 0.5 < one[1]


def test_figure_payload_matches_gate(study):
    f = study["figures"]
    d = f["designs"]
    assert d["accept"] == [f["tau"] is not None and s <= f["tau"] for s in d["score"]]
    assert len(f["calibration"]["thin"]) == len(f["calibration"]["nominal"])


def test_hours_charge_each_design_its_own_solve_time():
    h = bs._hours(np.array([True, False, True]), np.array([1.0, 5.0, 2.0]), 0.0, 0.5, "ensemble")
    assert h == {"excl_training": 3.0, "k1": 2.5, "k10": 2.95}


def test_dataset_order_does_not_depend_on_completion_order(tmp_path):
    from caetrust.bracket_demo import synthetic_bracket_dataset
    from caetrust.data.bracket import load_dataset

    synthetic_bracket_dataset(tmp_path, n_in=20, n_thin=3, n_rot=3)
    path = tmp_path / "results.jsonl"
    a = load_dataset(path)
    path.write_text("\n".join(reversed(path.read_text().splitlines())) + "\n")
    b = load_dataset(path)
    assert a["ids"] == b["ids"]
    np.testing.assert_array_equal(a["X"], b["X"])

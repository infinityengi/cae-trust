import json
from dataclasses import replace

import numpy as np
import pytest

from caetrust import study

COSTS = study.Costs(solver_h=0.5, surrogate_h=0.001, train_h=10.0)


def test_resplit_is_disjoint_seeded_and_sized():
    pool = np.arange(400)
    t1, c1 = study.resplit(pool, seed=3)
    t2, c2 = study.resplit(pool, seed=3)
    assert len(t1) == 200 and len(c1) == 200 and not set(t1) & set(c1)
    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_array_equal(c1, c2)
    assert not np.array_equal(t1, study.resplit(pool, seed=4)[0])
    with pytest.raises(ValueError, match="pool"):
        study.resplit(np.arange(300), seed=0)


def test_study_data_rejects_bad_input(tmp_path):
    d = study.synthetic_data(n_pool=60, n_shift=4, seeds=1)
    bad = d.members.copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        study.StudyData(d.names, d.family, d.shift, d.y, bad)
    names = d.names.copy()
    names[1] = names[0]
    with pytest.raises(ValueError, match="duplicate"):
        study.StudyData(names, d.family, d.shift, d.y, d.members)
    with pytest.raises(ValueError, match="members"):
        study.StudyData(d.names, d.family, d.shift, d.y, d.members[0])
    d.save(tmp_path / "p.npz")
    back = study.StudyData.load(tmp_path / "p.npz")
    np.testing.assert_array_equal(back.members, d.members)
    assert back.names.tolist() == d.names.tolist()


def _heteroscedastic(n, seed=0, err_scale=1.0):
    rng = np.random.default_rng(seed)
    sig = rng.uniform(0.001, 0.03, n)
    y = np.zeros((n, 2))
    mu = np.column_stack([err_scale * sig * rng.standard_normal(n), np.zeros(n)])
    return y, mu, np.column_stack([sig, sig])


def test_gate_accepts_low_sigma_and_bounds_risk_with_confidence():
    # LTT guarantees P(conditional risk > delta) <= eta, so check the failure frequency, not one draw.
    reps, fails = 200, 0
    for rep in range(reps):
        y, mu, sg = _heteroscedastic(21000, seed=rep)
        c, e = slice(0, 1000), slice(1000, None)
        g = study.gate(y[c], mu[c], sg[c], mu[e], sg[e])
        assert g["support"] == "ok" and 0 < g["accept"].mean() < 1
        assert sg[e][g["accept"], 0].max() <= sg[e][~g["accept"], 0].min()
        err = np.abs(mu[e][:, 0])
        fails += (err[g["accept"]] > study.EPS).mean() > study.DELTA
    assert fails / reps <= study.ETA + 0.03


def test_gate_small_calibration_is_insufficient_and_defers_all():
    y, mu, sg = _heteroscedastic(300)
    g = study.gate(y[:25], mu[:25], sg[:25], mu[25:], sg[25:])
    assert g["support"] == "insufficient" and g["n_min"] == 59
    assert not g["accept"].any()


def test_gate_defers_all_when_no_candidate_passes():
    y, mu, sg = _heteroscedastic(600, err_scale=50.0)
    g = study.gate(y[:300], mu[:300], sg[:300], mu[300:], sg[300:])
    assert g["support"] == "none_passed" and not g["accept"].any()


def test_absolute_score_is_all_or_nothing():
    y, mu, sg = _heteroscedastic(600)
    g = study.gate(y[:300], mu[:300], None, mu[300:], None, score="absolute")
    assert g["accept"].all() or not g["accept"].any()
    with pytest.raises(ValueError, match="spread"):
        study.gate(y[:300], mu[:300], None, mu[300:], None)


def test_outcome_costs_and_undefined_accepted_metrics():
    y = np.zeros((4, 2))
    mu = np.column_stack([[0.0, 0.01, 0.05, 0.0], np.zeros(4)])
    o = study.outcome(y, mu, np.array([1, 1, 0, 0], bool), COSTS)
    assert o["accept_rate"] == 0.5 and o["risk"] == 0.0 and o["p95_abs_dcl"] <= 0.01
    assert o["hours_saved"]["no_training"] == pytest.approx(2 * 0.5 - 4 * 0.001)
    assert o["hours_saved"]["K1"] == pytest.approx(2 * 0.5 - 4 * 0.001 - 10.0)
    assert o["hours_saved"]["K10"] == pytest.approx(2 * 0.5 - 4 * 0.001 - 1.0)
    none = study.outcome(y, mu, np.zeros(4, bool), COSTS, surrogate=False)
    assert none["risk"] is None and none["p95_abs_dcl"] is None
    assert none["hours_saved"] == {"no_training": 0.0, "K1": 0.0, "K10": 0.0}


def test_bootstrap_resamples_are_paired_across_methods():
    err = np.linspace(0.0, 0.04, 100)
    acc = err < 0.03
    reps = study.bootstrap({"a": (err, acc), "b": (err, acc.copy())}, COSTS, B=200, seed=1)
    for k in reps["a"]:
        np.testing.assert_array_equal(reps["a"][k], reps["b"][k])
    lo, hi = study.ci(reps["a"]["accept_rate"])
    assert lo <= acc.mean() <= hi
    p95 = reps["a"]["p95_abs_dcl"]
    assert np.all((p95 >= 0.0) & (p95 <= 0.03))


def test_weighted_p95_matches_percentile_of_expanded_multiset():
    rng = np.random.default_rng(5)
    e = rng.random(37)
    w = rng.integers(0, 4, size=(50, 37))
    w[0] = 0
    got = study._weighted_p95(e, w)
    assert np.isnan(got[0])
    want = [np.percentile(np.repeat(e, row), 95) for row in w[1:]]
    np.testing.assert_allclose(got[1:], want, rtol=0, atol=1e-12)


def _design_set(members, n_pool=400, n_shift=20, seed=0):
    rng = np.random.default_rng(seed)
    n = n_pool + n_shift
    shift = np.arange(n) >= n_pool
    y = np.column_stack([rng.uniform(0.0, 1.0, n), rng.uniform(0.01, 0.05, n)])
    names = np.array([f"d{i}" for i in range(n)])
    return study.StudyData(names, np.where(shift, "naca5", "naca4"), shift, y, y + members(rng, n))


def test_member_subsets_bootstrap_their_own_predictions():
    def members(rng, n):
        good = 0.002 * rng.standard_normal((1, 5, n, 2))
        return np.concatenate([good, 1.0 + 0.002 * rng.standard_normal((1, 3, n, 2))], axis=1)

    s = study.run_study(_design_set(members), COSTS, splits=1, B=50)["summary"]["members_5"]
    assert s["test"]["risk"]["mean"] == 0.0
    assert s["test_ci"]["risk"] == [0.0, 0.0]


def test_bootstrap_ci_is_not_narrowed_by_repeating_identical_seeds():
    d1 = study.synthetic_data(seeds=1)
    d3 = study.StudyData(d1.names, d1.family, d1.shift, d1.y, np.repeat(d1.members, 3, axis=0))
    one = study.run_study(d1, COSTS, B=200)["summary"]["never_solve"]["test_ci"]
    three = study.run_study(d3, COSTS, B=200)["summary"]["never_solve"]["test_ci"]
    for k in ("accept_rate", "risk", "p95_abs_dcl"):
        assert three[k] == pytest.approx(one[k])


def test_run_study_synthetic_end_to_end():
    res = study.run_study(study.synthetic_data(), study.SYNTHETIC_COSTS, B=100)
    assert len(res["runs"]) == 15
    h = res["headline"]
    assert h["method"] == "ensemble" and h["eps"] == 0.02
    assert 0 < h["accept_rate"]["mean"] < 1
    assert h["shift_defer_rate"]["mean"] > 1 - h["accept_rate"]["mean"]
    s = res["summary"]
    assert s["cal_25"]["support"] == {"insufficient": 15}
    assert s["cal_25"]["test"]["accept_rate"]["mean"] == 0.0
    assert s["cal_25"]["test"]["p95_abs_dcl"]["undefined"] == 15
    assert s["always_solve"]["test"]["hours_saved"]["K1"]["mean"] == 0.0
    assert s["never_solve"]["test"]["accept_rate"]["mean"] == 1.0
    assert {"ensemble_absolute", "single", "raw_sigma", "members_1", "members_3", "per_family"} <= set(s)
    assert s["members_1"]["score"] == "absolute"
    json.dumps(res, allow_nan=False)


def test_cli_synthetic_writes_study_and_valid_rows(tmp_path):
    from caetrust.store.leaderboard import _missing, read_rows

    assert study.main(["--synthetic", "--out", str(tmp_path), "--bootstrap", "50"]) == 0
    res = json.loads((tmp_path / "m5-study.json").read_text())
    assert res["dataset"] == "synthetic" and res["costs"]["measured"] is False
    assert set(res["figures"]) == {"F2", "F3", "F4", "F5", "F6"}
    rows = read_rows(tmp_path / "leaderboard.jsonl")
    assert len(rows) == len(res["summary"]) and not any(_missing(r) for r in rows)
    assert study.main(["--synthetic", "--out", str(tmp_path), "--bootstrap", "50"]) == 0
    assert len(read_rows(tmp_path / "leaderboard.jsonl")) == len(rows)


def test_recorded_splits_are_used_and_checked():
    d = study.synthetic_data(n_pool=400, n_shift=4, seeds=1)
    n = d.names.tolist()
    spec = {"101": {"test": n[200:400], "calib": n[199::-1]}}
    got = study.named_splits(d, spec)
    np.testing.assert_array_equal(got[101][1], np.arange(199, -1, -1))
    res = study.run_study(d, COSTS, B=20, resplits=got)
    assert [r["split_seed"] for r in res["runs"]] == [101] and res["protocol"]["splits"] == 1
    assert res["figures"]["F2"]["names"][:200] == n[200:400]
    for bad in (n[199:399], n[204:404]):  # overlaps calibration; contains shifted designs
        with pytest.raises(ValueError, match="split 101"):
            study.named_splits(d, {"101": {"test": bad, "calib": n[:200]}})


def test_recorded_splits_reject_one_airfoil_on_both_sides():
    base = study.synthetic_data(seed=0)
    a, b = "airFoil2D_SST_40.0_1.0_2.0_4.0_12.0", "airFoil2D_SST_60.0_5.0_2.0_4.0_12.0"
    names = base.names.copy().astype("<U60")
    i, j = np.flatnonzero(~base.shift)[:2]
    names[i], names[j] = a, b
    data = replace(base, names=names)
    with pytest.raises(ValueError, match="airfoil"):
        study.named_splits(data, {"1": {"test": [a], "calib": [b]}})


def test_airfoil_predictions_need_recorded_splits(tmp_path):
    base = study.synthetic_data(seed=0)
    names = np.array([f"airFoil2D_SST_{30 + i / 100:.2f}_1.0_2.0_4.0_12.0" for i in range(len(base.names))])
    replace(base, names=names).save(tmp_path / "p.npz")
    (tmp_path / "c.json").write_text(
        json.dumps({"solver_h": 1, "surrogate_h": 0, "train_h": 0, "measured": True, "note": ""})
    )
    args = [
        "--predictions",
        str(tmp_path / "p.npz"),
        "--costs",
        str(tmp_path / "c.json"),
        "--out",
        str(tmp_path / "o"),
    ]
    with pytest.raises(SystemExit):
        study.main([*args, "--bootstrap", "10"])
    assert not (tmp_path / "o").exists()

"""Ensemble evaluation: member record checks, single-pass metrics and the recorded M5 re-splits."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "workstation" / "evaluate_ensembles.py"


@pytest.fixture(scope="module")
def script():
    s = importlib.util.spec_from_file_location("evaluate_ensembles", SCRIPT)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def _member(root, i, *, seed=None, epochs=3, complete=True, dirty=False, lr=0.1, blob=None):
    d = root / f"member_{i}"
    d.mkdir(parents=True)
    seed = i if seed is None else seed
    ident = {"seed": seed, "lr": lr, "names_sha256": "n", "config_sha256": f"c{seed}"}
    (d / "JOB.json").write_text(json.dumps({"identity": ident, "git_sha": "g", "dirty": dirty}))
    (d / "RESULT.json").write_text(json.dumps({"complete": complete, "revision": {"dirty": dirty}}))
    summary = {
        "epochs_done": epochs, "epochs_target": 3, "final_train_loss": 0.1, "wall_s": 2.0,
        "cfg": {"seed": seed},
    }  # fmt: skip
    (d / "SUMMARY.json").write_text(json.dumps(summary))
    (d / "last.pt").write_bytes(blob or f"w{i}".encode())


def test_member_records_accepts_a_complete_ensemble(tmp_path):
    from caetrust.train.ensemble_run import member_records

    for i in range(2):
        _member(tmp_path, i)
    entries, problems = member_records(tmp_path, [0, 1], epochs=3, names_sha256="n")
    assert problems == [] and [e["seed"] for e in entries] == [0, 1]


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"epochs": 2}, "not complete"),
        ({"complete": False}, "not complete"),
        ({"seed": 7}, "seed differs"),
        ({"dirty": True}, "dirty"),
        ({"lr": 0.2}, "configuration differs"),
        ({"blob": b"w0"}, "share one checkpoint"),
    ],
)
def test_member_records_reports_a_bad_member(tmp_path, kw, message):
    from caetrust.train.ensemble_run import member_records

    _member(tmp_path, 0)
    _member(tmp_path, 1, **kw)
    _, problems = member_records(tmp_path, [0, 1], epochs=3, names_sha256="n")
    assert any(message in p for p in problems)


def test_member_records_reports_missing_member_and_other_cases(tmp_path):
    from caetrust.train.ensemble_run import member_records

    _member(tmp_path, 0)
    _, problems = member_records(tmp_path, [0, 1], epochs=3, names_sha256="other")
    assert "member_0: trained on other cases" in problems
    assert any(p.startswith("member_1: records unreadable") for p in problems)


def test_single_pass_matches_the_reference_evaluator(tmp_path):
    from caetrust.data.airfrans_fixture import write_case, write_manifest
    from caetrust.data.airfrans_tensors import Normalizer, case_arrays
    from caetrust.train.airfrans_eval import evaluate
    from caetrust.train.ensemble_run import aggregate, coefficients, evaluate_case

    names = ["airFoil2D_SST_40.0_0.0_0.0_0.0_12.0", "airFoil2D_SST_50.0_6.0_2.0_4.0_12.0",
             "airFoil2D_SST_45.0_-3.0_0.0_0.0_9.0"]  # fmt: skip
    for n in names:
        write_case(tmp_path, n)
    write_manifest(tmp_path, {"full_train": names})
    norm = Normalizer().fit([case_arrays(tmp_path, n)[:2] for n in names])

    class Fake:
        normalizer = norm

        def predict_normalised(self, x):
            return np.stack([0.5 * x[:, :4] + k * x[:, 1:5] for k in (0.1, 0.3)])

    fake = Fake()
    rows = [evaluate_case([fake], tmp_path, n) for n in names]
    for pick, fn in (
        (lambda r: r["ensembles"][0]["members"][1], lambda x: fake.predict_normalised(x)[1]),
        (lambda r: r["ensembles"][0]["mean"], lambda x: fake.predict_normalised(x).mean(axis=0)),
    ):
        want, got = evaluate(fn, norm, tmp_path, names), aggregate(rows, pick)
        for k in ("volume", "surface", "cl_rel_err", "rho_l", "rho_d"):
            assert got[k] == pytest.approx(want[k], rel=1e-9)
    assert coefficients(rows, 0).shape == (2, 3, 2)


def test_m5_splits_are_disjoint_and_calibration_prefix_is_not_sorted(script):
    names = [f"airFoil2D_SST_{40 + i * 0.1:.3f}_1.000_{1 + i * 0.01:.3f}_4.000_10.000" for i in range(80)]
    roles = {"train": names[:20], "calib": names[20:50], "test": names[50:70], "shift": names[70:]}
    splits = script.m5_splits(roles, seeds=(101, 102))
    assert splits == script.m5_splits(roles, seeds=(101, 102))
    for s in splits.values():
        assert set(s["calib"]) | set(s["test"]) == set(names[20:70]) and not set(s["calib"]) & set(s["test"])
        assert s["calib"] != sorted(s["calib"])
    assert set(splits["101"]["test"]) != set(splits["102"]["test"])


def test_solver_cost_uses_one_host_type(script):
    rows = [
        {"wall_s": w, "host": {"cpu_model": c}} for w, c in ((9000, "slow"), (3600, "fast"), (7200, "fast"))
    ]
    hours, note = script.solver_cost({"rows": rows})
    assert hours == pytest.approx(1.5) and "not solved again" in note


def test_member_records_reports_an_extra_checkpoint(tmp_path):
    from caetrust.train.ensemble_run import member_records

    for i in range(3):
        _member(tmp_path, i)
    _, problems = member_records(tmp_path, [0, 1], epochs=3, names_sha256="n")
    assert any("member_2" in p for p in problems)

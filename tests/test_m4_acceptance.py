import json
import math
import re
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"
ENSEMBLE = json.loads((RESULTS / "transolver-ensemble.json").read_text())
TRAINING = json.loads((RESULTS / "airfrans-training.json").read_text())
STUDY = json.loads((RESULTS / "m5-study.json").read_text())
FOLLOW_UP = json.loads((RESULTS / "airfrans-gp-study.json").read_text())


def test_ensemble_is_five_distinct_full_length_members():
    rows = ENSEMBLE["members"]
    assert len(rows) == 5
    assert len({r["seed"] for r in rows}) == len({r["last_pt_sha256"] for r in rows}) == 5
    assert all(r["epochs_done"] == ENSEMBLE["schedule"]["epochs_target"] == 345 for r in rows)
    recorded = {r["last_pt_sha256"] for r in TRAINING["groups"]["m4"]}
    assert recorded == {r["last_pt_sha256"] for r in rows}


def test_ensemble_gate_follows_from_the_recorded_metrics():
    m = ENSEMBLE["metrics"]
    assert ENSEMBLE["split"]["n_test"] == len(ENSEMBLE["per_case"]["cl_true"]) == 200
    assert all(math.isfinite(v) for v in m.values())
    assert m["volume"] <= 0.02 and m["rho_l"] >= 0.90 and ENSEMBLE["gate"]["passed"] is True
    assert "no paper-parity claim" in ENSEMBLE["claim"]


def test_twenty_networks_are_recorded():
    rows = [r for g in TRAINING["groups"].values() for r in g]
    assert len(rows) == len({r["last_pt_sha256"] for r in rows}) == len({r["seed"] for r in rows}) == 20
    assert all(len(r["epoch_losses"]) == 345 for r in rows)
    assert {r["n_train"] for r in TRAINING["groups"]["m4"]} == {800}
    assert {r["n_train"] for k, g in TRAINING["groups"].items() if k != "m4" for r in g} == {368}


def test_main_study_result_stays_negative_and_unedited():
    h = STUDY["headline"]
    assert STUDY["dataset"] == "airfrans-m5" and STUDY["revision"]["dirty"] is False
    assert h["accept_rate"]["max"] == 0 and h["support"] == {"none_passed": 15}
    assert h["p95_abs_dcl_accepted"]["mean"] is None


def test_follow_up_is_labelled_and_uses_the_same_protocol():
    assert FOLLOW_UP["dataset"] == "airfrans-gp" and FOLLOW_UP["revision"]["dirty"] is False
    assert FOLLOW_UP["protocol"] == STUDY["protocol"]
    assert "added after the main airfoil result was known" in FOLLOW_UP["costs"]["note"]
    splits = [[r["split_seed"] for r in d["runs"]] for d in (STUDY, FOLLOW_UP)]
    assert splits[0] == splits[1] and set(splits[0]) == {101, 102, 103, 104, 105}
    assert FOLLOW_UP["costs"]["solver_h"] == STUDY["costs"]["solver_h"]


def test_both_studies_used_the_recorded_split_members():
    from caetrust.study import splits_sha256

    recorded = splits_sha256(
        json.loads((RESULTS.parent / "manifests" / "airfrans-m5-splits.json").read_text())
    )
    assert STUDY["splits_sha256"] == FOLLOW_UP["splits_sha256"] == recorded


def test_every_design_deferred_by_the_follow_up_was_solved_live():
    live = json.loads((RESULTS / "airfrans-gp-live.json").read_text())
    assert live["complete"] and live["n_pass"] == live["n_requested"] == len(live["rows"])
    assert all(r["dcl_abs"] <= 0.005 and r["dcd_rel"] <= 0.02 for r in live["rows"])
    deferred = sum(
        round((1 - r["methods"]["ensemble"]["test"]["accept_rate"]) * FOLLOW_UP["protocol"]["n_test"])
        + round((1 - r["methods"]["ensemble"]["shift"]["accept_rate"]) * FOLLOW_UP["protocol"]["n_shift"])
        for r in FOLLOW_UP["runs"]
    )
    assert deferred == sum(r["deferred_in_runs"] for r in live["rows"])


@pytest.mark.parametrize("path", sorted(RESULTS.glob("*.json*")), ids=lambda p: p.name)
def test_results_hold_no_machine_paths(path):
    assert not re.search(r"/(home|media|mnt|Users)/|azut", path.read_text())

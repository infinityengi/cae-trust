import json
import math

import numpy as np
import pytest


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from caetrust import bracket_demo
    from caetrust.config import load

    d = tmp_path_factory.mktemp("bk")
    res = bracket_demo.synthetic_bracket_dataset(d, n_in=200, n_thin=15, n_rot=15, seed=0)
    cfg = load(["data.path=" + str(d), "model.epochs=1500"], config_name="bracket")
    calls = []

    def solver(items):
        calls.append([i for i, _ in items])
        return bracket_demo.synthetic_solver(items)

    details: dict = {}
    row = bracket_demo.run_bracket_demo(cfg, solver, details=details)
    return {"dir": d, "res": res, "cfg": cfg, "calls": calls, "row": row, "det": details}


def test_row_appends(run, tmp_path):
    from caetrust.store.leaderboard import append_row, read_rows

    append_row(tmp_path / "lb.jsonl", run["row"])
    assert len(read_rows(tmp_path / "lb.jsonl")) == 1
    assert run["row"]["dataset"] == "bracket-v1"


def test_solver_called_once_with_deferred(run):
    det, row = run["det"], run["row"]
    assert len(run["calls"]) == 1
    assert sorted(run["calls"][0]) == sorted(det["deferred_ids"])
    assert row["gate"]["n_deferred"] > 0
    assert row["gate"]["n_resolved"] == row["gate"]["n_deferred"]


def test_final_answers(run):
    det = run["det"]
    for i, cid in enumerate(det["pool_ids"]):
        if cid in set(det["deferred_ids"]):
            assert det["final"][i] == pytest.approx(det["solver_sigma"][cid])
        else:
            assert det["final"][i] == pytest.approx(det["surrogate"][i])


def test_shifted_defers_more(run):
    g = run["row"]["gate"]
    shifted = (g["defer_rate_thin"] + g["defer_rate_rotated"]) / 2
    assert shifted >= 1.0 - g["accept_rate_in"]


def test_hours_saved(run):
    g = run["row"]["gate"]
    assert g["hours_saved"] == pytest.approx(
        g["pool_solver_h"] - g["deferred_solver_h"] - g["n_pool"] * g["c_surr_h"]
    )


def test_tau_depends_on_calibration_only(run, tmp_path):
    from caetrust import bracket_demo

    det = run["det"]
    skip = set(det["test_ids"]) | {i for i in det["pool_ids"] if not i.startswith("in-")}
    rows = [json.loads(ln) for ln in (run["dir"] / "results.jsonl").read_text().splitlines()]
    for r in rows:
        if r["id"] in skip:
            r["sigma_vm_max"] *= 3.7
            r["u_max"] *= 0.4
    d2 = tmp_path / "alt"
    d2.mkdir()
    (d2 / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    from caetrust.config import load

    cfg = load(["data.path=" + str(d2), "model.epochs=1500"], config_name="bracket")
    row2 = bracket_demo.run_bracket_demo(cfg, bracket_demo.synthetic_solver)
    t1, t2 = run["row"]["gate"]["tau"], row2["gate"]["tau"]
    assert (t1 == t2) or (math.isnan(t1) and math.isnan(t2))


def test_cli(run, tmp_path, capsys):
    from caetrust.cli import main
    from caetrust.store.leaderboard import read_rows

    out = tmp_path / "o.jsonl"
    from caetrust import bracket_demo

    orig = bracket_demo.ccx_fallback
    bracket_demo.ccx_fallback = lambda cfg: bracket_demo.synthetic_solver
    try:
        rc = main(["demo", "bracket", "--data", str(run["dir"]), "--out", str(out)])
    finally:
        bracket_demo.ccx_fallback = orig
    assert rc == 0
    assert len(read_rows(out)) == 1
    txt = capsys.readouterr().out
    assert txt.startswith("SUMMARY") or "\nSUMMARY" in txt
    assert np.isfinite(read_rows(out)[0]["metrics"]["r2_svm"])

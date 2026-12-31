import math


def test_fem_matches_ccx(solver_workdir):
    from caetrust.fem.xcheck import run_reference_cases

    cases = run_reference_cases(solver_workdir)
    assert len(cases) == 3
    for c in cases:
        for k in ("rel_u", "rel_svm", "rel_u_field"):
            assert c[k] <= 0.01, (c["name"], k, c[k])


def test_demo_live_ccx_fallback(solver_workdir):
    from caetrust import bracket_demo
    from caetrust.config import load
    from caetrust.store.leaderboard import append_row, read_rows

    d = solver_workdir / "data"
    bracket_demo.synthetic_bracket_dataset(d, n_in=200, n_thin=10, n_rot=10)
    cfg = load(
        [
            "data.path=" + str(d),
            "fallback.mesh_size=0.006",
            "fallback.workers=8",
            "model.epochs=1500",
        ],
        config_name="bracket",
    )
    details: dict = {}
    row = bracket_demo.run_bracket_demo(cfg, None, details=details)
    g = row["gate"]
    assert g["n_deferred"] > 0
    assert g["n_resolved"] == g["n_deferred"]

    sigma = details["solver_sigma"]
    shifted = [c for c in details["deferred_ids"] if not c.startswith("in-")]
    for c in shifted:
        assert math.isfinite(sigma[c]) and sigma[c] > 0.0, c

    n_sh = sum(1 for c in details["pool_ids"] if not c.startswith("in-"))
    sh_rate = len(shifted) / n_sh
    assert sh_rate >= 1.0 - g["accept_rate_in"]
    assert math.isfinite(g["hours_saved"])

    lb = solver_workdir / "lb.jsonl"
    append_row(lb, row)
    rows = read_rows(lb)
    assert len(rows) == 1 and rows[0]["gate"]["n_resolved"] == g["n_resolved"]

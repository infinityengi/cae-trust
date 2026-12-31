import json

import pytest
from omegaconf import OmegaConf

from caetrust import bracket_demo, cli
from caetrust.data.bracket import default_mesh_size, default_refine_size
from caetrust.geometry.bracket import PARAM_NAMES, RANGES_IN, sample_designs

MAN = {"refine": True, "solver": "ITERATIVE CHOLESKY", "timeout_s": 2700, "mesh_frac": 3.0}


def _cfg(path, **fb):
    fallback = {
        "workers": 1,
        "mesh_size": None,
        "refine": None,
        "solver": None,
        "timeout_s": None,
        "image": "img",
    }
    fallback.update(fb)
    return OmegaConf.create(
        {"data": {"path": str(path), "fractions": [0.5, 0.25, 0.25]}, "fallback": fallback}
    )


def _items(n=3):
    return [(f"d{i}", p) for i, p in enumerate(sample_designs(n, RANGES_IN, 0))]


def _setup(tmp_path, man=MAN):
    if man is not None:
        (tmp_path / "manifest.json").write_text(json.dumps(man))
    items = _items()
    rows = [
        {
            "id": c,
            "params": {k: float(getattr(p, k)) for k in PARAM_NAMES},
            "mesh_size": default_mesh_size(p),
            "refine_size": default_refine_size(p),
        }
        for c, p in items
    ]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return items, rows


def _run_jobs(monkeypatch, jobs):
    calls = []

    def fake(p, wd, mesh_size=None, image=None, **kw):
        calls.append((mesh_size, kw))
        return {"sigma_vm_max": 1.0, "u_max": 2.0, "wall_s": 3.0}

    monkeypatch.setattr(bracket_demo, "solve_design", fake)
    for j in jobs:
        assert bracket_demo._solve_one(j)[1:] == (1.0, 2.0, 3.0)
    return calls


def test_manifest_recipe(tmp_path, monkeypatch):
    items, rows = _setup(tmp_path)
    cfg = _cfg(tmp_path)
    assert bracket_demo.fallback_recipe(cfg) == {
        "mesh_size": None,
        "refine": True,
        "solver": "ITERATIVE CHOLESKY",
        "timeout_s": 2700.0,
    }
    jobs = bracket_demo.fallback_jobs(cfg, items, tmp_path / "root")
    calls = _run_jobs(monkeypatch, jobs)
    for (ms, kw), r in zip(calls, rows, strict=True):
        assert ms == pytest.approx(r["mesh_size"], abs=1e-12)
        assert kw["refine_size"] == pytest.approx(r["refine_size"], abs=1e-12)
        assert kw["solver"] == "ITERATIVE CHOLESKY"
        assert kw["timeout_s"] == 2700.0


def test_no_manifest(tmp_path, monkeypatch):
    items, _ = _setup(tmp_path, man=None)
    cfg = _cfg(tmp_path)
    calls = _run_jobs(monkeypatch, bracket_demo.fallback_jobs(cfg, items, tmp_path))
    for _ms, kw in calls:
        assert kw == {"refine_size": None, "solver": None, "timeout_s": 600.0}


def test_overrides_win(tmp_path, monkeypatch):
    items, _ = _setup(tmp_path)
    cfg = _cfg(tmp_path, refine=False, solver="SPOOLES", timeout_s=10, mesh_size=0.002)
    calls = _run_jobs(monkeypatch, bracket_demo.fallback_jobs(cfg, items, tmp_path))
    for ms, kw in calls:
        assert ms == 0.002
        assert kw == {"refine_size": None, "solver": "SPOOLES", "timeout_s": 10.0}


def test_fixed_size_manifest_needs_mesh_size(tmp_path):
    _setup(tmp_path, man={**MAN, "mesh_frac": None})
    with pytest.raises(ValueError, match="mesh_frac.*fallback.mesh_size"):
        bracket_demo.fallback_recipe(_cfg(tmp_path))
    assert bracket_demo.fallback_recipe(_cfg(tmp_path, mesh_size=0.001))["mesh_size"] == 0.001


def test_summary_lines(tmp_path, monkeypatch, capsys):
    _setup(tmp_path)
    cfg = _cfg(tmp_path)
    cfg.seed = 0
    cfg.out = str(tmp_path / "lb.jsonl")
    row = {
        "seed": 0,
        "dataset": "bracket-v1",
        "members": 5,
        "uq": {"coverage": 0.9, "coverage_shifted": 0.8},
        "gate": {
            k: 0.5
            for k in [
                "accept_rate",
                "accept_rate_in",
                "defer_rate_thin",
                "defer_rate_rotated",
                "risk",
                "risk_all",
                "final_violation_rate",
                "tau",
                "tau_crc",
                "hours_saved",
                "hours_saved_k1",
                "hours_saved_k10",
            ]
        }
        | {
            "eps": 0.05,
            "delta": 0.1,
            "eta": 0.05,
            "n_deferred": 1,
            "n_pool": 2,
            "n_resolved": 1,
            "resolve_max_rel_diff": 1.5e-4,
        },
    }
    monkeypatch.setattr("caetrust.config.load", lambda ov, config_name=None: cfg)
    monkeypatch.setattr(bracket_demo, "run_bracket_demo", lambda c, s=None: row)
    monkeypatch.setattr(bracket_demo, "ccx_fallback", lambda c: None)
    monkeypatch.setattr("caetrust.store.leaderboard.append_row", lambda p, r: None)
    assert cli._demo_bracket(None, None, None, None) == 0
    out = capsys.readouterr().out
    assert "gate: eps 0.05  delta 0.1  eta 0.05  split 0.5/0.25/0.25" in out
    assert "resolve max rel diff: 1.500e-04" in out
    assert "fallback: mesh t/3  refine True  solver ITERATIVE CHOLESKY  timeout 2700 s" in out

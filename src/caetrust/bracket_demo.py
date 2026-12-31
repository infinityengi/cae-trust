"""Bracket trust pipeline: deep ensemble, conformal intervals, risk-controlled gate, live ccx fallback.

Gate score is the conformal interval half-width of log(sigma_vm_max). Deferred designs are re-solved
with CalculiX (``ccx_fallback``) and the solver answer replaces the surrogate's.

``tau`` is stored as a float; ``-inf`` (no threshold passed, everything deferred) is written by
``json.dumps`` as ``-Infinity``, which Python's ``json`` reads back.
"""

from __future__ import annotations

import json
import math
import shutil
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from caetrust import metrics
from caetrust.calib.conformal import SplitConformal
from caetrust.data.bracket import default_mesh_size, default_refine_size, load_dataset, solve_design
from caetrust.data.synthetic import split_by_group
from caetrust.gate import crc_threshold, select_threshold
from caetrust.geometry.bracket import (
    PARAM_NAMES,
    RANGES_IN,
    RANGES_ROTATED,
    RANGES_THIN,
    BracketParams,
    sample_designs,
)
from caetrust.models.mlp import fit_deep_ensemble
from caetrust.solvers.container import image_digest, scratch_root
from caetrust.store import provenance
from caetrust.uq.ensemble import aggregate, predict_members

REPO = Path(__file__).resolve().parents[2]
E_STEEL = 210e9

Solver = Callable[[list[tuple[str, BracketParams]]], dict[str, tuple[float, float, float]]]


def _cfg_get(cfg, key: str):
    return cfg.fallback.get(key, None)


def fallback_recipe(cfg) -> dict:
    """Mesh/solver recipe for the fallback: explicit fallback.* wins, else the dataset manifest."""
    man: dict = {}
    mp = Path(str(cfg.data.path)) / "manifest.json"
    if mp.exists():
        man = json.loads(mp.read_text())
    mesh_size = _cfg_get(cfg, "mesh_size")
    if mesh_size is None and mp.exists() and man.get("mesh_frac") is None:
        raise ValueError(
            "dataset manifest has mesh_frac null (built with a fixed mesh size) and "
            "fallback.mesh_size is null: set fallback.mesh_size explicitly"
        )
    refine = _cfg_get(cfg, "refine")
    if refine is None:
        refine = man.get("refine", False)
    solver = _cfg_get(cfg, "solver")
    if solver is None:
        solver = man.get("solver")
    timeout_s = _cfg_get(cfg, "timeout_s")
    if timeout_s is None:
        timeout_s = man.get("timeout_s")
    if timeout_s is None:
        timeout_s = 600.0
    return {
        "mesh_size": None if mesh_size is None else float(mesh_size),
        "refine": bool(refine),
        "solver": None if solver is None else str(solver),
        "timeout_s": float(timeout_s),
    }


def fallback_jobs(cfg, items, root: Path) -> list[tuple]:
    rec = fallback_recipe(cfg)
    jobs = []
    for cid, p in items:
        ms = rec["mesh_size"] if rec["mesh_size"] is not None else default_mesh_size(p)
        rs = default_refine_size(p) if rec["refine"] else None
        jobs.append(
            (
                cid,
                {n: float(getattr(p, n)) for n in PARAM_NAMES},
                str(Path(root) / cid),
                ms,
                str(cfg.fallback.image),
                rs,
                rec["solver"],
                rec["timeout_s"],
            )
        )
    return jobs


def _solve_one(args: tuple) -> tuple[str, float, float, float]:
    cid, params, case_dir, mesh_size, image, refine_size, solver, timeout_s = args
    r = solve_design(
        BracketParams(**params),
        Path(case_dir),
        mesh_size,
        image,
        solver=solver,
        timeout_s=timeout_s,
        refine_size=refine_size,
    )
    return cid, r["sigma_vm_max"], r["u_max"], r["wall_s"]


def ccx_fallback(cfg) -> Solver:
    """Solver that re-solves designs with gmsh + CalculiX in a process pool."""

    def solve(items):
        if not items:
            return {}
        root = scratch_root() / f"demo-{uuid.uuid4().hex[:8]}"
        jobs = fallback_jobs(cfg, items, root)
        try:
            with ProcessPoolExecutor(max_workers=max(1, int(cfg.fallback.workers))) as ex:
                res = list(ex.map(_solve_one, jobs))
        finally:
            shutil.rmtree(root, ignore_errors=True)
        return {cid: (s, u, w) for cid, s, u, w in res}

    return solve


def _closed_form(p: BracketParams) -> tuple[float, float]:
    th = math.radians(p.theta_deg)
    F, L, W, t, r = 200.0, p.L, p.W, p.t, p.r
    sigma = 6 * F * L / (W * t**2) * (1 + 0.3 * t / r) * (math.cos(th) + 0.2 * abs(math.sin(th)))
    u = 4 * F * L**3 / (E_STEEL * W * t**3) * math.cos(th) + 1e-7
    return sigma, u


def synthetic_solver(ids_to_params) -> dict[str, tuple[float, float, float]]:
    """Closed-form stand-in for the solver (tests and dry runs only, not physics)."""
    return {cid: (*_closed_form(p), 5.0) for cid, p in ids_to_params}


def synthetic_bracket_dataset(
    out_dir: Path, n_in: int = 400, n_thin: int = 25, n_rot: int = 25, seed: int = 0
) -> Path:
    """Write a results.jsonl with closed-form targets. For tests and dry runs only."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = (
        ("in", "in", n_in, RANGES_IN, seed),
        ("thin", "thin", n_thin, RANGES_THIN, seed + 1),
        ("rot", "rotated", n_rot, RANGES_ROTATED, seed + 2),
    )
    path = out_dir / "results.jsonl"
    with path.open("w") as fh:
        for prefix, kind, n, ranges, s in groups:
            for i, p in enumerate(sample_designs(n, ranges, s)):
                sigma, u = _closed_form(p)
                row = {
                    "id": f"{prefix}-{i:03d}",
                    "kind": kind,
                    "params": {k: float(getattr(p, k)) for k in PARAM_NAMES},
                    "sigma_vm_max": sigma,
                    "u_max": u,
                    "n_nodes": 0,
                    "n_elems": 0,
                    "wall_s": 5.0,
                    "error": None,
                }
                fh.write(json.dumps(row) + "\n")
    return path


def _r2(y, p) -> float:
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def run_bracket_demo(cfg, solver: Solver | None = None, details: dict | None = None) -> dict:
    """Run the pipeline and return a leaderboard row. ``details`` (optional dict) receives per-design data."""
    if solver is None:
        solver = ccx_fallback(cfg)
    seed = int(cfg.seed)
    ds = load_dataset(Path(str(cfg.data.path)) / "results.jsonl")
    ids, kinds, X, Y = ds["ids"], ds["kinds"], ds["X"], ds["Y"]
    L = np.log(Y)
    i_in = np.flatnonzero(kinds == "in")
    i_sh = np.flatnonzero(kinds != "in")
    tr, ca, te = split_by_group(np.arange(len(i_in)), tuple(cfg.data.fractions), seed)
    tr, ca, te = i_in[tr], i_in[ca], i_in[te]

    m = cfg.model
    t0 = time.perf_counter()
    models = fit_deep_ensemble(
        X[tr],
        L[tr],
        members=int(cfg.uq.members),
        seed=seed,
        hidden=tuple(m.hidden),
        epochs=int(m.epochs),
        lr=float(m.lr),
        weight_decay=float(m.weight_decay),
    )
    train_h = (time.perf_counter() - t0) / 3600.0

    def predict(idx):
        return aggregate(predict_members(models, X[idx]))

    mu_c, sd_c = predict(ca)
    mu_i, sd_i = predict(te)
    pool = np.concatenate([te, i_sh])
    t0 = time.perf_counter()
    mu_p, sd_p = predict(pool)
    c_surr_h = (time.perf_counter() - t0) / 3600.0 / len(pool)
    solver_h = np.asarray(ds["wall_s"], dtype=float)[pool] / 3600.0

    confs = [
        SplitConformal(cfg.calib.score, cfg.calib.alpha).fit(L[ca, k], mu_c[:, k], sd_c[:, k])
        for k in range(2)
    ]

    def interval(k, mu, sd):
        return confs[k].predict_interval(mu[:, k], sd[:, k])

    def score0(mu, sd):
        lo, hi = interval(0, mu, sd)
        return (hi - lo) / 2.0

    g = cfg.gate
    eps = float(g.eps)

    def loss(mu_log, y):
        return np.abs(np.exp(mu_log) / y - 1.0) > eps

    s_cal = score0(mu_c, sd_c)
    l_cal = loss(mu_c[:, 0], Y[ca, 0]).astype(np.float64)
    tau = select_threshold(s_cal, l_cal, float(g.delta), float(g.eta))
    tau_crc = crc_threshold(s_cal, l_cal, float(g.delta))

    s_pool = score0(mu_p, sd_p)
    acc = s_pool <= tau
    n_in = len(te)
    kinds_pool = kinds[pool]
    surrogate = np.exp(mu_p[:, 0])
    final = surrogate.copy()
    pool_ids = [ids[i] for i in pool]
    deferred_idx = np.flatnonzero(~acc)
    deferred_ids = [pool_ids[j] for j in deferred_idx]
    resolved: dict[str, tuple[float, float, float]] = {}
    if len(deferred_idx):
        items = [(pool_ids[j], BracketParams.from_array(X[pool[j]])) for j in deferred_idx]
        resolved = solver(items)
        for j in deferred_idx:
            final[j] = resolved[pool_ids[j]][0]
    n_resolved = len(resolved)
    y_pool = Y[pool, 0]
    loss_pool = loss(mu_p[:, 0], y_pool)
    resolve_diff = [abs(resolved[c][0] / Y[ids.index(c), 0] - 1.0) for c in resolved]

    acc_in = acc[:n_in]
    err_log = np.abs(L[te, 0] - mu_i[:, 0])
    lo0, hi0 = interval(0, mu_i, sd_i)
    lo1, hi1 = interval(1, mu_i, sd_i)
    sh = slice(n_in, None)
    lo_s, hi_s = interval(0, mu_p[sh], sd_p[sh])
    err_s = np.abs(L[pool[sh], 0] - mu_p[sh, 0])

    def rate(kind):
        sel = kinds_pool == kind
        return float((~acc[sel]).mean()) if sel.any() else float("nan")

    def risk(a, ls):
        return float(ls[a].mean()) if a.any() else float("nan")

    n_pool, n_def = len(pool), len(deferred_ids)
    pool_h, deferred_h = float(solver_h.sum()), float(solver_h[~acc].sum())
    saved_h = pool_h - deferred_h - n_pool * c_surr_h
    prov = provenance.collect(REPO, seed)
    try:
        digest = image_digest(str(cfg.fallback.image)) or "none"
    except Exception:
        digest = "none"
    pred_te = np.exp(mu_i)
    row = {
        "run_id": uuid.uuid4().hex[:12],
        "git_sha": prov["git_sha"],
        "dirty": prov["dirty"],
        "container_digest": digest,
        "provenance": prov,
        "dataset": str(cfg.data.name),
        "split": "test+shifted",
        "seed": seed,
        "model": "mlp",
        "members": int(cfg.uq.members),
        "metrics": {
            "r2_svm": _r2(Y[te, 0], pred_te[:, 0]),
            "r2_u": _r2(Y[te, 1], pred_te[:, 1]),
            "median_rel_err_svm": float(np.median(np.abs(pred_te[:, 0] / Y[te, 0] - 1.0))),
            "median_rel_err_u": float(np.median(np.abs(pred_te[:, 1] / Y[te, 1] - 1.0))),
        },
        "uq": {
            "coverage": metrics.coverage(L[te, 0], lo0, hi0),
            "width": metrics.mean_width(lo0, hi0),
            "spearman": metrics.spearman(sd_i[:, 0], err_log),
            "ause": metrics.ause(err_log, sd_i[:, 0]),
            "coverage_u": metrics.coverage(L[te, 1], lo1, hi1),
            "coverage_shifted": metrics.coverage(L[pool[sh], 0], lo_s, hi_s),
            "spearman_shifted": metrics.spearman(sd_p[sh, 0], err_s),
        },
        "gate": {
            "eps": eps,
            "delta": float(g.delta),
            "eta": float(g.eta),
            "tau": float(tau),
            "tau_crc": float(tau_crc),
            "accept_rate": float(acc.mean()),
            "accept_rate_in": float(acc_in.mean()),
            "defer_rate_thin": rate("thin"),
            "defer_rate_rotated": rate("rotated"),
            "risk": risk(acc_in, loss_pool[:n_in]),
            "risk_all": risk(acc, loss_pool),
            "final_violation_rate": float((np.abs(final / y_pool - 1.0) > eps).mean()),
            "n_pool": n_pool,
            "n_deferred": n_def,
            "n_resolved": n_resolved,
            "resolve_max_rel_diff": float(max(resolve_diff)) if resolve_diff else 0.0,
            "pool_solver_h": pool_h,
            "deferred_solver_h": deferred_h,
            "c_surr_h": c_surr_h,
            "train_h": train_h,
            "hours_saved": saved_h,
            "hours_saved_k1": saved_h - train_h,
            "hours_saved_k10": saved_h - train_h / 10,
        },
    }
    if details is not None:
        details.update(
            pool_ids=pool_ids,
            test_ids=[ids[i] for i in te],
            deferred_ids=deferred_ids,
            surrogate=surrogate,
            final=final,
            solver_sigma={c: v[0] for c, v in resolved.items()},
        )
    return row

"""Bracket trust study: training seeds x re-splits, baselines, ablations, paired design bootstrap.

Replay only: deferred designs take the stored CalculiX label and its measured wall time. The live
fallback is ``caetrust demo bracket``. Every threshold and interval is fitted on calibration designs.

    python -m caetrust.bracket_study --data DIR --out results/bracket-study.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from caetrust import metrics
from caetrust.calib.conformal import SplitConformal
from caetrust.data.bracket import load_dataset
from caetrust.data.synthetic import split_by_group
from caetrust.gate import select_threshold
from caetrust.models.mlp import fit_deep_ensemble
from caetrust.store import provenance
from caetrust.uq.ensemble import aggregate, predict_members

REPO = Path(__file__).resolve().parents[2]
FRACTIONS = (0.5, 0.25, 0.25)
EPS, DELTA, ETA, ALPHA = 0.05, 0.10, 0.05, 0.10
EPS_GRID = (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10)
NOMINAL = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
KEEP = tuple(round(0.05 * i, 2) for i in range(1, 21))
CAL_SIZES = (25, 50, 100)
SHIFTS = ("thin", "rotated")


def rel_err(mu_log, y) -> np.ndarray:
    return np.abs(np.exp(mu_log) / y - 1.0)


def gate(ylog_cal, y_cal, mu_cal, sd_cal, mu, sd, *, score="normalized", eps=EPS) -> dict:
    """Fit the conformal score and threshold on calibration designs, then accept or defer the rest."""
    conf = SplitConformal(score, ALPHA).fit(ylog_cal, mu_cal, sd_cal)
    if score == "absolute":
        half_cal, half = np.full(len(mu_cal), conf.qhat), np.full(len(mu), conf.qhat)
    else:
        half_cal, half = conf.qhat * np.asarray(sd_cal), conf.qhat * np.asarray(sd)
    tau = select_threshold(half_cal, (rel_err(mu_cal, y_cal) > eps).astype(float), DELTA, ETA)
    return {"tau": tau, "half": half, "accept": half <= tau}


def _methods(preds, idx, ca, L, Y) -> dict:
    """name -> (mu, accept, tau) on the evaluation designs ``idx``. ``preds`` is (members, designs, 2)."""
    out = {}
    M = len(preds)

    def add(name, m, score, n_cal=None):
        mu, sd = aggregate(preds[:m])
        c = ca[:n_cal]
        g = gate(L[c, 0], Y[c, 0], mu[c, 0], sd[c, 0], mu[idx, 0], sd[idx, 0], score=score)
        out[name] = (mu[idx, 0], g["accept"], g["tau"])

    add("ensemble", M, "normalized")
    add("single", 1, "absolute")
    add("ensemble_absolute", M, "absolute")
    if M > 3:
        add("members_3", 3, "normalized")
    for n in CAL_SIZES:
        if n < len(ca):
            add(f"cal_{n}", M, "normalized", n)
    mu, sd = aggregate(preds)
    out["raw_sigma"] = (mu[idx, 0], 2.0 * sd[idx, 0] <= math.log1p(EPS), None)
    out["never_solve"] = (mu[idx, 0], np.ones(len(idx), bool), None)
    out["always_solve"] = (mu[idx, 0], np.zeros(len(idx), bool), None)
    return out


def _outcome(err, acc) -> dict:
    return {
        "accept_rate": float(acc.mean()),
        "risk": float((err[acc] > EPS).mean()) if acc.any() else None,
        "p95_rel_err": float(np.percentile(err[acc], 95)) if acc.any() else None,
    }


def _hours(acc, solver_h, c_surr, train_h, name) -> dict:
    """Measured solver hours of the kept designs, minus overheads (none for always-solve)."""
    if name == "always_solve":
        return {"excl_training": 0.0, "k1": 0.0, "k10": 0.0}
    base = float(solver_h[acc].sum()) - len(acc) * c_surr
    return {"excl_training": base, "k1": base - train_h, "k10": base - train_h / 10}


def _spread(vals) -> dict:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return {"mean": None, "min": None, "max": None, "runs": 0}
    return {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v)), "runs": len(v)}


def _bootstrap(arrays, n, groups, B, seed) -> dict:
    """95 % intervals. One multinomial draw per replicate and design group, shared by all runs."""
    rng = np.random.default_rng(seed)
    W = np.zeros((B, n))
    for g in groups:
        W[:, g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=B)
    out: dict = {}
    for name, runs in arrays.items():
        reps: dict = {}
        for idx, acc, bad, part in runs:
            for key, sel in part.items():
                w, a, b = W[:, idx[sel]], acc[sel].astype(float), bad[sel].astype(float)
                kept = w @ a
                with np.errstate(invalid="ignore", divide="ignore"):
                    reps.setdefault(f"accept_rate_{key}", []).append(kept / w.sum(1))
                    reps.setdefault(f"risk_{key}", []).append((w @ (a * b)) / kept)
        out[name] = {}
        for key, r in reps.items():
            r = np.asarray(r)
            r = r[:, np.isfinite(r).any(axis=0)]
            out[name][key] = (
                [float(q) for q in np.percentile(np.nanmean(r, axis=0), [2.5, 97.5])] if r.size else None
            )
    return out


def _figures(ds, idx, L, ca, mu, sd, g, n_test) -> dict:
    """Per-design payload of the representative run (first seed, first split)."""
    kinds, Y = ds["kinds"], ds["Y"]
    half90 = {}
    for k, name in ((0, "svm"), (1, "u")):
        c = SplitConformal("normalized", ALPHA).fit(L[ca, k], mu[ca, k], sd[ca, k])
        half90[name] = (c.qhat * sd[idx, k]).tolist()
    parts = {"test": idx[:n_test], **{s: idx[kinds[idx] == s] for s in SHIFTS}}
    calib: dict = {"nominal": list(NOMINAL), **{p: [] for p in parts}}
    for nom in NOMINAL:
        c = SplitConformal("normalized", round(1 - nom, 2)).fit(L[ca, 0], mu[ca, 0], sd[ca, 0])
        for p, j in parts.items():
            calib[p].append(metrics.coverage(L[j, 0], *c.predict_interval(mu[j, 0], sd[j, 0])))
    e_t, s_t = rel_err(mu[idx, 0], Y[idx, 0])[:n_test], sd[idx[:n_test], 0]

    def keep(key):
        e = e_t[np.argsort(key, kind="stable")]
        return [float(np.percentile(e[: max(1, math.ceil(f * len(e)))], 95)) for f in KEEP]

    return {
        "designs": {
            "id": [ds["ids"][i] for i in idx],
            "kind": kinds[idx].tolist(),
            "params": ds["X"][idx].round(6).tolist(),
            "y": Y[idx].tolist(),
            "mu": np.exp(mu[idx]).tolist(),
            "half90_log": half90,
            "sigma_log": sd[idx, 0].tolist(),
            "score": g["half"].tolist(),
            "accept": g["accept"].tolist(),
            "wall_s": ds["wall_s"][idx].round(2).tolist(),
        },
        "tau": g["tau"] if math.isfinite(g["tau"]) else None,
        "calibration": calib,
        "risk_coverage": {"coverage": list(KEEP), "ensemble_sigma": keep(s_t), "oracle": keep(e_t)},
    }


def run_study(data: Path, *, seeds=3, splits=5, members=5, epochs=3000, B=1000, seed=0) -> dict:
    data = Path(data)
    ds = load_dataset(data / "results.jsonl")
    kinds, X, Y = ds["kinds"], ds["X"], ds["Y"]
    L = np.log(Y)
    i_in = np.flatnonzero(kinds == "in")
    shifted = {k: np.flatnonzero(kinds == k) for k in SHIFTS}
    wall_h = ds["wall_s"] / 3600.0
    pool_h: dict = {"pool": [], "test": []}
    runs, arrays, figures = [], {}, None
    sweep: dict = {e: [] for e in EPS_GRID}
    for r in range(splits):
        tr, ca, te = (i_in[a] for a in split_by_group(np.arange(len(i_in)), FRACTIONS, seed + r))
        # Calibration-size ablations use a prefix, so the order must not follow the Sobol sequence.
        ca = np.random.default_rng(seed + r).permutation(ca)
        idx = np.concatenate([te, *shifted.values()])
        cost = wall_h[idx]
        pool_h["pool"].append(float(cost.sum()))
        pool_h["test"].append(float(cost[: len(te)].sum()))
        part = {"test": np.arange(len(te)), **{k: np.flatnonzero(kinds[idx] == k) for k in SHIFTS}}
        for s in range(seeds):
            t0 = time.perf_counter()
            models = fit_deep_ensemble(
                X[tr], L[tr], members=members, seed=s, hidden=(64, 64), epochs=epochs, lr=3e-3
            )
            train_h = (time.perf_counter() - t0) / 3600.0
            t0 = time.perf_counter()
            preds = predict_members(models, X)
            c_surr = (time.perf_counter() - t0) / 3600.0 / len(X)
            mu, sd = aggregate(preds)
            rec = {}
            for name, (m_mu, acc, tau) in _methods(preds, idx, ca, L, Y).items():
                err = rel_err(m_mu, Y[idx, 0])
                rec[name] = {
                    "tau": tau if tau is None or math.isfinite(tau) else None,
                    **{k: _outcome(err[v], acc[v]) for k, v in part.items()},
                    "all": _outcome(err, acc),
                    "final_violation_rate": float(((err > EPS) & acc).mean()),
                    "hours_saved": _hours(acc, cost, c_surr, train_h, name),
                    "hours_saved_test": _hours(acc[: len(te)], cost[: len(te)], c_surr, train_h, name),
                }
                arrays.setdefault(name, []).append((idx, acc, err > EPS, part))
            conf = SplitConformal("normalized", ALPHA).fit(L[ca, 0], mu[ca, 0], sd[ca, 0])
            uq = {}
            for k, v in part.items():
                j = idx[v]
                e = np.abs(L[j, 0] - mu[j, 0])
                lo, hi = conf.predict_interval(mu[j, 0], sd[j, 0])
                uq[k] = {
                    "coverage90": metrics.coverage(L[j, 0], lo, hi),
                    "width90": metrics.mean_width(lo, hi),
                    "spearman": metrics.spearman(sd[j, 0], e),
                    "ause": metrics.ause(e, sd[j, 0]),
                    "median_rel_err": float(np.median(rel_err(mu[j, 0], Y[j, 0]))),
                    "ood_auroc": None if k == "test" else metrics.ood_auroc(sd[te, 0], sd[j, 0]),
                }
            fit = (L[ca, 0], Y[ca, 0], mu[ca, 0], sd[ca, 0], mu[idx, 0], sd[idx, 0])
            for e in EPS_GRID:
                a = gate(*fit, eps=e)["accept"][: len(te)]
                sweep[e].append((a.mean(), _hours(a, cost[: len(te)], c_surr, train_h, "ensemble")))
            runs.append(
                {"training_seed": s, "split_seed": seed + r, "train_h": train_h, "methods": rec, "uq": uq}
            )
            if figures is None:
                figures = _figures(ds, idx, L, ca, mu, sd, gate(*fit), len(te))
    boot = _bootstrap(arrays, len(kinds), [i_in, *shifted.values()], B, seed)
    summary = {}
    for name in arrays:
        recs = [r["methods"][name] for r in runs]
        summary[name] = {
            **{
                f"{f}_{k}": _spread([x[k][f] for x in recs])
                for k in ("test", *SHIFTS, "all")
                for f in ("accept_rate", "risk", "p95_rel_err")
            },
            "final_violation_rate": _spread([x["final_violation_rate"] for x in recs]),
            **{
                h: {k: _spread([x[h][k] for x in recs]) for k in recs[0][h]}
                for h in ("hours_saved", "hours_saved_test")
            },
            "runs_deferring_everything": sum(x["all"]["accept_rate"] == 0 for x in recs),
            "ci95": boot[name],
        }
    figures["eps_sweep"] = [
        {
            "eps": e,
            "accept_rate_test": _spread([a for a, _ in v]),
            **{h: _spread([x[h] for _, x in v]) for h in ("excl_training", "k1", "k10")},
        }
        for e, v in sweep.items()
    ]
    man = json.loads((data / "manifest.json").read_text()) if (data / "manifest.json").exists() else {}
    return {
        "kind": "replay of stored CalculiX labels; no live solves in this study",
        "protocol": {
            "eps_rel": EPS,
            "delta": DELTA,
            "eta": ETA,
            "gate_alpha": ALPHA,
            "training_seeds": seeds,
            "splits": splits,
            "members": members,
            "epochs": epochs,
            "bootstrap": B,
            "n_train": len(tr),
            "n_cal": len(ca),
            "n_test": len(te),
            "n_shift": {k: len(v) for k, v in shifted.items()},
            "ci_scope": "designs resampled, models and calibration fixed; averaged over runs",
        },
        "costs": {
            "median_solver_h": {
                k: float(np.median(wall_h[v]))
                for k, v in (("all", slice(None)), ("test", i_in), *shifted.items())
            },
            "pool_solver_h": _spread(pool_h["pool"]),
            "test_solver_h": _spread(pool_h["test"]),
            "train_h_per_ensemble": float(np.mean([r["train_h"] for r in runs])),
            "label_workers": man.get("workers"),
            "note": "measured wall time of each design, labels built with concurrent workers",
        },
        "dataset": {k: man.get(k) for k in ("n_ok", "results_sha256", "image_digest", "git_sha")},
        "summary": summary,
        "uq": {
            k: {f: _spread([r["uq"][k][f] for r in runs]) for f in runs[0]["uq"][k]}
            for k in ("test", *SHIFTS)
        },
        "runs": runs,
        "figures": figures,
        "provenance": provenance.collect(REPO, seed),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="caetrust.bracket_study")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3000)
    a = ap.parse_args(argv)
    res = run_study(a.data, seeds=a.seeds, splits=a.splits, epochs=a.epochs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    for name, s in res["summary"].items():
        risk = s["risk_test"]["mean"]
        print(
            f"{name:18s} accept {s['accept_rate_test']['mean']:.3f}  "
            f"risk {'-' if risk is None else format(risk, '.3f')}  "
            f"thin {s['accept_rate_thin']['mean']:.2f}  rotated {s['accept_rate_rotated']['mean']:.2f}  "
            f"hours {s['hours_saved']['excl_training']['mean']:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

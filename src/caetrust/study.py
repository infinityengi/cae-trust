"""M5 trust study: calibrated accept/defer on ensemble predictions of C_L and C_D.

Model-agnostic. Input: member predictions per training seed (``StudyData``) and per-design costs.
For every training seed and calibration/test re-split it runs the SPEC gate (score = conformal
half-width of C_L; fixed-sequence learn-then-test with a Clopper-Pearson bound; candidates below
n_min accepted calibration points skipped; defer all if none passes), the baselines and ablations,
interval and error-tracking metrics, solver hours saved at K = 1 and K = 10, and paired design-level
bootstrap intervals. ``synthetic_data`` rehearses the analysis before any trained model exists.

    python -m caetrust.study --synthetic --out DIR
    python -m caetrust.study --predictions preds.npz --costs costs.json [--splits splits.json] --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from caetrust.calib.conformal import SplitConformal
from caetrust.data.airfrans_groups import shared_airfoils
from caetrust.gate import min_accept_count, select_threshold
from caetrust.metrics import aurc, ause, coverage, mean_width, ood_auroc, spearman
from caetrust.report.ledger import hours_saved

EPS, DELTA, ETA = 0.02, 0.05, 0.05
GATE_ALPHA = 0.1  # scales every half-width by the same q-hat, so it never changes which designs are accepted
ALPHAS = (0.1, 0.05)
RAW_Z = 1.96  # raw-sigma baseline: accept when the uncalibrated Gaussian 95 % half-width is within eps
CL, CD = 0, 1
N_TEST, N_CAL, SPLITS = 200, 200, 5
CAL_SIZES = (25, 50, 100, 200)
MEMBER_SIZES = (1, 3, 5)
STUDIES = (1, 10)
EPS_GRID = (0.005, 0.01, 0.015, 0.02, 0.03, 0.05)
FRACTIONS = tuple(round(0.05 * i, 2) for i in range(1, 21))
SHIFT_NOTE = (
    "Shift deferral is measured, not guaranteed. The error bound is a design target for designs like the "
    "calibration set, checked by experiment: thresholds come from the calibration scores."
)


@dataclass(frozen=True)
class StudyData:
    names: np.ndarray  # (designs,)
    family: np.ndarray  # (designs,)
    shift: np.ndarray  # (designs,) True for the deliberately shifted designs
    y: np.ndarray  # (designs, 2) reference C_L, C_D
    members: np.ndarray  # (training seeds, members, designs, 2)

    def __post_init__(self) -> None:
        n = len(self.names)
        if len(set(self.names.tolist())) != n:
            raise ValueError("duplicate design names")
        if self.family.shape != (n,) or self.shift.shape != (n,):
            raise ValueError("family and shift need one entry per design")
        if self.y.shape != (n, 2):
            raise ValueError("y must be (designs, 2) for C_L, C_D")
        if self.members.ndim != 4 or self.members.shape[2:] != (n, 2):
            raise ValueError("members must be (training seeds, members, designs, 2)")
        if not (np.isfinite(self.y).all() and np.isfinite(self.members).all()):
            raise ValueError("non-finite reference or prediction")

    def save(self, path: Path) -> None:
        np.savez(path, names=self.names, family=self.family, shift=self.shift, y=self.y, members=self.members)

    @classmethod
    def load(cls, path: Path) -> StudyData:
        with np.load(path, allow_pickle=False) as z:
            return cls(z["names"], z["family"], z["shift"].astype(bool), z["y"], z["members"])


@dataclass(frozen=True)
class Costs:
    solver_h: float  # solver wall hours per design on the fallback host
    surrogate_h: float  # surrogate inference hours per design
    train_h: float  # hours to train one ensemble
    measured: bool = False  # False: planning placeholders, never reported as measured
    note: str = ""  # where the numbers come from


SYNTHETIC_COSTS = Costs(solver_h=0.55, surrogate_h=1e-4, train_h=30.0, measured=False)


def synthetic_data(
    n_pool: int = 400, n_shift: int = 20, seeds: int = 3, members: int = 5, seed: int = 0
) -> StudyData:
    """Heteroscedastic ensembles whose member spread tracks the error; shifted designs are harder."""
    rng = np.random.default_rng(seed)
    n = n_pool + n_shift
    shift = np.arange(n) >= n_pool
    family = np.where(shift, "naca5", np.where(rng.random(n) < 0.55, "naca4", "naca5_reflex"))
    y = np.column_stack([rng.uniform(-0.3, 1.6, n), rng.uniform(0.008, 0.05, n)])
    scale = 0.006 * np.exp(0.7 * rng.standard_normal(n))
    scale *= np.where(family == "naca5_reflex", 1.4, 1.0) * np.where(shift, 2.5, 1.0)
    out = np.empty((seeds, members, n, 2))
    for s in range(seeds):
        bias = scale * rng.standard_normal(n)
        for m in range(members):
            dev = bias + scale * rng.standard_normal(n)
            out[s, m, :, CL] = y[:, CL] + dev
            out[s, m, :, CD] = y[:, CD] * (1.0 + 5.0 * dev)
    return StudyData(np.array([f"syn_{i:04d}" for i in range(n)]), family, shift, y, out)


def resplit(pool, seed: int, n_test: int = N_TEST, n_cal: int = N_CAL) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint random test and calibration indices; smaller calibration sizes use a prefix of the second."""
    pool = np.asarray(pool)
    if n_test + n_cal > len(pool):
        raise ValueError(f"pool of {len(pool)} is smaller than test {n_test} + calibration {n_cal}")
    perm = np.random.default_rng(seed).permutation(pool)
    return perm[:n_test], perm[n_test : n_test + n_cal]


def is_airfrans(names) -> bool:
    return any(str(n).startswith("airFoil2D_SST_") for n in names)


def splits_sha256(spec: dict) -> str:
    """Digest of the ordered test and calibration names of every split."""
    ordered = {str(s): [list(sp["test"]), list(sp["calib"])] for s, sp in spec.items()}
    return hashlib.sha256(json.dumps(ordered, sort_keys=True).encode()).hexdigest()


def named_splits(data: StudyData, spec: dict) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{seed: {"test": names, "calib": names}} -> {seed: (test, calibration) indices}, order kept."""
    pos = {n: i for i, n in enumerate(data.names.tolist())}
    pool = {n for n, s in zip(data.names.tolist(), data.shift, strict=True) if not s}
    out = {}
    for seed, sp in spec.items():
        test, cal = sp["test"], sp["calib"]
        if len(set(test) | set(cal)) != len(test) + len(cal) or not set(test) | set(cal) <= pool:
            raise ValueError(f"split {seed}: test and calibration must be disjoint, unshifted known designs")
        if is_airfrans(test) and shared_airfoils(test, cal):
            raise ValueError(f"split {seed}: one airfoil is in both test and calibration")
        out[int(seed)] = (np.array([pos[n] for n in test]), np.array([pos[n] for n in cal]))
    return out


def ensemble(members: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """(members, designs, 2) -> mean and sample spread (None for a single member)."""
    return members.mean(axis=0), (members.std(axis=0, ddof=1) if len(members) > 1 else None)


def _num(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def gate(y_cal, mu_cal, sig_cal, mu_ev, sig_ev, *, score="normalized", eps=EPS, delta=DELTA, eta=ETA) -> dict:
    """Fit the C_L score on calibration, select tau (SPEC gate) and return the accept mask for mu_ev."""
    if score == "normalized" and (sig_cal is None or sig_ev is None):
        raise ValueError("normalized score needs member spread (two or more members)")
    norm = score == "normalized"
    conf = SplitConformal(score, GATE_ALPHA).fit(
        y_cal[:, CL], mu_cal[:, CL], sig_cal[:, CL] if norm else None
    )

    def half(sig, n):
        return conf.qhat * np.maximum(sig[:, CL], 1e-12) if norm else np.full(n, conf.qhat)

    s_cal, s_ev = half(sig_cal, len(y_cal)), half(sig_ev, len(mu_ev))
    loss = (np.abs(y_cal[:, CL] - mu_cal[:, CL]) > eps).astype(float)
    n_min = min_accept_count(delta, eta)
    tau = select_threshold(s_cal, loss, delta, eta)
    support = "insufficient" if len(y_cal) < n_min else ("none_passed" if tau == -math.inf else "ok")
    return {
        "accept": s_ev <= tau,
        "score": s_ev,
        "tau": tau,
        "support": support,
        "n_cal": len(y_cal),
        "n_min": n_min,
        "cal_accept": int((s_cal <= tau).sum()),
    }


def _gate_record(g: dict | None) -> dict | None:
    if g is None:
        return None
    if "families" in g:
        return g
    return {"tau": _num(g["tau"]), **{k: g[k] for k in ("support", "n_cal", "n_min", "cal_accept")}}


def outcome(y, mu, accept, costs: Costs, *, eps=EPS, surrogate=True) -> dict:
    """Accept-rate, accepted-only risk and P95 |dC_L| (None when nothing is accepted) and hours saved."""
    err = np.abs(y[:, CL] - mu[:, CL])
    n, k = len(err), int(accept.sum())
    acc = err[accept]
    if surrogate:
        hours = {"no_training": hours_saved(n, n - k, costs.solver_h, costs.surrogate_h)}
        for K in STUDIES:
            hours[f"K{K}"] = hours_saved(n, n - k, costs.solver_h, costs.surrogate_h, costs.train_h, K)
    else:
        hours = {"no_training": 0.0, **{f"K{K}": 0.0 for K in STUDIES}}
    return {
        "n": n,
        "n_accept": k,
        "accept_rate": k / n if n else None,
        "defer_rate": 1 - k / n if n else None,
        "risk": float((acc > eps).mean()) if k else None,
        "p95_abs_dcl": float(np.percentile(acc, 95)) if k else None,
        "hours_saved": hours,
    }


def pool_weights(n: int, B: int, seed: int) -> np.ndarray:
    """(B, n) multiplicities of n designs resampled with replacement, one row per bootstrap replicate."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=B)


def _weighted_p95(e: np.ndarray, w: np.ndarray) -> np.ndarray:
    """np.percentile(..., 95) (linear) of e repeated w[b] times, per row b; nan where the row is empty."""
    order = np.argsort(e, kind="stable")
    x, cw = e[order], np.cumsum(w[:, order], axis=1)
    total = cw[:, -1]
    h = np.maximum(total - 1, 0) * 0.95
    lo = np.floor(h)
    i_lo = np.minimum((cw <= lo[:, None]).sum(axis=1), len(x) - 1)
    i_hi = np.minimum((cw <= np.minimum(lo + 1, np.maximum(total - 1, 0))[:, None]).sum(axis=1), len(x) - 1)
    return np.where(total > 0, x[i_lo] + (h - lo) * (x[i_hi] - x[i_lo]), np.nan)


def bootstrap(items: dict, costs: Costs, *, weights=None, no_surrogate=(), eps=EPS, B=1000, seed=0) -> dict:
    """Paired design-level bootstrap. items: method -> (abs C_L error, accept mask) over the same designs.

    weights (B, n) are per-replicate design multiplicities shared by every method; by default the designs
    are resampled with replacement. Hours are scaled to the nominal number of designs.
    """
    n = len(next(iter(items.values()))[0])
    w = pool_weights(n, B, seed) if weights is None else np.asarray(weights)
    size = w.sum(axis=1)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, (err, acc) in items.items():
            wa = w * acc
            k = wa.sum(axis=1)
            rate = k / size
            out[name] = {
                "accept_rate": rate,
                "risk": np.where(k > 0, (wa * (err > eps)).sum(axis=1) / np.maximum(k, 1), np.nan),
                "p95_abs_dcl": _weighted_p95(err, wa),
                "hours_saved_no_training": (rate * n * costs.solver_h - n * costs.surrogate_h)
                if name not in no_surrogate
                else np.zeros(len(w)),
            }
    return out


def ci(values) -> list[float] | None:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None


def _stats(values) -> dict:
    v = [x for x in values if x is not None]
    return {
        "mean": float(np.mean(v)) if v else None,
        "min": float(min(v)) if v else None,
        "max": float(max(v)) if v else None,
        "undefined": len(values) - len(v),
    }


def _methods(data: StudyData, s: int, test, cal, sh, eps, delta, eta) -> dict:
    """name -> (mean prediction over all designs, accept mask over test+shift, gate record, score kind)."""
    M, y = data.members[s], data.y
    ev = np.concatenate([test, sh])
    mu5, sig5 = ensemble(M)
    out = {}

    def gated(name, members, cal_idx, score):
        mu, sig = ensemble(members)
        g = gate(
            y[cal_idx], mu[cal_idx], None if sig is None else sig[cal_idx],
            mu[ev], None if sig is None else sig[ev], score=score, eps=eps, delta=delta, eta=eta,
        )  # fmt: skip
        out[name] = (mu, g["accept"], g, score)

    gated("ensemble", M, cal, "normalized")
    gated("ensemble_absolute", M, cal, "absolute")
    gated("single", M[:1], cal, "absolute")
    out["raw_sigma"] = (mu5, RAW_Z * sig5[ev, CL] <= eps, None, "raw_sigma")
    out["never_solve"] = (mu5, np.ones(len(ev), bool), None, None)
    out["always_solve"] = (mu5, np.zeros(len(ev), bool), None, None)
    for m in MEMBER_SIZES:
        if m <= len(M):
            gated(f"members_{m}", M[:m], cal, "normalized" if m > 1 else "absolute")
    for n in CAL_SIZES:
        if n <= len(cal):
            gated(f"cal_{n}", M, cal[:n], "normalized")
    acc, fams = np.zeros(len(ev), bool), {}
    for f in np.unique(data.family[cal]):
        cf, sel = cal[data.family[cal] == f], data.family[ev] == f
        g = gate(y[cf], mu5[cf], sig5[cf], mu5[ev][sel], sig5[ev][sel], eps=eps, delta=delta, eta=eta)
        acc[sel] = g["accept"]
        fams[str(f)] = _gate_record(g)
    support = ",".join(f"{f}:{r['support']}" for f, r in fams.items())
    out["per_family"] = (mu5, acc, {"families": fams, "support": support}, "normalized")
    return out


def _uq(y, mu, sig, cal, test, sh, eps) -> dict:
    out: dict = {}
    for score in ("normalized", "absolute"):
        for q, qn in ((CL, "cl"), (CD, "cd")):
            for a in ALPHAS:
                c = SplitConformal(score, a).fit(
                    y[cal, q], mu[cal, q], sig[cal, q] if score == "normalized" else None
                )
                for part, idx in (("test", test), ("shift", sh)):
                    if len(idx):
                        lo, hi = c.predict_interval(
                            mu[idx, q], sig[idx, q] if score == "normalized" else None
                        )
                        rec = {"coverage": coverage(y[idx, q], lo, hi), "width": _num(mean_width(lo, hi))}
                        out.setdefault(score, {}).setdefault(qn, {}).setdefault(str(a), {})[part] = rec
    e_t, s_t = np.abs(y[test, CL] - mu[test, CL]), sig[test, CL]
    track = {
        "spearman_test": _num(spearman(s_t, e_t)),
        "ause_test": _num(ause(e_t, s_t)),
        "aurc_test": _num(aurc((e_t > eps).astype(float), s_t)),
    }
    if len(sh):
        e_s = np.abs(y[sh, CL] - mu[sh, CL])
        track["spearman_shift"] = _num(spearman(sig[sh, CL], e_s))
        track["ood_auroc"] = _num(ood_auroc(s_t, sig[sh, CL]))
    out["tracking"] = track
    return out


def _selective_p95(err, score) -> list[float]:
    e = err[np.argsort(score, kind="stable")]
    return [float(np.percentile(e[: max(1, math.ceil(f * len(e)))], 95)) for f in FRACTIONS]


def _figures(data, mu, sig, cal, test, sh, eps_rows) -> dict:
    y, ev = data.y, np.concatenate([test, sh])
    half = {}
    for q, qn in ((CL, "cl"), (CD, "cd")):
        c = SplitConformal("normalized", 0.1).fit(y[cal, q], mu[cal, q], sig[cal, q])
        half[qn] = (c.qhat * sig[ev, q]).round(6).tolist()
    nominal = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    calib: dict = {"nominal": nominal, "test": [], "shift": []}
    for nom in nominal:
        c = SplitConformal("normalized", round(1 - nom, 2)).fit(y[cal, CL], mu[cal, CL], sig[cal, CL])
        for part, idx in (("test", test), ("shift", sh)):
            if len(idx):
                calib[part].append(coverage(y[idx, CL], *c.predict_interval(mu[idx, CL], sig[idx, CL])))
    e_t = np.abs(y[test, CL] - mu[test, CL])
    return {
        "F2": {
            "names": data.names[ev].tolist(),
            "family": data.family[ev].tolist(),
            "shift": data.shift[ev].tolist(),
            "y": y[ev].round(6).tolist(),
            "mu": mu[ev].round(6).tolist(),
            "half90": half,
        },
        "F3": calib,
        "F4": {
            "sigma_cl": sig[ev, CL].round(6).tolist(),
            "abs_err_cl": np.abs(y[ev, CL] - mu[ev, CL]).round(6).tolist(),
            "shift": data.shift[ev].tolist(),
        },
        "F5": {
            "coverage": list(FRACTIONS),
            "ensemble_sigma": _selective_p95(e_t, sig[test, CL]),
            "oracle": _selective_p95(e_t, e_t),
        },
        "F6": eps_rows,
    }


def run_study(
    data: StudyData,
    costs: Costs,
    *,
    splits=SPLITS,
    eps=EPS,
    delta=DELTA,
    eta=ETA,
    B=1000,
    seed=0,
    resplits: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict:
    """All training seeds x re-splits (recorded `resplits`, or `splits` random ones).

    Returns per-run records, the cross-run summary, the headline and figure inputs."""
    pool, sh = np.flatnonzero(~data.shift), np.flatnonzero(data.shift)
    # One resample of the whole pool per replicate, shared by every seed, split and method: runs that
    # reuse designs (same split across seeds, overlapping splits) see the same design counts.
    weights = pool_weights(len(pool), B, seed)
    if resplits is None:
        resplits = {seed + r: resplit(pool, seed=seed + r) for r in range(splits)}
    pos = np.full(len(data.names), -1)
    pos[pool] = np.arange(len(pool))
    runs, reps, figures = [], [], None
    eps_hours: dict = {e: [] for e in EPS_GRID}
    for s in range(data.members.shape[0]):
        for split_seed, (test, cal) in resplits.items():
            ev, n_t = np.concatenate([test, sh]), len(test)
            meth = _methods(data, s, test, cal, sh, eps, delta, eta)
            rec = {}
            for name, (mu, acc, g, score) in meth.items():
                surrogate = name != "always_solve"
                rec[name] = {
                    "score": score,
                    "gate": _gate_record(g),
                    "test": outcome(data.y[test], mu[test], acc[:n_t], costs, eps=eps, surrogate=surrogate),
                    "shift": outcome(data.y[sh], mu[sh], acc[n_t:], costs, eps=eps, surrogate=surrogate)
                    if len(sh)
                    else None,
                    "all": outcome(data.y[ev], mu[ev], acc, costs, eps=eps, surrogate=surrogate),
                }
            mu5, sig5 = ensemble(data.members[s])
            items = {n: (np.abs(data.y[test, CL] - m[0][test, CL]), m[1][:n_t]) for n, m in meth.items()}
            rep = bootstrap(
                items, costs, weights=weights[:, pos[test]], no_surrogate=("always_solve",), eps=eps
            )
            reps.append(rep)
            for e in EPS_GRID:
                g = gate(data.y[cal], mu5[cal], sig5[cal], mu5[ev], sig5[ev], eps=e, delta=delta, eta=eta)
                eps_hours[e].append(outcome(data.y[ev], mu5[ev], g["accept"], costs, eps=e))
            runs.append(
                {
                    "training_seed": s,
                    "split_seed": split_seed,
                    "methods": rec,
                    "uq": _uq(data.y, mu5, sig5, cal, test, sh, eps),
                }
            )
            if figures is None:
                figures = (mu5, sig5, cal, test)
    eps_rows = [
        {
            "eps": e,
            "accept_rate": _stats([o["accept_rate"] for o in eps_hours[e]]),
            **{
                h: _stats([o["hours_saved"][h] for o in eps_hours[e]]) for h in eps_hours[e][0]["hours_saved"]
            },
        }
        for e in EPS_GRID
    ]
    summary = _summarize(runs, reps, costs)
    e = summary["ensemble"]
    headline = {
        "method": "ensemble",
        "eps": eps,
        "delta": delta,
        "eta": eta,
        "runs": len(runs),
        "accept_rate": e["test"]["accept_rate"],
        "p95_abs_dcl_accepted": e["test"]["p95_abs_dcl"],
        "runs_with_p95_le_eps": sum(
            1 for r in runs if (p := r["methods"]["ensemble"]["test"]["p95_abs_dcl"]) is not None and p <= eps
        ),
        "hours_saved_test": e["test"]["hours_saved"],
        "hours_saved_test_ci": e["test_ci"]["hours_saved"],
        "hours_saved_all": e["all"]["hours_saved"],
        "shift_defer_rate": e["shift"]["defer_rate"] if "shift" in e else None,
        "support": e["support"],
        "note": SHIFT_NOTE,
    }
    mu5, sig5, cal, test = figures
    return {
        "protocol": {
            "eps": eps,
            "delta": delta,
            "eta": eta,
            "gate_alpha": GATE_ALPHA,
            "raw_z": RAW_Z,
            "n_test": len(test),
            "n_cal": len(cal),
            "n_shift": len(sh),
            "splits": len(resplits),
            "training_seeds": int(data.members.shape[0]),
            "members": int(data.members.shape[1]),
            "bootstrap": B,
            "seed": seed,
            "bootstrap_scope": "test designs resampled, calibration fixed; across-run CIs average replicates",
        },
        "headline": headline,
        "summary": summary,
        "runs": runs,
        "figures": _figures(data, mu5, sig5, cal, test, sh, eps_rows),
    }


def _summarize(runs: list[dict], reps: list[dict], costs: Costs) -> dict:
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for m in runs[0]["methods"]:
            rec: dict = {"score": runs[0]["methods"][m]["score"]}
            for part in ("test", "shift", "all"):
                vals = [r["methods"][m][part] for r in runs if r["methods"][m][part] is not None]
                if vals:
                    rec[part] = {
                        k: _stats([v[k] for v in vals])
                        for k in ("accept_rate", "defer_rate", "risk", "p95_abs_dcl")
                    }
                    rec[part]["hours_saved"] = {
                        h: _stats([v["hours_saved"][h] for v in vals]) for h in vals[0]["hours_saved"]
                    }
            gates = [r["methods"][m]["gate"] for r in runs if r["methods"][m]["gate"] is not None]
            rec["support"] = dict(Counter(g["support"] for g in gates)) if gates else None
            rec["tau"] = _stats([g.get("tau") for g in gates]) if gates and "tau" in gates[0] else None
            mean_rep = {k: np.nanmean(np.stack([rep[m][k] for rep in reps]), axis=0) for k in reps[0][m]}
            hours_ci = ci(mean_rep.pop("hours_saved_no_training"))
            rec["test_ci"] = {k: ci(v) for k, v in mean_rep.items()}
            shift = {"no_training": 0.0} | {f"K{K}": costs.train_h / K for K in STUDIES}
            if m == "always_solve":
                shift = dict.fromkeys(shift, 0.0)
            rec["test_ci"]["hours_saved"] = {
                h: None if hours_ci is None else [x - d for x in hours_ci] for h, d in shift.items()
            }
            out[m] = rec
    return out


def _tracking_means(runs: list[dict]) -> dict:
    keys = runs[0]["uq"]["tracking"]
    return {k: _stats([r["uq"]["tracking"][k] for r in runs])["mean"] for k in keys}


def leaderboard_rows(res: dict, dataset: str, revision: dict) -> list[dict]:
    p, rows = res["protocol"], []
    track = _tracking_means(res["runs"])
    cov = _stats([r["uq"]["normalized"]["cl"]["0.1"]["test"]["coverage"] for r in res["runs"]])["mean"]
    width = _stats([r["uq"]["normalized"]["cl"]["0.1"]["test"]["width"] for r in res["runs"]])["mean"]
    for m, s in res["summary"].items():
        members = {"single": 1}.get(m, int(m.split("_")[1]) if m.startswith("members_") else p["members"])
        ens = m in ("ensemble", f"members_{p['members']}")
        rows.append(
            {
                "run_id": f"m5-{dataset}-{m}",
                "git_sha": revision.get("git_sha"),
                "dirty": revision.get("dirty"),
                "container_digest": None,
                "dataset": dataset,
                "split": f"test {p['n_test']} / cal {p['n_cal']} / shift {p['n_shift']} x {p['splits']}",
                "seed": list(range(p["training_seeds"])),
                "model": m,
                "members": members,
                "metrics": {"p95_abs_dcl_accepted": s["test"]["p95_abs_dcl"]["mean"], "score": s["score"]},
                "uq": {
                    "coverage": cov if ens else None,
                    "width": width if ens else None,
                    "spearman": track["spearman_test"] if ens else None,
                    "ause": track["ause_test"] if ens else None,
                },
                "gate": {
                    "eps": p["eps"],
                    "delta": p["delta"],
                    "eta": p["eta"],
                    "tau": None if s["tau"] is None else s["tau"]["mean"],
                    "accept_rate": s["test"]["accept_rate"]["mean"],
                    "risk": s["test"]["risk"]["mean"],
                    "hours_saved": s["test"]["hours_saved"]["K1"]["mean"],
                },
            }
        )
    return rows


def _revision() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        )
        st = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return {"git_sha": None, "dirty": None}
    return {"git_sha": sha.stdout.strip(), "dirty": bool(st.stdout.strip())}


def main(argv=None) -> int:
    from caetrust.store.leaderboard import append_row

    ap = argparse.ArgumentParser(prog="python -m caetrust.study", description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="rehearse on synthetic ensembles")
    src.add_argument("--predictions", type=Path, help="npz with names, family, shift, y, members")
    ap.add_argument("--costs", type=Path, help="JSON with solver_h, surrogate_h, train_h, measured")
    ap.add_argument(
        "--splits", type=Path, help="JSON with recorded test and calibration names per split seed"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.synthetic:
        data, costs, dataset = synthetic_data(seed=a.seed), SYNTHETIC_COSTS, "synthetic"
    else:
        if a.costs is None:
            ap.error("--predictions needs --costs")
        data, dataset = StudyData.load(a.predictions), a.predictions.stem
        costs = Costs(**json.loads(a.costs.read_text()))
        if a.splits is None and is_airfrans(data.names):
            ap.error("AirfRANS predictions need --splits: random splits would share airfoils")
    spec = json.loads(a.splits.read_text()) if a.splits else None
    recorded = named_splits(data, spec) if spec else None
    res = run_study(data, costs, B=a.bootstrap, seed=a.seed, resplits=recorded)
    rev = _revision()
    res = {
        "dataset": dataset,
        "costs": asdict(costs),
        "revision": rev,
        "splits_sha256": splits_sha256(spec) if spec else None,
        **res,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "m5-study.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    lb = a.out / "leaderboard.jsonl"
    lb.unlink(missing_ok=True)
    for row in leaderboard_rows(res, dataset, rev):
        append_row(lb, row)
    h = res["headline"]
    print(
        f"{dataset}: accept {h['accept_rate']['mean']:.3f}, "
        f"P95 |dC_L| accepted {h['p95_abs_dcl_accepted']['mean']}, "
        f"runs with P95 <= eps {h['runs_with_p95_le_eps']}/{h['runs']}, hours saved K1 "
        f"{h['hours_saved_test']['K1']['mean']:.2f} (costs measured={costs.measured}), "
        f"shift defer {h['shift_defer_rate'] and h['shift_defer_rate']['mean']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

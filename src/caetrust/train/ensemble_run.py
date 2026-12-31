"""Evaluate trained ensembles: check member records, then predict every case once with all members (CPU)."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from caetrust.train.spec import sha256_file

METRICS = ("volume", "surface", "cl_rel_err", "rho_l", "rho_d")
_STATE: dict = {}


def member_records(root, seeds: list[int], *, epochs: int, names_sha256: str) -> tuple[list[dict], list[str]]:
    """Read member_<i>/ records under root; return (entries, problems). Any problem forbids evaluation."""
    entries, problems = [], []
    shared = None
    expected = {f"member_{i}" for i in range(len(seeds))}
    problems += [
        f"{p.name}: unexpected member" for p in Path(root).glob("member_*") if p.name not in expected
    ]
    for i, seed in enumerate(seeds):
        d = Path(root) / f"member_{i}"
        try:
            job = json.loads((d / "JOB.json").read_text())
            res = json.loads((d / "RESULT.json").read_text())
            summary = json.loads((d / "SUMMARY.json").read_text())
            digest = sha256_file(d / "last.pt")
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"{d.name}: records unreadable: {type(exc).__name__}")
            continue
        ident = dict(job["identity"])
        if not res["complete"] or not summary["epochs_done"] == summary["epochs_target"] == epochs:
            problems.append(f"{d.name}: training is not complete at {epochs} epochs")
        if ident.pop("seed") != seed or summary["cfg"]["seed"] != seed:
            problems.append(f"{d.name}: seed differs from {seed}")
        if ident["names_sha256"] != names_sha256:
            problems.append(f"{d.name}: trained on other cases")
        if job["dirty"] or res["revision"]["dirty"]:
            problems.append(f"{d.name}: trained from a dirty tree")
        if not np.isfinite(summary["final_train_loss"]):
            problems.append(f"{d.name}: non-finite training loss")
        ident.pop("config_sha256")
        if shared is None:
            shared = ident
        elif ident != shared:
            problems.append(f"{d.name}: configuration differs from the first member")
        entries.append(
            {
                "dir": d.name,
                "seed": seed,
                "last_pt_sha256": digest,
                "epochs_done": summary["epochs_done"],
                "final_train_loss": summary["final_train_loss"],
                "wall_s": summary["wall_s"],
                "git_sha": job["git_sha"],
            }
        )
    if len({e["last_pt_sha256"] for e in entries}) != len(entries):
        problems.append("two members share one checkpoint")
    return entries, problems


def evaluate_case(ensembles: list, data_dir, name: str) -> dict:
    """Metrics of one case for every ensemble: per member, and for the mean predicted field ("mean")."""
    from caetrust.data.airfrans import CaseParams, load_case
    from caetrust.data.airfrans_forces import force_coefficients
    from caetrust.data.airfrans_tensors import case_arrays
    from caetrust.train.airfrans_eval import field_mse, predicted_forces

    data_dir = Path(data_dir)
    X, Y, surface = case_arrays(data_dir, name)
    case = load_case(data_dir, name)
    prm = CaseParams.from_name(name)
    true = force_coefficients(case[0].copy(), case[1], prm.u_inf, prm.aoa_deg)
    out: dict = {"name": name, "cl_true": float(true["cl"]), "cd_true": float(true["cd"]), "ensembles": []}
    for ens in ensembles:
        n = ens.normalizer
        t0 = time.perf_counter()
        pred = ens.predict_normalised(n.apply_x(X))
        seconds = time.perf_counter() - t0
        yn = n.apply_y(Y)

        def score(p, n=n, yn=yn):
            f = predicted_forces(data_dir, name, p.astype(np.float64) * n.std_y + n.mean_y, case=case)
            return {**field_mse(p, yn, surface), "cl": float(f["cl"]), "cd": float(f["cd"])}

        out["ensembles"].append(
            {"seconds": seconds, "members": [score(p) for p in pred], "mean": score(pred.mean(axis=0))}
        )
    return out


def _init(roots, data_dir, threads: int) -> None:
    import torch

    from caetrust.train.ensemble import TransolverEnsemble

    torch.set_num_threads(threads)
    _STATE["ensembles"] = [TransolverEnsemble.from_dir(r) for r in roots]
    _STATE["data_dir"] = data_dir


def _work(name: str) -> dict:
    return evaluate_case(_STATE["ensembles"], _STATE["data_dir"], name)


def evaluate_cases(roots, data_dir, names, *, workers: int = 8, threads: int = 5) -> list[dict]:
    """evaluate_case for all names in order, spread over worker processes."""
    import multiprocessing as mp

    with ProcessPoolExecutor(workers, mp.get_context("spawn"), _init, (list(roots), data_dir, threads)) as ex:
        return list(ex.map(_work, list(names)))


def aggregate(rows: list[dict], pick) -> dict:
    """Metrics over cases for one predictor; pick(row) returns its per-case scores."""
    from caetrust.train.airfrans_eval import rho_l

    got = [pick(r) for r in rows]
    cl, cd = [g["cl"] for g in got], [g["cd"] for g in got]
    cl_t, cd_t = [r["cl_true"] for r in rows], [r["cd_true"] for r in rows]
    err = np.abs(np.subtract(cl, cl_t))
    return {
        "volume": float(np.mean([g["volume"] for g in got])),
        "surface": float(np.mean([g["surface"] for g in got])),
        "cl_rel_err": float(np.mean(err / np.abs(cl_t))),
        "rho_l": rho_l(cl, cl_t),
        "rho_d": rho_l(cd, cd_t),
        "cl_within_0.02": float(np.mean(err <= 0.02)),
        "cl_abs_err_median": float(np.median(err)),
        "cl_abs_err_p95": float(np.percentile(err, 95)),
        "cd_bias": float(np.mean(np.subtract(cd, cd_t))),
    }


def coefficients(rows: list[dict], e: int) -> np.ndarray:
    """(members, cases, 2) C_L and C_D predictions of ensemble e."""
    k = len(rows[0]["ensembles"][e]["members"])
    return np.array(
        [[[r["ensembles"][e]["members"][m][q] for q in ("cl", "cd")] for r in rows] for m in range(k)]
    )

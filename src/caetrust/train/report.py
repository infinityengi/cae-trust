"""Torch-free builder for results/transolver-single.json: reference comparison and sanity gate."""

from __future__ import annotations

import json
import math
from pathlib import Path

LABEL = "reduced-budget reproduction"
REFERENCE = {"volume": 0.0037, "surface": 0.0142, "rho_l": 0.9978, "cl_rel_err": 0.1030}
GATE = {
    "volume_max": 0.02,
    "rho_l_min": 0.90,
}  # sanity gate only: the model learned. Not a paper-match claim.
METRIC_KEYS = ("volume", "surface", "cl_rel_err", "rho_l", "rho_d")


def gate(metrics: dict) -> dict:
    vals = [metrics.get(k) for k in METRIC_KEYS]
    finite = all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)
    vol_ok = finite and metrics["volume"] <= GATE["volume_max"]
    rho_ok = finite and metrics["rho_l"] >= GATE["rho_l_min"]
    return {
        "finite": finite,
        "volume_le_0.02": vol_ok,
        "rho_l_ge_0.90": rho_ok,
        "passed": finite and vol_ok and rho_ok,
    }


def single_result(
    metrics: dict, summary: dict, *, n_test: int, names_test_sha256: str, ckpt_sha256: str, n_params: int
) -> dict:
    """Result record for member 0 evaluated once on the official test split. `summary` is its SUMMARY.json."""
    cfg = summary["cfg"]
    return {
        "label": LABEL,
        "claim": "reduced-budget reproduction; no paper-parity claim, no tuning on the test split",
        "split": {"task": "official full_test", "n_test": n_test, "names_sha256": names_test_sha256},
        "schedule": {
            "epochs": summary["epochs_done"],
            "epochs_target": summary["epochs_target"],
            "reference_epochs": 398,
            "seed": cfg["seed"],
        },
        "model": {
            "name": "Transolver",
            "n_params": n_params,
            **{k: cfg[k] for k in ("n_layers", "n_hidden", "n_heads", "slice_num", "mlp_ratio")},
        },
        "metrics": {k: metrics[k] for k in METRIC_KEYS},
        "per_case": {k: metrics[k] for k in ("cl_pred", "cl_true", "cd_pred", "cd_true")},
        "reference": REFERENCE,
        "gate": gate(metrics),
        "ckpt_sha256": ckpt_sha256,
        "device_trained": summary.get("host", {}).get("gpus"),
        "host": summary.get("host"),
        "resources": summary.get("resources"),
        "provenance": summary.get("provenance"),
    }


def write_once(path, obj) -> None:
    """The test split is evaluated once: refuse to overwrite an existing result."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(
            f"{p} exists: the official test split is evaluated once; diagnose on development data"
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(p)

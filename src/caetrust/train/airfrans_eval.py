"""AirfRANS metrics: volume/surface MSE on z-scored targets, predicted C_L, rho_L."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from caetrust.data.airfrans import CaseParams, load_case
from caetrust.data.airfrans_forces import force_coefficients
from caetrust.data.airfrans_tensors import case_arrays


def field_mse(pred_n: np.ndarray, true_n: np.ndarray, surface: np.ndarray) -> dict:
    """MSE on normalised targets over volume and surface nodes (float64)."""
    err = (np.asarray(pred_n, dtype=np.float64) - np.asarray(true_n, dtype=np.float64)) ** 2
    s = np.asarray(surface, dtype=bool)
    return {
        "volume": float(err[~s].mean()) if (~s).any() else float("nan"),
        "surface": float(err[s].mean()) if s.any() else float("nan"),
    }


def predicted_forces(data_dir, name: str, pred: np.ndarray, case=None) -> dict:
    """Force coefficients with internal U, p, nut replaced by pred (N,4, physical units).

    Surface nodes keep U = 0 (no-slip); force_coefficients locates them by U_x == 0.
    case: an already loaded (internal, aerofoil) pair, left unchanged.
    """
    internal, aerofoil = load_case(Path(data_dir), name) if case is None else (case[0].copy(), case[1])
    prm = CaseParams.from_name(name)
    pred = np.asarray(pred, dtype=np.float64)
    surface = np.asarray(internal.point_data["U"])[:, 0] == 0
    u = np.zeros((len(pred), 3), dtype=np.float64)
    u[:, :2] = pred[:, :2]
    u[surface] = 0.0
    internal.point_data["U"] = u
    internal.point_data["p"] = pred[:, 2].copy()
    internal.point_data["nut"] = pred[:, 3].copy()
    return force_coefficients(internal, aerofoil, prm.u_inf, prm.aoa_deg)


def rho_l(cl_pred, cl_true) -> float:
    return float(spearmanr(cl_pred, cl_true)[0])


def evaluate(predict_fn, normalizer, data_dir, names, n_points=None) -> dict:
    """Full-mesh evaluation over cases. predict_fn: normalised X (N,7) -> normalised Y (N,4)."""
    data_dir = Path(data_dir)
    vol, surf, rel = [], [], []
    cl_p, cl_t, cd_p, cd_t = [], [], [], []
    for name in names:
        X, Y, surface = case_arrays(data_dir, name)
        yn = normalizer.apply_y(Y)
        pn = np.asarray(predict_fn(normalizer.apply_x(X)))
        m = field_mse(pn, yn, surface)
        vol.append(m["volume"])
        surf.append(m["surface"])
        phys = pn.astype(np.float64) * normalizer.std_y + normalizer.mean_y
        fp = predicted_forces(data_dir, name, phys)
        internal, aerofoil = load_case(data_dir, name)
        prm = CaseParams.from_name(name)
        ft = force_coefficients(internal, aerofoil, prm.u_inf, prm.aoa_deg)
        cl_p.append(float(fp["cl"]))
        cl_t.append(float(ft["cl"]))
        cd_p.append(float(fp["cd"]))
        cd_t.append(float(ft["cd"]))
        rel.append(abs(cl_p[-1] - cl_t[-1]) / abs(cl_t[-1]))
    return {
        "volume": float(np.mean(vol)),
        "surface": float(np.mean(surf)),
        "cl_rel_err": float(np.mean(rel)),
        "rho_l": rho_l(cl_p, cl_t),
        "rho_d": rho_l(cd_p, cd_t),
        "cl_pred": cl_p,
        "cl_true": cl_t,
        "cd_pred": cd_p,
        "cd_true": cd_t,
    }

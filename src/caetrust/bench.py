"""Synthetic end-to-end benchmark: ensemble, conformal intervals, risk-controlled gate."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np

from caetrust import metrics
from caetrust.calib.conformal import SplitConformal
from caetrust.data.synthetic import make_regression
from caetrust.gate import Gate, select_threshold
from caetrust.models.rff import RFFRidge
from caetrust.report.ledger import hours_saved
from caetrust.store import provenance
from caetrust.uq.ensemble import aggregate, fit_bootstrap_ensemble, predict_members


def _predict(models, X):
    mu, sd = aggregate(predict_members(models, X))
    return mu, sd


def run_synthetic(cfg) -> dict:
    seed = int(cfg.seed)
    d = cfg.data
    train = make_regression(d.n_train, d.d, 0.0, seed, d.noise)
    cal = make_regression(d.n_cal, d.d, 0.0, seed + 100, d.noise)
    n_in = d.n_test // 2
    t_in = make_regression(n_in, d.d, 0.0, seed + 200, d.noise)
    t_out = make_regression(d.n_test - n_in, d.d, d.shift, seed + 300, d.noise)
    X_test = np.concatenate([t_in.X, t_out.X])
    y_test = np.concatenate([t_in.y, t_out.y])

    m = cfg.model

    def factory(s):
        return RFFRidge(m.n_features, m.lengthscale, m.alpha, seed=s)

    models = fit_bootstrap_ensemble(factory, train.X, train.y, int(cfg.uq.members), seed)

    mu_c, sd_c = _predict(models, cal.X)
    conf = SplitConformal(cfg.calib.score, cfg.calib.alpha).fit(cal.y, mu_c, sd_c)

    mu_i, sd_i = _predict(models, t_in.X)
    lo, hi = conf.predict_interval(mu_i, sd_i)
    cov = metrics.coverage(t_in.y, lo, hi)
    width = metrics.mean_width(lo, hi)

    mu_t, sd_t = _predict(models, X_test)
    err_t = np.abs(y_test - mu_t)

    g = cfg.gate
    loss_c = (np.abs(cal.y - mu_c) > g.eps).astype(np.float64)
    tau = select_threshold(sd_c, loss_c, g.delta, g.eta)
    gate = Gate(tau)

    # gate risk and accept rate are measured on the in-distribution test half
    acc = gate.accept(sd_i)
    loss_i = np.abs(t_in.y - mu_i) > g.eps
    risk = float(loss_i[acc].mean()) if acc.any() else 0.0
    accept_rate = float(acc.mean())

    n_deferred = int((~gate.accept(sd_t)).sum())
    saved = hours_saved(len(y_test), n_deferred, g.c_solver_h, g.c_surr_h)

    prov = provenance.collect(Path(__file__).resolve().parents[2], seed)
    return {
        "run_id": uuid.uuid4().hex[:12],
        "git_sha": prov["git_sha"],
        "dirty": prov["dirty"],
        "container_digest": prov["container_digest"],
        "provenance": prov,
        "dataset": "synthetic",
        "split": "test",
        "seed": seed,
        "model": "rff_ridge",
        "members": int(cfg.uq.members),
        "metrics": {
            "rmse": float(np.sqrt(np.mean((y_test - mu_t) ** 2))),
            "n_test": int(len(y_test)),
        },
        "uq": {
            "coverage": cov,
            "width": width,
            "spearman": metrics.spearman(sd_t, err_t),
            "ause": metrics.ause(err_t, sd_t),
        },
        "gate": {
            "eps": float(g.eps),
            "delta": float(g.delta),
            "eta": float(g.eta),
            "tau": float(tau),
            "accept_rate": accept_rate,
            "risk": risk,
            "hours_saved": saved,
            "c_solver_h": float(g.c_solver_h),
            "c_surr_h": float(g.c_surr_h),
        },
    }

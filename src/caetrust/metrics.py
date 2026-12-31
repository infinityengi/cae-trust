"""Trust metrics: interval quality, rank correlation, sparsification, selective risk, OOD."""

from __future__ import annotations

import numpy as np


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).ravel()


def coverage(y, lo, hi) -> float:
    y, lo, hi = _arr(y), _arr(lo), _arr(hi)
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lo, hi) -> float:
    return float(np.mean(_arr(hi) - _arr(lo)))


def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) with ties sharing the mean rank."""
    order = np.argsort(x, kind="stable")
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b) -> float:
    a, b = _arr(a), _arr(b)
    if a.size < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    ra, rb = _rank(a) - _rank(a).mean(), _rank(b) - _rank(b).mean()
    return float(np.sum(ra * rb) / np.sqrt(np.sum(ra**2) * np.sum(rb**2)))


def _keep_curve(err: np.ndarray, key: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    n = len(err)
    kept = err[np.argsort(-key, kind="stable")]  # highest key first
    out = np.empty(len(fractions))
    for i, f in enumerate(fractions):
        k = min(int(round(f * n)), n - 1)
        out[i] = kept[k:].mean()
    return out


def sparsification(err, unc, n_points: int = 20):
    err, unc = np.abs(_arr(err)), _arr(unc)
    fractions = np.arange(n_points) / n_points
    return fractions, _keep_curve(err, unc, fractions), _keep_curve(err, err, fractions)


def ause(err, unc) -> float:
    fractions, by_unc, oracle = sparsification(err, unc)
    return float(np.trapezoid(by_unc - oracle, fractions))


def risk_coverage(loss, score):
    loss, score = _arr(loss), _arr(score)
    n = len(loss)
    ordered = loss[np.argsort(score, kind="stable")]
    k = np.arange(1, n + 1)
    return k / n, np.cumsum(ordered) / k


def aurc(loss, score) -> float:
    return float(np.mean(risk_coverage(loss, score)[1]))


def ood_auroc(score_in, score_out) -> float:
    s_in, s_out = _arr(score_in), _arr(score_out)
    gt = (s_out[:, None] > s_in[None, :]).sum()
    eq = (s_out[:, None] == s_in[None, :]).sum()
    return float((gt + 0.5 * eq) / (s_in.size * s_out.size))

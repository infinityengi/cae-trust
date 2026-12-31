"""Risk-controlled gate: Clopper-Pearson learn-then-test and CRC thresholds."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _log_binom_cdf(k: int, n: int, p: float) -> float:
    """log P(Bin(n, p) <= k) in log space."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return -math.inf if k < n else 0.0
    j = np.arange(0, k + 1)
    lg = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in j])
    t = lg + j * math.log(p) + (n - j) * math.log1p(-p)
    m = t.max()
    return float(m + math.log(np.exp(t - m).sum()))


def clopper_pearson_upper(k: int, n: int, conf: float) -> float:
    """One-sided exact upper bound p with P(Bin(n, p) <= k) = 1 - conf."""
    if n == 0 or k >= n:
        return 1.0
    target = math.log(1.0 - conf)
    lo, hi = 0.0, 1.0
    while hi - lo > 1e-10:
        mid = 0.5 * (lo + hi)
        if _log_binom_cdf(k, n, mid) > target:
            lo = mid
        else:
            hi = mid
    return hi


def _candidates(scores: np.ndarray, grid: int) -> np.ndarray:
    return np.quantile(scores, np.arange(1, grid + 1) / grid)


def min_accept_count(delta: float, eta: float) -> int:
    """Smallest accepted count n for which a zero-loss Clopper-Pearson bound is <= delta."""
    return math.ceil(math.log(eta) / math.log(1.0 - delta))


def select_threshold(
    scores, losses, delta: float, eta: float, *, grid: int = 20, min_accept: int | None = None
) -> float:
    """Learn-then-test, fixed sequence over ascending score quantiles.

    Candidates are quantiles j/grid (accept fractions 5 %, 10 %, ..., 100 %).
    Candidates whose accepted count is below ``min_accept`` (default
    ``min_accept_count(delta, eta)``) can never pass, whatever the losses; they
    are skipped (not tested, and they do not stop the scan). Among the remaining
    candidates keep the last t whose Clopper-Pearson upper bound on the
    accepted-loss rate is <= delta; stop at the first failure. Returns -inf when
    none passes. The candidates are quantiles of the calibration scores, not
    values fixed in advance, so the bound is a target to check by experiment,
    not a proven guarantee.
    """
    scores = np.asarray(scores, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    if min_accept is None:
        min_accept = min_accept_count(delta, eta)
    best = -math.inf
    for t in _candidates(scores, grid):
        acc = scores <= t
        if int(acc.sum()) < min_accept:
            continue
        ub = clopper_pearson_upper(int(losses[acc].sum()), int(acc.sum()), 1.0 - eta)
        if ub <= delta:
            best = float(t)
        else:
            break
    return best


def crc_threshold(scores, losses, delta: float, *, grid: int = 20) -> float:
    """Largest candidate t with (sum of accepted losses + 1) / (n + 1) <= delta."""
    scores = np.asarray(scores, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    n = len(scores)
    best = -math.inf
    for t in _candidates(scores, grid):
        if (losses[scores <= t].sum() + 1.0) / (n + 1.0) <= delta:
            best = float(t)
    return best


@dataclass
class Gate:
    tau: float

    def accept(self, scores) -> np.ndarray:
        return np.asarray(scores) <= self.tau

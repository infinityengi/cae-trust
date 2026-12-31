"""Split, normalised and CQR conformal prediction intervals."""

from __future__ import annotations

import math

import numpy as np

_SIGMA_FLOOR = 1e-12


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    n = len(s)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf")
    return float(s[max(k, 1) - 1])


class SplitConformal:
    def __init__(self, score: str = "absolute", alpha: float = 0.1) -> None:
        if score not in ("absolute", "normalized"):
            raise ValueError(f"unknown score: {score!r}")
        self.score = score
        self.alpha = alpha
        self.qhat: float | None = None

    def _scale(self, sigma: np.ndarray | None, shape: tuple) -> np.ndarray | float:
        if self.score == "absolute":
            return 1.0
        if sigma is None:
            raise ValueError("normalized score requires sigma")
        return np.maximum(np.asarray(sigma, dtype=np.float64), _SIGMA_FLOOR)

    def fit(self, y, mu, sigma=None) -> SplitConformal:
        y, mu = np.asarray(y, dtype=np.float64), np.asarray(mu, dtype=np.float64)
        self.qhat = conformal_quantile(np.abs(y - mu) / self._scale(sigma, y.shape), self.alpha)
        return self

    def predict_interval(self, mu, sigma=None):
        if self.qhat is None:
            raise RuntimeError("fit first")
        mu = np.asarray(mu, dtype=np.float64)
        half = self.qhat * self._scale(sigma, mu.shape)
        return mu - half, mu + half


class CQR:
    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.qhat: float | None = None

    def fit(self, y, q_lo, q_hi) -> CQR:
        y, q_lo, q_hi = (np.asarray(a, dtype=np.float64) for a in (y, q_lo, q_hi))
        self.qhat = conformal_quantile(np.maximum(q_lo - y, y - q_hi), self.alpha)
        return self

    def predict_interval(self, q_lo, q_hi):
        if self.qhat is None:
            raise RuntimeError("fit first")
        return np.asarray(q_lo, dtype=np.float64) - self.qhat, np.asarray(q_hi, dtype=np.float64) + self.qhat

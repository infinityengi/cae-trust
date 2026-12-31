"""Bootstrap deep-ensemble style aggregation and sample-wise propagation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def fit_bootstrap_ensemble(
    factory: Callable[[int], Any],
    X: np.ndarray,
    y: np.ndarray,
    members: int = 5,
    seed: int = 0,
) -> list[Any]:
    X = np.asarray(X)
    y = np.asarray(y)
    n = len(X)
    models = []
    for i in range(members):
        s = seed * 1000 + i
        idx = np.random.default_rng(s).integers(0, n, size=n)
        models.append(factory(s).fit(X[idx], y[idx]))
    return models


def predict_members(models: list[Any], X: np.ndarray) -> np.ndarray:
    return np.stack([np.asarray(m.predict(X)) for m in models], axis=0)


def aggregate(preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    preds = np.asarray(preds)
    mean = preds.mean(axis=0)
    if preds.shape[0] == 1:
        return mean, np.zeros_like(mean)
    return mean, preds.std(axis=0, ddof=1)


def propagate(member_fields: np.ndarray, fn: Callable[[np.ndarray], Any]) -> tuple[np.ndarray, np.ndarray]:
    """Apply fn to each member's field, then aggregate the resulting quantities."""
    vals = np.stack([np.asarray(fn(f)) for f in member_fields], axis=0)
    return aggregate(vals)

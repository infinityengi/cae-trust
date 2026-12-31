"""Synthetic heteroscedastic regression benchmark and group split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    noise_std: np.ndarray


def make_regression(n: int, d: int = 4, shift: float = 0.0, seed: int = 0, noise: float = 1.0) -> Dataset:
    """noise scales the heteroscedastic noise std (1.0 = the reference benchmark; small values make
    errors model-dominated, like deterministic CFD/FEM surrogates)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n, d)).astype(np.float64)
    if d > 0:
        X[:, 0] = rng.uniform(-1.0 + shift, 1.0 + shift, size=n)

    def col(i: int) -> np.ndarray:
        return X[:, i] if i < d else np.zeros(n)

    f = np.sin(np.pi * col(0)) + 0.5 * col(1) ** 2 + 0.3 * col(2) * col(3)
    noise_std = noise * (0.1 + 0.4 * np.abs(col(0)))
    y = f + noise_std * rng.standard_normal(n)
    groups = np.clip(np.floor((col(1) + 1.0) / 2.0 * 10).astype(np.int64), 0, 9)
    return Dataset(X=X, y=y.astype(np.float64), groups=groups, noise_std=noise_std)


def split_by_group(
    groups: np.ndarray,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = np.asarray(groups)
    ids = np.unique(groups)
    rng = np.random.default_rng(seed)
    ids = ids[rng.permutation(len(ids))]
    cum = np.cumsum(fractions) / np.sum(fractions)
    cuts = [int(round(c * len(ids))) for c in cum]
    cuts[-1] = len(ids)
    bounds = [0, *cuts]
    out = []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        out.append(np.flatnonzero(np.isin(groups, ids[lo:hi])))
    return out[0], out[1], out[2]

"""Random Fourier feature ridge regression (Gaussian kernel), numpy only."""

from __future__ import annotations

import numpy as np


class RFFRidge:
    def __init__(
        self,
        n_features: int = 300,
        lengthscale: float = 0.5,
        alpha: float = 1e-3,
        seed: int = 0,
    ) -> None:
        self.n_features = n_features
        self.lengthscale = lengthscale
        self.alpha = alpha
        self.seed = seed

    def _phi(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float64) - self._mu) / self._sd
        return np.sqrt(2.0 / self.n_features) * np.cos(Z @ self._W + self._b)

    def fit(self, X: np.ndarray, y: np.ndarray) -> RFFRidge:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        self._mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self._sd = np.where(sd > 0, sd, 1.0)
        d = X.shape[1]
        # lengthscale is relative to sqrt(d): typical standardised distances grow as sqrt(d)
        self._W = rng.standard_normal((d, self.n_features)) / (self.lengthscale * np.sqrt(d))
        self._b = rng.uniform(0.0, 2.0 * np.pi, self.n_features)
        self._ymean = y.mean()
        P = self._phi(X)
        A = P.T @ P + self.alpha * np.eye(self.n_features)
        self._coef = np.linalg.solve(A, P.T @ (y - self._ymean))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._phi(X) @ self._coef + self._ymean

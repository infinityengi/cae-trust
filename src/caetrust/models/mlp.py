"""PyTorch MLP regressor and deep ensemble (CPU, float64)."""

from __future__ import annotations

import numpy as np
import torch


class MLPRegressor:
    def __init__(
        self,
        hidden: tuple[int, ...] = (64, 64),
        epochs: int = 3000,
        lr: float = 3e-3,
        weight_decay: float = 1e-5,
        seed: int = 0,
    ):
        self.hidden = tuple(hidden)
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed

    def fit(self, X: np.ndarray, Y: np.ndarray) -> MLPRegressor:
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        self._yshape = Y.shape[1:]
        Y2 = Y.reshape(len(Y), -1)
        self._xm, self._xs = X.mean(0), np.maximum(X.std(0), 1e-12)
        self._ym, self._ys = Y2.mean(0), np.maximum(Y2.std(0), 1e-12)
        Xt = torch.from_numpy((X - self._xm) / self._xs)
        Yt = torch.from_numpy((Y2 - self._ym) / self._ys)
        torch.manual_seed(self.seed)
        layers: list[torch.nn.Module] = []
        d = X.shape[1]
        for h in self.hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.SiLU()]
            d = h
        layers.append(torch.nn.Linear(d, Y2.shape[1]))
        self.net_ = torch.nn.Sequential(*layers).to(torch.float64)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        nthreads = torch.get_num_threads()
        torch.set_num_threads(1)  # tiny nets: threading only adds overhead
        try:
            for _ in range(self.epochs):
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(self.net_(Xt), Yt)
                loss.backward()
                opt.step()
        finally:
            torch.set_num_threads(nthreads)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xt = torch.from_numpy((X - self._xm) / self._xs)
        with torch.no_grad():
            out = self.net_(Xt).numpy().astype(np.float64)
        out = out * self._ys + self._ym
        return out.reshape((len(X), *self._yshape))


def fit_deep_ensemble(
    X: np.ndarray, Y: np.ndarray, members: int = 5, seed: int = 0, **kw
) -> list[MLPRegressor]:
    return [MLPRegressor(seed=seed * 1000 + i, **kw).fit(X, Y) for i in range(members)]

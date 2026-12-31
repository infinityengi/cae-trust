"""Gaussian-process regression of C_L and C_D from the design inputs of an AirfRANS case.

A plain reference for the Transolver: it sees flow speed, angle of attack and airfoil shape, never the
flow field. ``build`` writes predictions in the ``caetrust.study`` layout, so the gate, the splits and the
limits stay exactly those of the main study. It was added after the main result was known.

    python -m caetrust.airfrans_regression --data DATASET --study DIR --train-names JSON --out DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

CAMBER_X = (0.1, 0.25, 0.5, 0.75, 0.9)
THICKNESS_X = 0.3
SEEDS, MEMBERS, SHARE = 3, 5, 0.8
NOTE = (
    "follow-up added after the main airfoil result was known; same gate, splits, limits and training designs"
)


def shape_features(xy: np.ndarray, ny: np.ndarray) -> list[float]:
    """Camber at five chord stations and thickness at one, from surface points and their normals."""

    def side(mask, at):
        order = np.argsort(xy[mask, 0])
        return np.interp(at, xy[mask, 0][order], xy[mask, 1][order])

    at = np.array([*CAMBER_X, THICKNESS_X])
    a, b = side(ny > 0, at), side(ny < 0, at)
    return [*((a + b) / 2)[:-1], abs(a[-1] - b[-1])]


class GP:
    """Matern-5/2 kernel with one length scale per input, plus a linear trend and noise.

    Hyperparameters maximise the marginal likelihood of the training data only.
    """

    TREND = 10.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> GP:
        self.x_mean, self.x_std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-12)
        self.y_mean, self.y_std = float(y.mean()), max(float(y.std()), 1e-12)
        self.x, t = (x - self.x_mean) / self.x_std, (y - self.y_mean) / self.y_std
        d = x.shape[1]

        def loss(q):
            try:
                c = cho_factor(self._kernel(self.x, q) + np.exp(q[-1]) * np.eye(len(t)), lower=True)
            except np.linalg.LinAlgError:
                return 1e10
            return float(0.5 * t @ cho_solve(c, t) + np.log(np.diag(c[0])).sum())

        start = np.r_[np.full(d, -1.0), -1.0, -7.0]
        bounds = [(-6.0, 3.0)] * d + [(-8.0, 4.0), (-14.0, 0.0)]
        self.q = minimize(loss, start, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200}).x
        c = cho_factor(self._kernel(self.x, self.q) + np.exp(self.q[-1]) * np.eye(len(t)), lower=True)
        self.weights = cho_solve(c, t)
        return self

    def _kernel(self, a, q):
        z = a[:, None, :] - self.x[None, :, :]
        r = np.sqrt(5.0 * np.maximum(((z * np.exp(q[:-2])) ** 2).sum(axis=-1), 1e-24))
        return np.exp(q[-2]) * (1 + r + r * r / 3) * np.exp(-r) + self.TREND * (1 + a @ self.x.T)

    def predict(self, x: np.ndarray) -> np.ndarray:
        a = (x - self.x_mean) / self.x_std
        return self.y_mean + self.y_std * (self._kernel(a, self.q) @ self.weights)


def member_predictions(x, y, x_new, *, seeds=SEEDS, members=MEMBERS, share=SHARE) -> np.ndarray:
    """(seeds, members, designs, 2): every member is fitted on a random share of the training designs."""
    out = np.empty((seeds, members, len(x_new), 2))
    k = round(share * len(x))
    for s in range(seeds):
        for m in range(members):
            idx = np.random.default_rng([s, m]).choice(len(x), k, replace=False)
            out[s, m, :, 0] = GP().fit(x[idx], y[idx, 0]).predict(x_new)
            out[s, m, :, 1] = np.exp(GP().fit(x[idx], np.log(y[idx, 1])).predict(x_new))
    return out


def case_inputs(job: tuple[str, str]) -> tuple[list[float], list[float]]:
    """(design inputs, solver C_L and C_D) of one dataset case."""
    from caetrust.data.airfrans import CaseParams, load_case
    from caetrust.data.airfrans_forces import force_coefficients

    data_dir, name = job
    p = CaseParams.from_name(name)
    internal, foil = load_case(Path(data_dir), name)
    f = force_coefficients(internal, foil, p.u_inf, p.aoa_deg)
    shape = shape_features(np.asarray(foil.points)[:, :2], np.asarray(foil.point_data["Normals"])[:, 1])
    return [p.aoa_deg, float(np.log(p.u_inf)), *shape], [f["cl"], f["cd"]]


def check_training_names(train: list[str], held_out: list[str]) -> None:
    from caetrust.data.airfrans_groups import M5_TRAIN_SHA256, shared_airfoils
    from caetrust.train.spec import names_sha256

    if names_sha256(train) != M5_TRAIN_SHA256:
        raise ValueError("training designs are not the recorded list of the main study")
    if shared_airfoils(train, held_out):
        raise ValueError("a training airfoil is also a calibration, test or shifted airfoil")


def build(data_dir: Path, study_dir: Path, train: list[str], out: Path, workers: int = 16) -> dict:
    from concurrent.futures import ProcessPoolExecutor

    from caetrust.study import StudyData

    base = StudyData.load(study_dir / "airfrans-m5.npz")
    names = base.names.tolist()
    check_training_names(train, names)
    with ProcessPoolExecutor(workers) as ex:
        got = list(ex.map(case_inputs, [(str(data_dir), n) for n in [*train, *names]], chunksize=4))
    x, y = np.array([g[0] for g in got]), np.array([g[1] for g in got])
    n = len(train)
    if not np.allclose(y[n:], base.y, rtol=0, atol=1e-9):
        raise ValueError("solver coefficients differ from those of the main study")
    t0 = time.perf_counter()
    pred = member_predictions(x[:n], y[:n], x[n:])
    seconds = (time.perf_counter() - t0) / SEEDS
    out.mkdir(parents=True, exist_ok=True)
    StudyData(base.names, base.family, base.shift, base.y, pred).save(out / "airfrans-gp.npz")
    main = json.loads((study_dir / "costs.json").read_text())
    costs = {
        "solver_h": main["solver_h"],
        "surrogate_h": 0.0,
        "train_h": seconds / 3600,
        "measured": True,
        "note": main["note"].split("; surrogate")[0]
        + "; training: measured time to fit five members and predict every design; "
        "separate prediction time not charged. " + NOTE,
    }
    (out / "costs.json").write_text(json.dumps(costs, indent=1) + "\n")
    return {"n_train": n, "train_s": seconds}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="AirfRANS Dataset folder")
    ap.add_argument("--study", type=Path, required=True, help="folder with airfrans-m5.npz and costs.json")
    ap.add_argument("--train-names", type=Path, required=True, help="JSON list of the 368 training designs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(build(a.data, a.study, json.loads(a.train_names.read_text()), a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

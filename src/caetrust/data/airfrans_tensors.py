"""AirfRANS point-cloud tensors: features, targets, normaliser, subsample, cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from caetrust.data.airfrans import CaseParams, load_case
from caetrust.data.airfrans_forces import _match

FEATURES = ("x", "y", "ux_inf", "uy_inf", "sdf", "nx", "ny")
TARGETS = ("ux", "uy", "p", "nut")


def case_arrays(data_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return X float32 (N,7), Y float32 (N,4), surface bool (N,) in file order."""
    internal, aerofoil = load_case(data_dir, name)
    prm = CaseParams.from_name(name)
    pts = np.asarray(internal.points, dtype=np.float64)[:, :2]
    u = np.asarray(internal.point_data["U"])
    surface = u[:, 0] == 0
    air_xy = np.asarray(aerofoil.points, dtype=np.float64)[:, :2]
    if "implicit_distance" in internal.point_data:
        sdf = np.asarray(internal.point_data["implicit_distance"], dtype=np.float64)
    else:
        d = np.linalg.norm(pts[:, None, :] - air_xy[None, :, :], axis=-1)
        sdf = d.min(axis=1)
    normals = np.zeros((len(pts), 2))
    to_air = _match(pts[surface], air_xy)
    normals[surface] = np.asarray(aerofoil.point_data["Normals"], dtype=np.float64)[to_air, :2]
    a = np.deg2rad(prm.aoa_deg)
    n = len(pts)
    X = np.column_stack(
        [
            pts[:, 0],
            pts[:, 1],
            np.full(n, prm.u_inf * np.cos(a)),
            np.full(n, prm.u_inf * np.sin(a)),
            sdf,
            normals[:, 0],
            normals[:, 1],
        ]
    ).astype(np.float32)
    Y = np.column_stack(
        [
            u[:, 0],
            u[:, 1],
            np.asarray(internal.point_data["p"]),
            np.asarray(internal.point_data["nut"]),
        ]
    ).astype(np.float32)
    return X, Y, surface


class Normalizer:
    """Per-column mean/std (float64) fitted on training cases only."""

    def __init__(self) -> None:
        self.mean_x = self.std_x = self.mean_y = self.std_y = None

    def fit(self, arrays: list[tuple[np.ndarray, np.ndarray]]) -> Normalizer:
        x = np.concatenate([np.asarray(a, dtype=np.float64) for a, _ in arrays])
        y = np.concatenate([np.asarray(b, dtype=np.float64) for _, b in arrays])
        self.mean_x, self.mean_y = x.mean(axis=0), y.mean(axis=0)
        self.std_x = np.maximum(x.std(axis=0), 1e-12)
        self.std_y = np.maximum(y.std(axis=0), 1e-12)
        return self

    def apply_x(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float64) - self.mean_x) / self.std_x).astype(np.float32)

    def apply_y(self, y: np.ndarray) -> np.ndarray:
        return ((np.asarray(y, dtype=np.float64) - self.mean_y) / self.std_y).astype(np.float32)

    def invert_y(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, dtype=np.float64) * self.std_y + self.mean_y).astype(np.float32)

    def to_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("mean_x", "std_x", "mean_y", "std_y")}

    @classmethod
    def from_dict(cls, d: dict) -> Normalizer:
        o = cls()
        for k in ("mean_x", "std_x", "mean_y", "std_y"):
            setattr(o, k, np.asarray(d[k], dtype=np.float64))
        return o


def subsample(n: int, seed: int, surface: np.ndarray) -> np.ndarray:
    """n indices without replacement; all surface nodes kept when n >= surface.sum()."""
    surface = np.asarray(surface, dtype=bool)
    total = len(surface)
    n = min(n, total)
    rng = np.random.default_rng(seed)
    surf = np.flatnonzero(surface)
    if n < len(surf):
        return np.sort(rng.choice(surf, size=n, replace=False))
    vol = np.flatnonzero(~surface)
    pick = rng.choice(vol, size=n - len(surf), replace=False)
    return np.sort(np.concatenate([surf, pick]))


def write_cache(data_dir: Path, names: list[str], out_dir: Path, before_case=None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for nm in names:
        if before_case is not None:
            before_case(nm)
        X, Y, s = case_arrays(data_dir, nm)
        np.savez(out_dir / f"{nm}.npz", X=X, Y=Y, surface=s)
    meta = {"names": list(names), "features": list(FEATURES), "targets": list(TARGETS)}
    (out_dir / "cache.json").write_text(json.dumps(meta, indent=1) + "\n")


def read_cache(out_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(Path(out_dir) / f"{name}.npz") as z:
        return z["X"], z["Y"], z["surface"]

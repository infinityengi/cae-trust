"""Parametric L-bracket: parameters, Sobol designs and a gmsh .geo writer.

SI units (m, N), angles in degrees. This module only writes .geo text; gmsh
(GPL) runs only inside the container.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

PARAM_NAMES = ("L", "H", "W", "t", "r", "d", "theta_deg")

RANGES_IN: dict[str, tuple[float, float]] = {
    "L": (0.06, 0.10),
    "H": (0.04, 0.08),
    "W": (0.02, 0.04),
    "t": (0.004, 0.008),
    "r": (0.003, 0.008),
    "d": (0.006, 0.012),
    "theta_deg": (-15, 15),
}
RANGES_THIN = {**RANGES_IN, "t": (0.0025, 0.0035)}
RANGES_ROTATED = {**RANGES_IN, "theta_deg": (30, 45)}

FORCE_N = 200.0


@dataclass(frozen=True)
class BracketParams:
    L: float
    H: float
    W: float
    t: float
    r: float
    d: float
    theta_deg: float

    def to_array(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in PARAM_NAMES], dtype=np.float64)

    @classmethod
    def from_array(cls, a) -> BracketParams:
        a = np.asarray(a, dtype=np.float64).ravel()
        if a.shape != (len(PARAM_NAMES),):
            raise ValueError(f"expected {len(PARAM_NAMES)} values, got {a.shape}")
        return cls(**{n: float(v) for n, v in zip(PARAM_NAMES, a, strict=True)})


def volume(p: BracketParams) -> float:
    return p.W * (p.L * p.t + (p.H - p.t) * p.t + p.r**2 * (1 - math.pi / 4)) - (math.pi * p.d**2 / 4 * p.t)


def check(p: BracketParams) -> None:
    if not all(v > 0 for v in (p.L, p.H, p.W, p.t, p.r, p.d)):
        raise ValueError("all lengths must be > 0")
    if p.t + p.r + p.d + 0.008 > p.L:
        raise ValueError("t + r + d + 0.008 must be <= L")
    if p.H - p.t - p.r < 0.01:
        raise ValueError("H - t - r must be >= 0.01")
    if p.d + 0.008 > p.W:
        raise ValueError("d + 0.008 must be <= W")
    if abs(p.theta_deg) > 90:
        raise ValueError("|theta_deg| must be <= 90")


def midpoint(ranges: dict[str, tuple[float, float]]) -> BracketParams:
    return BracketParams(**{n: (ranges[n][0] + ranges[n][1]) / 2 for n in PARAM_NAMES})


def sample_designs(n: int, ranges: dict[str, tuple[float, float]], seed: int) -> list[BracketParams]:
    sampler = qmc.Sobol(d=len(PARAM_NAMES), scramble=True, rng=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*power of 2.*")
        u = sampler.random(n)
    lo = np.array([ranges[k][0] for k in PARAM_NAMES], dtype=np.float64)
    hi = np.array([ranges[k][1] for k in PARAM_NAMES], dtype=np.float64)
    designs = [BracketParams.from_array(lo + row * (hi - lo)) for row in u]
    for p in designs:
        check(p)
    return designs


def load_vector(theta_deg: float, force: float = FORCE_N) -> np.ndarray:
    th = math.radians(theta_deg)
    return force * np.array([0.0, math.sin(th), -math.cos(th)], dtype=np.float64)


def bracket_geo(p: BracketParams, mesh_size: float | None = None, refine_size: float | None = None) -> str:
    check(p)
    h = mesh_size if mesh_size is not None else p.t / 2
    if refine_size is not None and not 0 < refine_size <= h:
        raise ValueError("refine_size must satisfy 0 < refine_size <= mesh_size")
    L, H, W, t, r, d = p.L, p.H, p.W, p.t, p.r, p.d
    xc = t + r + (L - t - r) / 2
    yc = W / 2
    eps = t / 10
    pts = [
        (0.0, 0.0),
        (t, 0.0),
        (t, H - t - r),
        (t + r, H - t),
        (L, H - t),
        (L, H),
        (0.0, H),
        (t + r, H - t - r),  # fillet centre
    ]
    lines = ['SetFactory("OpenCASCADE");', f"h = {h!r};"]
    for i, (x, z) in enumerate(pts, start=1):
        lines.append(f"Point({i}) = {{{x!r}, 0, {z!r}, h}};")
    lines += [
        "Line(1) = {1, 2};",
        "Line(2) = {2, 3};",
        # counter-clockwise arc from (t+r, H-t) to (t, H-t-r), traversed reversed
        "Circle(3) = {4, 8, 3};",
        "Line(4) = {4, 5};",
        "Line(5) = {5, 6};",
        "Line(6) = {6, 7};",
        "Line(7) = {7, 1};",
        "Curve Loop(1) = {1, 2, -3, 4, 5, 6, 7};",
        "Plane Surface(1) = {1};",
        f"ex[] = Extrude {{0, {W!r}, 0}} {{ Surface{{1}}; }};",
        f"Cylinder(100) = {{{xc!r}, {yc!r}, {H - t - eps!r}, 0, 0, {t + 2 * eps!r}, {d / 2!r}}};",
        "vol[] = BooleanDifference{ Volume{ex[1]}; Delete; }{ Volume{100}; Delete; };",
        'Physical Volume("solid") = {vol[0]};',
        f"fixed[] = Surface In BoundingBox{{-1e-6, -1e-6, -1e-6, 1e-6, {W + 1e-6!r}, {H + 1e-6!r}}};",
        f"load[] = Surface In BoundingBox{{{L - 1e-6!r}, -1e-6, -1e-6, "
        f"{L + 1e-6!r}, {W + 1e-6!r}, {H + 1e-6!r}}};",
        'Physical Surface("fixed") = {fixed[]};',
        'Physical Surface("load") = {load[]};',
        "Mesh.ElementOrder = 2;",
        f"Mesh.MeshSizeMax = {h!r};",
        f"Mesh.MeshSizeMin = {(h if refine_size is None else refine_size) / 2!r};",
        "Mesh.MeshSizeFromCurvature = 12;",
        "Mesh.MshFileVersion = 2.2;",
        "Mesh.SaveAll = 0;",
    ]
    if refine_size is not None:
        b = t / 4
        rf = refine_size
        lines += [
            "Field[1] = Box;",
            f"Field[1].VIn = {rf!r};",
            f"Field[1].VOut = {h!r};",
            f"Field[1].XMin = {t - b!r};",
            f"Field[1].XMax = {t + r + b!r};",
            "Field[1].YMin = -1;",
            "Field[1].YMax = 1;",
            f"Field[1].ZMin = {H - t - r - b!r};",
            f"Field[1].ZMax = {H - t + b!r};",
            f"Field[1].Thickness = {2 * h!r};",
            "Field[2] = Box;",
            f"Field[2].VIn = {rf!r};",
            f"Field[2].VOut = {h!r};",
            f"Field[2].XMin = {xc - d / 2 - b!r};",
            f"Field[2].XMax = {xc + d / 2 + b!r};",
            f"Field[2].YMin = {yc - d / 2 - b!r};",
            f"Field[2].YMax = {yc + d / 2 + b!r};",
            "Field[2].ZMin = -1;",
            "Field[2].ZMax = 1;",
            f"Field[2].Thickness = {2 * h!r};",
            "Field[3] = Min;",
            "Field[3].FieldsList = {1, 2};",
            "Background Field = 3;",
        ]
    return "\n".join(lines) + "\n"

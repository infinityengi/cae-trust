"""Synthetic AirfRANS-layout NACA cases for CI (no real data, no solver).

Writes a small structured O-grid around a NACA 4-digit section with analytic fields,
in the same file layout as the dataset (``caetrust.data.airfrans.case_paths``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from caetrust.data.airfrans import CaseParams, case_paths
from caetrust.geometry.naca import naca4

Z = 0.5  # dataset slice plane
GROWTH = 1.4
FIELDS = ("flow", "uniform_p", "linear_p")


def _closed_normals(wall: np.ndarray) -> np.ndarray:
    """Unit inward normals (CCW loop) whose cell-averaged force closes exactly."""
    nxt = np.roll(wall, -1, axis=0)
    seg = nxt - wall
    length = np.linalg.norm(seg, axis=1)
    seg_n = np.column_stack([-seg[:, 1], seg[:, 0]]) / length[:, None]  # left = inward
    v = seg_n + np.roll(seg_n, 1, axis=0)
    phi = np.arctan2(v[:, 1], v[:, 0])
    w = 0.5 * (length + np.roll(length, 1))  # sum_i w_i n_i = sum_c L_c (n_c)
    for _ in range(20):
        n = np.column_stack([np.cos(phi), np.sin(phi)])
        r = (w[:, None] * n).sum(axis=0)
        if np.linalg.norm(r) < 1e-15:
            break
        t = np.column_stack([-n[:, 1], n[:, 0]])
        jac = (w[:, None, None] * t[:, :, None] * t[:, None, :]).sum(axis=0)
        phi = phi + t @ np.linalg.solve(jac, -r)
    return np.column_stack([np.cos(phi), np.sin(phi)])


def _fields(pts: np.ndarray, dist: np.ndarray, p: CaseParams, field: str, wall: np.ndarray):
    a = np.deg2rad(p.aoa_deg)
    x, y = pts[:, 0], pts[:, 1]
    prof = np.tanh(dist / 0.03) * (1.0 + 0.1 * np.sin(2.0 * np.pi * x))
    u = np.zeros((len(pts), 3))
    u[:, 0] = p.u_inf * prof * np.cos(a) + 0.05 * p.u_inf * prof * y
    u[:, 1] = p.u_inf * prof * np.sin(a) + 0.05 * p.u_inf * prof * x
    u[wall] = 0.0
    if field == "uniform_p":
        pr = np.full(len(pts), 1000.0)
    elif field == "linear_p":
        pr = 1000.0 * y
    else:
        pr = 0.5 * p.u_inf**2 * (0.3 * np.cos(2.0 * np.pi * x) * np.exp(-dist / 0.3) - 0.2 * y)
    nut = 1e-4 * np.tanh(dist / 0.05)
    return (
        u.astype(np.float32),
        pr.astype(np.float32),
        nut.astype(np.float32),
    )


def write_case(data_dir: Path, name: str, n_wall=80, n_layers=12, outer=1.0, field="flow") -> Path:
    """Write data_dir/name/ with internal.vtu, aerofoil.vtp, freestream.vtp."""
    import pyvista as pv

    if field not in FIELDS:
        raise ValueError(f"field must be one of {FIELDS}")
    prm = CaseParams.from_name(name)
    code = f"{int(round(prm.digits[0]))}{int(round(prm.digits[1]))}{int(round(prm.digits[2])):02d}"
    dense = naca4(code, n=200)
    if np.linalg.norm(dense[0] - dense[-1]) < 1e-9:  # closed TE: drop duplicate end point
        dense = dense[:-1]
    t = np.linspace(0.0, len(dense) - 1.0, n_wall)
    idx = np.arange(len(dense))
    wall = np.column_stack([np.interp(t, idx, dense[:, 0]), np.interp(t, idx, dense[:, 1])])

    centre = np.array([0.5, 0.0])
    rel = wall - centre
    r_w = np.linalg.norm(rel, axis=1)
    unit = rel / r_w[:, None]
    r_out = 0.5 + outer
    s = (GROWTH ** np.arange(n_layers + 1) - 1.0) / (GROWTH**n_layers - 1.0)
    # node (k, i): radial from the centre, wall at k=0, outer ring at k=n_layers
    radius = r_w[None, :] + s[:, None] * (r_out - r_w[None, :])
    xy = centre + radius[:, :, None] * unit[None, :, :]
    dist = (radius - r_w[None, :]).ravel()
    xy = xy.reshape(-1, 2)
    pts = np.column_stack([xy, np.full(len(xy), Z)])
    wall_mask = np.zeros(len(xy), dtype=bool)
    wall_mask[:n_wall] = True

    ii = np.arange(n_wall)
    quads = []
    for k in range(n_layers):
        a, b = k * n_wall + ii, k * n_wall + (ii + 1) % n_wall
        c, d = a + n_wall, b + n_wall
        quads.append(np.column_stack([np.full(n_wall, 4), a, c, d, b]))
    cells = np.vstack(quads).astype(np.int64).ravel()
    ctype = np.full(n_layers * n_wall, pv.CellType.QUAD, dtype=np.uint8)
    grid = pv.UnstructuredGrid(cells, ctype, pts)
    u, pr, nut = _fields(pts, dist, prm, field, wall_mask)
    grid.point_data["U"] = u
    grid.point_data["p"] = pr
    grid.point_data["nut"] = nut
    grid.point_data["implicit_distance"] = dist.astype(np.float32)

    def loop(points, normals=None, sl=slice(None)):
        n = len(points)
        lines = np.column_stack([np.full(n, 2), np.arange(n), (np.arange(n) + 1) % n]).ravel()
        poly = pv.PolyData(points.copy(), lines=lines)
        poly.point_data["U"] = u[sl]
        poly.point_data["p"] = pr[sl]
        poly.point_data["nut"] = nut[sl]
        if normals is not None:
            poly.point_data["Normals"] = normals
        return poly

    nrm = np.column_stack([_closed_normals(wall), np.zeros(n_wall)])
    aero = loop(pts[:n_wall], nrm, slice(0, n_wall))
    aero.point_data["U"] = np.zeros((n_wall, 3), dtype=np.float32)
    free = loop(pts[-n_wall:], None, slice(-n_wall, None))

    paths = case_paths(data_dir, name)
    paths["internal"].parent.mkdir(parents=True, exist_ok=True)
    grid.save(paths["internal"])
    aero.save(paths["aerofoil"])
    free.save(paths["freestream"])
    return paths["internal"].parent


def write_manifest(data_dir: Path, splits: dict[str, list[str]]) -> Path:
    """Write data_dir/manifest.json with the given split keys (AirfRANS layout)."""
    path = Path(data_dir) / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: list(v) for k, v in splits.items()}, indent=1) + "\n")
    return path

"""Force coefficients (C_D, C_L) of an AirfRANS case, from the airfrans definition.

The definition follows airfrans 0.1.5.1 ``Simulation.force_coefficient(reference=True)``
(MIT, Extrality): wall shear stress from the deviatoric-style strain rate at the no-slip
nodes, pressure and shear integrated over the aerofoil line cells, rotated into the
wind frame and normalised by 0.5*rho*u_inf^2. The code here is written from that formula
(see NOTICE) and checked against the library on synthetic cases only.
"""

from __future__ import annotations

import numpy as np

from caetrust.data.airfrans import NU, RHO


def _positions(xy: np.ndarray) -> list[tuple[float, float]]:
    xy = np.asarray(xy, dtype=np.float64) + 0.0  # +0.0 folds -0.0 into 0.0
    return list(map(tuple, xy.tolist()))


def _match(src_xy: np.ndarray, dst_xy: np.ndarray) -> np.ndarray:
    """Index into dst of the unique exact 2D position match of every src point."""
    table: dict[tuple[float, float], int] = {}
    for j, key in enumerate(_positions(dst_xy)):
        if key in table:
            raise ValueError("duplicate 2D position among aerofoil points")
        table[key] = j
    idx = np.empty(len(src_xy), dtype=np.int64)
    for i, key in enumerate(_positions(src_xy)):
        j = table.get(key)
        if j is None:
            raise ValueError("surface node has no exact match among aerofoil points")
        idx[i] = j
    if len(np.unique(idx)) != len(idx) or len(idx) != len(dst_xy):
        raise ValueError("surface nodes and aerofoil points are not one-to-one")
    return idx


def force_coefficients(
    internal, aerofoil, u_inf: float, aoa_deg: float, rho: float = RHO, nu: float = NU
) -> dict[str, float]:
    """Return cd, cdp, cdv, cl, clp, clv (float64) for one case."""
    u_all = np.asarray(internal.point_data["U"], dtype=np.float64)
    surface = np.flatnonzero(u_all[:, 0] == 0)
    surf_xy = np.asarray(internal.points, dtype=np.float64)[surface, :2]
    air_xy = np.asarray(aerofoil.points, dtype=np.float64)[:, :2]
    to_air = _match(surf_xy, air_xy)  # surface node k -> aerofoil point to_air[k]
    normals = np.asarray(aerofoil.point_data["Normals"], dtype=np.float64)[to_air, :2]

    work = internal.copy()
    work.point_data["U"] = u_all
    jac = work.compute_derivative(scalars="U", gradient="jacobian").point_data["jacobian"]
    jac = np.asarray(jac, dtype=np.float64).reshape(-1, 3, 3)[surface, :2, :2]
    s = 0.5 * (jac + jac.transpose(0, 2, 1))
    s = s - np.trace(s, axis1=-2, axis2=-1).reshape(-1, 1, 1) * np.eye(2)[None] / 3.0
    wss_s = -np.einsum("kij,kj->ki", 2.0 * nu * s, normals)

    p_s = np.asarray(internal.point_data["p"], dtype=np.float64)[surface]
    wss = np.zeros((len(air_xy), 2))
    p = np.zeros(len(air_xy))
    wss[to_air] = wss_s
    p[to_air] = p_s

    air = aerofoil.copy()
    air.clear_data()
    air.point_data["Normals"] = np.asarray(aerofoil.point_data["Normals"], dtype=np.float64)
    air.point_data["wss"] = wss
    air.point_data["p"] = p
    cells = air.point_data_to_cell_data(pass_point_data=False)
    length = np.asarray(
        cells.compute_cell_sizes(length=True, area=False, volume=False)["Length"], dtype=np.float64
    ).reshape(-1, 1)
    n_c = np.asarray(cells.cell_data["Normals"], dtype=np.float64)[:, :2]
    p_c = np.asarray(cells.cell_data["p"], dtype=np.float64).reshape(-1, 1)
    wss_c = np.asarray(cells.cell_data["wss"], dtype=np.float64)

    fp = rho * (p_c * n_c * length).sum(axis=0)
    fv = rho * (wss_c * length).sum(axis=0)
    a = np.deg2rad(float(aoa_deg))
    basis = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    q = 0.5 * rho * float(u_inf) ** 2
    cp, cv = basis @ fp / q, basis @ fv / q
    cdp, cdv, clp, clv = (float(cp[0]), float(cv[0]), float(cp[1]), float(cv[1]))
    return {"cd": cdp + cdv, "cdp": cdp, "cdv": cdv, "cl": clp + clv, "clp": clp, "clv": clv}

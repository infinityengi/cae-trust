"""Solve chosen bracket designs with CalculiX, keep the stress field, and render it (CPU only).

    python scripts/media/stress_render.py solve  --ids in-000,thin-00 --work DIR
    python scripts/media/stress_render.py render --ids in-000,thin-00 --work DIR --out FIGURE.png

Rendering needs OpenGL. On a shared GPU host, set ``LIBGL_ALWAYS_SOFTWARE=1`` or render the saved
``.npz`` fields on another machine; only ``solve`` needs the solver.
"""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SOLVER = "ITERATIVE CHOLESKY"
WARP = 15.0


def _solve(job) -> str:
    from caetrust.data.bracket import default_refine_size, solve_design
    from caetrust.fem.mesh import read_msh22
    from caetrust.fem.stress import von_mises
    from caetrust.solvers.calculix import parse_dat

    cid, kind, p, work = job
    d = Path(work) / cid
    r = solve_design(p, d, keep=True, solver=SOLVER, timeout_s=2700, refine_size=default_refine_size(p))
    mesh = read_msh22(d / "mesh.msh")
    u, s = parse_dat(d / "job.dat", len(mesh.nodes), len(mesh.elems))
    vm = von_mises(s).reshape(len(mesh.elems), -1)
    np.savez_compressed(
        Path(work) / f"{cid}.npz", nodes=mesh.nodes, elems=mesh.elems, u=u, vm=vm.mean(axis=1),
        peak=r["sigma_vm_max"], kind=kind, params=json.dumps(p.__dict__),
    )  # fmt: skip
    shutil.rmtree(d, ignore_errors=True)
    return f"{cid}: peak {r['sigma_vm_max'] / 1e6:.1f} MPa, {r['wall_s']:.0f} s"


def surface(path: Path, warp: float = 0.0):
    """Outer surface with nodal von Mises stress in MPa (element means averaged to nodes, display only)."""
    import pyvista as pv

    z = np.load(path)
    e = z["elems"][:, :4]
    cells = np.column_stack([np.full(len(e), 4), e]).ravel()
    g = pv.UnstructuredGrid(cells, np.full(len(e), pv.CellType.TETRA), z["nodes"] + warp * z["u"])
    g.cell_data["vm"] = z["vm"] / 1e6
    surf = g.cell_data_to_point_data().extract_surface(algorithm="dataset_surface")
    return surf, float(z["peak"]) / 1e6, str(z["kind"]), json.loads(str(z["params"]))


def render(work: Path, ids: list[str], out: Path) -> None:
    import matplotlib
    import pyvista as pv

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from caetrust.report.figures import INK, STYLE

    label = {"in": "In distribution", "thin": "Thin plate", "rotated": "Rotated load"}
    shots, vmax = [], 0.0
    parts = [surface(work / f"{i}.npz", warp=WARP) for i in ids]
    vmax = max(float(np.percentile(s["vm"], 99.7)) for s, *_ in parts)
    for surf, *_ in parts:
        pl = pv.Plotter(off_screen=True, window_size=(1000, 900))
        pl.set_background("white")
        pl.add_mesh(
            surf, scalars="vm", cmap="magma_r", clim=(0, vmax), smooth_shading=True, split_sharp_edges=True,
            show_scalar_bar=False, ambient=0.4, diffuse=0.7,
        )  # fmt: skip
        c = np.array(surf.center)
        pl.camera_position = [c + np.array([0.15, -0.22, 0.15]), c, (0, 0, 1)]
        pl.reset_camera(bounds=surf.bounds)
        pl.camera.zoom(1.12)
        pl.enable_anti_aliasing("ssaa")
        shots.append(pl.screenshot(return_img=True))
        pl.close()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(ids), figsize=(3.2 * len(ids), 3.3))
        for ax, img, (_, peak, kind, p) in zip(np.atleast_1d(axes), shots, parts, strict=True):
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(label[kind])
            ax.text(
                0, -0.02, f"t = {p['t'] * 1e3:.1f} mm, load angle {p['theta_deg']:.0f}°\npeak {peak:.0f} MPa",
                transform=ax.transAxes, va="top", fontsize=8.5, color=INK,
            )  # fmt: skip
        sm = plt.cm.ScalarMappable(cmap="magma_r", norm=plt.Normalize(0, vmax))
        fig.colorbar(sm, ax=axes, shrink=0.75, label="von Mises stress (MPa)", extend="max")
        fig.text(0.13, 0.03, f"Displacement drawn {WARP:g} times larger.", fontsize=8.5, color=INK)
        fig.savefig(out, bbox_inches="tight", metadata={"Software": None})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("solve", "render"))
    ap.add_argument("--ids", required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    ids = a.ids.split(",")
    if a.cmd == "render":
        if a.out is None:
            ap.error("render needs --out")
        render(a.work, ids, a.out)
        return
    from caetrust.data.bracket import designs_m2

    a.work.mkdir(parents=True, exist_ok=True)
    jobs = [(c, k, p, str(a.work)) for c, k, p in designs_m2() if c in ids]
    with ProcessPoolExecutor(3) as ex:
        print("\n".join(ex.map(_solve, jobs)))


if __name__ == "__main__":
    main()

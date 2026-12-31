"""Flow pictures for the airfoil track: OpenFOAM fields beside the trained five-network ensemble.

    python scripts/media/flow_fields.py predict --data DATASET --ckpt DIR --work DIR   # CPU, minutes
    python scripts/media/flow_fields.py draw --data DATASET --work DIR --out docs/figures

Cases come from the official AirfRANS test set by a fixed rule: median lift error, largest lift error and
highest angle of attack. The flows are steady, so moving particles follow a fixed velocity field.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RESULT = REPO / "results" / "transolver-ensemble.json"
VIEW = (-0.35, 1.75, -0.48, 0.48)


def pick(names: list[str], cl_true, cl_pred) -> dict[str, str]:
    from caetrust.data.airfrans import CaseParams

    e = np.abs(np.asarray(cl_pred) - np.asarray(cl_true))
    aoa = [CaseParams.from_name(n).aoa_deg for n in names]
    return {
        "median": names[int(np.argsort(e, kind="stable")[(len(e) - 1) // 2])],
        "worst": names[int(np.argmax(e))],
        "steepest": names[int(np.argmax(aoa))],
    }


def cases(data: Path) -> dict[str, str]:
    from caetrust.data.airfrans_manifest import official_split
    from caetrust.train.spec import names_sha256

    res = json.loads(RESULT.read_text())
    names, per = official_split(data, "full")[1], res["per_case"]
    if names_sha256(names) != res["split"]["names_sha256"]:
        raise SystemExit("the dataset's test list differs from the evaluated one")
    return pick(names, per["cl_true"], per["cl_pred"])


def predict(data: Path, ckpt: Path, work: Path) -> None:
    from caetrust.data.airfrans_tensors import case_arrays
    from caetrust.train.ensemble import TransolverEnsemble
    from caetrust.train.spec import sha256_file

    want = [m["last_pt_sha256"] for m in json.loads(RESULT.read_text())["members"]]
    if [sha256_file(p) for p in sorted(ckpt.glob("member_*/last.pt"))] != want:
        raise SystemExit("the checkpoints are not those of the evaluated ensemble")
    ens = TransolverEnsemble.from_dir(ckpt)
    n = ens.normalizer
    work.mkdir(parents=True, exist_ok=True)
    for name in sorted(set(cases(data).values())):
        x, _, _ = case_arrays(data, name)
        y = ens.predict_normalised(n.apply_x(x)).astype(np.float64) * n.std_y + n.mean_y
        np.savez(work / f"{name}.npz", members=y.astype(np.float32))
        print("predicted", name, flush=True)


class Flow:
    """Solver and mean predicted fields of one case, scaled by free-stream speed and chord."""

    def __init__(self, data: Path, work: Path, name: str) -> None:
        import pyvista as pv

        from caetrust.data.airfrans import CaseParams, load_case

        self.name, self.p = name, CaseParams.from_name(name)
        self.mesh, foil = load_case(data, name)
        self.members = np.load(work / f"{name}.npz")["members"]
        u = self.p.u_inf
        mean = self.members.mean(axis=0).astype(np.float64)
        truth = np.asarray(self.mesh.point_data["U"], dtype=np.float64)[:, :2]
        p = np.asarray(self.mesh.point_data["p"], dtype=np.float64)
        flat = pv.UnstructuredGrid(self.mesh.cells, self.mesh.celltypes, np.asarray(self.mesh.points))
        for tag, vel, prs in (("solver", truth, p), ("network", mean[:, :2], mean[:, 2])):
            flat.point_data[f"{tag}_U"] = np.column_stack([vel / u, np.zeros(len(vel))])
            flat.point_data[f"{tag}_p"] = prs / (0.5 * u * u)
            grad = flat.compute_derivative(f"{tag}_U", gradient="g").point_data["g"]
            flat.point_data[f"{tag}_w"] = grad[:, 3] - grad[:, 1]
        self.flat = flat
        xy = np.asarray(foil.points)[:, :2]
        top = np.asarray(foil.point_data["Normals"])[:, 1] > 0
        up, low = xy[top][np.argsort(xy[top, 0])], xy[~top][np.argsort(xy[~top, 0])]
        self.outline = np.vstack([up, low[::-1]])
        wall = np.flatnonzero(np.asarray(self.mesh.point_data["U"])[:, 0] == 0)
        self.wall_xy = np.asarray(self.mesh.points)[wall, :2]
        self.cp_true = p[wall] / (0.5 * u * u)
        self.cp_members = self.members[:, wall, 2] / (0.5 * u * u)

    def title(self) -> str:
        return f"{self.p.aoa_deg:.1f}° angle of attack, {self.p.u_inf:.0f} m/s"

    def grid(self, nx: int = 1050, view=VIEW) -> dict:
        import pyvista as pv
        from matplotlib.path import Path as Outline

        x0, x1, y0, y1 = view
        ny = round(nx * (y1 - y0) / (x1 - x0))
        x, y = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
        gx, gy = np.meshgrid(x, y)
        z = float(np.asarray(self.flat.points)[0, 2])
        got = pv.PolyData(np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])).sample(self.flat)
        solid = Outline(self.outline).contains_points(np.column_stack([gx.ravel(), gy.ravel()]))
        solid |= np.asarray(got.point_data["vtkValidPointMask"]) == 0
        out = {"x": x, "y": y, "solid": solid.reshape(gx.shape)}
        for k in ("solver_U", "solver_p", "solver_w", "network_U", "network_p", "network_w"):
            v = np.array(got.point_data[k], dtype=float)
            v[solid] = np.nan
            out[k] = v.reshape(*gx.shape, *v.shape[1:])
        return out


def _panel(ax, flow: Flow, g: dict, v, title, **kw):
    im = ax.imshow(v, origin="lower", extent=(g["x"][0], g["x"][-1], g["y"][0], g["y"][-1]), **kw)
    ax.fill(*flow.outline.T, color="#1c2b36", lw=0)
    ax.set(xlim=VIEW[:2], ylim=VIEW[2:], xticks=[], yticks=[])
    ax.set_title(title, fontsize=9.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def draw_fields(flow: Flow, g: dict, out: Path, name: str) -> None:
    import matplotlib.pyplot as plt

    from caetrust.report.figures import _save

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 4.3), layout="constrained")
    speed = [np.linalg.norm(g[f"{k}_U"], axis=-1) for k in ("solver", "network")]
    press = [g["solver_p"], g["network_p"]]
    for row, (a, b), label, cmap, lim, err in (
        (axes[0], speed, "Speed / free stream", "viridis", (0, np.nanpercentile(speed[0], 99.8)), 0.1),
        (axes[1], press, "Pressure coefficient", "RdBu_r", (-2, 2), 0.2),
    ):
        im = _panel(row[0], flow, g, a, f"{label}: OpenFOAM", cmap=cmap, vmin=lim[0], vmax=lim[1])
        _panel(row[1], flow, g, b, "Five-network ensemble", cmap=cmap, vmin=lim[0], vmax=lim[1])
        fig.colorbar(im, ax=row[:2], shrink=0.85, pad=0.01)
        im = _panel(row[2], flow, g, b - a, "Network minus OpenFOAM", cmap="PuOr_r", vmin=-err, vmax=err)
        fig.colorbar(im, ax=row[2], shrink=0.85, pad=0.01, extend="both")
    fig.suptitle(flow.title(), x=0.01, ha="left", fontsize=11, fontweight="bold")
    _save(fig, out, name)


def draw_vorticity(flow: Flow, g: dict, out: Path, name: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    from caetrust.report.figures import _save

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.1), layout="constrained")
    for ax, tag, title in zip(
        axes, ("solver", "network"), ("OpenFOAM", "Five-network ensemble"), strict=True
    ):
        norm = SymLogNorm(linthresh=1, vmin=-300, vmax=300, base=10)
        im = _panel(
            ax, flow, g, g[f"{tag}_w"], f"Vorticity and streamlines: {title}", cmap="RdBu_r", norm=norm
        )
        u = np.where(g["solid"], 0.0, g[f"{tag}_U"][..., 0])
        v = np.where(g["solid"], 0.0, g[f"{tag}_U"][..., 1])
        s = slice(None, None, 4)
        ax.streamplot(
            np.linspace(g["x"][0], g["x"][-1], len(g["x"][s])),
            np.linspace(g["y"][0], g["y"][-1], len(g["y"][s])),
            u[s, s], v[s, s], density=1.1, color="#33424d", linewidth=0.5, arrowsize=0.6,
        )  # fmt: skip
        ax.set(xlim=VIEW[:2], ylim=VIEW[2:])
    fig.colorbar(im, ax=axes, shrink=0.9, pad=0.01, label="ω c / U∞", ticks=[-100, -10, 0, 10, 100])
    fig.suptitle(flow.title(), x=0.01, ha="left", fontsize=11, fontweight="bold")
    _save(fig, out, name)


def draw_pressure(flows: list[tuple[str, Flow]], out: Path, name: str) -> None:
    import matplotlib.pyplot as plt

    from caetrust.report.figures import ACCEPT, INK, _save

    fig, axes = plt.subplots(1, len(flows), figsize=(11.4, 3.3), layout="constrained")
    for ax, (label, f) in zip(axes, flows, strict=True):
        mid = np.interp(f.wall_xy[:, 0], *_camber(f.outline))
        for i, side in enumerate((f.wall_xy[:, 1] >= mid, f.wall_xy[:, 1] < mid)):
            k = np.flatnonzero(side)[np.argsort(f.wall_xy[side, 0])]
            x, m = f.wall_xy[k, 0], f.cp_members[:, k]
            band = "network range" if i == 0 else None
            ax.fill_between(x, m.min(0), m.max(0), color=ACCEPT, alpha=0.3, lw=0, label=band)
            ax.plot(x, m.mean(0), color=ACCEPT, lw=1.3, label="network mean" if i == 0 else None)
            ax.plot(x, f.cp_true[k], color=INK, lw=1, ls="--", label="OpenFOAM" if i == 0 else None)
        ax.invert_yaxis()
        ax.set(xlabel="Chord position", title=f"{label}: {f.p.aoa_deg:.1f}°")
    axes[0].set_ylabel("Pressure coefficient")
    axes[0].legend()
    _save(fig, out, name)


def _camber(outline):
    lead = int(np.argmax(outline[:, 0]))
    up, low = outline[: lead + 1], outline[lead + 1 :][::-1]
    x = np.linspace(0, 1, 400)
    return x, (np.interp(x, up[:, 0], up[:, 1]) + np.interp(x, low[:, 0], low[:, 1])) / 2


def tracks(g: dict, tag: str, seeds: np.ndarray, steps: int, dt: float) -> np.ndarray:
    """Midpoint-rule particle paths (steps + 1, particles, 2) through a fixed velocity field."""
    from scipy.interpolate import RegularGridInterpolator

    u = np.nan_to_num(g[f"{tag}_U"][..., :2])
    vel = RegularGridInterpolator((g["y"], g["x"]), u, bounds_error=False, fill_value=None)
    path = [seeds]
    for _ in range(steps):
        a = path[-1]
        path.append(a + dt * vel((a + 0.5 * dt * vel(a[:, ::-1]))[:, ::-1]))
    return np.array(path)


def draw_particles(flow: Flow, out: Path, name: str, frames: int = 40, n: int = 620) -> None:
    import io

    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from PIL import Image

    view = (-0.8, 1.75, -0.6, 0.6)
    g = flow.grid(800, view)
    rng = np.random.default_rng(0)
    steps, tail = 240, 9
    seeds = np.column_stack([np.full(n, view[0]), rng.uniform(-1.0, 0.75, n)])
    phase = rng.integers(0, steps, n)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.55), facecolor="#0e1a22")
    fig.subplots_adjust(0.005, 0.01, 0.995, 0.9, wspace=0.02)
    lines, paths = [], []
    for ax, tag, title in zip(
        axes, ("solver", "network"), ("OpenFOAM", "Five-network ensemble"), strict=True
    ):
        ax.set(xlim=view[:2], ylim=view[2:], xticks=[], yticks=[], facecolor="#0e1a22")
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(title, color="#e8eef1", fontsize=10)
        ax.spines[:].set_visible(False)
        ax.fill(*flow.outline.T, color="#e8eef1", lw=0, zorder=3)
        lc = LineCollection([], cmap="plasma", clim=(0.2, 1.7), linewidths=1.1)
        lines.append(ax.add_collection(lc))
        paths.append(tracks(g, tag, seeds, steps + tail, 0.012))
    images = []
    for f in range(frames):
        age = (phase + round(f * steps / frames)) % steps
        for lc, p in zip(lines, paths, strict=True):
            seg = np.stack([p[age + j, np.arange(n)] for j in range(tail + 1)], axis=1)
            lc.set_segments(seg)
            lc.set_array(np.linalg.norm(seg[:, -1] - seg[:, 0], axis=1) / (0.012 * tail))
        buf = io.BytesIO()
        fig.savefig(buf, dpi=100, facecolor=fig.get_facecolor())
        images.append(Image.open(buf).convert("RGB").quantize(48, dither=Image.Dither.NONE))
    plt.close(fig)
    images[0].save(out / name, save_all=True, append_images=images[1:], duration=60, loop=0, optimize=True)


def draw(data: Path, work: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from caetrust.report.figures import STYLE

    out.mkdir(parents=True, exist_ok=True)
    chosen = cases(data)
    flows = {k: Flow(data, work, n) for k, n in chosen.items()}
    with plt.rc_context(STYLE):
        draw_fields(flows["median"], flows["median"].grid(), out, "flow-median")
        draw_fields(flows["worst"], flows["worst"].grid(), out, "flow-worst")
        draw_vorticity(flows["steepest"], flows["steepest"].grid(), out, "flow-vorticity")
        labels = {"median": "Median lift error", "worst": "Largest lift error", "steepest": "Steepest angle"}
        draw_pressure([(labels[k], f) for k, f in flows.items()], out, "flow-pressure")
        draw_particles(flows["steepest"], out, "flow-particles.gif")
    print(json.dumps(chosen, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("predict", "draw"):
        s = sub.add_parser(cmd)
        s.add_argument("--data", type=Path, required=True)
        s.add_argument("--work", type=Path, required=True)
        s.add_argument("--ckpt" if cmd == "predict" else "--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        predict(a.data, a.ckpt, a.work)
    else:
        draw(a.data, a.work, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

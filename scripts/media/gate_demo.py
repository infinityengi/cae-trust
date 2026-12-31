"""Animate the saved gate decisions: each design is drawn, scored, then accepted or sent to the solver.

    python scripts/media/gate_demo.py --gif docs/figures/gate-demo.gif --mp4 gate-demo.mp4

Replays ``results/bracket-study.json``; needs matplotlib and an ffmpeg binary. No solver or model runs.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

REPO = Path(__file__).resolve().parents[2]
INK, MUTED, GRID = "#1c2b36", "#6b7a85", "#dfe5e8"
ACCEPT, DEFER, WARN = "#1f6f8b", "#d9622b", "#a61c3c"
MARK = {"in": "o", "thin": "^", "rotated": "s"}
NAME = {"in": "in distribution", "thin": "thin plate, shifted", "rotated": "rotated load, shifted"}


def profile(p: dict) -> np.ndarray:
    """Side view (x, z) of the L-bracket in mm."""
    L, H, t, r = (1e3 * p[k] for k in ("L", "H", "t", "r"))
    a = np.linspace(math.pi, math.pi / 2, 12)
    arc = np.column_stack([t + r + r * np.cos(a), H - t - r + r * np.sin(a)])
    return np.vstack([[0, 0], [t, 0], arc, [L, H - t], [L, H], [0, H]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=REPO / "results/bracket-study.json")
    ap.add_argument("--gif", type=Path)
    ap.add_argument("--mp4", type=Path)
    ap.add_argument("--per-frame", type=int, default=1)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--dpi", type=int, default=100, help="200 gives 1920x1080 frames")
    ap.add_argument("--hold", type=int, default=30, help="still frames at the end")
    a = ap.parse_args()
    st = json.loads(a.study.read_text())
    d, tau = st["figures"]["designs"], st["figures"]["tau"]
    n = len(d["id"])
    order = np.random.default_rng(0).permutation(n)
    keys = ("L", "H", "W", "t", "r", "d", "theta_deg")
    half = np.array(d["score"])[order]
    score = 100 * np.expm1(half)
    cost = np.array(d["wall_s"])[order] / 3600
    acc = np.array(d["accept"])[order]
    kind = np.array(d["kind"])[order]
    y, mu = np.array(d["y"])[order, 0] / 1e6, np.array(d["mu"])[order, 0] / 1e6

    err, eps = np.abs(mu / y - 1) * 100, st["protocol"]["eps_rel"] * 100
    wrong = acc & (err > eps)
    paint = np.where(wrong, WARN, np.where(acc, ACCEPT, DEFER))

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": MUTED})
    fig = plt.figure(figsize=(9.6, 5.4), dpi=a.dpi)
    shape = fig.add_axes((0.03, 0.40, 0.30, 0.42))
    ax = fig.add_axes((0.43, 0.32, 0.51, 0.50))
    bar = fig.add_axes((0.43, 0.09, 0.51, 0.09))
    fig.text(0.03, 0.92, "Accept the surrogate, or call the solver?", fontsize=16, weight="bold")
    info = fig.text(0.03, 0.36, "", va="top", fontsize=10, linespacing=1.5)
    verdict = fig.text(0.03, 0.17, "", va="top", fontsize=12, weight="bold")

    ax.set(xlim=(-2, n + 1), yscale="log", ylim=(score.min() * 0.7, score.max() * 1.5))
    ax.set_ylabel("90 % interval, reach above\nprediction (%)", color=INK)
    ax.set_xlabel("Designs screened", color=INK)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.03, 0.86, "○ in distribution   △ thin plate   □ rotated load", fontsize=9)
    if tau is not None:
        ax.axhline(100 * math.expm1(tau), color=INK, lw=1.3)
        ax.text(n + 2, 100 * math.expm1(tau), "gate", va="center", fontsize=9.5, weight="bold")
    for x, word, c in (
        (0.43, "deferred", DEFER),
        (0.53, "accepted", ACCEPT),
        (0.63, "accepted, wrong", WARN),
    ):
        fig.text(x, 0.86, word, color=c, weight="bold", fontsize=9.5)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    bar.set(xlim=(0, cost.sum()), ylim=(-0.5, 0.5), yticks=[])
    bar.set_xlabel("Solver hours (replayed from measured solve times)", color=INK)
    for s in ("top", "right", "left"):
        bar.spines[s].set_visible(False)
    spent = bar.barh([0], [0], color=DEFER, height=0.8)[0]
    saved = bar.barh([0], [0], color=ACCEPT, height=0.8)[0]
    label = fig.text(0.43, 0.20, "", fontsize=10)

    steps = list(range(0, n, a.per_frame))
    with tempfile.TemporaryDirectory() as tmp:
        for f, i0 in enumerate(steps):
            for i in range(i0, min(i0 + a.per_frame, n)):
                ax.scatter(i + 1, score[i], s=22, marker=MARK[kind[i]], color=paint[i])
            i = min(i0 + a.per_frame, n) - 1
            p = dict(zip(keys, d["params"][order[i]], strict=True))
            color = paint[i]
            shape.clear()
            shape.add_patch(Polygon(profile(p), fc=color, ec=INK, lw=1.2, alpha=0.85))
            th = math.radians(p["theta_deg"])
            L, H = p["L"] * 1e3, p["H"] * 1e3
            shape.plot([0, 0], [-4, H + 4], color=INK, lw=4)
            shape.annotate(
                "",
                (L, H - 26 * math.cos(th)),
                (L, H),
                arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 2},
            )
            shape.set(xlim=(-6, 112), ylim=(-8, 90), aspect="equal")
            shape.axis("off")
            info.set_text(
                f"{d['id'][order[i]]} ({NAME[kind[i]]})\nthickness {p['t'] * 1e3:.1f} mm, "
                f"load angle {p['theta_deg']:.0f}°\nsurrogate {mu[i]:.0f} MPa, 90 % interval "
                f"{mu[i] * math.exp(-half[i]):.0f}–{mu[i] * math.exp(half[i]):.0f}"
            )
            if wrong[i]:
                verdict.set_text(f"Accepted, but {err[i]:.0f} % off\nCalculiX says {y[i]:.0f} MPa")
            elif acc[i]:
                verdict.set_text(f"Accepted, {err[i]:.1f} % off")
            else:
                verdict.set_text(f"Deferred\nCalculiX says {y[i]:.0f} MPa")
            verdict.set_color(color)
            nd, na = int((~acc[: i + 1]).sum()), int(acc[: i + 1].sum())
            used, kept = cost[: i + 1][~acc[: i + 1]].sum(), cost[: i + 1][acc[: i + 1]].sum()
            spent.set_width(used)
            saved.set_x(used)
            saved.set_width(kept)
            label.set_text(
                f"{nd} solved, {used:.1f} h        "
                f"{na} accepted ({wrong[: i + 1].sum()} wrong), {kept:.1f} h saved"
            )
            fig.savefig(f"{tmp}/{f:04d}.png")
        for j in range(a.hold):
            shutil.copy(f"{tmp}/{len(steps) - 1:04d}.png", f"{tmp}/{len(steps) + j:04d}.png")
        src = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", f"{tmp}/%04d.png"]
        if a.gif:
            vf = (
                "scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];"
                "[b][p]paletteuse=dither=none"
            )
            subprocess.run([*src, "-vf", vf, str(a.gif)], check=True)
        if a.mp4:
            subprocess.run(
                [*src, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(a.mp4)], check=True
            )


if __name__ == "__main__":
    main()

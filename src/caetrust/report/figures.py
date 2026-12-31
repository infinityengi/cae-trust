"""Portfolio figures, drawn only from saved result files.

    python -m caetrust.report.figures --out docs/figures

``results/m5-study.json`` (AirfRANS) is optional: its figures appear once that study exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
INK, MUTED, GRID = "#1c2b36", "#6b7a85", "#dfe5e8"
ACCEPT, DEFER, WARN = "#1f6f8b", "#d9622b", "#a61c3c"
KIND = {
    "in": ("in distribution", ACCEPT, "o"),
    "thin": ("thin plate (shifted)", "#c98a00", "^"),
    "rotated": ("rotated load (shifted)", "#6a4c93", "s"),
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "figure.dpi": 100,
    "savefig.dpi": 180,
    "savefig.facecolor": "white",
    "svg.hashsalt": "caetrust",
}


def _save(fig, out: Path, name: str) -> str:
    fig.savefig(out / f"{name}.png", bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return f"{name}.png"


def pipeline(out: Path) -> str:
    fig, ax = plt.subplots(figsize=(10.4, 3.7))
    ax.set(xlim=(-1, 101), ylim=(0, 38))
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc="white", ec=color, lw=1.6
            )
        )
        ax.text(
            x + w / 2, y + h - 2.6, title, ha="center", va="top", weight="bold", color=color, fontsize=9.5
        )
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=7.9, linespacing=1.4)

    def arrow(a, b, color=MUTED, label=None, at=None):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.5))
        if label:
            ax.text(*at, label, color=color, fontsize=8.2, weight="bold", ha="center")

    box(0, 21, 18, 15, "New design", "bracket parameters\nor airfoil and flow", INK)
    box(23, 21, 18, 15, "Deep ensemble", "5 surrogates\nmean and spread", INK)
    box(46, 21, 21, 15, "Conformal interval", "half-width from held-out\ncalibration designs", INK)
    box(72, 21, 28, 15, "Gate", "accept if half-width is at most τ\nτ from a Clopper-Pearson test", INK)
    box(72, 1, 28, 12, "Solver in a container", "CalculiX or OpenFOAM\nre-solves the design", DEFER)
    box(
        23, 1, 44, 12, "Answer and ledger", "value, source, error level, solver hours spent and saved", ACCEPT
    )
    for a, b in (((18, 28.5), (23, 28.5)), ((41, 28.5), (46, 28.5)), ((67, 28.5), (72, 28.5))):
        arrow(a, b)
    arrow((90, 21), (90, 13), DEFER, "defer", (94, 16.4))
    arrow((72, 5.5), (67, 5.5), DEFER)
    arrow((76, 21), (62, 13), ACCEPT, "accept", (64, 17.4))
    return _save(fig, out, "f1-pipeline")


def parity(out: Path, st: dict) -> str:
    d = st["figures"]["designs"]
    kind, y, mu = np.array(d["kind"]), np.array(d["y"]), np.array(d["mu"])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for ax, k, key, scale, unit, title in (
        (axes[0], 0, "svm", 1e-6, "MPa", "Peak von Mises stress"),
        (axes[1], 1, "u", 1e3, "mm", "Peak displacement"),
    ):
        h = np.array(d["half90_log"][key])
        lo, hi = mu[:, k] * np.exp(-h), mu[:, k] * np.exp(h)
        for name, (label, color, mark) in KIND.items():
            s = kind == name
            err = np.vstack([mu[s, k] - lo[s], hi[s] - mu[s, k]]) * scale
            ax.errorbar(
                y[s, k] * scale, mu[s, k] * scale, err, fmt=mark, ms=3.6, color=color, lw=0.8, alpha=0.8,
                label=label,
            )  # fmt: skip
        lim = np.array([y[:, k].min() * 0.85, y[:, k].max() * 1.15]) * scale
        ax.plot(lim, lim, color=INK, lw=0.9, zorder=0)
        ax.set(xscale="log", yscale="log", xlabel=f"CalculiX ({unit})", ylabel=f"Surrogate ({unit})")
        ticks = [t for t in (0.03, 0.1, 0.3, 1, 3, 30, 100, 300) if lim[0] <= t <= lim[1]]
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_major_formatter(lambda v, _: f"{v:g}")
            axis.set_minor_formatter(NullFormatter())
        ax.set_title(title)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, out, "f2-bracket-parity")


def calibration(out: Path, name: str, nominal, series: list[tuple[str, str, str, list]], title: str) -> str:
    fig, ax = plt.subplots(figsize=(4.9, 4.2))
    ax.plot([0.45, 1], [0.45, 1], color=INK, lw=0.9, label="ideal")
    for label, color, mark, cov in series:
        ax.plot(nominal, cov, marker=mark, ms=4, lw=1.5, color=color, label=label)
    ax.set(xlabel="Nominal coverage", ylabel="Observed coverage", xlim=(0.47, 0.98), ylim=(0, 1.03))
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return _save(fig, out, name)


def error_tracking(out: Path, st: dict) -> str:
    f = st["figures"]
    d = f["designs"]
    kind, score = np.array(d["kind"]), np.array(d["score"])
    err = np.abs(np.array(d["mu"])[:, 0] / np.array(d["y"])[:, 0] - 1) * 100
    eps = st["protocol"]["eps_rel"] * 100
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    for name, (label, color, mark) in KIND.items():
        s = kind == name
        ax.scatter(
            score[s] * 100, np.maximum(err[s], 1e-2), s=17, marker=mark, color=color, label=label, alpha=0.85
        )
    ax.axhline(eps, color=INK, lw=1, ls="--")
    ax.text(0.42, eps * 1.12, f"error limit {eps:g} %", fontsize=8.5)
    if f["tau"] is not None:
        ax.axvline(f["tau"] * 100, color=INK, lw=1)
        ax.text(f["tau"] * 106, 0.032, "gate τ: defer\nto the right", fontsize=8.5)
    ax.set(xscale="log", yscale="log", xlabel="Conformal half-width of log stress (×100)")
    ax.set_ylabel("Actual stress error (%)")
    ax.set_title("Does the interval width track the error?")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return _save(fig, out, "f4-bracket-error-tracking")


def risk_coverage(out: Path, name: str, rc: dict, limit: float, scale: float, ylabel: str, title: str) -> str:
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    x = np.array(rc["coverage"]) * 100
    ax.plot(
        x, np.array(rc["ensemble_sigma"]) * scale, color=ACCEPT, lw=1.9, label="ranked by ensemble spread"
    )
    ax.plot(
        x, np.array(rc["oracle"]) * scale, color=MUTED, lw=1.4, ls=":", label="ranked by true error (oracle)"
    )
    ax.axhline(limit * scale, color=INK, lw=1, ls="--", label="error limit")
    ax.set(xlabel="Test designs kept (%)", ylabel=ylabel, xlim=(0, 102))
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.legend(loc="best")
    return _save(fig, out, name)


def hours(
    out: Path, name: str, rows: list[dict], to_x: float, chosen: float, xlabel: str, keys, title: str
) -> str:
    """``keys``: (accept key, row key, label, colour, line style) for each saved-hours line."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    x = np.array([r["eps"] for r in rows]) * to_x
    acc = [r[keys[0][0]] for r in rows]
    a.fill_between(
        x, [100 * v["min"] for v in acc], [100 * v["max"] for v in acc], color=ACCEPT, alpha=0.15, lw=0
    )
    a.plot(x, [100 * v["mean"] for v in acc], color=ACCEPT, marker="o", ms=4)
    a.set(xlabel=xlabel, ylabel="Test designs accepted (%)", ylim=(-3, 103))
    a.set_title("Accepted by the gate (band: range over runs)")
    for _, key, label, color, ls in keys:
        b.plot(x, [r[key]["mean"] for r in rows], color=color, ls=ls, marker="o", ms=3.5, label=label)
    b.axhline(0, color=INK, lw=0.8)
    b.set(xlabel=xlabel, ylabel="Solver hours saved")
    b.set_title(title)
    b.legend(loc="lower right", bbox_to_anchor=(1, 0.08))
    for ax in (a, b):
        ax.axvline(chosen * to_x, color=INK, lw=0.9, ls="--")
    fig.tight_layout()
    return _save(fig, out, name)


def failures(out: Path, st: dict, n: int = 12) -> str:
    d = st["figures"]["designs"]
    err = np.abs(np.array(d["mu"])[:, 0] / np.array(d["y"])[:, 0] - 1) * 100
    eps = st["protocol"]["eps_rel"] * 100
    top = np.argsort(-err)[:n][::-1]
    acc = np.array(d["accept"])[top]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    bad = err[top] > eps
    colors = [WARN if a and b else ACCEPT if a else DEFER for a, b in zip(acc, bad, strict=True)]
    ax.barh(range(n), err[top], color=colors, height=0.68)
    ax.set_yticks(range(n), [d["id"][i] for i in top])
    ax.axvline(eps, color=INK, lw=1, ls="--")
    for c, label in ((DEFER, "deferred, solver answer used"), (WARN, "accepted above the limit (missed)")):
        ax.barh([0], [0], color=c, label=label)
    if (acc & ~bad).any():
        ax.barh([0], [0], color=ACCEPT, label="accepted within the limit")
    ax.grid(axis="y", visible=False)
    ax.set(xlabel=f"Surrogate stress error (%), limit {eps:g} %")
    ax.set_title(f"The {n} hardest designs of one run: caught or missed")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncols=2)
    return _save(fig, out, "f8-bracket-hardest")


def outcomes(out: Path, st: dict) -> str:
    """Share of each design group kept correctly, kept wrongly or sent to the solver, averaged over runs."""
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    eps = st["protocol"]["eps_rel"] * 100
    rows = [
        (f"{label}, {tag}", method, "test" if k == "in" else k)
        for k, (label, *_) in KIND.items()
        for tag, method in (("no gate", "never_solve"), ("gate", "ensemble"))
    ]
    y = np.array([0, 1, 2.6, 3.6, 5.2, 6.2])
    for yi, (_, method, part) in zip(y, rows, strict=True):
        recs = [r["methods"][method][part] for r in st["runs"]]
        kept = np.array([r["accept_rate"] for r in recs])
        wrong = float((kept * np.array([r["risk"] or 0.0 for r in recs])).mean()) * 100
        kept = float(kept.mean()) * 100
        left = 0.0
        for width, color in ((kept - wrong, ACCEPT), (wrong, WARN), (100 - kept, DEFER)):
            ax.barh(yi, width, left=left, color=color, height=0.8)
            if width >= 5:
                ax.text(left + width / 2, yi, f"{width:.0f}", ha="center", va="center", color="white")
            left += width
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(visible=False)
    ax.set(xlim=(0, 100), xlabel=f"Share of designs (%), mean of {len(st['runs'])} runs")
    ax.set_title("What the gate does with each kind of design", pad=26)
    for c, label in (
        (ACCEPT, f"kept, error within {eps:g} %"),
        (WARN, f"kept, error above {eps:g} %"),
        (DEFER, "sent to the solver"),
    ):
        ax.barh([0], [0], color=c, label=label)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.98), ncols=3)
    return _save(fig, out, "f10-bracket-outcomes")


def resolve(out: Path, res: dict) -> str:
    rows = res["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=True)
    lab = [f"{r['family']}, α = {r['aoa_deg']:g}°" for r in rows]
    for ax, key, tol, scale, xlabel in (
        (axes[0], "dcl_abs", res["tol_cl_abs"], 1, "Absolute lift coefficient difference"),
        (axes[1], "dcd_rel", res["tol_cd_rel"], 100, "Relative drag coefficient difference (%)"),
    ):
        v = np.array([r[key] for r in rows]) * scale
        ax.hlines(range(len(v)), v.min() / 3, v, color=GRID, lw=2)
        ax.plot(v, range(len(v)), "o", color=ACCEPT, ms=6)
        ax.axvline(tol * scale, color=INK, lw=1, ls="--")
        ax.text(tol * scale * 0.93, len(v) - 0.55, "tolerance", ha="right", fontsize=8.5)
        ax.set(xscale="log", xlabel=xlabel, ylim=(-0.6, len(v) - 0.2))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), lab)
    axes[0].set_title("Fresh OpenFOAM runs against the AirfRANS reference")
    fig.tight_layout()
    return _save(fig, out, "f9-openfoam-resolve")


def bracket(out: Path, st: dict) -> list[str]:
    f = st["figures"]
    cal = f["calibration"]
    keys = [("test" if k == "in" else k, *v) for k, v in KIND.items()]
    runs = st["protocol"]["training_seeds"] * st["protocol"]["splits"]
    return [
        parity(out, st),
        calibration(
            out, "f3-bracket-calibration", cal["nominal"], [(lb, c, m, cal[k]) for k, lb, c, m in keys],
            "Interval coverage, peak stress (one run)",
        ),
        error_tracking(out, st),
        risk_coverage(
            out, "f5-bracket-risk-coverage", f["risk_coverage"], st["protocol"]["eps_rel"], 100,
            "95th-percentile stress error (%)", "Error among the designs kept (one run)",
        ),
        hours(
            out, "f6-bracket-hours", f["eps_sweep"], 100, st["protocol"]["eps_rel"],
            "Allowed stress error (%)",
            [("accept_rate_test", "excl_training", "inference only", ACCEPT, "-"),
             ("accept_rate_test", "k1", "training charged to one study", DEFER, "--")],
            f"In-distribution hours saved, mean of {runs} runs",
        ),
        failures(out, st),
        outcomes(out, st),
    ]  # fmt: skip


def airfrans(out: Path, m5: dict) -> list[str]:
    """Same figures for the AirfRANS study (``caetrust.study`` layout)."""
    if not m5.get("costs", {}).get("measured"):
        raise ValueError("refusing to draw AirfRANS figures from placeholder costs or synthetic data")
    f = m5["figures"]
    eps = m5["protocol"]["eps"]
    series = [("test", ACCEPT, "o", f["F3"]["test"])]
    if f["F3"]["shift"]:
        series.append(("shifted", WARN, "s", f["F3"]["shift"]))
    rows = f["F6"]
    names = [k for k in rows[0] if k not in ("eps", "accept_rate")]
    looks = [(ACCEPT, "-"), (DEFER, "--"), (MUTED, ":")]
    return [
        calibration(out, "f3-airfrans-calibration", f["F3"]["nominal"], series, "Interval coverage, lift"),
        risk_coverage(
            out, "f5-airfrans-risk-coverage", f["F5"], eps, 1, "95th-percentile |ΔC_L|",
            "Error among the designs kept",
        ),
        hours(
            out, "f6-airfrans-hours", rows, 1, eps, "Allowed |ΔC_L|",
            [("accept_rate", k, k.replace("_", " "), *looks[i % 3]) for i, k in enumerate(names)],
            "Hours saved, 200 test and 20 shifted designs",
        ),
    ]  # fmt: skip


def training(out: Path, rec: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2), layout="constrained", sharey=True)
    panels = (("800 training designs", {"m4": ACCEPT}), ("368 training designs", dict(zip(
        ("m5_seed_1", "m5_seed_2", "m5_seed_3"), (ACCEPT, DEFER, "#6a4c93"), strict=True))))  # fmt: skip
    for ax, (title, groups) in zip(axes, panels, strict=True):
        for i, (g, color) in enumerate(groups.items()):
            curves = np.array([r["epoch_losses"] for r in rec["groups"][g]])
            smooth = np.array([np.convolve(c, np.ones(9) / 9, "valid") for c in curves])
            x = np.arange(smooth.shape[1]) + 5
            ax.plot(x, curves[:, 4:-4].T, color=color, lw=0.4, alpha=0.18)
            ax.plot(x, smooth.T, color=color, lw=1.0, alpha=0.85)
            ax.plot([], [], color=color, label="five networks" if len(groups) == 1 else f"ensemble {i + 1}")
        ax.set(yscale="log", xlabel="Epoch", title=title)
        ax.legend()
    axes[0].set_ylabel("Training loss")
    return _save(fig, out, "f11-airfrans-training")


def lift_error(out: Path, runs: list[tuple[str, str, dict]]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
    for title, color, st in runs:
        f = st["figures"]["F2"]
        y, mu = np.array(f["y"], dtype=float), np.array(f["mu"], dtype=float)
        y, mu = (v[:, 0] if v.ndim == 2 else v for v in (y, mu))
        e = np.sort(np.abs(mu - y))
        axes[0].plot(y, mu - y, "o", ms=3.2, color=color, alpha=0.65, mew=0, label=title)
        axes[1].step(np.maximum(e, 1e-5), np.arange(1, len(e) + 1) / len(e), color=color, lw=1.6, label=title)
    eps = runs[0][2]["protocol"]["eps"]
    axes[0].axhspan(-eps, eps, color=ACCEPT, alpha=0.12, lw=0)
    axes[0].set(
        xlabel="OpenFOAM lift coefficient", ylabel="Predicted minus OpenFOAM", title="Lift error by design"
    )
    axes[1].axvline(eps, color=INK, lw=1, ls="--")
    axes[1].axhline(0.95, color=MUTED, lw=0.8, ls=":")
    axes[1].set(xscale="log", xlim=(1e-5, 0.3), ylim=(0, 1.01), xlabel="|ΔC_L|", ylabel="Share of designs",
                title="Share within a given error")  # fmt: skip
    axes[1].text(eps * 0.9, 0.05, "limit 0.02", ha="right", fontsize=8.5)
    axes[0].legend()
    return _save(fig, out, "f12-airfrans-lift-error")


def drag_split(out: Path, rec: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), layout="constrained")
    for ax, key, title, color in (
        (axes[0], "cdp", "Pressure drag", ACCEPT),
        (axes[1], "cdv", "Wall-friction drag", DEFER),
    ):
        t, p = (np.array([r[k][key] for r in rec["rows"]]) for k in ("true", "pred"))
        lim = [min(0, p.min(), t.min()) * 1.1, max(p.max(), t.max()) * 1.05]
        ax.plot(lim, lim, color=MUTED, lw=1, ls="--", label="exact")
        ax.plot(t, p, "o", ms=4.5, color=color, alpha=0.75, mew=0, label="one design")
        ax.set(xlabel="OpenFOAM", ylabel="Network ensemble", title=title, xlim=lim, ylim=lim)
        ax.legend(loc="upper left" if key == "cdp" else "lower right")
    return _save(fig, out, "f13-airfrans-drag-split")


def build(results: Path, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        names = [pipeline(out), resolve(out, json.loads((results / "airfrans-resolve.json").read_text()))]
        names += bracket(out, json.loads((results / "bracket-study.json").read_text()))
        if (results / "m5-study.json").exists():
            main, extra = (
                json.loads((results / f).read_text()) for f in ("m5-study.json", "airfrans-gp-study.json")
            )
            names += airfrans(out, main)
            names.append(training(out, json.loads((results / "airfrans-training.json").read_text())))
            names.append(lift_error(out, [("network ensemble", DEFER, main), ("regression", ACCEPT, extra)]))
            names.append(drag_split(out, json.loads((results / "airfrans-drag-split.json").read_text())))
    return names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="caetrust.report.figures")
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "figures")
    a = ap.parse_args(argv)
    print("\n".join(build(a.results, a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

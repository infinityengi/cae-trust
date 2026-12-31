"""Compile the report and slides, and write the data file for docs/index.html.

uv run --with typst python scripts/media/build_docs.py [--png DIR]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def reach(half_log: float) -> float:
    """How far a log interval extends above the prediction, in percent."""
    return 100 * math.expm1(half_log)


def site_data(study: dict) -> dict:
    f, d = study["figures"], study["figures"]["designs"]
    rows = []
    for i, cid in enumerate(d["id"]):
        y, mu = d["y"][i][0] / 1e6, d["mu"][i][0] / 1e6
        rows.append(
            {
                "id": cid,
                "kind": d["kind"][i],
                "p": [round(v, 5) for v in d["params"][i]],
                "y": round(y, 2),
                "mu": round(mu, 2),
                "err": round(abs(mu / y - 1) * 100, 4),
                "reach": round(reach(d["score"][i]), 4),
                "lo": round(mu * math.exp(-d["score"][i]), 1),
                "hi": round(mu * math.exp(d["score"][i]), 1),
                "h": round(d["wall_s"][i] / 3600, 6),
            }
        )
    return {
        "tau": None if f["tau"] is None else reach(f["tau"]),
        "eps": study["protocol"]["eps_rel"] * 100,
        "designs": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--png", type=Path, help="also export the slides as PNG files into this folder")
    a = ap.parse_args()
    study = json.loads((REPO / "results/bracket-study.json").read_text())
    data = json.dumps(site_data(study), separators=(",", ":"))
    (REPO / "docs/site-data.js").write_text(f"window.STUDY = {data};\n")

    import typst

    opts = {"root": str(REPO), "font_paths": [str(REPO / "docs/fonts")]}
    for name in ("report", "slides"):
        src = REPO / f"docs/report/{name}.typ"
        typst.compile(str(src), output=str(src.with_suffix(".pdf")), **opts)
    if a.png:
        a.png.mkdir(parents=True, exist_ok=True)
        out = str(a.png / "slide-{0p}.png")
        typst.compile(str(REPO / "docs/report/slides.typ"), output=out, ppi=152.4, **opts)


if __name__ == "__main__":
    main()

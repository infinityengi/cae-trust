"""Write the training record of all 20 airfoil networks to one small JSON file without machine paths.

python scripts/workstation/export_training.py --runs "$CAETRUST_HDD/runs" --out results/airfrans-training.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

GROUPS = {
    "m4": "m4/ckpt",
    "m5_seed_1": "m5/ckpt/seed_1",
    "m5_seed_2": "m5/ckpt/seed_2",
    "m5_seed_3": "m5/ckpt/seed_3",
}


def export(runs: Path) -> dict:
    out = {}
    for group, folder in GROUPS.items():
        rows = []
        for member in sorted((runs / folder).glob("member_[0-9]")):
            s = json.loads((member / "SUMMARY.json").read_text())
            rows.append(
                {
                    "dir": member.name,
                    "seed": s["cfg"]["seed"],
                    "last_pt_sha256": hashlib.sha256((member / "last.pt").read_bytes()).hexdigest(),
                    "epochs_done": s["epochs_done"],
                    "git_sha": s["git_sha"],
                    "n_train": len(s["cfg"]["names_train"]),
                    "wall_h": s["wall_s"] / 3600,
                    "gpu": s["host"]["gpus"][0]["name"],
                    "epoch_losses": [float(f"{v:.5g}") for v in s["epoch_losses"]],
                }
            )
        out[group] = rows
    hours = sum(r["wall_h"] for rows in out.values() for r in rows)
    return {
        "loss": "training loss on normalised fields, mean over each epoch",
        "wall_h_total": hours,
        "groups": out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.write_text(json.dumps(export(a.runs)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

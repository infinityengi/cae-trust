"""Split lift and drag errors of one M5 ensemble into pressure and wall friction, on calibration designs only.

python scripts/workstation/drag_split.py --splits splits.json --out results/airfrans-drag-split.json   # CPU
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SEED, SPLIT, COUNT = "seed_1", "101", 40


def _init(ckpt: str) -> None:
    global ENSEMBLE
    import torch

    from caetrust.train.ensemble import TransolverEnsemble

    torch.set_num_threads(3)
    ENSEMBLE = TransolverEnsemble.from_dir(ckpt)


def _case(job: tuple[str, str]) -> dict:
    from caetrust.data.airfrans import CaseParams, load_case
    from caetrust.data.airfrans_forces import force_coefficients
    from caetrust.data.airfrans_tensors import case_arrays
    from caetrust.train.airfrans_eval import predicted_forces

    data, name = job
    n = ENSEMBLE.normalizer
    x, _, _ = case_arrays(Path(data), name)
    mean = ENSEMBLE.predict_normalised(n.apply_x(x)).mean(0).astype(np.float64) * n.std_y + n.mean_y
    internal, foil = load_case(Path(data), name)
    p = CaseParams.from_name(name)
    true = force_coefficients(internal.copy(), foil, p.u_inf, p.aoa_deg)
    return {"true": true, "pred": predicted_forces(Path(data), name, mean, case=(internal, foil))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--splits", type=Path, required=True, help="splits.json of the M5 evaluation")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    hdd = Path(os.environ["CAETRUST_HDD"])
    names = json.loads(a.splits.read_text())[SPLIT]["calib"][:COUNT]
    jobs = [(str(hdd / "data/airfrans/Dataset"), n) for n in names]
    init = (str(hdd / "runs/m5/ckpt" / SEED),)
    with ProcessPoolExecutor(8, mp.get_context("spawn"), _init, init) as ex:
        rows = list(ex.map(_case, jobs))
    designs = f"first {COUNT} calibration designs of split {SPLIT}"
    a.out.write_text(json.dumps({"ensemble": SEED, "designs": designs, "rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

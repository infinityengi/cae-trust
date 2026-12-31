"""Turn finished training runs into results, on CPU. Nothing here trains or touches a GPU.

m4 --out DIR   T11: check five members, evaluate them once on the official 200 cases.
               Writes ENSEMBLE.json next to the checkpoints and DIR/transolver-ensemble.json.
m5 --out DIR   Check 15 members, predict calibration, test and shift cases.
               Writes DIR/airfrans-m5.npz, splits.json, costs.json and members.json for `caetrust.study`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_member as launcher  # noqa: E402

ROOT = launcher.ROOT
MEMBERS = 5
SPLIT_SEEDS = (101, 102, 103, 104, 105)


def m5_roles(train: list[str], test: list[str]) -> dict[str, list[str]]:
    from caetrust.data.airfrans_groups import assign_groups

    return assign_groups([*train, *test], launcher.M5_SIZES, launcher.M5_SPLIT_SEED, launcher.M5_SHIFT_FAMILY)


def m5_splits(roles: dict[str, list[str]], seeds=SPLIT_SEEDS) -> dict[str, dict[str, list[str]]]:
    """Recorded calibration/test re-splits by airfoil. Calibration order is shuffled because the
    calibration-size ablation takes a prefix and assign_groups returns sorted names."""
    from caetrust.data.airfrans_groups import assign_groups, audit

    pool = [*roles["calib"], *roles["test"]]
    sizes = {"calib": len(roles["calib"]), "test": len(roles["test"])}
    out = {}
    for s in seeds:
        sp = assign_groups(pool, sizes, s)
        check = audit({"train": roles["train"], "shift": roles["shift"], **sp})
        if not check["ok"]:
            raise SystemExit(f"split {s}: {check['errors']}")
        order = np.random.default_rng(s).permutation(len(sp["calib"]))
        out[str(s)] = {"calib": [sp["calib"][i] for i in order], "test": sp["test"]}
    return out


def solver_cost(resolve: dict) -> tuple[float, str]:
    """Mean wall hours of the repeated OpenFOAM solves on the host type that ran most of them."""
    by_cpu: dict[str, list[float]] = {}
    for r in resolve["rows"]:
        by_cpu.setdefault(r["host"]["cpu_model"], []).append(r["wall_s"] / 3600)
    cpu, hours = max(by_cpu.items(), key=lambda kv: len(kv[1]))
    note = (
        f"solver: mean of {len(hours)} measured OpenFOAM solves on {cpu} "
        f"({min(hours):.2f}-{max(hours):.2f} h, 16 ranks), "
        "applied to every design; deferred designs were not solved again"
    )
    return float(np.mean(hours)), note


def _setup():
    from caetrust.data.airfrans import dataset_dir
    from caetrust.data.airfrans_manifest import official_split
    from caetrust.train import spec

    hdd = Path(os.environ.get("CAETRUST_HDD") or "")
    if not hdd.is_dir():
        raise SystemExit("CAETRUST_HDD is unset: run `source scripts/workstation/env.sh` first")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ddir = dataset_dir(hdd / "data" / "airfrans")
    train, test = official_split(ddir, "full")
    if (spec.names_sha256(train), spec.names_sha256(test)) != launcher.FULL_HASHES:
        raise SystemExit("official full split IDs or order changed")
    return hdd, ddir, train, test


def _epochs() -> int:
    return int(json.loads(launcher.BUDGET.read_text())["proposed_epochs"])


def _stop(problems: list[str]) -> None:
    if problems:
        print("\n".join(problems), file=sys.stderr)
        raise SystemExit(launcher.EXIT_BLOCKED)


def _write(path: Path, obj) -> None:
    from caetrust.train.report import write_once

    write_once(path, obj)


def cmd_m4(args) -> int:
    from caetrust.store.host import host_info
    from caetrust.train import ensemble_run as er
    from caetrust.train import report, spec

    hdd, ddir, train, test = _setup()
    root = hdd / "runs" / "m4" / "ckpt"
    out = args.out / "transolver-ensemble.json"
    entries, problems = er.member_records(
        root, list(range(MEMBERS)), epochs=_epochs(), names_sha256=spec.names_sha256(train)
    )
    if out.exists() or (ROOT / "results" / out.name).exists():
        problems.append(f"{out.name} exists: the test split is evaluated once")
    _stop(problems)
    launcher._write_json(
        root / "ENSEMBLE.json",
        {"n_members": MEMBERS, "names_sha256": spec.names_sha256(train), "members": entries},
    )
    rows = er.evaluate_cases([root], ddir, test, workers=args.workers, threads=args.threads)
    coef = er.coefficients(rows, 0)
    mean = er.aggregate(rows, lambda r: r["ensembles"][0]["mean"])
    result = {
        "label": report.LABEL,
        "claim": "reduced-budget reproduction; no paper-parity claim, no tuning on the test split",
        "split": {"task": "official full_test", "n_test": len(test), "names_sha256": spec.names_sha256(test)},
        "schedule": {"epochs": _epochs(), "epochs_target": _epochs(), "reference_epochs": 398},
        "ensemble_rule": "forces of the mean predicted field; spread: sample deviation of member forces",
        "members": [
            {**e, "metrics": er.aggregate(rows, lambda r, m=m: r["ensembles"][0]["members"][m])}
            for m, e in enumerate(entries)
        ],
        "metrics": mean,
        "gate": report.gate(mean),
        "reference": report.REFERENCE,
        "per_case": {
            "cl_true": [r["cl_true"] for r in rows],
            "cd_true": [r["cd_true"] for r in rows],
            "cl_pred": [r["ensembles"][0]["mean"]["cl"] for r in rows],
            "cd_pred": [r["ensembles"][0]["mean"]["cd"] for r in rows],
            "cl_std": coef[:, :, 0].std(axis=0, ddof=1).tolist(),
            "cd_std": coef[:, :, 1].std(axis=0, ddof=1).tolist(),
        },
        "evaluated": {
            "revision": launcher.git_state(),
            "at": datetime.now(UTC).isoformat(),
            "device": "cpu",
            "host": host_info(),
        },
    }
    _write(out, result)
    print(json.dumps({"metrics": mean, "gate": result["gate"]}, indent=1))
    return launcher.EXIT_OK if result["gate"]["passed"] else launcher.EXIT_GATE


def cmd_m5(args) -> int:
    from caetrust.data.airfrans import CaseParams
    from caetrust.study import StudyData
    from caetrust.train import ensemble_run as er
    from caetrust.train import spec

    hdd, ddir, train, test = _setup()
    roles = m5_roles(train, test)
    if spec.names_sha256(roles["train"]) != launcher.M5_TRAIN_HASH:
        raise SystemExit("M5 training split is not the recorded geometry-disjoint one")
    splits = m5_splits(roles)
    roots, records, problems = [], {}, []
    for b in launcher.M5_BASE_SEEDS:
        root = hdd / "runs" / "m5" / "ckpt" / f"seed_{b}"
        seeds = [spec.member_seed(b, m) for m in range(MEMBERS)]
        got, errs = er.member_records(root, seeds, epochs=_epochs(), names_sha256=launcher.M5_TRAIN_HASH)
        roots.append(root)
        records[root.name] = got
        problems += [f"{root.name}/{e}" for e in errs]
    npz = args.out / "airfrans-m5.npz"
    if npz.exists():
        problems.append(f"{npz.name} exists")
    _stop(problems)
    names = [*roles["calib"], *roles["test"], *roles["shift"]]
    rows = er.evaluate_cases(roots, ddir, names, workers=args.workers, threads=args.threads)
    data = StudyData(
        names=np.array(names),
        family=np.array([CaseParams.from_name(n).family for n in names]),
        shift=np.isin(names, roles["shift"]),
        y=np.array([[r["cl_true"], r["cd_true"]] for r in rows]),
        members=np.stack([er.coefficients(rows, e) for e in range(len(roots))]),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    solver_h, note = solver_cost(json.loads((ROOT / "results" / "airfrans-resolve.json").read_text()))
    infer_s = float(np.median([e["seconds"] for r in rows for e in r["ensembles"]]))
    train_h = float(np.mean([sum(e["wall_s"] for e in v) for v in records.values()])) / 3600
    note += (
        "; surrogate: median five-member CPU inference; training: mean wall time of one five-member ensemble"
    )
    _write(args.out / "splits.json", splits)
    _write(
        args.out / "costs.json",
        {
            "solver_h": solver_h,
            "surrogate_h": infer_s / 3600,
            "train_h": train_h,
            "measured": True,
            "note": note,
        },
    )
    field = {
        root.name: {
            part: er.aggregate(
                [r for r in rows if (r["name"] in shift) == (part == "shift")],
                lambda r, e=e: r["ensembles"][e]["mean"],
            )
            for part in ("pool", "shift")
        }
        for shift in (set(roles["shift"]),)
        for e, root in enumerate(roots)
    }
    _write(
        args.out / "members.json", {"members": records, "metrics": field, "revision": launcher.git_state()}
    )
    data.save(npz)
    print(
        json.dumps({"solver_h": solver_h, "infer_s": infer_s, "train_h": train_h, "metrics": field}, indent=1)
    )
    return launcher.EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="evaluate_ensembles", description=__doc__.split("\n\n")[0])
    ap.add_argument("study", choices=["m4", "m5"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=5)
    args = ap.parse_args(argv)
    return (cmd_m4 if args.study == "m4" else cmd_m5)(args)


if __name__ == "__main__":
    raise SystemExit(main())

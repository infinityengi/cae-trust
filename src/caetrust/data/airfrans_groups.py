"""Group-aware split audit for AirfRANS. Works on case names only, so it needs no dataset files.

A geometry group is one airfoil: (family, NACA parameters). The same airfoil can appear at several
flow conditions, and a whole group must live in exactly one role. Roles: train, calib, test, shift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from caetrust.data.airfrans import FAMILIES, CaseParams

ROLES = ("train", "calib", "test", "shift")

M5_TRAIN_SHA256 = "d4baea2af6b8851797f0d8b50bf6c513732f9cc9d63b46df24a88dae034d4637"


def geometry_key(name: str) -> tuple:
    p = CaseParams.from_name(name)
    return (p.family, p.digits)


def shared_airfoils(a, b) -> set[tuple]:
    """Airfoils that occur in both lists of case names, at any speed or angle."""
    return {geometry_key(n) for n in a} & {geometry_key(n) for n in b}


def _groups(names) -> dict[tuple, list[str]]:
    out: dict[tuple, list[str]] = {}
    for n in sorted(names):
        out.setdefault(geometry_key(n), []).append(n)
    return out


def group_counts(names) -> dict:
    g = _groups(names)
    per_family = {f: sum(1 for k in g if k[0] == f) for f in FAMILIES}
    return {
        "n_cases": len(list(names)),
        "n_geometry_groups": len(g),
        "max_group_size": max((len(v) for v in g.values()), default=0),
        "groups_per_family": per_family,
        "cases_per_family": {f: sum(len(v) for k, v in g.items() if k[0] == f) for f in FAMILIES},
    }


def assign_groups(names, sizes: dict[str, int | None], seed: int, shift_family: str | None = None) -> dict:
    """Assign whole geometry groups to roles. `sizes[role]=None` (train only) takes whatever remains.

    With `shift_family` the shift role is drawn from that family and no other role contains it.
    Raises ValueError naming the shortfall instead of borrowing cases from another role."""
    if set(sizes) - set(ROLES) or any(sizes.get(r) is None for r in ROLES if r != "train" and r in sizes):
        raise ValueError(f"sizes must use roles {ROLES}; only train may be None")
    if shift_family is not None and shift_family not in FAMILIES:
        raise ValueError(f"unknown family {shift_family!r}")
    groups = _groups(names)
    keys = sorted(groups)
    order = np.random.default_rng(seed).permutation(len(keys))
    pool = [keys[i] for i in order]
    split: dict[str, list[str]] = {r: [] for r in sizes}
    used: set[tuple] = set()
    for role in ("shift", "test", "calib", "train"):
        if role not in sizes:
            continue
        want = sizes[role]
        for key in pool:
            if key in used:
                continue
            in_shift_family = shift_family is not None and key[0] == shift_family
            if in_shift_family != (role == "shift") and shift_family is not None:
                continue
            take = groups[key]
            if want is not None and len(split[role]) + len(take) > want:
                continue
            split[role] += take
            used.add(key)
            if want is not None and len(split[role]) == want:
                break
        if want is not None and len(split[role]) < want:
            raise ValueError(
                f"{role}: only {len(split[role])} of {want} cases fit in whole geometry groups "
                f"(shortfall {want - len(split[role])}); do not borrow from another role"
            )
    return {r: sorted(v) for r, v in split.items()}


def _nearest(train_names, other_names) -> dict | None:
    """Nearest training airfoil in NACA-parameter space, within family, each digit scaled by its range."""
    dist: list[float] = []
    for fam in FAMILIES:
        tr = np.array(
            [CaseParams.from_name(n).digits for n in train_names if CaseParams.from_name(n).family == fam]
        )
        ot = np.array(
            [CaseParams.from_name(n).digits for n in other_names if CaseParams.from_name(n).family == fam]
        )
        if not len(tr) or not len(ot):
            continue
        span = np.ptp(np.vstack([tr, ot]), axis=0)
        span[span == 0] = 1.0
        d = np.linalg.norm((ot[:, None, :] - tr[None, :, :]) / span, axis=-1).min(axis=1)
        dist += d.tolist()
    if not dist:
        return None
    return {"min": float(np.min(dist)), "median": float(np.median(dist)), "n": len(dist)}


def audit(split: dict[str, list[str]]) -> dict:
    """Overlap checks by case name and by geometry, per-role counts, nearest-training distances, a digest."""
    errors: list[str] = []
    roles = {}
    for role, names in split.items():
        if len(set(names)) != len(names):
            errors.append(f"{role}: duplicate case names")
        fam = {f: sum(CaseParams.from_name(n).family == f for n in names) for f in FAMILIES}
        roles[role] = {"n_cases": len(names), "n_groups": len(_groups(names)), "families": fam}
    ordered = [r for r in ROLES if r in split] + [r for r in split if r not in ROLES]
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            same_name = set(split[a]) & set(split[b])
            same_geo = {geometry_key(n) for n in split[a]} & {geometry_key(n) for n in split[b]}
            if same_name:
                errors.append(f"{a}/{b}: {len(same_name)} shared case names")
            if same_geo:
                errors.append(f"{a}/{b}: {len(same_geo)} shared geometries")
    if "train" in split:
        for role in split:
            if role != "train":
                roles[role]["nearest_train"] = _nearest(split["train"], split[role])
    canon = json.dumps({r: sorted(v) for r, v in sorted(split.items())}, separators=(",", ":"))
    return {
        "ok": not errors,
        "errors": errors,
        "roles": roles,
        "sha256": hashlib.sha256(canon.encode()).hexdigest(),
    }


def main(argv=None) -> int:
    from caetrust.data.airfrans import dataset_dir
    from caetrust.data.airfrans_manifest import official_split

    ap = argparse.ArgumentParser(
        prog="airfrans_groups", description="Audit the official 800/200 split by geometry."
    )
    ap.add_argument("--root", required=True, type=Path)
    ns = ap.parse_args(argv)
    train, test = official_split(dataset_dir(ns.root), "full")
    out = {"counts": group_counts([*train, *test]), "official": audit({"train": train, "test": test})}
    print(json.dumps(out, indent=1))
    return 0 if out["official"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

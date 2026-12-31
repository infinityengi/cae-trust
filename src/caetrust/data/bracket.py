"""Bracket case pipeline: gmsh -> CalculiX -> (sigma_vm_max, u_max), resumable dataset builder, pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import statistics
import sys
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from caetrust.fem.loads import traction_forces
from caetrust.fem.mesh import TetMesh, mesh_volume, read_msh22
from caetrust.fem.stress import von_mises
from caetrust.geometry.bracket import (
    PARAM_NAMES,
    RANGES_IN,
    RANGES_ROTATED,
    RANGES_THIN,
    BracketParams,
    bracket_geo,
    load_vector,
    midpoint,
    sample_designs,
)
from caetrust.solvers.calculix import ccx_version, parse_dat, run_ccx, write_deck
from caetrust.solvers.container import IMAGE, image_digest, scratch_root
from caetrust.solvers.gmsh import gmsh_version, mesh_geo
from caetrust.store.provenance import collect

E_STEEL = 210e9  # Pa
NU_STEEL = 0.3  # -
DEFAULT_ROOT = Path.home() / "data/datasets/cae-trust/bracket"
REPO = Path(__file__).resolve().parents[3]

Design = tuple[str, str, BracketParams]

MESH_FRAC = 3.0  # default element size = t / MESH_FRAC


REFINE_FRAC = 7.0  # local refinement size = min(r, d/2, t) / REFINE_FRAC


def default_refine_size(p: BracketParams) -> float:
    """Default local (fillet/hole) refinement size (m)."""
    return min(p.r, p.d / 2, p.t) / REFINE_FRAC


def default_mesh_size(p: BracketParams) -> float:
    """Default global mesh size (m), thickness-relative."""
    return p.t / MESH_FRAC


def mesh_design(
    p: BracketParams,
    workdir: Path,
    mesh_size: float | None = None,
    image: str = IMAGE,
    refine_size: float | None = None,
) -> TetMesh:
    workdir = Path(workdir)
    if mesh_size is None:
        mesh_size = default_mesh_size(p)
    geo = bracket_geo(p, mesh_size) if refine_size is None else bracket_geo(p, mesh_size, refine_size)
    msh = mesh_geo(geo, workdir, "mesh", image)
    return read_msh22(msh)


def design_loads(mesh: TetMesh, p: BracketParams) -> tuple[np.ndarray, np.ndarray]:
    return mesh.node_sets["fixed"], traction_forces(mesh, "load", load_vector(p.theta_deg))


def _cleanup(workdir: Path) -> None:
    for f in Path(workdir).iterdir():
        if f.is_file() and f.stem in ("mesh", "job"):
            f.unlink(missing_ok=True)


def solve_design(
    p: BracketParams,
    workdir: Path,
    mesh_size: float | None = None,
    image: str = IMAGE,
    keep: bool = False,
    solver: str | None = None,
    timeout_s: float = 600.0,
    refine_size: float | None = None,
) -> dict:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        if refine_size is None:
            mesh = mesh_design(p, workdir, mesh_size, image)
        else:
            mesh = mesh_design(p, workdir, mesh_size, image, refine_size=refine_size)
        t1 = time.perf_counter()
        fixed, forces = design_loads(mesh, p)
        write_deck(workdir / "job.inp", mesh, E_STEEL, NU_STEEL, fixed, forces, solver=solver)
        run_ccx(workdir, "job", image, timeout_s)
        u, stress = parse_dat(workdir / "job.dat", len(mesh.nodes), len(mesh.elems))
        t2 = time.perf_counter()
        res = {
            "sigma_vm_max": float(von_mises(stress).max()),
            "u_max": float(np.linalg.norm(u, axis=1).max()),
            "n_nodes": int(len(mesh.nodes)),
            "n_elems": int(len(mesh.elems)),
            "mesh_volume": float(mesh_volume(mesh)),
            "mesh_s": t1 - t0,
            "solve_s": t2 - t1,
            "wall_s": time.perf_counter() - t0,
        }
        if refine_size is not None:
            res["refine_size"] = float(refine_size)
    finally:
        if not keep:
            _cleanup(workdir)
    return res


def designs_m2() -> list[Design]:
    out: list[Design] = []
    for i, p in enumerate(sample_designs(400, RANGES_IN, 0)):
        out.append((f"in-{i:03d}", "in", p))
    for i, p in enumerate(sample_designs(25, RANGES_THIN, 1)):
        out.append((f"thin-{i:02d}", "thin", p))
    for i, p in enumerate(sample_designs(25, RANGES_ROTATED, 2)):
        out.append((f"rot-{i:02d}", "rotated", p))
    return out


def pilot_designs() -> list[Design]:
    nominal = midpoint(RANGES_IN)
    out: list[Design] = [("pilot-nominal", "in", nominal)]
    for i, p in enumerate(sample_designs(7, RANGES_IN, 99)):
        out.append((f"pilot-in-{i}", "in", p))
    thin = midpoint(RANGES_THIN)
    out.append(("pilot-thin", "thin", BracketParams(**{**thin.__dict__, "t": 0.0025})))
    rot = midpoint(RANGES_ROTATED)
    out.append(("pilot-rot", "rotated", BracketParams(**{**rot.__dict__, "theta_deg": 45.0})))
    return out


def _work(args: tuple) -> dict:
    cid, kind, params, case_dir, mesh_size, image, *rest = args
    refine_size, solver, timeout_s = (list(rest) + [None, None, None])[:3]
    row = {"id": cid, "kind": kind, "params": params, "mesh_size": mesh_size}
    if refine_size is not None:
        row["refine_size"] = float(refine_size)
    try:
        p = BracketParams(**params)
        row["mesh_size"] = float(mesh_size if mesh_size is not None else default_mesh_size(p))
        kw: dict = {}
        if refine_size is not None:
            kw["refine_size"] = refine_size
        if solver is not None:
            kw["solver"] = solver
        if timeout_s is not None and timeout_s != 600.0:
            kw["timeout_s"] = float(timeout_s)
        r = solve_design(p, Path(case_dir), mesh_size, image, **kw)
        row.update({k: r[k] for k in ("sigma_vm_max", "u_max", "n_nodes", "n_elems", "wall_s")})
        row["error"] = None
        shutil.rmtree(case_dir, ignore_errors=True)
    except Exception as e:  # a failing design never stops the build
        row.update({"sigma_vm_max": None, "u_max": None, "n_nodes": None, "n_elems": None, "wall_s": None})
        row["error"] = f"{type(e).__name__}: {e}"[:2000]
    return row


_clock = time.monotonic


def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def build_dataset(
    designs: list[Design],
    out_dir: Path,
    workers: int = 8,
    mesh_size: float | None = None,
    image: str = IMAGE,
    refine: bool = False,
    solver: str | None = None,
    time_budget_min: float | None = None,
    timeout_s: float = 600.0,
) -> Path:
    out_dir = Path(out_dir)
    (out_dir / "cases").mkdir(parents=True, exist_ok=True)
    results = out_dir / "results.jsonl"
    ok_sizes: dict[str, list[tuple[float, float | None]]] = {}
    for r in _read_rows(results):
        if r.get("error") is None and r.get("mesh_size") is not None:
            rs = r.get("refine_size")
            ok_sizes.setdefault(r["id"], []).append(
                (float(r["mesh_size"]), None if rs is None else float(rs))
            )

    def _want_refine(p: BracketParams) -> float | None:
        return default_refine_size(p) if refine else None

    def _is_done(d: Design) -> bool:
        want = mesh_size if mesh_size is not None else default_mesh_size(d[2])
        want_r = _want_refine(d[2])
        for m, rs in ok_sizes.get(d[0], []):
            if not math.isclose(m, want, rel_tol=1e-9):
                continue
            if (rs is None) == (want_r is None) and (rs is None or math.isclose(rs, want_r, rel_tol=1e-9)):
                return True
        return False

    todo = [d for d in designs if not _is_done(d)]
    jobs = [
        (
            cid,
            kind,
            {n: float(getattr(p, n)) for n in PARAM_NAMES},
            str(out_dir / "cases" / cid),
            mesh_size,
            image,
            _want_refine(p),
            solver,
            timeout_s,
        )
        for cid, kind, p in todo
    ]
    if jobs:
        t0 = _clock()
        nw = max(1, workers)
        queue = list(jobs)
        running: set = set()
        with ProcessPoolExecutor(max_workers=nw) as ex, results.open("a") as fh:
            while queue or running:
                while queue and len(running) < nw:
                    if time_budget_min is not None and (_clock() - t0) >= time_budget_min * 60.0:
                        queue.clear()  # budget spent: start nothing new
                        break
                    running.add(ex.submit(_work, queue.pop(0)))
                if not running:
                    break
                done, running = wait(running, return_when=FIRST_COMPLETED)
                for fut in done:
                    fh.write(json.dumps(fut.result()) + "\n")
                    fh.flush()
    _write_manifest(designs, out_dir, results, workers, image, mesh_size, refine, solver, timeout_s)
    return results


def _latest(rows: list[dict]) -> dict[str, dict]:
    best: dict[str, dict] = {}
    for r in rows:
        if r["id"] not in best or r.get("error") is None or best[r["id"]].get("error") is not None:
            best[r["id"]] = r
    return best


def _write_manifest(
    designs: list[Design],
    out_dir: Path,
    results: Path,
    workers: int,
    image: str,
    mesh_size: float | None = None,
    refine: bool = False,
    solver: str | None = None,
    timeout_s: float = 600.0,
) -> None:
    best = _latest(_read_rows(results))
    ids = [d[0] for d in designs]
    ok = [best[i] for i in ids if i in best and best[i].get("error") is None]
    failed = [i for i in ids if i not in best or best[i].get("error") is not None]
    pending = [i for i in ids if i not in best]
    walls = [r["wall_s"] for r in ok]
    kinds: dict[str, int] = {}
    for r in ok:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    man = {
        "n": len(ids),
        "n_ok": len(ok),
        "n_failed": len(failed),
        "failed_ids": failed,
        "n_ok_per_kind": kinds,
        "ccx_version": ccx_version(image),
        "gmsh_version": gmsh_version(image),
        "image_digest": image_digest(image),
        "git_sha": collect(REPO, 0)["git_sha"],
        "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest() if results.exists() else None,
        "median_wall_s": statistics.median(walls) if walls else None,
        "total_wall_s": float(sum(walls)),
        "workers": workers,
        "mesh_frac": MESH_FRAC if mesh_size is None else None,
        "refine": refine,
        "solver": solver,
        "timeout_s": float(timeout_s),
        "complete": not pending,
        "n_pending": len(pending),
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")


def load_dataset(results_path: Path) -> dict:
    best: dict[str, dict] = {}
    for r in _read_rows(Path(results_path)):
        if r.get("error") is None:
            best[r["id"]] = r  # last error-free row wins
    # Parallel builds append in completion order; splits must not depend on it.
    rows = [best[k] for k in sorted(best)]
    return {
        "ids": [r["id"] for r in rows],
        "kinds": np.array([r["kind"] for r in rows], dtype=str),
        "X": np.array([[r["params"][n] for n in PARAM_NAMES] for r in rows], dtype=np.float64).reshape(
            -1, len(PARAM_NAMES)
        ),
        "Y": np.array([[r["sigma_vm_max"], r["u_max"]] for r in rows], dtype=np.float64).reshape(-1, 2),
        "wall_s": np.array([r["wall_s"] for r in rows], dtype=np.float64),
    }


def run_pilot(
    out_dir: Path,
    workers: int = 8,
    image: str = IMAGE,
    study_solver: str | None = None,
    study_timeout_s: float = 600.0,
    refine: bool = False,
    solver: str | None = None,
) -> dict:
    out_dir = Path(out_dir)
    if refine:
        res = build_dataset(
            pilot_designs(), out_dir, workers=workers, image=image, refine=True, solver=solver
        )
    else:
        res = build_dataset(pilot_designs(), out_dir, workers=workers, image=image)
    best = _latest(_read_rows(res))
    ok = [r for r in best.values() if r.get("error") is None]
    nominal = midpoint(RANGES_IN)
    sizes = [nominal.t / 3, nominal.t / 4, nominal.t / 6]
    walls = [r["wall_s"] for r in ok]
    pilot_part = {
        "n_ok": len(ok),
        "failed_ids": sorted(r["id"] for r in best.values() if r.get("error") is not None),
        "median_wall_s": statistics.median(walls) if walls else None,
        "max_wall_s": max(walls) if walls else None,
        "max_n_nodes": max((r["n_nodes"] for r in ok), default=None),
    }
    (out_dir / "pilot.json").write_text(json.dumps(pilot_part, indent=2) + "\n")
    extra: dict = {}
    if study_solver is not None:
        extra["solver"] = study_solver
    if study_timeout_s != 600.0:
        extra["timeout_s"] = study_timeout_s
    if refine:
        hf = default_refine_size(nominal)
        refine_sizes = [hf, hf / math.sqrt(2), hf / 2]
        sizes = [default_mesh_size(nominal)] * 3
        study = [
            solve_design(
                nominal, out_dir / "mesh_study" / f"h{i}", mesh_size=h, image=image, refine_size=rf, **extra
            )
            for i, (h, rf) in enumerate(zip(sizes, refine_sizes, strict=True))
        ]
    else:
        study = [
            solve_design(nominal, out_dir / "mesh_study" / f"h{i}", mesh_size=h, image=image, **extra)
            for i, h in enumerate(sizes)
        ]
    svm = [s["sigma_vm_max"] for s in study]
    um = [s["u_max"] for s in study]
    nom_row = next((r for r in ok if r["id"] == "pilot-nominal"), None)
    rel_study = (
        abs(svm[0] - nom_row["sigma_vm_max"]) / nom_row["sigma_vm_max"] if nom_row is not None else None
    )
    out = {
        **pilot_part,
        "study_solver": study_solver or "SPOOLES",
        "rel_svm_study_vs_pilot": rel_study,
        "mesh_sizes": sizes,
        "default_mesh_size": default_mesh_size(nominal),
        "svm": svm,
        "u_max": um,
        "n_nodes": [s["n_nodes"] for s in study],
        "rel_svm_default_vs_finest": abs(svm[0] - svm[2]) / svm[2],
        "rel_u_default_vs_finest": abs(um[0] - um[2]) / um[2],
    }
    if refine:
        s0, s1, s2 = svm
        q = (s2 - s1) / (s1 - s0) if s1 != s0 else None
        valid = q is not None and 0 < q < 1
        extrap = s2 + (s2 - s1) * q / (1 - q) if valid else None
        out.update(
            {
                "refine": True,
                "solver": solver,
                "default_refine_size": hf,
                "refine_sizes": refine_sizes,
                "rel_svm_default_vs_next": abs(s0 - s1) / s1,
                "rel_svm_default_vs_finest": abs(s0 - s2) / s2,
                "observed_order": math.log((s1 - s0) / (s2 - s1)) / math.log(math.sqrt(2)) if valid else None,
                "svm_extrapolated": extrap,
                "rel_svm_default_vs_extrapolated": abs(s0 - extrap) / extrap if valid else None,
            }
        )
    (out_dir / "pilot.json").write_text(json.dumps(out, indent=2) + "\n")
    shutil.rmtree(out_dir / "mesh_study", ignore_errors=True)
    return out


def _rehearse() -> int:
    work = scratch_root() / f"bracket-rehearse-{uuid.uuid4().hex[:8]}"
    try:
        p = midpoint(RANGES_IN)
        (work / "refine").mkdir(parents=True, exist_ok=True)
        mesh_design(p, work / "refine", mesh_size=p.t, refine_size=p.t / 2)
        r = solve_design(p, work, mesh_size=p.t)
        if not (1e6 < r["sigma_vm_max"] < 2e9 and 1e-7 < r["u_max"] < 1e-2):
            print(f"REHEARSE FAIL: implausible result {r}")
            return 1
        print(
            f"REHEARSE OK bracket: {r['n_nodes']} nodes, sigma_vm_max {r['sigma_vm_max']:.3g} Pa, "
            f"u_max {r['u_max']:.3g} m, {r['wall_s']:.1f} s"
        )
        return 0
    except Exception as e:
        print(f"REHEARSE FAIL: bracket: {type(e).__name__}: {str(e)[-500:]}")
        return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _emit(summary: dict, path: str | None) -> None:
    lines = ["SUMMARY"] + [f"{k}: {json.dumps(v)}"[:200] for k, v in summary.items()]
    print("\n".join(lines[:30]))
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(summary, indent=2) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="caetrust.data.bracket")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rehearse")
    for name in ("pilot", "build"):
        sp = sub.add_parser(name)
        sp.add_argument("--out", required=True)
        sp.add_argument("--workers", type=int, default=8)
        sp.add_argument("--summary")
        sp.add_argument("--refine", action="store_true")
        sp.add_argument("--solver", default=None)
        if name == "build":
            sp.add_argument("--time-budget-min", type=float, default=None)
            sp.add_argument("--timeout", type=float, default=600.0, metavar="SECONDS")
        if name == "pilot":
            sp.add_argument("--study-solver", default=None)
            sp.add_argument("--study-timeout", type=float, default=600.0)
    a = ap.parse_args(argv)
    if a.cmd == "rehearse":
        return _rehearse()
    if a.cmd == "pilot":
        pk: dict = {}
        if a.refine or a.solver is not None:
            pk = {"refine": a.refine, "solver": a.solver}
        _emit(
            run_pilot(
                Path(a.out),
                a.workers,
                study_solver=a.study_solver,
                study_timeout_s=a.study_timeout,
                **pk,
            ),
            a.summary,
        )
        return 0
    bk: dict = {}
    if a.refine or a.solver is not None:
        bk = {"refine": a.refine, "solver": a.solver}
    if a.time_budget_min is not None:
        bk["time_budget_min"] = a.time_budget_min
    if a.timeout != 600.0:
        bk["timeout_s"] = a.timeout
    res = build_dataset(designs_m2(), Path(a.out), workers=a.workers, **bk)
    man = json.loads((Path(a.out) / "manifest.json").read_text())
    man["results"] = str(res)
    man["failed_ids"] = man["failed_ids"][:10]
    _emit(man, a.summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())

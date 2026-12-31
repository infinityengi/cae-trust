"""Re-solve AirfRANS cases with the dataset's own recipe (NACA_simulation in the OpenFOAM image).

Lesson L13: a fallback re-solve uses the exact generator and params.yaml of the dataset
(Extrality/NACA_simulation at NACA_SHA, OpenFOAM v2112, 16 MPI ranks). GPL OpenFOAM runs only
inside the container; this module writes params.yaml, runs main.py and post-processes the VTK.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from caetrust.data.airfrans import NU, CaseParams, load_case, make_name
from caetrust.solvers.container import (
    SolverError,
    docker_run,
    image_digest,
    image_source,
    scratch_root,
)

IMAGE = os.environ.get("CAETRUST_OF_IMAGE", "caetrust-openfoam:dev")
NACA_SHA = "2dbf00c5ecbb8d6cef720db1e72c1fe40307eeab"
# params.yaml at NACA_SHA; n_proc as used for the dataset
RECIPE = {
    "L": 200,
    "y_h": 2e-6,
    "y_hd": 1e-4,
    "x_h": 1e-5,
    "y_exp": 1.075,
    "x_exp": 1.025,
    "x_expd": 1.075,
    "compressible": False,
    "n_proc": 16,
    "temperature": 298.15,
}
# Fixed on 2026-12-15, before any re-solve. Do not change.
TOL_CL_ABS = 0.005
TOL_CD_REL = 0.02

MAIN_CMD = "python3 main.py -i 0 -g 0 -v 1 -f 0"
# `apptainer exec` skips the image ENTRYPOINT that Docker runs, so source the OpenFOAM env here too.
OF_ENV = 'for f in /usr/lib/openfoam/openfoam*/etc/bashrc; do [ -f "$f" ] && . "$f"; done;'
# main.py's own lines, minus the two plotting calls at its end
DRIVER = (
    "import sys\n"
    "sys.argv = ['main.py', '-i', '0', '-g', '0', '-v', '1', '-f', '0']\n"
    "src = open('main.py').read().split('res = metrics.plot_residuals')[0]\n"
    "exec(compile(src, 'main.py', 'exec'))\n"
)
_state = {"use_driver": False}  # set once main.py's plotting failed after a finished solve

_TIME = re.compile(r"^Time = ([-+0-9.eE]+)\s*$", re.M)
_EXEC = re.compile(r"^ExecutionTime = ([-+0-9.eE]+) s", re.M)
_RES = re.compile(r"Solving for (\w+), Initial residual = ([-+0-9.eE]+)")


def params_yaml(p: CaseParams, *, turbulence=None, n_iter=None, n_proc: int = 16) -> dict:
    return {
        **RECIPE,
        "n_proc": n_proc,
        "turbulence": turbulence or p.turbulence,
        "reynolds": p.u_inf / NU,
        "aoa": p.aoa_deg,
        "digits": [float(d) for d in p.digits],
        "n_iter": int(n_iter or p.n_iter),
    }


def compare(*, cl: float, cd: float, cl_ref: float, cd_ref: float) -> dict:
    dcl = abs(cl - cl_ref)
    dcd = abs(cd - cd_ref) / abs(cd_ref)
    # small slack so values exactly on the stated tolerance pass despite float rounding
    ok = dcl <= TOL_CL_ABS + 1e-12 and dcd <= TOL_CD_REL + 1e-12
    return {"dcl_abs": dcl, "dcd_rel": dcd, "pass": bool(ok)}


def parse_solver_log(text: str) -> dict:
    times = _TIME.findall(text)
    n = round(float(times[-1])) if times else 0  # steady solver: Time = iteration
    ex = _EXEC.findall(text)
    t = float(ex[-1]) if ex else None
    res: dict[str, float] = {}
    for field, val in _RES.findall(text):
        res[field] = float(val)
    return {
        "n_iter_done": n,
        "execution_time_s": t,
        "s_per_iter": t / n if t is not None and n else None,
        "final_residuals": res,
    }


def _sim_dir(case_dir: Path) -> Path:
    dirs = [d for d in (case_dir / "Simulations").glob("airFoil2D_*") if d.name != "airFoil2DInit"]
    if len(dirs) != 1:
        raise SolverError(f"expected one simulation dir under {case_dir}, found {len(dirs)}")
    return dirs[0]


def _is_time_dir(d: Path) -> bool:
    try:
        float(d.name)
    except ValueError:
        return False
    return d.is_dir()


def _solve(p, case_dir: Path, turb: str, n_iter, n_proc: int, timeout_s: float, image: str):
    """Run NACA_simulation for one case; return (params, sim_dir, driver, dataset paths)."""
    from caetrust.solvers.openfoam_post import to_dataset_format

    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)
    params = params_yaml(p, turbulence=turb, n_iter=n_iter, n_proc=n_proc)
    import yaml

    (case_dir / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    (case_dir / "caetrust_driver.py").write_text(DRIVER)
    run = "python3 caetrust_driver.py" if _state["use_driver"] else MAIN_CMD
    driver = "driver" if _state["use_driver"] else "main.py"
    script = f"{OF_ENV} cp -rn /opt/NACA_simulation/. . && {run} > log.main 2>&1"
    try:
        docker_run(["bash", "-c", script], case_dir, image=image, timeout_s=timeout_s,
                   extra_args=["--shm-size=1g"])  # fmt: skip
    except SolverError as e:
        finished = False
        try:
            sd = _sim_dir(case_dir)
            finished = (sd / "VTK").is_dir() and "\nEnd" in (sd / "log.simpleFoam").read_text()
        except (SolverError, OSError):
            pass
        if driver != "main.py" or not finished or "timeout" in str(e):
            tail = ""
            if (case_dir / "log.main").is_file():
                tail = "\n".join((case_dir / "log.main").read_text().splitlines()[-15:])
            raise SolverError(f"{e}\n{tail}") from e
        _state["use_driver"] = True  # plots failed after a finished solve; later cases skip them
        driver = "main.py (plots failed after the solve; later cases use the driver)"
    sd = _sim_dir(case_dir)
    if not (sd / "VTK").is_dir():
        raise SolverError(f"no VTK output in {sd.name}; see {case_dir / 'log.main'}")
    paths = to_dataset_format(sd / "VTK", case_dir / "dataset", p.name)
    return params, sd, driver, paths


def _forces(internal, aerofoil, p) -> dict:
    from caetrust.data.airfrans_forces import force_coefficients

    return force_coefficients(internal, aerofoil, p.u_inf, p.aoa_deg)


def _result_forces(paths, p) -> dict:
    import pyvista

    return _forces(pyvista.read(paths["internal"]), pyvista.read(paths["aerofoil"]), p)


def _cleanup(sd: Path) -> None:
    for d in sd.iterdir():
        if d.is_dir() and (d.name.startswith("processor") or d.name == "VTK" or _is_time_dir(d)):
            shutil.rmtree(d, ignore_errors=True)


def run_case(
    p, data_dir, work_root, *, turbulence=None, n_iter=None, n_proc=16, timeout_s, image=IMAGE
) -> dict:
    from caetrust.store.host import ResourceMeter, host_info

    turb = turbulence or p.turbulence
    params = params_yaml(p, turbulence=turb, n_iter=n_iter, n_proc=n_proc)
    row = {
        "name": p.name, "family": p.family, "aoa_deg": p.aoa_deg, "turbulence": turb,
        "recipe_override": turb != p.turbulence, "n_iter": params["n_iter"], "n_proc": n_proc,
        "cl": None, "cd": None, "cl_ref": None, "cd_ref": None,
        "dcl_abs": None, "dcd_rel": None, "pass": False,
        "wall_s": None, "s_per_iter": None, "final_residuals": {}, "driver": None,
        "image_digest": None, "image_source": None, "naca_sha": NACA_SHA, "recipe": params,
        "host": host_info(), "resources": None, "status": "error", "error": None,
    }  # fmt: skip
    meter = ResourceMeter()
    try:
        row["image_digest"] = image_digest(image)
        row["image_source"] = image_source(image)
        with meter:
            _, sd, driver, paths = _solve(
                p, Path(work_root) / f"{p.name}--{turb}", turb, n_iter, n_proc, timeout_s, image
            )
        row["driver"] = driver
        log = sd / "log.simpleFoam"
        if log.is_file():
            st = parse_solver_log(log.read_text(errors="replace"))
            row["s_per_iter"] = st["s_per_iter"]
            row["final_residuals"] = st["final_residuals"]
        res = _result_forces(paths, p)
        ref = _forces(*load_case(data_dir, p.name), p)
        row.update(cl=float(res["cl"]), cd=float(res["cd"]), cl_ref=float(ref["cl"]), cd_ref=float(ref["cd"]))
        row.update(compare(cl=row["cl"], cd=row["cd"], cl_ref=row["cl_ref"], cd_ref=row["cd_ref"]))
        _cleanup(sd)
        row["status"] = "ok"
    except Exception as e:  # one failed case must not stop the batch
        row["error"] = f"{type(e).__name__}: {e}"[-2000:]
    row["wall_s"] = meter.wall_s
    row["resources"] = {**meter.as_dict(), "mpi_ranks": n_proc}
    return row


def _read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _summary(names_turbs, rows_by_pair, complete, host) -> dict:
    rows = [rows_by_pair[k] for k in names_turbs if k in rows_by_pair]
    ok = [r for r in rows if r["status"] == "ok"]
    rec = [r for r in ok if not r["recipe_override"]]
    spi = [r["s_per_iter"] for r in rows if r.get("s_per_iter")]
    return {
        "n_requested": len(names_turbs),
        "n_done": len(ok),
        "n_pass": sum(bool(r["pass"]) for r in ok),
        "rows": rows,
        "max_dcl_abs": max((r["dcl_abs"] for r in rec), default=None),
        "max_dcd_rel": max((r["dcd_rel"] for r in rec), default=None),
        "tol_cl_abs": TOL_CL_ABS,
        "tol_cd_rel": TOL_CD_REL,
        "all_pass": bool(complete and rec and len(ok) == len(names_turbs) and all(r["pass"] for r in rec)),
        "complete": complete,
        "projected_wall_min_40k": spi[-1] * 40000 / 60 if spi else None,
        "host": host,
        "image_digest": next((r["image_digest"] for r in reversed(rows) if r.get("image_digest")), None),
        "naca_sha": NACA_SHA,
    }


def _print_summary(s: dict) -> None:
    h = s["host"]
    print("SUMMARY")
    for k in ("n_requested", "n_done", "n_pass"):
        print(f"{k}: {s[k]}")
    print(
        "rows: name family aoa turbulence n_iter wall_s s_per_iter cl_ref cl dcl_abs cd_ref cd dcd_rel pass"
    )
    for r in s["rows"]:
        keys = ("name", "family", "aoa_deg", "turbulence", "n_iter", "wall_s", "s_per_iter",
                "cl_ref", "cl", "dcl_abs", "cd_ref", "cd", "dcd_rel", "pass")  # fmt: skip
        vals = [r.get(k) for k in keys]
        print("  " + " ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in vals)
              + ("" if r["status"] == "ok" else f" ERROR {str(r['error'])[-200:]}"))  # fmt: skip
    for k in ("max_dcl_abs", "max_dcd_rel", "tol_cl_abs", "tol_cd_rel", "all_pass", "complete",
              "projected_wall_min_40k"):  # fmt: skip
        print(f"{k}: {s[k]}")
    for k in ("machine", "cpu_model", "cpu_logical", "ram_gb"):
        print(f"{k}: {h.get(k)}")
    print(f"image_digest: {s['image_digest']}")
    print(f"naca_sha: {s['naca_sha']}")


def _merge_rows(paths) -> dict[tuple[str, str], dict]:
    """Rows of the given files in order, one per (name, turbulence); later rows win."""
    merged: dict[tuple[str, str], dict] = {}
    for path in paths:
        for r in _read_rows(Path(path)):
            merged[(r["name"], r["turbulence"])] = r
    return merged


def _pairs(names, turbulences) -> list[tuple[CaseParams, str]]:
    pairs = []
    for name in names:
        p = CaseParams.from_name(name)
        for t in turbulences:
            pairs.append((p, p.turbulence if t == "name" else t))
    return pairs


def _counts(rows_by_pair, p, turb) -> bool:
    """Resume rule: status ok and the recipe equals params_yaml for this pair."""
    old = rows_by_pair.get((p.name, turb))
    return bool(old and old["status"] == "ok" and old["recipe"] == params_yaml(p, turbulence=turb))


def summarize(names, row_files, *, turbulences=("name",), summary_path) -> dict:
    from caetrust.store.host import host_info

    merged = _merge_rows(row_files)
    pairs = _pairs(names, turbulences)
    keys = list(dict.fromkeys((p.name, t) for p, t in pairs))
    complete = all(_counts(merged, p, t) for p, t in pairs)
    s = _summary(keys, merged, complete, host_info())
    s["n_row_files"] = len(row_files)
    s["image_digests"] = sorted({r["image_digest"] for r in s["rows"] if r.get("image_digest")})
    _print_summary(s)
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(json.dumps(s, indent=1) + "\n")
    return s


def pending(names, row_files, *, turbulences=("name",)) -> list[str]:
    merged = _merge_rows(row_files)
    out = [p.name for p, t in _pairs(names, turbulences) if not _counts(merged, p, t)]
    return list(dict.fromkeys(out))


def resolve(
    names, data_dir, out_dir, *, turbulences=("name",), budget_min, timeout_min, summary_path
) -> dict:
    from caetrust.store.host import host_info

    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = out_dir / "results.jsonl"
    rows_by_pair = _merge_rows([results])
    last_spi = None
    for r in _read_rows(results):
        if r.get("s_per_iter"):
            last_spi = r["s_per_iter"]
    pairs = _pairs(names, turbulences)
    keys = list(dict.fromkeys((p.name, t) for p, t in pairs))
    complete = True
    for p, turb in pairs:
        recipe = params_yaml(p, turbulence=turb)
        if _counts(rows_by_pair, p, turb):
            continue  # resume (L5, L13): same recipe and turbulence
        projected = last_spi * recipe["n_iter"] if last_spi else timeout_min * 60.0
        if time.monotonic() - t0 + projected > budget_min * 60.0:  # L12
            complete = False
            break
        row = run_case(p, data_dir, out_dir / "cases", turbulence=turb, timeout_s=timeout_min * 60.0)
        with results.open("a") as f:
            f.write(json.dumps(row) + "\n")
        rows_by_pair[(p.name, turb)] = row
        if row.get("s_per_iter"):
            last_spi = row["s_per_iter"]
    s = _summary(keys, rows_by_pair, complete, host_info())
    _print_summary(s)
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(json.dumps(s, indent=1) + "\n")
    return s


def rehearse(n_proc: int = 16, timeout_s: float = 600.0, image: str = IMAGE) -> dict:
    """One NACA 0012 case, 5 iterations, whole pipeline; forces of the result only."""
    p = CaseParams.from_name(make_name("SST", 30.0, 4.0, (0, 0, 12)))
    work = Path(tempfile.mkdtemp(prefix="rehearse-openfoam.", dir=scratch_root()))
    t0 = time.perf_counter()
    try:
        _, _, driver, paths = _solve(p, work / f"{p.name}--SST", "SST", 5, n_proc, timeout_s, image)
        f = _result_forces(paths, p)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    wall = time.perf_counter() - t0
    cl, cd = float(f["cl"]), float(f["cd"])
    if not (math.isfinite(cl) and math.isfinite(cd)):
        raise SolverError(f"non-finite coefficients cl={cl} cd={cd}")
    print(f"REHEARSE OK openfoam {wall:.0f} s (cl={cl:.4f} cd={cd:.4f}, {driver})")
    return {"cl": cl, "cd": cd, "wall_s": wall, "driver": driver}


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="caetrust.solvers.openfoam")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def selection(sp, *, rows=False):
        sp.add_argument("--data", required=True, type=Path)
        g = sp.add_mutually_exclusive_group(required=True)
        g.add_argument("--names")
        g.add_argument("--select", choices=("pilot", "acceptance"))
        sp.add_argument("--turbulence", default="name")
        if rows:
            sp.add_argument("--rows", action="append", required=True, type=Path)

    r = sub.add_parser("resolve")
    selection(r)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--budget-min", required=True, type=float)
    r.add_argument("--timeout-min", required=True, type=float)
    r.add_argument("--summary", required=True, type=Path)
    selection(sub.add_parser("pending"), rows=True)
    sm = sub.add_parser("summarize")
    selection(sm, rows=True)
    sm.add_argument("--summary", required=True, type=Path)
    sub.add_parser("rehearse")
    return ap


def main(argv=None) -> int:
    ap = _build_parser()
    a = ap.parse_args(argv)
    if a.cmd == "rehearse":
        rehearse()
        return 0
    if a.names:
        names = [n for n in a.names.split(",") if n]
    else:
        from caetrust.data.airfrans_manifest import official_split, select_acceptance, select_pilot

        _, test = official_split(a.data, "full")
        names = [select_pilot(test)] if a.select == "pilot" else select_acceptance(test)
    turbs = tuple(t.strip() for t in a.turbulence.split(",") if t.strip())
    bad = [t for t in turbs if t not in ("name", "SST", "SA")]
    if bad:
        ap.error(f"unknown turbulence {bad}")
    if a.cmd == "pending":
        for n in pending(names, a.rows, turbulences=turbs):
            print(n)
        return 0
    if a.cmd == "summarize":
        summarize(names, a.rows, turbulences=turbs, summary_path=a.summary)
        return 0
    resolve(names, a.data, a.out, turbulences=turbs, budget_min=a.budget_min,
            timeout_min=a.timeout_min, summary_path=a.summary)  # fmt: skip
    return 0  # a budget stop is a normal, resumable end (L12)


if __name__ == "__main__":
    sys.exit(main())

"""CalculiX deck writer, runner and .dat parser (ccx runs only inside the container)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from caetrust.fem.mesh import TetMesh
from caetrust.fem.stress import von_mises
from caetrust.solvers.container import IMAGE, SolverError, docker_run


def ccx_float(v: float) -> str:
    """Format v for a ccx data field (read as f20.0): 13 significant digits, <= 20 characters."""
    x = float(v)
    if not np.isfinite(x):
        raise ValueError(f"non-finite value {v!r} cannot be written to a ccx deck")
    return f"{x:.12e}"


def write_deck(
    path: Path,
    mesh: TetMesh,
    E: float,
    nu: float,
    fixed_nodes: np.ndarray,
    forces: np.ndarray,
    solver: str | None = None,
) -> None:
    n = len(mesh.nodes)
    out = ["*NODE"]
    for i, x in enumerate(mesh.nodes):
        out.append(f"{i + 1}, {ccx_float(x[0])}, {ccx_float(x[1])}, {ccx_float(x[2])}")
    out.append("*ELEMENT, TYPE=C3D10, ELSET=EALL")
    for i, e in enumerate(mesh.elems):
        out.append(f"{i + 1}, " + ", ".join(str(int(v) + 1) for v in e))
    out.append("*NSET, NSET=FIX")
    ids = [int(v) + 1 for v in np.asarray(fixed_nodes).ravel()]
    for k in range(0, len(ids), 16):
        out.append(", ".join(map(str, ids[k : k + 16])))
    out += ["*NSET, NSET=NOUT, GENERATE", f"1, {n}, 1"]
    out += ["*BOUNDARY", "FIX, 1, 3"]
    out += ["*MATERIAL, NAME=MAT", "*ELASTIC", f"{ccx_float(E)}, {ccx_float(nu)}"]
    out += ["*SOLID SECTION, ELSET=EALL, MATERIAL=MAT", "*STEP"]
    out += ["*STATIC" if solver is None else f"*STATIC, SOLVER={solver}", "*CLOAD"]
    f = np.asarray(forces, dtype=np.float64)
    for i, c in zip(*np.nonzero(f), strict=True):
        out.append(f"{i + 1}, {c + 1}, {ccx_float(f[i, c])}")
    out += ["*NODE PRINT, NSET=NOUT", "U", "*EL PRINT, ELSET=EALL", "S", "*END STEP"]
    Path(path).write_text("\n".join(out) + "\n")


def run_ccx(workdir: Path, job: str = "job", image: str = IMAGE, timeout_s: float = 600.0) -> float:
    workdir = Path(workdir)
    t0 = time.perf_counter()
    log = docker_run(["ccx", "-i", job], workdir, image, timeout_s)
    wall = time.perf_counter() - t0
    if "Job finished" not in log:
        raise SolverError("ccx log lacks 'Job finished'\n" + "\n".join(log.splitlines()[-20:]))
    if not (workdir / f"{job}.dat").exists():
        raise SolverError(f"ccx produced no {job}.dat")
    return wall


_NUM = re.compile(r"^\s*\d+(\s+[-+0-9.EeDd]+)+\s*$")


def _blocks(text: str) -> tuple[list[list[str]], list[list[str]]]:
    disp: list[list[str]] = []
    stress: list[list[str]] = []
    cur = None
    for ln in text.splitlines():
        low = ln.lower()
        if "displacements (vx,vy,vz) for set nout" in low:
            cur = disp
        elif "stresses (elem, integ.pnt." in low and "for set eall" in low:
            cur = stress
        elif ln.strip() and not _NUM.match(ln):
            cur = None
        elif cur is not None and ln.strip():
            cur.append(ln.split())
    return disp, stress


def parse_dat(path: Path, n_nodes: int, n_elems: int) -> tuple[np.ndarray, np.ndarray]:
    disp, stress = _blocks(Path(path).read_text())
    if len(disp) != n_nodes:
        raise ValueError(f"expected {n_nodes} displacement rows, found {len(disp)}")
    if n_elems == 0 or len(stress) != 4 * n_elems:
        raise ValueError(f"expected {4 * n_elems} stress rows, found {len(stress)}")
    u = np.full((n_nodes, 3), np.nan)
    for r in disp:
        u[int(r[0]) - 1] = [float(v.replace("D", "E")) for v in r[1:4]]
    s = np.full((n_elems, 4, 6), np.nan)
    for r in stress:
        s[int(r[0]) - 1, int(r[1]) - 1] = [float(v.replace("D", "E")) for v in r[2:8]]
    if np.isnan(u).any() or np.isnan(s).any():
        raise ValueError("ids in .dat do not cover all nodes/elements")
    return u, s


def ccx_version(image: str = IMAGE) -> str:
    try:
        out = docker_run(["ccx", "-v"], Path.home(), image, 120.0)
    except SolverError as e:  # ccx -v prints the version but exits non-zero
        out = str(e)
    m = re.search(r"Version\s+(\d+(?:\.\d+)*)", out)
    if not m:
        raise SolverError(f"cannot parse ccx version from: {out[-200:]}")
    return m.group(1)


@dataclass
class CcxResult:
    u: np.ndarray
    stress: np.ndarray
    vm: np.ndarray
    wall_s: float


def solve_ccx(
    mesh: TetMesh,
    E: float,
    nu: float,
    fixed_nodes: np.ndarray,
    forces: np.ndarray,
    workdir: Path,
    job: str = "job",
    image: str = IMAGE,
    timeout_s: float = 600.0,
) -> CcxResult:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    write_deck(workdir / f"{job}.inp", mesh, E, nu, fixed_nodes, forces)
    wall = run_ccx(workdir, job, image, timeout_s)
    u, s = parse_dat(workdir / f"{job}.dat", len(mesh.nodes), len(mesh.elems))
    return CcxResult(u, s, von_mises(s), wall)

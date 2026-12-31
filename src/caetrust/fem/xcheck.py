"""Cross-check own FEM against CalculiX on identical inputs."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from caetrust.data.bracket import E_STEEL, NU_STEEL, design_loads, mesh_design
from caetrust.fem.loads import traction_forces
from caetrust.fem.mesh import TetMesh, box_tet10
from caetrust.fem.solver import sigma_vm_max, solve_linear_elastic, u_max
from caetrust.geometry.bracket import RANGES_IN, midpoint
from caetrust.solvers.calculix import solve_ccx
from caetrust.solvers.container import IMAGE, scratch_root


def _rel(a: float, b: float) -> float:
    return float(abs(a - b) / abs(b))


def compare(
    mesh: TetMesh,
    E: float,
    nu: float,
    fixed_nodes: np.ndarray,
    forces: np.ndarray,
    workdir: Path,
    image: str = IMAGE,
) -> dict:
    fem = solve_linear_elastic(mesh, E, nu, fixed_nodes, forces)
    ccx = solve_ccx(mesh, E, nu, fixed_nodes, forces, Path(workdir), image=image)
    um_f, um_c = u_max(fem.u), u_max(ccx.u)
    sv_f, sv_c = sigma_vm_max(fem.vm), sigma_vm_max(ccx.vm)
    field = float(np.linalg.norm(fem.u - ccx.u, axis=1).max() / um_c)
    return {
        "n_nodes": int(len(mesh.nodes)),
        "u_max_fem": um_f,
        "u_max_ccx": um_c,
        "svm_max_fem": sv_f,
        "svm_max_ccx": sv_c,
        "rel_u": _rel(um_f, um_c),
        "rel_svm": _rel(sv_f, sv_c),
        "rel_u_field": field,
    }


def reference_cases() -> list[str]:
    return ["box_cantilever", "bracket_nominal", "bracket_thin_rotated"]


def _case(name: str, d: Path, image: str):
    if name == "box_cantilever":
        m = box_tet10(0.1, 0.01, 0.01, 20, 2, 2)
        return m, m.node_sets["x0"], traction_forces(m, "x1", np.array([0.0, 0.0, -100.0]))
    p = midpoint(RANGES_IN)
    if name == "bracket_thin_rotated":
        p = dataclasses.replace(p, t=0.003, theta_deg=40.0)
        m = mesh_design(p, d, 0.003, image)
    else:
        m = mesh_design(p, d, None, image)
    fixed, forces = design_loads(m, p)
    return m, fixed, forces


def run_reference_cases(workdir: Path, image: str = IMAGE) -> list[dict]:
    out = []
    for name in reference_cases():
        d = Path(workdir) / name
        d.mkdir(parents=True, exist_ok=True)
        m, fixed, forces = _case(name, d, image)
        out.append({"name": name, **compare(m, E_STEEL, NU_STEEL, fixed, forces, d, image)})
    return out


def main() -> int:
    root = scratch_root() / "xcheck"
    root.mkdir(parents=True, exist_ok=True)
    cols = [
        "name",
        "n_nodes",
        "u_max_fem",
        "u_max_ccx",
        "svm_max_fem",
        "svm_max_ccx",
        "rel_u",
        "rel_svm",
        "rel_u_field",
    ]
    print(" ".join(cols))
    for r in run_reference_cases(root):
        print(" ".join(f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]) for c in cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

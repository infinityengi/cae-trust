"""Linear-elastic quadratic tetrahedron (C3D10) FEM solver, numpy + scipy.sparse only. SI units."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from caetrust.fem.mesh import TetMesh
from caetrust.fem.stress import von_mises

_A = 0.5854101966249685
_B = 0.1381966011250105
# Volume coordinates (L1..L4) of the 4 Gauss points, weight 1/24 each (volume of ref tet = 1/6).
_GP = np.array([[_A, _B, _B, _B], [_B, _A, _B, _B], [_B, _B, _A, _B], [_B, _B, _B, _A]])
_W = 1.0 / 24.0
_MID = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]


def _dn_local() -> np.ndarray:
    """dN/d(xi, eta, zeta) at the Gauss points, shape (4, 10, 3)."""
    dl = np.zeros((4, 10, 4))  # derivative wrt L1..L4 treated as independent
    for g in range(4):
        L = _GP[g]
        for i in range(4):
            dl[g, i, i] = 4.0 * L[i] - 1.0
        for k, (a, b) in enumerate(_MID):
            dl[g, 4 + k, a] = 4.0 * L[b]
            dl[g, 4 + k, b] = 4.0 * L[a]
    return dl[:, :, 1:] - dl[:, :, :1]  # L1 = 1 - xi - eta - zeta


def _elasticity(E: float, nu: float) -> np.ndarray:
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[range(3), range(3)] += 2 * mu
    D[range(3, 6), range(3, 6)] = mu
    return D


def _b_matrices(mesh: TetMesh) -> tuple[np.ndarray, np.ndarray]:
    """B (m, 4, 6, 30) and detJ (m, 4)."""
    x = mesh.nodes[mesh.elems]  # (m, 10, 3)
    dn = _dn_local()  # (4, 10, 3)
    J = np.einsum("gak,eaj->egkj", dn, x)  # (m, 4, 3, 3), J[k, j] = dx_j / dxi_k
    det = np.linalg.det(J)
    dndx = np.einsum("egjk,gak->egaj", np.linalg.inv(J), dn)  # (m, 4, 10, 3)
    m = x.shape[0]
    B = np.zeros((m, 4, 6, 10, 3))
    for i in range(3):
        B[:, :, i, :, i] = dndx[..., i]
    B[:, :, 3, :, 0] = dndx[..., 1]
    B[:, :, 3, :, 1] = dndx[..., 0]
    B[:, :, 4, :, 0] = dndx[..., 2]
    B[:, :, 4, :, 2] = dndx[..., 0]
    B[:, :, 5, :, 1] = dndx[..., 2]
    B[:, :, 5, :, 2] = dndx[..., 1]
    return B.reshape(m, 4, 6, 30), det


def assemble_stiffness(mesh: TetMesh, E: float, nu: float) -> sp.csr_matrix:
    """Global stiffness matrix (3n x 3n, CSR)."""
    B, det = _b_matrices(mesh)
    D = _elasticity(E, nu)
    Ke = np.einsum("egsi,st,egtj,eg->eij", B, D, B, det * _W)
    dofs = (3 * mesh.elems[:, :, None] + np.arange(3)).reshape(-1, 30)
    rows = np.repeat(dofs[:, :, None], 30, axis=2).ravel()
    cols = np.repeat(dofs[:, None, :], 30, axis=1).ravel()
    n = 3 * mesh.nodes.shape[0]
    return sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(n, n)).tocsr()


@dataclass
class FemResult:
    u: np.ndarray
    stress: np.ndarray
    vm: np.ndarray


def solve_linear_elastic(
    mesh: TetMesh,
    E: float,
    nu: float,
    fixed_nodes: np.ndarray,
    forces: np.ndarray,
    fixed_dofs: np.ndarray | None = None,
) -> FemResult:
    n = mesh.nodes.shape[0]
    fixed = np.asarray(fixed_nodes, dtype=np.int64).ravel()
    fixed = (3 * fixed[:, None] + np.arange(3)).ravel()
    if fixed_dofs is not None and len(fixed_dofs):
        fd = np.asarray(fixed_dofs, dtype=np.int64).reshape(-1, 2)
        fixed = np.concatenate([fixed, 3 * fd[:, 0] + fd[:, 1]])
    fixed = np.unique(fixed)
    if fixed.size == 0:
        raise ValueError("unconstrained system: no fixed DOFs")
    K = assemble_stiffness(mesh, E, nu)
    f = np.asarray(forces, dtype=np.float64).reshape(-1)
    free = np.setdiff1d(np.arange(3 * n), fixed)
    u = np.zeros(3 * n)
    if free.size:
        Kff = K[free][:, free].tocsc()
        with np.errstate(all="ignore"):
            sol = spla.spsolve(Kff, f[free])
        if not np.all(np.isfinite(sol)):
            raise ValueError("singular system: insufficient constraints")
        u[free] = sol
    B, _ = _b_matrices(mesh)
    ue = u.reshape(n, 3)[mesh.elems].reshape(-1, 30)
    stress = np.einsum("st,egtj,ej->egs", _elasticity(E, nu), B, ue).astype(np.float64)
    return FemResult(u.reshape(n, 3), stress, von_mises(stress))


def u_max(u: np.ndarray) -> float:
    return float(np.linalg.norm(u, axis=1).max())


def sigma_vm_max(vm: np.ndarray) -> float:
    return float(np.max(vm))

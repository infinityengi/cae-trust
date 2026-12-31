"""Consistent nodal loads."""

from __future__ import annotations

import numpy as np

from caetrust.fem.mesh import TetMesh


def traction_forces(mesh: TetMesh, face_set: str, force: np.ndarray) -> np.ndarray:
    """Spread `force` as uniform traction over tri6 faces; midsides get tau*A/3, corners 0."""
    force = np.asarray(force, dtype=np.float64)
    faces = mesh.faces[face_set]
    x = mesh.nodes[faces[:, :3]]
    area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    tau = force / area.sum()
    out = np.zeros((mesh.nodes.shape[0], 3), dtype=np.float64)
    for c in range(3, 6):
        np.add.at(out, faces[:, c], area[:, None] * tau[None, :] / 3.0)
    return out

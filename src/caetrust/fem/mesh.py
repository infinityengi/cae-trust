"""Tet10 mesh type, gmsh msh 2.2 reader and structured box mesher.

Node order is CalculiX/Abaqus C3D10, 0-based: corners 0-3, then midside nodes on edges
(0,1), (1,2), (2,0), (0,3), (1,3), (2,3). Tri6 faces: corners 0-2, midsides (0,1), (1,2), (2,0).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
_TET_FACES = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]


@dataclass
class TetMesh:
    nodes: np.ndarray
    elems: np.ndarray
    node_sets: dict[str, np.ndarray] = field(default_factory=dict)
    faces: dict[str, np.ndarray] = field(default_factory=dict)


def _corner_volumes(nodes: np.ndarray, elems: np.ndarray) -> np.ndarray:
    x = nodes[elems[:, :4]]
    a, b, c = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]
    return np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0


def mesh_volume(mesh: TetMesh) -> float:
    return float(_corner_volumes(mesh.nodes, mesh.elems).sum())


def read_msh22(path) -> TetMesh:
    lines = Path(path).read_text().splitlines()
    sections: dict[str, list[str]] = {}
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("$") and not s.startswith("$End"):
            name = s[1:]
            j = i + 1
            while lines[j].strip() != "$End" + name:
                j += 1
            sections[name] = lines[i + 1 : j]
            i = j
        i += 1

    names: dict[int, str] = {}
    for ln in sections.get("PhysicalNames", [])[1:]:
        dim, tag, nm = ln.split(None, 2)
        names[int(tag)] = nm.strip().strip('"')

    nl = sections["Nodes"]
    n = int(nl[0])
    ids = np.empty(n, dtype=np.int64)
    nodes = np.empty((n, 3), dtype=np.float64)
    for k in range(n):
        p = nl[1 + k].split()
        ids[k] = int(p[0])
        nodes[k] = [float(v) for v in p[1:4]]
    idmap = {int(g): k for k, g in enumerate(ids)}

    tets: list[list[int]] = []
    tris: dict[str, list[list[int]]] = {}
    for ln in sections["Elements"][1:]:
        p = ln.split()
        etype, ntags = int(p[1]), int(p[2])
        conn = [idmap[int(v)] for v in p[3 + ntags :]]
        if etype == 11:
            tets.append(conn)
        elif etype == 9:
            tag = int(p[3]) if ntags else 0
            tris.setdefault(names.get(tag, str(tag)), []).append(conn)
    if not tets:
        raise ValueError(f"{path}: no tet10 elements (type 11) found")
    elems = np.array(tets, dtype=np.int64)
    elems[:, [8, 9]] = elems[:, [9, 8]]
    if (_corner_volumes(nodes, elems) <= 0).any():
        raise ValueError(f"{path}: tet with non-positive corner volume")
    faces = {k: np.array(v, dtype=np.int64) for k, v in tris.items()}
    node_sets = {k: np.unique(v) for k, v in faces.items()}
    return TetMesh(nodes, elems, node_sets, faces)


def box_tet10(lx, ly, lz, nx, ny, nz) -> TetMesh:
    gi = np.arange(nx + 1)[:, None, None]
    gj = np.arange(ny + 1)[None, :, None]
    gk = np.arange(nz + 1)[None, None, :]
    nid = (gi * (ny + 1) + gj) * (nz + 1) + gk
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    zs = np.linspace(0.0, lz, nz + 1)
    corners = np.array([[x, y, z] for x in xs for y in ys for z in zs])
    nodes = [c for c in corners]
    edge_node: dict[tuple[int, int], int] = {}

    def mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key not in edge_node:
            edge_node[key] = len(nodes)
            nodes.append(0.5 * (nodes[a] + nodes[b]))
        return edge_node[key]

    elems = []
    for i, j, k in itertools.product(range(nx), range(ny), range(nz)):
        for perm in itertools.permutations(range(3)):
            off = np.zeros(3, dtype=int)
            path = [int(nid[i, j, k])]
            for ax in perm:
                off[ax] += 1
                path.append(int(nid[i + off[0], j + off[1], k + off[2]]))
            c = path[:]
            vol = np.dot(
                nodes[c[1]] - nodes[c[0]],
                np.cross(nodes[c[2]] - nodes[c[0]], nodes[c[3]] - nodes[c[0]]),
            )
            if vol < 0:
                c[2], c[3] = c[3], c[2]
            elems.append(c + [mid(c[a], c[b]) for a, b in _EDGES])
    nodes_a = np.array(nodes, dtype=np.float64)
    elems_a = np.array(elems, dtype=np.int64)

    # Boundary faces: tet faces that occur exactly once.
    count: dict[tuple, list] = {}
    for e in elems_a:
        for a, b, c in _TET_FACES:
            f6 = [
                e[a], e[b], e[c],
                edge_node[tuple(sorted((e[a], e[b])))],
                edge_node[tuple(sorted((e[b], e[c])))],
                edge_node[tuple(sorted((e[c], e[a])))],
            ]  # fmt: skip
            count.setdefault(tuple(sorted((e[a], e[b], e[c]))), []).append(f6)
    bnd = np.array([v[0] for v in count.values() if len(v) == 1], dtype=np.int64)
    planes = {"x0": (0, 0.0), "x1": (0, lx), "y0": (1, 0.0), "z0": (2, 0.0)}
    faces, node_sets = {}, {}
    for name, (ax, val) in planes.items():
        sel = bnd[np.all(nodes_a[bnd][:, :, ax] == val, axis=1)]
        node_sets[name] = np.unique(sel)
        if name in ("x0", "x1"):
            faces[name] = sel
    return TetMesh(nodes_a, elems_a, node_sets, faces)

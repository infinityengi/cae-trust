"""Tests for caetrust.fem mesh, loads and stress (numpy only)."""

import numpy as np
import pytest

EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]


def _corner_vols(mesh):
    x = mesh.nodes[mesh.elems[:, :4]]
    a, b, c = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]
    return np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0


def test_box_counts_and_midsides():
    from caetrust.fem.mesh import box_tet10, mesh_volume

    lx, ly, lz, nx, ny, nz = 0.2, 0.1, 0.05, 4, 2, 2
    m = box_tet10(lx, ly, lz, nx, ny, nz)
    corners = (nx + 1) * (ny + 1) * (nz + 1)
    axis = nx * (ny + 1) * (nz + 1) + ny * (nx + 1) * (nz + 1) + nz * (nx + 1) * (ny + 1)
    face = nx * ny * (nz + 1) + ny * nz * (nx + 1) + nx * nz * (ny + 1)
    assert m.nodes.shape[0] == corners + axis + face + nx * ny * nz
    assert m.elems.shape == (6 * nx * ny * nz, 10)
    for k, (a, b) in enumerate(EDGES):
        mid = 0.5 * (m.nodes[m.elems[:, a]] + m.nodes[m.elems[:, b]])
        assert np.abs(m.nodes[m.elems[:, 4 + k]] - mid).max() < 1e-12
    assert (_corner_vols(m) > 0).all()
    assert mesh_volume(m) == pytest.approx(lx * ly * lz, rel=1e-12)
    assert (m.nodes[m.node_sets["x0"], 0] == 0).all()
    assert (m.nodes[m.node_sets["x1"], 0] == lx).all()
    assert "y0" in m.node_sets and "z0" in m.node_sets
    assert m.faces["x0"].shape[1] == 6
    assert m.faces["x0"].shape[0] == 2 * ny * nz


MSH = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
1
2 7 "load"
$EndPhysicalNames
$Nodes
10
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
5 0.5 0 0
6 0.5 0.5 0
7 0 0.5 0
8 0 0 0.5
9 0 0.5 0.5
10 0.5 0 0.5
$EndNodes
$Elements
2
1 11 2 7 1 1 2 3 4 5 6 7 8 9 10
2 9 2 7 1 1 2 3 5 6 7
$EndElements
"""
# gmsh: node 9 = edge (2,3), node 10 = edge (1,3)


def test_read_msh22(tmp_path):
    from caetrust.fem.mesh import read_msh22

    p = tmp_path / "a.msh"
    p.write_text(MSH)
    m = read_msh22(p)
    assert m.elems.shape == (1, 10)
    for k, (a, b) in enumerate(EDGES):
        mid = 0.5 * (m.nodes[m.elems[0, a]] + m.nodes[m.elems[0, b]])
        assert np.allclose(m.nodes[m.elems[0, 4 + k]], mid, atol=1e-12)
    assert m.faces["load"].shape == (1, 6)
    assert list(m.node_sets["load"]) == [0, 1, 2, 4, 5, 6]


def test_read_msh22_no_tet10(tmp_path):
    from caetrust.fem.mesh import read_msh22

    txt = MSH.replace("2\n1 11 2 7 1 1 2 3 4 5 6 7 8 9 10\n", "1\n")
    p = tmp_path / "b.msh"
    p.write_text(txt)
    with pytest.raises(ValueError):
        read_msh22(p)


def test_traction_forces():
    from caetrust.fem.loads import traction_forces
    from caetrust.fem.mesh import TetMesh, box_tet10

    m = box_tet10(0.2, 0.1, 0.05, 4, 2, 2)
    f = np.array([10.0, -3.0, 2.0])
    r = traction_forces(m, "x1", f)
    assert r.shape == (m.nodes.shape[0], 3)
    assert np.abs(r.sum(axis=0) - f).max() <= 1e-12 * np.abs(f).max()
    face = m.faces["x1"]
    assert (r[face[:, :3]] == 0).all()
    single = TetMesh(m.nodes, m.elems, {}, {"one": m.faces["x1"][:1]})
    r1 = traction_forces(single, "one", f)
    rows = r1[single.faces["one"][0, 3:]]
    assert np.allclose(rows, rows[0]) and np.allclose(rows.sum(axis=0), f)


def test_von_mises():
    from caetrust.fem.stress import von_mises

    s = 5.0e6
    assert von_mises(np.array([s, 0, 0, 0, 0, 0.0])) == pytest.approx(s)
    assert von_mises(np.array([0, 0, 0, s, 0, 0.0])) == pytest.approx(np.sqrt(3) * s)
    assert von_mises(np.array([-s, -s, -s, 0, 0, 0.0])) == pytest.approx(0, abs=1e-6)
    assert von_mises(np.zeros((4, 2, 6))).shape == (4, 2)

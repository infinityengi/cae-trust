"""Container runner, gmsh mesher and CalculiX deck/run/parse."""

import numpy as np
import pytest

BOX_GEO = """SetFactory("OpenCASCADE");
Box(1) = {0, 0, 0, 2, 1, 1};
Mesh.CharacteristicLengthMax = 0.5;
Mesh.ElementOrder = 2;
Mesh.MshFileVersion = 2.2;
Physical Volume("body") = {1};
"""

DAT = """
 displacements (vx,vy,vz) for set NOUT and time  0.1000000E+01

         1  1.000000E-03 2.000000E-03 3.000000E-03
         2 -1.000000E-03 0.000000E+00 5.000000E-03

 stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL and time  0.1000000E+01

         1   1  1.0E+00  2.0E+00  3.0E+00  4.0E+00  5.0E+00  6.0E+00
         1   2  1.1E+00  2.1E+00  3.1E+00  4.1E+00  5.1E+00  6.1E+00
         1   3  1.2E+00  2.2E+00  3.2E+00  4.2E+00  5.2E+00  6.2E+00
         1   4  1.3E+00  2.3E+00  3.3E+00  4.3E+00  5.3E+00  6.3E+00
"""


def test_write_deck_text(tmp_path):
    from caetrust.fem.mesh import box_tet10
    from caetrust.solvers.calculix import write_deck

    m = box_tet10(1.0, 1.0, 1.0, 2, 2, 2)
    fixed = m.node_sets["x0"]
    forces = np.zeros((len(m.nodes), 3))
    forces[3] = [0.0, 0.0, -2.5]
    forces[5] = [1.0, 0.5, 0.0]
    p = tmp_path / "job.inp"
    write_deck(p, m, 210e9, 0.3, fixed, forces)
    lines = p.read_text().splitlines()
    up = [ln.upper() for ln in lines]
    i = next(k for k, ln in enumerate(up) if ln.startswith("*ELEMENT"))
    assert "C3D10" in up[i] and "EALL" in up[i]
    j = next(k for k, ln in enumerate(up) if ln.startswith("*NSET, NSET=FIX"))
    ids = []
    k = j + 1
    while not lines[k].startswith("*"):
        row = [int(t) for t in lines[k].replace(",", " ").split()]
        assert 1 <= len(row) <= 16
        ids += row
        k += 1
    assert ids == [int(n) + 1 for n in fixed]
    assert sum(1 for ln in up if ln.startswith("*NSET, NSET=NOUT")) == 1
    n = len(m.nodes)
    assert f"1, {n}, 1" in lines
    n_elem = sum(
        1 for ln in lines[i + 1 :] if ln and not ln.startswith("*") and ln.split(",")[0].strip().isdigit()
    )
    assert n_elem >= len(m.elems)
    cl = [ln for ln in up if ln.startswith("*CLOAD")]
    i0 = up.index(cl[0]) if cl else -1
    assert i0 >= 0
    after = []
    for ln in lines[i0 + 1 :]:
        if ln.startswith("*"):
            break
        after.append(ln)
    assert len(after) == 3
    assert {tuple(a.split(",")[:2]) for a in after} >= {("4", " 3")}


def test_parse_dat(tmp_path):
    from caetrust.solvers.calculix import parse_dat

    p = tmp_path / "job.dat"
    p.write_text(DAT)
    u, s = parse_dat(p, 2, 1)
    assert u.shape == (2, 3) and s.shape == (1, 4, 6)
    np.testing.assert_allclose(u[1], [-1e-3, 0.0, 5e-3])
    np.testing.assert_allclose(s[0, 2], [1.2, 2.2, 3.2, 4.2, 5.2, 6.2])
    with pytest.raises(ValueError):
        parse_dat(p, 3, 1)
    with pytest.raises(ValueError):
        parse_dat(p, 2, 2)


def test_docker_run_rejects_tmp(monkeypatch):
    from caetrust.solvers.container import docker_run

    monkeypatch.setenv("CAETRUST_CONTAINER_ENGINE", "docker")
    with pytest.raises(ValueError):
        docker_run(["true"], __import__("pathlib").Path("/tmp"))


def test_ccx_version(solver_image):
    from caetrust.solvers.calculix import ccx_version

    assert ccx_version(solver_image) == "2.21"


def test_mesh_geo_box(solver_workdir, solver_image):
    from caetrust.fem.mesh import mesh_volume, read_msh22
    from caetrust.solvers.gmsh import gmsh_version, mesh_geo

    assert gmsh_version(solver_image).startswith("4.")
    path = mesh_geo(BOX_GEO, solver_workdir, image=solver_image)
    m = read_msh22(path)
    assert abs(mesh_volume(m) - 2.0) / 2.0 < 1e-9


def test_solve_ccx_cantilever(solver_workdir, solver_image):
    from caetrust.fem.loads import traction_forces
    from caetrust.fem.mesh import box_tet10
    from caetrust.solvers.calculix import solve_ccx

    L, b, h, E, nu, F = 0.2, 0.01, 0.01, 210e9, 0.3, 10.0
    m = box_tet10(L, b, h, 40, 2, 2)
    f = traction_forces(m, "x1", np.array([0.0, 0.0, -F]))
    r = solve_ccx(m, E, nu, m.node_sets["x0"], f, solver_workdir, image=solver_image)
    assert r.u.shape == (len(m.nodes), 3) and r.vm.shape == r.stress.shape[:2]
    inertia = b * h**3 / 12.0
    A = b * h
    G = E / (2 * (1 + nu))
    ref = F * L**3 / (3 * E * inertia) + F * L / ((5 / 6) * G * A)
    uz = r.u[m.node_sets["x1"], 2].mean()
    assert abs(-uz - ref) / ref < 0.03


def test_run_ccx_missing_set(solver_workdir, solver_image):
    from caetrust.solvers.calculix import run_ccx
    from caetrust.solvers.container import SolverError

    (solver_workdir / "job.inp").write_text(
        "*NODE\n1, 0, 0, 0\n*BOUNDARY\nNOPE, 1, 3\n*STEP\n*STATIC\n*END STEP\n"
    )
    with pytest.raises(SolverError):
        run_ccx(solver_workdir, image=solver_image)

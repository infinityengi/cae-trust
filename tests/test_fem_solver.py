"""Tests for the own linear-elastic tet10 solver (numpy + scipy only)."""

import numpy as np
import pytest

E = 210e9
NU = 0.3


def _patch():
    from caetrust.fem.loads import traction_forces
    from caetrust.fem.mesh import box_tet10
    from caetrust.fem.solver import solve_linear_elastic

    lx, ly, lz = 0.1, 0.02, 0.02
    m = box_tet10(lx, ly, lz, 4, 2, 2)
    fd = np.vstack(
        [
            np.column_stack([m.node_sets["x0"], np.zeros_like(m.node_sets["x0"])]),
            np.column_stack([m.node_sets["y0"], np.ones_like(m.node_sets["y0"])]),
            np.column_stack([m.node_sets["z0"], np.full_like(m.node_sets["z0"], 2)]),
        ]
    )
    f = traction_forces(m, "x1", np.array([1e6 * ly * lz, 0.0, 0.0]))
    res = solve_linear_elastic(m, E, NU, np.array([], dtype=int), f, fixed_dofs=fd)
    return m, res, lx


def test_patch_uniform_stress():
    m, res, lx = _patch()
    assert res.u.shape == (m.nodes.shape[0], 3) and res.u.dtype == np.float64
    assert res.stress.shape == (m.elems.shape[0], 4, 6)
    target = np.array([1e6, 0, 0, 0, 0, 0])
    assert np.abs(res.stress - target).max() <= 1e-8 * 1e6
    x1 = m.node_sets["x1"]
    assert res.u[x1, 0] == pytest.approx(1e6 * lx / E, rel=1e-8)
    assert res.vm.shape == (m.elems.shape[0], 4)


def test_cantilever_timoshenko():
    from caetrust.fem.loads import traction_forces
    from caetrust.fem.mesh import box_tet10
    from caetrust.fem.solver import sigma_vm_max, solve_linear_elastic, u_max

    L, b, F = 0.2, 0.01, 10.0
    m = box_tet10(L, b, b, 40, 2, 2)
    f = traction_forces(m, "x1", np.array([0.0, 0.0, -F]))
    res = solve_linear_elastic(m, E, NU, m.node_sets["x0"], f)
    Iz = b**4 / 12
    G = E / (2 * (1 + NU))
    ref = F * L**3 / (3 * E * Iz) + F * L / ((5 / 6) * G * b * b)
    got = -res.u[m.node_sets["x1"], 2].mean()
    assert got == pytest.approx(ref, rel=0.03)
    assert u_max(res.u) >= got
    assert sigma_vm_max(res.vm) == res.vm.max() > 0


def test_stiffness_symmetric():
    from caetrust.fem.mesh import box_tet10
    from caetrust.fem.solver import assemble_stiffness

    m = box_tet10(0.04, 0.02, 0.02, 2, 1, 1)
    K = assemble_stiffness(m, E, NU)
    assert K.shape == (3 * m.nodes.shape[0],) * 2
    assert abs(K - K.T).max() <= 1e-9 * abs(K).max()


def test_zero_forces_zero_displacement():
    from caetrust.fem.mesh import box_tet10
    from caetrust.fem.solver import solve_linear_elastic

    m = box_tet10(0.04, 0.02, 0.02, 2, 1, 1)
    res = solve_linear_elastic(m, E, NU, m.node_sets["x0"], np.zeros((m.nodes.shape[0], 3)))
    assert np.abs(res.u).max() == 0.0
    assert np.abs(res.stress).max() == 0.0


def test_no_fixed_raises():
    from caetrust.fem.mesh import box_tet10
    from caetrust.fem.solver import solve_linear_elastic

    m = box_tet10(0.04, 0.02, 0.02, 2, 1, 1)
    f = np.zeros((m.nodes.shape[0], 3))
    with pytest.raises(ValueError):
        solve_linear_elastic(m, E, NU, np.array([], dtype=int), f)

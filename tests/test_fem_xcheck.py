"""Own FEM vs CalculiX on the reference cases."""

import numpy as np

KEYS = {"n_nodes", "u_max_fem", "u_max_ccx", "svm_max_fem", "svm_max_ccx", "rel_u", "rel_svm", "rel_u_field"}


def test_reference_cases_agree(solver_workdir):
    from caetrust.fem.xcheck import reference_cases, run_reference_cases

    rows = run_reference_cases(solver_workdir)
    assert (
        [r["name"] for r in rows]
        == reference_cases()
        == [
            "box_cantilever",
            "bracket_nominal",
            "bracket_thin_rotated",
        ]
    )
    for r in rows:
        for k in ("rel_u", "rel_svm", "rel_u_field"):
            assert r[k] <= 0.01, (r["name"], k, r[k])
    for r in rows[1:]:
        assert 1e6 < r["svm_max_fem"] < 2e9
        assert 1e6 < r["svm_max_ccx"] < 2e9


def test_compare_single_cell(solver_workdir):
    from caetrust.data.bracket import E_STEEL, NU_STEEL
    from caetrust.fem.loads import traction_forces
    from caetrust.fem.mesh import box_tet10
    from caetrust.fem.xcheck import compare

    m = box_tet10(0.01, 0.01, 0.01, 1, 1, 1)
    f = traction_forces(m, "x1", np.array([0.0, 0.0, -10.0]))
    r = compare(m, E_STEEL, NU_STEEL, m.node_sets["x0"], f, solver_workdir / "one")
    assert KEYS <= set(r)
    assert r["n_nodes"] == len(m.nodes)

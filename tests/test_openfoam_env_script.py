"""The solve script must source the OpenFOAM env itself: `apptainer exec` skips the ENTRYPOINT."""

from pathlib import Path

from caetrust.solvers import openfoam


def test_solve_script_sources_openfoam_env(monkeypatch, tmp_path):
    seen = {}

    def fake_run(argv, wd, image, timeout_s, extra_args=None, env=None):
        seen["script"] = argv[-1]
        raise openfoam.SolverError("stop here")

    monkeypatch.setattr(openfoam, "docker_run", fake_run)
    p = openfoam.CaseParams.from_name(openfoam.make_name("SST", 30.0, 4.0, (0, 0, 12)))
    try:
        openfoam._solve(p, Path(tmp_path) / "c", "SST", 5, 2, 10.0, "x:y")
    except openfoam.SolverError:
        pass
    s = seen["script"]
    assert "/usr/lib/openfoam/openfoam*/etc/bashrc" in s
    assert s.index("etc/bashrc") < s.index("cp -rn /opt/NACA_simulation")

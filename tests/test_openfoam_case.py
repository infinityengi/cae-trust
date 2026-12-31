"""M3-T7: OpenFOAM case runner with the AirfRANS recipe, resumable re-solve batch, rehearsal."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

LOG = """\
Time = 4

smoothSolver:  Solving for Ux, Initial residual = 0.5, Final residual = 0.01, No Iterations 2
smoothSolver:  Solving for Uy, Initial residual = 0.6, Final residual = 0.02, No Iterations 2
GAMG:  Solving for p, Initial residual = 0.7, Final residual = 0.03, No Iterations 5
smoothSolver:  Solving for omega, Initial residual = 0.8, Final residual = 0.04, No Iterations 3
smoothSolver:  Solving for k, Initial residual = 0.9, Final residual = 0.05, No Iterations 3
ExecutionTime = 2.0 s  ClockTime = 3 s

Time = 5

smoothSolver:  Solving for Ux, Initial residual = 0.05, Final residual = 0.001, No Iterations 2
smoothSolver:  Solving for Uy, Initial residual = 0.06, Final residual = 0.002, No Iterations 2
GAMG:  Solving for p, Initial residual = 0.07, Final residual = 0.003, No Iterations 5
smoothSolver:  Solving for omega, Initial residual = 0.08, Final residual = 0.004, No Iterations 3
smoothSolver:  Solving for k, Initial residual = 0.09, Final residual = 0.005, No Iterations 3
ExecutionTime = 2.5 s  ClockTime = 4 s

End
"""

N1 = "airFoil2D_SST_30.0_4.0_0.0_0.0_12.0"
N2 = "airFoil2D_SST_45.123_12.5_2.0_3.0_1.0_15.0"


def test_params_yaml_is_recipe_plus_case():
    from caetrust.data.airfrans import NU, CaseParams
    from caetrust.solvers import openfoam as of

    p = CaseParams.from_name(N1)
    y = of.params_yaml(p)
    case = {k: y[k] for k in ("turbulence", "reynolds", "aoa", "digits", "n_iter")}
    assert {k: v for k, v in y.items() if k not in case} == of.RECIPE
    assert case == {
        "turbulence": "SST",
        "reynolds": p.u_inf / NU,
        "aoa": 4.0,
        "digits": [0.0, 0.0, 12.0],
        "n_iter": 20000,
    }
    assert of.RECIPE == {
        "L": 200,
        "y_h": 2e-6,
        "y_hd": 1e-4,
        "x_h": 1e-5,
        "y_exp": 1.075,
        "x_exp": 1.025,
        "x_expd": 1.075,
        "compressible": False,
        "n_proc": 16,
        "temperature": 298.15,
    }
    assert of.NACA_SHA == "2dbf00c5ecbb8d6cef720db1e72c1fe40307eeab"


def test_turbulence_override_and_n_iter_rule():
    from caetrust.data.airfrans import CaseParams
    from caetrust.solvers import openfoam as of

    p = CaseParams.from_name(N2)
    assert of.params_yaml(p)["n_iter"] == 40000  # |aoa| > 10
    assert of.params_yaml(p, turbulence="SA")["turbulence"] == "SA"
    assert of.params_yaml(p, n_iter=5)["n_iter"] == 5
    assert of.params_yaml(CaseParams.from_name(N1))["n_iter"] == 20000


def test_reynolds_round_trip_50_random_names():
    from caetrust.data.airfrans import NU, CaseParams, make_name
    from caetrust.solvers import openfoam as of

    rng = np.random.default_rng(7)
    for _ in range(50):
        u = round(float(rng.uniform(10.0, 90.0)), 3)
        aoa = round(float(rng.uniform(-5.0, 15.0)), 3)
        p = CaseParams.from_name(make_name("SST", u, aoa, (2.0, 4.0, 12.0)))
        y = of.params_yaml(p)
        assert round(y["reynolds"] * NU, 3) == p.u_inf


def test_tolerances_and_pass_logic():
    from caetrust.solvers import openfoam as of

    assert of.TOL_CL_ABS == 0.005 and of.TOL_CD_REL == 0.02
    ok = of.compare(cl=0.504, cd=0.0102, cl_ref=0.5, cd_ref=0.0100)
    assert ok["pass"] and math.isclose(ok["dcl_abs"], 0.004) and math.isclose(ok["dcd_rel"], 0.02)
    assert not of.compare(cl=0.506, cd=0.01, cl_ref=0.5, cd_ref=0.01)["pass"]
    assert not of.compare(cl=0.5, cd=0.0103, cl_ref=0.5, cd_ref=0.01)["pass"]


def test_log_parsing():
    from caetrust.solvers import openfoam as of

    st = of.parse_solver_log(LOG)
    assert st["n_iter_done"] == 5
    assert st["execution_time_s"] == 2.5
    assert st["s_per_iter"] == 0.5
    assert st["final_residuals"] == {"Ux": 0.05, "Uy": 0.06, "p": 0.07, "omega": 0.08, "k": 0.09}


def _fake_run_case(calls, s_per_iter=0.01):
    from caetrust.solvers import openfoam as of

    def fake(p, data_dir, work_root, *, turbulence=None, n_iter=None, n_proc=16, timeout_s, image=of.IMAGE):
        turb = turbulence or p.turbulence
        calls.append((p.name, turb))
        recipe = of.params_yaml(p, turbulence=turb, n_iter=n_iter, n_proc=n_proc)
        cmp = of.compare(cl=0.5, cd=0.01, cl_ref=0.5, cd_ref=0.01)
        return {
            "name": p.name,
            "family": p.family,
            "aoa_deg": p.aoa_deg,
            "turbulence": turb,
            "recipe_override": turb != p.turbulence,
            "n_iter": recipe["n_iter"],
            "n_proc": n_proc,
            "cl": 0.5,
            "cd": 0.01,
            "cl_ref": 0.5,
            "cd_ref": 0.01,
            **cmp,
            "wall_s": 1.0,
            "s_per_iter": s_per_iter,
            "final_residuals": {},
            "image_digest": "sha256:fake",
            "naca_sha": of.NACA_SHA,
            "recipe": recipe,
            "host": {},
            "resources": {},
            "status": "ok",
            "error": None,
        }

    return fake


def test_resolve_resume_skips_ok_and_resolves_mismatch(tmp_path, monkeypatch, capsys):
    from caetrust.data.airfrans import CaseParams
    from caetrust.solvers import openfoam as of

    calls: list = []
    monkeypatch.setattr(of, "run_case", _fake_run_case(calls))
    out = tmp_path / "out"
    kw = dict(budget_min=1000, timeout_min=1, summary_path=tmp_path / "s.json")
    s1 = of.resolve([N1, N2], tmp_path, out, **kw)
    assert calls == [(N1, "SST"), (N2, "SST")] and s1["complete"]

    # tamper with N2's recipe: it must be re-solved; N1 is skipped
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    rows[1]["recipe"]["y_h"] = 1e-5
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls.clear()
    s2 = of.resolve([N1, N2], tmp_path, out, **kw)
    assert calls == [(N2, "SST")]
    assert s2["complete"] and s2["n_done"] == 2 and s2["n_pass"] == 2

    # a different turbulence is a different pair
    calls.clear()
    of.resolve([N1], tmp_path, out, turbulences=("name", "SA"), **kw)
    assert calls == [(N1, "SA")]
    assert CaseParams.from_name(N1).turbulence == "SST"


def test_resolve_budget_stop_and_summary(tmp_path, monkeypatch, capsys):
    from caetrust.solvers import openfoam as of

    calls: list = []
    monkeypatch.setattr(of, "run_case", _fake_run_case(calls, s_per_iter=1.0))  # 20000 s per case
    summary_path = tmp_path / "s.json"
    # first case projected at timeout_min (5) < budget 10; second at 1.0 * 40000 s > budget
    s = of.resolve(
        [N1, N2], tmp_path, tmp_path / "o", budget_min=10, timeout_min=5, summary_path=summary_path
    )
    assert calls == [(N1, "SST")]
    assert s["complete"] is False and s["n_requested"] == 2 and s["n_done"] == 1
    text = capsys.readouterr().out
    assert "SUMMARY" in text
    for key in (
        "n_requested",
        "n_done",
        "n_pass",
        "max_dcl_abs",
        "max_dcd_rel",
        "tol_cl_abs",
        "tol_cd_rel",
        "all_pass",
        "complete",
        "projected_wall_min_40k",
        "machine",
        "cpu_model",
        "cpu_logical",
        "ram_gb",
        "image_digest",
        "naca_sha",
    ):
        assert key in text, key
    assert N1 in text
    js = json.loads(summary_path.read_text())
    assert "host" in js and "machine" in js["host"]
    assert js["complete"] is False and js["projected_wall_min_40k"] == pytest.approx(40000 / 60)

    # first case alone over budget: nothing runs, still a summary
    calls.clear()
    s = of.resolve([N2], tmp_path, tmp_path / "o2", budget_min=1, timeout_min=5, summary_path=summary_path)
    assert calls == [] and s["complete"] is False and s["n_done"] == 0


def test_cli_budget_stop_exits_zero(tmp_path, monkeypatch):
    from caetrust.solvers import openfoam as of

    monkeypatch.setattr(of, "run_case", _fake_run_case([]))
    rc = of.main(
        ["resolve", "--data", str(tmp_path), "--out", str(tmp_path / "o"), "--names", N1,
         "--budget-min", "0", "--timeout-min", "1", "--summary", str(tmp_path / "s.json")]
    )  # fmt: skip
    assert rc == 0 and json.loads((tmp_path / "s.json").read_text())["complete"] is False


def test_docker_run_extra_args_and_env(monkeypatch):
    from caetrust.solvers import container

    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, "out", "")

    monkeypatch.setenv("CAETRUST_CONTAINER_ENGINE", "docker")
    monkeypatch.setattr(container.subprocess, "run", fake_run)
    wd = Path.home() / ".cache"
    container.docker_run(["true"], wd, image="img:x", extra_args=["--shm-size=1g"], env={"A": "1"})
    cmd = seen["cmd"]
    i = cmd.index("img:x")
    assert "--shm-size=1g" in cmd[:i]
    assert cmd[cmd.index("A=1") - 1] == "-e" and cmd.index("A=1") < i
    assert cmd[i + 1 :] == ["true"]
    container.docker_run(["true"], wd, image="img:x")
    assert "--shm-size=1g" not in seen["cmd"] and "A=1" not in seen["cmd"]


def test_rehearse_in_image():
    from caetrust.solvers import container
    from caetrust.solvers import openfoam as of

    if not container.image_available("caetrust-openfoam:dev"):
        pytest.skip("caetrust-openfoam:dev missing (bash scripts/docker-build.sh openfoam)")
    r = of.rehearse()
    assert math.isfinite(r["cl"]) and math.isfinite(r["cd"])
    # 48 s on an idle laptop, 260-280 s while fleet verifies run in parallel (I20)
    assert r["wall_s"] < 600

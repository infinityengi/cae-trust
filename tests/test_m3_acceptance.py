import json
from pathlib import Path

import pytest

from caetrust.data.airfrans import DEFAULT_ROOT, dataset_dir

DATA = dataset_dir(DEFAULT_ROOT)
SUMMARY = Path(__file__).resolve().parents[1] / "results/airfrans-resolve.json"


def _full_test():
    from caetrust.data.airfrans_manifest import official_split

    if not (DATA / "manifest.json").exists():
        pytest.skip("AirfRANS dataset absent")
    return official_split(DATA, "full")[1]


def test_tolerances_stated_before_run():
    from caetrust.solvers import openfoam

    assert openfoam.TOL_CL_ABS == 0.005
    assert openfoam.TOL_CD_REL == 0.02


def test_acceptance_selection_follows_rule():
    from caetrust.data.airfrans_manifest import CaseParams, select_acceptance, select_pilot

    test = _full_test()
    sel = select_acceptance(test)
    assert len(sel) == 5 and len(set(sel)) == 5
    assert select_pilot(test) not in sel
    ps = [CaseParams.from_name(n) for n in sel]
    assert (ps[0].family, abs(ps[0].aoa_deg) <= 10) == ("naca4", True)
    assert (ps[1].family, abs(ps[1].aoa_deg) <= 10) == ("naca5", True)
    assert (ps[2].family, abs(ps[2].aoa_deg) <= 10) == ("naca5_reflex", True)
    assert ps[3].aoa_deg < 0
    assert abs(ps[4].aoa_deg) > 10


def test_resolve_summary_passes():
    if not SUMMARY.exists():
        pytest.skip("resolve summary not produced yet")
    from caetrust.data.airfrans_manifest import select_acceptance

    s = json.loads(SUMMARY.read_text())
    assert s["complete"] is True
    rows = [r for r in s["rows"] if not r["recipe_override"]]
    assert len(rows) == 5
    assert sorted(r["name"] for r in rows) == sorted(select_acceptance(_full_test()))
    for r in rows:
        assert r["status"] == "ok" and r["pass"] is True, r["name"]
        assert r["host"] and r["resources"], r["name"]
    assert s["max_dcl_abs"] <= 0.005
    assert s["max_dcd_rel"] <= 0.02

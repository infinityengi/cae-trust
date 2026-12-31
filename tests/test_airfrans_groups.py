import json

import pytest

from caetrust.data import airfrans_groups as g
from caetrust.data.airfrans import make_name


def naca4(i, u=40.0, aoa=2.0):
    return make_name("SST", u, aoa, (1.0 + i * 0.01, 4.0 + i * 0.013, 10.0 + i * 0.07))


def naca5(i, reflex=0.0):
    return make_name("SST", 50.0, 1.0, (2.0 + i * 0.011, 3.0, reflex, 9.0 + i * 0.05))


def pool():
    # 30 NACA4 airfoils, the first 10 also appear at a second flow condition; plus NACA5 and reflex families
    names = [naca4(i) for i in range(30)] + [naca4(i, u=60.0, aoa=-3.0) for i in range(10)]
    return names + [naca5(i) for i in range(20)] + [naca5(i, 1.0) for i in range(15)]


def test_group_counts_merge_repeated_airfoils():
    c = g.group_counts(pool())
    assert c["n_cases"] == 75 and c["n_geometry_groups"] == 65 and c["max_group_size"] == 2
    assert c["groups_per_family"] == {"naca4": 30, "naca5": 20, "naca5_reflex": 15}
    assert c["cases_per_family"]["naca4"] == 40


def test_assign_keeps_groups_whole_and_audit_passes():
    names = pool()
    split = g.assign_groups(names, {"shift": 10, "test": 12, "calib": 14, "train": None}, seed=3)
    assert [len(split[r]) for r in ("shift", "test", "calib")] == [10, 12, 14]
    assert sum(len(v) for v in split.values()) == len(names)
    a = g.audit(split)
    assert a["ok"], a["errors"]
    assert a["roles"]["test"]["nearest_train"]["min"] > 0
    assert g.assign_groups(names, {"shift": 10, "test": 12, "calib": 14, "train": None}, seed=3) == split
    assert g.assign_groups(names, {"test": 12, "train": None}, seed=4)["test"] != split["test"]


def test_shift_family_is_held_out_entirely():
    split = g.assign_groups(
        pool(), {"shift": 8, "test": 10, "calib": 10, "train": None}, 0, shift_family="naca5_reflex"
    )
    fam = g.audit(split)["roles"]
    assert fam["shift"]["families"] == {"naca4": 0, "naca5": 0, "naca5_reflex": 8}
    for role in ("train", "calib", "test"):
        assert fam[role]["families"]["naca5_reflex"] == 0


def test_shortfall_is_reported_not_borrowed():
    with pytest.raises(ValueError, match="shift: only 15 of 20"):
        g.assign_groups(pool(), {"shift": 20, "train": None}, 0, shift_family="naca5_reflex")
    with pytest.raises(ValueError, match="only train may be None"):
        g.assign_groups(pool(), {"test": None}, 0)


def test_audit_detects_name_and_geometry_overlap():
    same_airfoil_other_flow = {"train": [naca4(1)], "test": [naca4(1, u=70.0, aoa=5.0)]}
    a = g.audit(same_airfoil_other_flow)
    assert not a["ok"] and "1 shared geometries" in a["errors"][0]
    both = g.audit({"train": [naca4(1), naca4(2)], "calib": [naca4(2)]})
    assert any("shared case names" in e for e in both["errors"])
    assert any("duplicate" in e for e in g.audit({"train": [naca4(1), naca4(1)]})["errors"])


def test_official_cli_on_manifest_only(tmp_path, capsys):
    from caetrust.data.airfrans_fixture import write_manifest

    names = pool()
    write_manifest(tmp_path, {"full_train": names[:35], "full_test": names[35:]})
    assert g.main(["--root", str(tmp_path)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["counts"]["n_cases"] == 75
    # repeats of NACA4 airfoils 5-9 (cases 35-39) are tested while the originals are trained on: flagged
    assert out["official"]["ok"] is False and "5 shared geometries" in out["official"]["errors"][0]

"""Real AirfRANS checks (skipped in CI without the extracted dataset)."""

import hashlib
import json
import random
from pathlib import Path

import pytest

from caetrust.data.airfrans import DEFAULT_ROOT as ROOT

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "fetch.json").exists(), reason="AirfRANS not downloaded")


def _summary():
    return json.loads((REPO / "manifests" / "airfrans.json").read_text())


def _split():
    from caetrust.data.airfrans import dataset_dir
    from caetrust.data.airfrans_manifest import official_split

    return dataset_dir(ROOT), *official_split(dataset_dir(ROOT), "full")


def test_summary_fields():
    s = _summary()
    assert s["n_samples"] == 1000
    assert s["zip_bytes"] == 10029067577
    assert len(s["zip_sha256"]) == 64 and int(s["zip_sha256"], 16) >= 0
    assert sum(s["family_counts"].values()) == 1000


def test_official_full_split():
    from caetrust.data.airfrans import CaseParams

    _, train, test = _split()
    assert (len(train), len(test)) == (800, 200)
    assert not set(train) & set(test)
    assert len(set(train) | set(test)) == 1000
    for n in train + test:
        CaseParams.from_name(n)


def test_manifest_sha_matches_full_manifest():
    samples = json.loads((ROOT / "manifest.sha256.json").read_text())["samples"]
    assert len(samples) == 1000
    digest = hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest()
    assert _summary()["manifest_sha256"] == digest


def test_forces_match_airfrans():
    import airfrans
    import pyvista as pv

    from caetrust.data.airfrans import CaseParams, case_paths
    from caetrust.data.airfrans_forces import force_coefficients

    data_dir, _, test = _split()
    for name in random.Random(0).sample(sorted(test), 3):
        p = CaseParams.from_name(name)
        paths = case_paths(data_dir, name)
        ours = force_coefficients(pv.read(paths["internal"]), pv.read(paths["aerofoil"]), p.u_inf, p.aoa_deg)
        sim = airfrans.Simulation(root=str(data_dir), name=name)
        (cd, _, _), (cl, _, _) = sim.force_coefficient(reference=True)
        assert ours["cd"] == pytest.approx(float(cd), rel=1e-6)
        assert ours["cl"] == pytest.approx(float(cl), rel=1e-6)
        assert abs(ours["cl"]) < 3


def test_selection_names_present():
    from caetrust.data.airfrans_manifest import select_acceptance, select_pilot

    data_dir, _, test = _split()
    names = [select_pilot(test), *select_acceptance(test)]
    for n in names:
        assert n in test and (data_dir / n).is_dir()

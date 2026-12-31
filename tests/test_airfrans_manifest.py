"""Tests for caetrust.data.airfrans_manifest (no network, no dataset)."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

URL = "https://example.invalid/Dataset.zip"


def _make_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("Dataset/manifest.json", json.dumps({"full_train": ["a"], "full_test": ["b"]}))
        zf.writestr("Dataset/a/a_internal.vtu", b"x" * 20000)
        zf.writestr("Dataset/b/b_internal.vtu", bytes(range(256)) * 100)
    return buf.getvalue()


class FakeResp:
    def __init__(self, data: bytes, status: int):
        self._buf = io.BytesIO(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    def __init__(self, data: bytes):
        self.data = data
        self.calls: list[str | None] = []

    def __call__(self, req, *a, **k):
        rng = req.get_header("Range")
        self.calls.append(rng)
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            return FakeResp(self.data[start:], 206)
        return FakeResp(self.data, 200)


def test_fetch_full(tmp_path: Path):
    from caetrust.data import airfrans_manifest as m

    data = _make_zip()
    op = FakeOpener(data)
    r = m.fetch(tmp_path, url=URL, expected_bytes=len(data), urlopen=op)
    assert r["bytes"] == len(data)
    assert r["sha256"] == hashlib.sha256(data).hexdigest()
    assert r["url"] == URL
    assert (tmp_path / "Dataset" / "manifest.json").exists()
    assert (tmp_path / "fetch.json").exists()
    assert json.loads((tmp_path / "fetch.json").read_text()) == r
    assert not (tmp_path / "Dataset.zip").exists()
    assert not (tmp_path / "Dataset.zip.part").exists()
    assert op.calls == [None]


def test_fetch_resume(tmp_path: Path):
    from caetrust.data import airfrans_manifest as m

    data = _make_zip()
    full_root = tmp_path / "full"
    full_root.mkdir()
    full = m.fetch(full_root, url=URL, expected_bytes=len(data), urlopen=FakeOpener(data))
    res_root = tmp_path / "res"
    res_root.mkdir()
    half = len(data) // 2
    (res_root / "Dataset.zip.part").write_bytes(data[:half])
    op = FakeOpener(data)
    res = m.fetch(res_root, url=URL, expected_bytes=len(data), urlopen=op)
    assert op.calls == [f"bytes={half}-"]
    assert res["sha256"] == full["sha256"]
    assert res["bytes"] == full["bytes"]


def test_fetch_size_mismatch(tmp_path: Path):
    from caetrust.data import airfrans_manifest as m

    data = _make_zip()
    with pytest.raises(RuntimeError):
        m.fetch(tmp_path, url=URL, expected_bytes=len(data) + 5, urlopen=FakeOpener(data))
    assert not (tmp_path / "fetch.json").exists()


def test_fetch_keep_zip(tmp_path: Path):
    from caetrust.data import airfrans_manifest as m

    data = _make_zip()
    m.fetch(tmp_path, url=URL, expected_bytes=len(data), keep_zip=True, urlopen=FakeOpener(data))
    assert (tmp_path / "Dataset.zip").exists()


def test_fetch_second_call_no_download(tmp_path: Path):
    from caetrust.data import airfrans_manifest as m

    data = _make_zip()
    first = m.fetch(tmp_path, url=URL, expected_bytes=len(data), urlopen=FakeOpener(data))
    op = FakeOpener(data)
    second = m.fetch(tmp_path, url=URL, expected_bytes=len(data), urlopen=op)
    assert op.calls == []
    assert second == first


def _case(root: Path, name: str, content: bytes = b"abc") -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / f"{name}_internal.vtu").write_bytes(content)
    (d / f"{name}_aerofoil.vtp").write_bytes(content + b"2")
    return d


def test_sample_sha256_changes(tmp_path: Path):
    from caetrust.data import airfrans_manifest as m

    d = _case(tmp_path, "c1")
    h1 = m.sample_sha256(d)
    assert h1 == m.sample_sha256(d)
    f = d / "c1_internal.vtu"
    f.write_bytes(b"abd")
    assert m.sample_sha256(d) != h1


def test_build_manifest_and_verify(tmp_path: Path):
    from caetrust.data import airfrans_manifest as m

    data_dir = tmp_path / "Dataset"
    names = [f"case{i}" for i in range(4)]
    for i, n in enumerate(names):
        _case(data_dir, n, bytes([i]) * 10)
    man = m.build_manifest(data_dir, workers=2)
    assert man["dataset"] == "airfrans"
    assert man["n_samples"] == 4
    assert set(man["samples"]) == set(names)
    assert man["zip_bytes"] is None
    exp = hashlib.sha256(json.dumps(man["samples"], sort_keys=True).encode()).hexdigest()
    assert man["manifest_sha256"] == exp
    full = tmp_path / "manifest.sha256.json"
    summ = tmp_path / "summary.json"
    m.write_manifest(man, full, summ)
    assert m.verify(data_dir, full) == []
    (data_dir / "case2" / "case2_internal.vtu").write_bytes(b"changed")
    assert m.verify(data_dir, full) == ["case2"]
    (data_dir / "case1" / "case1_aerofoil.vtp").unlink()
    (data_dir / "case3" / "case3_internal.vtu").unlink()
    bad = m.verify(data_dir, full)
    assert "case2" in bad and "case1" in bad and "case3" in bad


def test_write_manifest_summary_no_samples(tmp_path: Path):
    from caetrust.data import airfrans_manifest as m
    from caetrust.data.airfrans import make_name

    data_dir = tmp_path / "Dataset"
    n = make_name("SST", 50.0, 3.0, (2.0, 4.0, 12.0))
    _case(data_dir, n)
    (data_dir / "manifest.json").write_text(json.dumps({"full_train": [n], "full_test": []}))
    man = m.build_manifest(data_dir)
    summ = tmp_path / "out" / "summary.json"
    m.write_manifest(man, data_dir / "manifest.sha256.json", summ)
    s = json.loads(summ.read_text())
    assert "samples" not in s
    assert s["n_samples"] == 1
    assert s["split_counts"] == {"full_train": 1, "full_test": 0}
    assert s["family_counts"]["naca4"] == 1
    assert "samples" in json.loads((data_dir / "manifest.sha256.json").read_text())


def test_official_split(tmp_path: Path):
    from caetrust.data import airfrans_manifest as m

    man = {
        "full_train": ["a", "b"],
        "full_test": ["c"],
        "scarce_train": ["a"],
        "reynolds_train": ["a", "b", "d"],
        "reynolds_test": ["e"],
        "aoa_train": ["b"],
        "aoa_test": ["f", "g"],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    assert m.official_split(tmp_path, "full") == (["a", "b"], ["c"])
    assert m.official_split(tmp_path, "scarce") == (["a"], ["c"])
    assert m.official_split(tmp_path, "reynolds") == (["a", "b", "d"], ["e"])
    assert m.official_split(tmp_path, "aoa") == (["b"], ["f", "g"])
    with pytest.raises(ValueError):
        m.official_split(tmp_path, "nope")


def _names(n: int = 200, seed: int = 1) -> list[str]:
    from caetrust.data.airfrans import make_name

    rng = np.random.default_rng(seed)
    out = set()
    while len(out) < n:
        fam = int(rng.integers(0, 3))
        digits = (
            (
                round(float(rng.uniform(0, 6)), 3),
                round(float(rng.uniform(0, 6)), 3),
                round(float(rng.uniform(6, 18)), 3),
            )
            if fam == 0
            else (
                round(float(rng.uniform(0, 5)), 3),
                round(float(rng.uniform(0, 5)), 3),
                float(fam == 2),
                round(float(rng.uniform(6, 18)), 3),
            )
        )
        out.add(
            make_name(
                "SST" if rng.random() < 0.5 else "SA",
                round(float(rng.uniform(30, 80)), 3),
                round(float(rng.uniform(-15, 15)), 3),
                digits,
            )
        )
    return sorted(out)


def test_family_counts_and_resplit():
    from caetrust.data import airfrans_manifest as m
    from caetrust.data.airfrans import FAMILIES

    pool = _names()
    fc = m.family_counts(pool)
    assert set(fc) == set(FAMILIES) and sum(fc.values()) == 200
    calib, test = m.resplit(pool, 60, 0)
    assert len(calib) == 60 and len(test) == 140
    assert not set(calib) & set(test)
    assert set(calib) | set(test) == set(pool)
    assert (calib, test) == m.resplit(list(reversed(pool)), 60, 0)
    assert m.resplit(pool, 60, 1)[0] != calib
    cc = m.family_counts(calib)
    for f in FAMILIES:
        assert abs(cc[f] - 60 * fc[f] / 200) <= 1.0


def test_select_pilot_and_acceptance():
    from caetrust.data import airfrans_manifest as m
    from caetrust.data.airfrans import CaseParams

    names = _names()
    pilot = m.select_pilot(names)
    p = CaseParams.from_name(pilot)
    assert p.family == "naca4" and p.turbulence == "SST" and 2 <= p.aoa_deg <= 8
    ok = [
        n
        for n in sorted(names)
        if CaseParams.from_name(n).family == "naca4"
        and CaseParams.from_name(n).turbulence == "SST"
        and 2 <= CaseParams.from_name(n).aoa_deg <= 8
    ]
    assert pilot == ok[0]
    acc = m.select_acceptance(names, seed=0)
    assert len(acc) == 5 and len(set(acc)) == 5 and pilot not in acc
    ps = [CaseParams.from_name(n) for n in acc]
    assert ps[0].family == "naca4" and abs(ps[0].aoa_deg) <= 10
    assert ps[1].family == "naca5" and abs(ps[1].aoa_deg) <= 10
    assert ps[2].family == "naca5_reflex" and abs(ps[2].aoa_deg) <= 10
    assert ps[3].aoa_deg < 0
    assert abs(ps[4].aoa_deg) > 10
    assert acc == m.select_acceptance(list(reversed(names)), seed=0)

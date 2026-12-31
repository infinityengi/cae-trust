import importlib.util
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "scripts" / "workstation"
SH = ("run-cases.sh", "pack-results.sh")


def _load():
    spec = importlib.util.spec_from_file_location("fetch_cases", D / "fetch_cases.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_files_exist_and_bash_syntax():
    for n in (*SH, "README.md", "names.txt", "cases.sha256.json", "fetch_cases.py"):
        assert (D / n).is_file(), n
    for n in SH:
        r = subprocess.run(["bash", "-n", str(D / n)], capture_output=True, text=True)
        assert r.returncode == 0, (n, r.stderr)
        assert "set -euo pipefail" in (D / n).read_text()


def test_no_slurm_no_home_paths():
    for p in D.iterdir():
        if not p.is_file():
            continue
        t = p.read_text()
        assert "/home/" not in t, p.name
        for word in ("sbatch", "srun", "apptainer", "#SBATCH"):
            assert word not in t.replace("no Apptainer", ""), (p.name, word)


def test_run_cases_content():
    t = (D / "run-cases.sh").read_text()
    for w in ("nproc", "rehearse", "REHEARSE OK", "--budget-min", "resolve", "--names"):
        assert w in t, w


def test_names_and_checks_agree():
    names = [n for n in (D / "names.txt").read_text().split() if n]
    checks = json.loads((D / "cases.sha256.json").read_text())
    assert len(names) == 4 and set(names) == set(checks)
    assert "airFoil2D_SST_86.745_2.442_0.921_0.0_6.854" not in names  # case 1 is done on the laptop
    assert all(re.fullmatch(r"[0-9a-f]{64}", v["sha256"]) for v in checks.values())


def test_readme_mentions_steps():
    t = (D / "README.md").read_text()
    for w in ("git clone", "docker-build.sh", "fetch_cases.py", "tmux", "run-cases.sh",
              "pack-results.sh", "results.tar", "resolve/m3-ws", "names.txt"):  # fmt: skip
        assert w in t, w


def _pack(out: Path, status: str) -> subprocess.CompletedProcess:
    (out / "case_a").mkdir(parents=True)
    (out / "case_a" / "results.jsonl").write_text(json.dumps({"name": "case_a", "status": status}) + "\n")
    return subprocess.run(["bash", str(D / "pack-results.sh"), str(out)], capture_output=True, text=True)


def test_pack_results_ok(tmp_path):
    r = _pack(tmp_path / "out", "ok")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "out" / "results.tar").is_file()


def test_pack_results_refuses_error_row(tmp_path):
    r = _pack(tmp_path / "out", "error")
    assert r.returncode != 0
    assert not (tmp_path / "out" / "results.tar").exists()


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for case in ("c1", "c2"):
            for f in ("a.vtp", "b.vtu"):
                z.writestr(f"Dataset/{case}/{case}_{f}", (case + f) * 50000)
    return buf.getvalue()


def test_fetch_cases_range_reads_only_named_case(tmp_path):
    fc = _load()
    data, calls = _zip_bytes(), []

    def get(s, e):
        calls.append((s, e))
        return data[s : e + 1]

    fc.BLOCK = 4096
    # checks computed from the same recipe on a reference extraction
    ref = tmp_path / "ref" / "c1"
    ref.mkdir(parents=True)
    for f in ("a.vtp", "b.vtu"):
        (ref / f"c1_{f}").write_text(("c1" + f) * 50000)
    checks = {"c1": {"sha256": fc.sample_sha256(ref)}}
    rf = fc.RangeFile(len(data), get)
    assert fc.fetch_cases(["c1"], tmp_path / "dst", rf, checks) == []
    assert (tmp_path / "dst" / "c1" / "c1_a.vtp").is_file()
    assert not (tmp_path / "dst" / "c2").exists()
    assert fc.fetch_cases(["c1"], tmp_path / "dst", rf, checks) == []  # re-run is a no-op
    bad = fc.fetch_cases(
        ["c1"], tmp_path / "dst2", fc.RangeFile(len(data), get), {"c1": {"sha256": "0" * 64}}
    )
    assert bad == ["c1"]


def test_range_file_requires_206():
    fc = _load()
    assert issubclass(fc.NoRange, RuntimeError)

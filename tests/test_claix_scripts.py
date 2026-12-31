import re
import subprocess
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "scripts" / "claix"
SLURM = ("rehearse.slurm.sh", "resolve.slurm.sh")
ALL = ("export-image.sh", "pack-cases.sh", *SLURM)


def test_bash_syntax():
    for n in ALL:
        assert (D / n).is_file(), n
        r = subprocess.run(["bash", "-n", str(D / n)], capture_output=True, text=True)
        assert r.returncode == 0, (n, r.stderr)


def test_slurm_content():
    for n in SLURM:
        t = (D / n).read_text()
        assert "--cpus-per-task=16" in t
        assert "CAETRUST_CONTAINER_ENGINE=apptainer" in t
        assert "uv run" in t


def test_no_account_or_home_paths():
    for p in D.iterdir():
        t = p.read_text()
        assert not re.search(r"^#SBATCH\s+(--account|-A)\b", t, re.M), p.name
        assert "/home/" not in t, p.name
    for n in ALL:
        assert "set -euo pipefail" in (D / n).read_text()

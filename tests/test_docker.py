"""Static checks for the Docker stubs and build script (no docker needed)."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["openfoam", "calculix", "train"]


def _run(*args):
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / "docker-build.sh"), *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def test_dockerfiles_have_pinned_from():
    files = sorted((ROOT / "docker").glob("*.Dockerfile"))
    assert {f.name for f in files} >= {f"{n}.Dockerfile" for n in NAMES}
    for f in files:
        froms = [ln.split()[1] for ln in f.read_text().splitlines() if ln.strip().upper().startswith("FROM ")]
        assert froms, f
        for image in froms:
            assert ":" in image, (f, image)
            assert image.rsplit(":", 1)[1] not in ("", "latest"), (f, image)


def test_dry_run_prints_command():
    for name in NAMES:
        r = _run(name, "--dry-run")
        assert r.returncode == 0, r.stderr
        expected = f"docker build -f docker/{name}.Dockerfile -t caetrust-{name}:dev ."
        assert expected in r.stdout


def test_unknown_name_exits_2():
    assert _run("bogus", "--dry-run").returncode == 2
    assert _run().returncode == 2


def test_dockerignore_entries():
    lines = (ROOT / ".dockerignore").read_text().split()
    for entry in [".git", ".venv", ".local", "results"]:
        assert entry in lines

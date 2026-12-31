"""OpenFOAM image: static Dockerfile checks and (if built) runtime checks."""

import os
import re
import subprocess
from pathlib import Path

import pytest

from caetrust.solvers.container import engine, image_available, sif_path

IMAGE = "caetrust-openfoam:dev"
SHA = "2dbf00c5ecbb8d6cef720db1e72c1fe40307eeab"
DOCKERFILE = Path(__file__).resolve().parents[1] / "docker" / "openfoam.Dockerfile"
TOOLS = [
    "blockMesh",
    "checkMesh",
    "decomposePar",
    "simpleFoam",
    "reconstructPar",
    "foamToVTK",
    "foamLog",
    "mpirun",
    "python3",
]


def _text() -> str:
    return DOCKERFILE.read_text()


def test_base_tag_is_2112():
    assert re.search(r"^FROM opencfd/openfoam-default:2112\s*$", _text(), re.M)


def test_naca_sha_pinned_in_full():
    t = _text()
    assert f"ARG NACA_SHA={SHA}" in t
    assert "Extrality/NACA_simulation" in t


def test_no_latest_tag():
    assert "latest" not in _text()


@pytest.fixture(scope="module")
def run_in_image():
    if not image_available(IMAGE):
        if os.environ.get("CAETRUST_REQUIRE_SOLVER") == "1":
            pytest.fail(f"{IMAGE} missing for {engine()}")
        pytest.skip(f"{IMAGE} not built")

    def run(*argv: str, shm: bool = False) -> subprocess.CompletedProcess:
        if engine() == "apptainer":
            cmd = [
                "apptainer",
                "exec",
                "--cleanenv",
                "--no-home",
                "--pwd",
                "/case",
                str(sif_path(IMAGE)),
                "/usr/local/bin/caetrust-entrypoint",
                *argv,
            ]
            return subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        cmd = [
            "docker",
            "run",
            "--rm",
            "-u",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "HOME=/tmp",
            "-e",
            "OMP_NUM_THREADS=1",
        ]
        if shm:
            cmd += ["--shm-size=1g"]
        cmd += [IMAGE, *argv]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    return run


@pytest.mark.parametrize("tool", TOOLS)
def test_tool_on_path(run_in_image, tool):
    r = run_in_image("which", tool)
    assert r.returncode == 0, r.stderr[-500:]


def test_python_imports(run_in_image):
    r = run_in_image("python3", "-c", "import numpy, yaml, matplotlib, seaborn")
    assert r.returncode == 0, r.stderr[-500:]


def test_naca_simulation_present(run_in_image):
    assert run_in_image("test", "-f", "/opt/NACA_simulation/main.py").returncode == 0
    r = run_in_image("grep", "-q", "kOmegaSST", "/opt/NACA_simulation/simulation_generator.py")
    assert r.returncode == 0


def test_simplefoam_help(run_in_image):
    r = run_in_image("simpleFoam", "-help")
    assert r.returncode == 0, r.stderr[-500:]


def test_mpirun_16_ranks(run_in_image):
    r = run_in_image("mpirun", "-np", "16", "true", shm=True)
    assert r.returncode == 0, r.stderr[-500:]

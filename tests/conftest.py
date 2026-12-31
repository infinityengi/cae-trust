"""Shared fixtures for solver tests (CalculiX/gmsh container image)."""

import os
import shutil
import uuid

import pytest


@pytest.fixture(scope="session")
def solver_image():
    from caetrust.solvers.container import IMAGE, image_available

    if image_available(IMAGE):
        return IMAGE
    if os.environ.get("CAETRUST_REQUIRE_SOLVER") == "1":
        pytest.fail(f"solver image {IMAGE} is missing (bash scripts/docker-build.sh calculix)")
    pytest.skip(f"solver image {IMAGE} not available")


@pytest.fixture
def solver_workdir(solver_image):
    from caetrust.solvers.container import scratch_root

    d = scratch_root() / f"pytest-{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)

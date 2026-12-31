"""gmsh through the solver container."""

from __future__ import annotations

from pathlib import Path

from caetrust.solvers.container import IMAGE, SolverError, docker_run


def mesh_geo(
    geo_text: str, workdir: Path, name: str = "mesh", image: str = IMAGE, timeout_s: float = 600.0
) -> Path:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / f"{name}.geo").write_text(geo_text)
    docker_run(
        ["gmsh", "-3", f"{name}.geo", "-o", f"{name}.msh", "-format", "msh22"],
        workdir,
        image,
        timeout_s,
    )
    msh = workdir / f"{name}.msh"
    if not msh.exists():
        raise SolverError(f"gmsh produced no {msh.name}")
    return msh


def gmsh_version(image: str = IMAGE) -> str:
    return docker_run(["gmsh", "--version"], Path.home(), image, 120.0).strip().splitlines()[-1].strip()

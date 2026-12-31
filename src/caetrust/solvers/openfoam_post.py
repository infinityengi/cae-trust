"""foamToVTK output -> AirfRANS dataset files (crop, slice, wall distance, normals).

Follows the published airfrans recipe ("Raw versus pre-processed dataset") so a re-solve
is scored exactly like the dataset. Input is the OpenFOAM v2112 foamToVTK layout:
``vtk_dir/<case>_<time>/internal.vtu`` and ``.../boundary/{aerofoil,freestream}.vtp``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from caetrust.data.airfrans import case_paths

BOUNDS = (-2.0, 4.0, -1.5, 1.5, 0.0, 1.0)
Z_SLICE = 0.5
_KEEP = {
    "internal": ("p", "U", "nut", "implicit_distance"),
    "aerofoil": ("p", "U", "nut", "Normals"),
    "freestream": ("p", "U", "nut"),
}


def _latest_time_dir(vtk_dir: Path) -> Path:
    if not vtk_dir.is_dir():
        raise ValueError(f"foamToVTK directory not found: {vtk_dir}")
    found = []
    for d in vtk_dir.iterdir():
        stem, _, tail = d.name.rpartition("_")
        if not d.is_dir() or not stem:
            continue
        try:
            found.append((float(tail), d))
        except ValueError:
            continue
    if not found:
        raise ValueError(f"no <case>_<time> directory in {vtk_dir}")
    return max(found, key=lambda t: t[0])[1]


def _keep(mesh, kind: str):
    names = _KEEP[kind]
    missing = [n for n in names if n not in mesh.point_data]
    if missing:
        raise ValueError(f"{kind}: point data {missing} missing")
    for n in list(mesh.point_data.keys()):
        if n not in names:
            del mesh.point_data[n]
    for n in list(mesh.cell_data.keys()):
        del mesh.cell_data[n]
    for n in names:
        if n != "Normals":
            mesh.point_data[n] = np.asarray(mesh.point_data[n], dtype=np.float32)
    return mesh


def to_dataset_format(vtk_dir: Path, out_dir: Path, name: str) -> dict[str, Path]:
    """Convert one case's foamToVTK tree (largest time) to AirfRANS files."""
    import pyvista as pv

    time_dir = _latest_time_dir(Path(vtk_dir))
    src = {
        "internal": time_dir / "internal.vtu",
        "aerofoil": time_dir / "boundary" / "aerofoil.vtp",
        "freestream": time_dir / "boundary" / "freestream.vtp",
    }
    absent = [str(p.relative_to(time_dir)) for p in src.values() if not p.is_file()]
    if absent:
        raise ValueError(f"missing in {time_dir.name}: {', '.join(absent)}")

    internal = pv.read(src["internal"])
    wall = pv.read(src["aerofoil"])
    free = pv.read(src["freestream"])

    # pyvista 0.49: invert=False keeps the inside of the box (invert=True keeps the outside);
    # crinkle keeps cells whole
    cropped = internal.clip_box(bounds=BOUNDS, invert=False, crinkle=True)
    dist = cropped.compute_implicit_distance(wall.triangulate(), inplace=False)
    cropped.point_data["implicit_distance"] = np.asarray(dist.point_data["implicit_distance"])
    sl = cropped.slice(normal="z", origin=(0.0, 0.0, Z_SLICE), generate_triangles=False)
    out_internal = _keep(sl.cast_to_unstructured_grid(), "internal")

    surf = wall.extract_surface() if not isinstance(wall, pv.PolyData) else wall
    surf = surf.compute_normals(
        cell_normals=False, point_normals=True, split_vertices=False, flip_normals=False
    )
    out_aero = _keep(surf.slice(normal="z", origin=(0.0, 0.0, Z_SLICE), generate_triangles=False), "aerofoil")
    out_free = _keep(
        free.slice(normal="z", origin=(0.0, 0.0, Z_SLICE), generate_triangles=False), "freestream"
    )

    paths = case_paths(Path(out_dir), name)
    paths["internal"].parent.mkdir(parents=True, exist_ok=True)
    out_internal.save(paths["internal"])
    out_aero.save(paths["aerofoil"])
    out_free.save(paths["freestream"])
    return paths

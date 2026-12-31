"""AirfRANS case names, air constants and file layout (no dataset access at import)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

T_REF = 298.15  # K, airfrans 0.1.5.1 Simulation.reset
MOL = 28.965338e-3  # kg/mol
P_REF = 1.01325e5  # Pa
RHO = P_REF * MOL / (8.3144621 * T_REF)  # kg/m^3
NU = -3.400747e-6 + 3.452139e-8 * T_REF + 1.00881778e-10 * T_REF**2 - 1.363528e-14 * T_REF**3  # m^2/s

DEFAULT_ROOT = (
    Path(os.environ["CAETRUST_HDD"]) / "data/airfrans"
    if os.environ.get("CAETRUST_HDD")
    else Path.home() / "data/datasets/cae-trust/airfrans"
)
FAMILIES = ("naca4", "naca5", "naca5_reflex")
_TURBULENCE = ("SST", "SA")


def dataset_dir(root: Path) -> Path:
    """Return root/'Dataset' when it holds a manifest.json, else root."""
    root = Path(root)
    if (root / "Dataset" / "manifest.json").exists():
        return root / "Dataset"
    return root


@dataclass(frozen=True)
class CaseParams:
    name: str
    turbulence: str
    u_inf: float
    aoa_deg: float
    digits: tuple[float, ...]

    @property
    def family(self) -> str:
        if len(self.digits) == 3:
            return "naca4"
        return "naca5_reflex" if self.digits[2] == 1.0 else "naca5"

    @property
    def reynolds(self) -> float:
        return self.u_inf / NU  # chord 1 m

    @property
    def n_iter(self) -> int:
        return 20000 if abs(self.aoa_deg) <= 10 else 40000

    @classmethod
    def from_name(cls, name: str) -> CaseParams:
        tokens = name.split("_")
        if len(tokens) < 3 or tokens[0] != "airFoil2D":
            raise ValueError(f"not an AirfRANS case name: {name!r}")
        if tokens[1] not in _TURBULENCE:
            raise ValueError(f"unknown turbulence token {tokens[1]!r} in {name!r}")
        try:
            nums = [float(t) for t in tokens[2:]]
        except ValueError as exc:
            raise ValueError(f"non-numeric token in {name!r}") from exc
        if len(nums) not in (5, 6):
            raise ValueError(f"expected 3 or 4 NACA digits in {name!r}")
        u_inf, aoa, digits = nums[0], nums[1], tuple(nums[2:])
        if len(digits) == 4 and digits[2] not in (0.0, 1.0):
            raise ValueError(f"NACA5 Q must be 0 or 1 in {name!r}")
        return cls(name, tokens[1], u_inf, aoa, digits)


def make_name(turbulence: str, u_inf: float, aoa_deg: float, digits) -> str:
    return (
        "airFoil2D_"
        + turbulence
        + "_"
        + str(float(u_inf))
        + "_"
        + str(float(aoa_deg))
        + "".join("_" + str(float(d)) for d in digits)
    )


def case_paths(data_dir: Path, name: str) -> dict[str, Path]:
    base = Path(data_dir) / name
    return {
        "internal": base / f"{name}_internal.vtu",
        "aerofoil": base / f"{name}_aerofoil.vtp",
        "freestream": base / f"{name}_freestream.vtp",
    }


def load_case(data_dir: Path, name: str):
    """Read (internal, aerofoil) meshes with pyvista."""
    import pyvista

    p = case_paths(data_dir, name)
    return pyvista.read(p["internal"]), pyvista.read(p["aerofoil"])

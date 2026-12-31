"""Stress measures."""

from __future__ import annotations

import numpy as np


def von_mises(s: np.ndarray) -> np.ndarray:
    """Von Mises stress; components xx, yy, zz, xy, xz, yz (tensor shear)."""
    s = np.asarray(s, dtype=np.float64)
    xx, yy, zz, xy, xz, yz = (s[..., i] for i in range(6))
    q = 0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
    q = q + 3.0 * (xy**2 + xz**2 + yz**2)
    return np.sqrt(q)

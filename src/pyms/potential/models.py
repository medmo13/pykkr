"""Simple analytic atomic and radial potentials in Rydberg atomic units."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

PotentialFn = Callable[[float | np.ndarray], float | np.ndarray]


def zero_potential(r: float | np.ndarray) -> float | np.ndarray:
    """Return r * V(r) = 0 everywhere (free-space reference)."""
    if np.ndim(r) == 0:
        return 0.0
    return np.zeros_like(r, dtype=float)


def square_well_potential(v0_ry: float, r_mt: float) -> PotentialFn:
    """Return r * V(r) for an attractive spherical square well of depth v0_ry > 0."""
    v0 = float(v0_ry)
    rm = float(r_mt)

    def rv(r: float | np.ndarray) -> float | np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        val = np.where(r_arr <= rm, -v0 * r_arr, 0.0)
        return float(val) if np.ndim(r) == 0 else val

    return rv


def screened_coulomb_potential(z_eff: float, alpha: float, r_mt: float) -> PotentialFn:
    """Return r * V(r) = -2 * z_eff * exp(-alpha * r) inside r_mt (Yukawa atom)."""
    ze = float(z_eff)
    al = float(alpha)
    rm = float(r_mt)

    def rv(r: float | np.ndarray) -> float | np.ndarray:
        r_arr = np.asarray(r, dtype=float)
        val = np.where(r_arr <= rm, -2.0 * ze * np.exp(-al * r_arr), 0.0)
        return float(val) if np.ndim(r) == 0 else val

    return rv


def hydrogenic_1s_radial(r: float | np.ndarray, z_eff: float) -> float | np.ndarray:
    """Return the normalized hydrogenic 1s radial wavefunction R_1s(r)."""
    ze = float(z_eff)
    r_arr = np.asarray(r, dtype=float)
    val = 2.0 * (ze ** 1.5) * np.exp(-ze * r_arr)
    return float(val) if np.ndim(r) == 0 else val

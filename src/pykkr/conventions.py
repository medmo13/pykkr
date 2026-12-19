"""Frozen physical units, angular indexing, and conservation checks for pykkr.

All internal calculations use Rydberg atomic units:
  - Length in bohr (a_0)
  - Energy and potential in Rydberg (Ry), so hbar = 1, 2m = 1, and k^2 = E - V_con
  - 0-based channel index L = l * (l + 1) + m
  - Single-site t-matrix t_l = sin(delta_l) * exp(1j * delta_l)
"""

from __future__ import annotations

import numpy as np

RY_TO_EV = 13.605693122994
EV_TO_RY = 1.0 / RY_TO_EV
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG


def ev_to_ry(energy_ev: float | np.ndarray) -> float | np.ndarray:
    """Convert energy from eV to Rydberg."""
    return np.asarray(energy_ev) * EV_TO_RY if isinstance(energy_ev, np.ndarray) else float(energy_ev) * EV_TO_RY


def ry_to_ev(energy_ry: float | np.ndarray) -> float | np.ndarray:
    """Convert energy from Rydberg to eV."""
    return np.asarray(energy_ry) * RY_TO_EV if isinstance(energy_ry, np.ndarray) else float(energy_ry) * RY_TO_EV


def ev_to_k(energy_ev: float | complex | np.ndarray, v_con_ev: float | complex = 0.0) -> complex | np.ndarray:
    """Compute wavenumber k in bohr^-1 from kinetic energy in eV."""
    diff_ry = (np.asarray(energy_ev) - v_con_ev) * EV_TO_RY
    k = np.sqrt(diff_ry + 0j)
    if np.ndim(k) == 0:
        val = complex(k)
        return val.real if val.imag == 0.0 else val
    return k


def channel_index(l: int, m: int) -> int:
    """Return the 0-based angular-momentum index L = l * (l + 1) + m."""
    if not (isinstance(l, int) and isinstance(m, int) and l >= 0 and -l <= m <= l):
        raise ValueError(f"Invalid angular momentum quantum numbers (l={l!r}, m={m!r}).")
    return l * (l + 1) + m


def channel_count(lmax: int) -> int:
    """Return the total number of channels (lmax + 1)^2."""
    if not (isinstance(lmax, int) and lmax >= 0):
        raise ValueError(f"lmax must be a non-negative integer, got {lmax!r}.")
    return (lmax + 1) ** 2


def assert_t_unitarity(tl: np.ndarray, tol: float = 1e-10) -> float:
    """Verify the optical-theorem unitarity law |1 + 2i * t_l| = 1 for real potentials.

    Returns the maximum deviation across all partial waves.
    """
    t_arr = np.asarray(tl, dtype=np.complex128)
    err = float(np.max(np.abs(np.abs(1.0 + 2j * t_arr) - 1.0)))
    if err > tol:
        raise AssertionError(f"t-matrix unitarity violated: max | |1 + 2i t_l| - 1 | = {err:.3e} > {tol:.3e}")
    return err

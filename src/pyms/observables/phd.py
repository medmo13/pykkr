"""Energy-scanned photoelectron diffraction (PhD): chi(E), energy scans, and height-fit sweeps."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .metrics import r_factor_chi, r_factor_pendry, r_factor_ra


def compute_chi(
    energies_ev: np.ndarray,
    intensity: np.ndarray,
    *,
    smooth_sigma: float = 15.0,
    method: str = "gaussian",
    poly_deg: int = 3,
) -> np.ndarray:
    """Compute the PhD modulation curve chi(E) = (I(E) - I_0(E)) / I_0(E).

    Parameters
    ----------
    energies_ev : ndarray [nE]
        Kinetic energies in eV (uniform or non-uniform grid).
    intensity : ndarray [nE]
        Energy-scan photoelectron intensity.
    smooth_sigma : float
        Gaussian smoothing width in eV (used when method='gaussian').
    method : str
        Background model: 'gaussian' or 'poly'.
    poly_deg : int
        Polynomial degree for the smooth background (used when method='poly').
    """
    E = np.asarray(energies_ev, dtype=float).ravel()
    I = np.asarray(intensity, dtype=float).ravel()
    if E.shape != I.shape:
        raise ValueError(f"Shape mismatch: energies_ev {E.shape} vs intensity {I.shape}.")
    if E.size == 0:
        return np.array([], dtype=float)

    if method == "gaussian":
        sigma = float(smooth_sigma)
        if sigma <= 0.0:
            raise ValueError(f"smooth_sigma must be positive, got {sigma}.")
        diff = E[:, None] - E[None, :]
        weights = np.exp(-0.5 * (diff / sigma) ** 2)
        w_sum = np.sum(weights, axis=1)
        I0 = (weights @ I) / np.where(w_sum > 0.0, w_sum, 1.0)
    elif method == "poly":
        span = float(np.max(E) - np.min(E))
        if span == 0.0 or E.size <= poly_deg:
            I0 = np.full_like(I, float(np.mean(I)))
        else:
            xs = (E - np.mean(E)) / span
            deg = min(int(poly_deg), E.size - 1)
            coeffs = np.polyfit(xs, I, deg)
            I0 = np.polyval(coeffs, xs)
    else:
        raise ValueError(f"Unknown background method {method!r}. Expected 'gaussian' or 'poly'.")

    floor = max(1e-30, 1e-12 * float(np.max(np.abs(I0))))
    safe_I0 = np.where(np.abs(I0) > floor, I0, np.where(I0 >= 0.0, floor, -floor))
    return (I - I0) / safe_I0


def energy_scan(
    cluster: Any,
    energies_ev: np.ndarray,
    angles_deg: tuple[float, float] = (0.0, 0.0),
    *,
    core: str = "1s",
    polarization: str = "linear",
    method: str = "gmres",
    backend: str = "auto",
    smooth_sigma: float = 15.0,
    chi_method: str = "gaussian",
    poly_deg: int = 3,
    **prepare_kwargs: Any,
) -> dict[str, np.ndarray]:
    """Run an energy-scanned PhD calculation over energies_ev.

    Returns dict with keys:
      'energies_ev', 'k_bohr_inv', 'intensity', 'direct', 'chi'.
    """
    from ..api import dipole_sources, observe, prepare, solve

    E_arr = np.asarray(energies_ev, dtype=float).ravel()
    th_deg, ph_deg = float(angles_deg[0]), float(angles_deg[1])

    k_arr = np.empty(E_arr.size, dtype=float)
    i_tot = np.empty(E_arr.size, dtype=float)
    i_dir = np.empty(E_arr.size, dtype=float)

    for idx, energy in enumerate(E_arr):
        system = prepare(cluster, float(energy), backend=backend, **prepare_kwargs)
        sources = dipole_sources(system, core=core, polarization=polarization)
        waves = solve(system, sources, method=method)
        obs = observe(waves, (np.array([th_deg]), np.array([ph_deg])))
        k_arr[idx] = float(np.real(system.k))
        i_tot[idx] = float(obs.intensity[0])
        i_dir[idx] = float(obs.direct[0])

    chi = compute_chi(E_arr, i_tot, smooth_sigma=smooth_sigma, method=chi_method, poly_deg=poly_deg)
    return {
        "energies_ev": E_arr,
        "k_bohr_inv": k_arr,
        "intensity": i_tot,
        "direct": i_dir,
        "chi": chi,
    }


def _eval_metric(r_metric: str, energies_ev: np.ndarray, sim_chi: np.ndarray, exp_chi: np.ndarray) -> float:
    if r_metric == "pendry":
        # Shift chi by +1 to form positive pseudo-intensity for Pendry's logarithmic derivative.
        return r_factor_pendry(energies_ev, 1.0 + sim_chi, 1.0 + exp_chi)
    if r_metric == "chi":
        return r_factor_chi(sim_chi, exp_chi)
    if r_metric == "ra":
        return r_factor_ra(1.0 + sim_chi, 1.0 + exp_chi)
    raise ValueError(f"Unknown r_metric {r_metric!r}. Expected 'pendry', 'chi', or 'ra'.")


def height_fit_sweep(
    builder_fn: Callable[[float], Any],
    heights_ang: np.ndarray,
    energies_ev: np.ndarray,
    exp_chi: np.ndarray,
    *,
    angles_deg: tuple[float, float] = (0.0, 0.0),
    r_metric: str = "pendry",
    **scan_kwargs: Any,
) -> dict[str, Any]:
    """Sweep adsorbate height d_perp to minimize the R-factor against exp_chi.

    Returns dict with keys:
      'heights_ang', 'r_factors', 'best_height_ang', 'best_r', 'best_chi'.
    """
    heights = np.asarray(heights_ang, dtype=float).ravel()
    E_arr = np.asarray(energies_ev, dtype=float).ravel()
    exp_arr = np.asarray(exp_chi, dtype=float).ravel()
    if heights.size == 0:
        raise ValueError("heights_ang must be non-empty.")

    r_factors = np.empty(heights.size, dtype=float)
    chis: list[np.ndarray] = []

    for idx, h in enumerate(heights):
        cluster = builder_fn(float(h))
        scan = energy_scan(cluster, E_arr, angles_deg=angles_deg, **scan_kwargs)
        sim_chi = scan["chi"]
        chis.append(sim_chi)
        r_factors[idx] = _eval_metric(r_metric, E_arr, sim_chi, exp_arr)

    best_idx = int(np.argmin(r_factors))
    return {
        "heights_ang": heights,
        "r_factors": r_factors,
        "best_height_ang": float(heights[best_idx]),
        "best_r": float(r_factors[best_idx]),
        "best_chi": chis[best_idx],
    }

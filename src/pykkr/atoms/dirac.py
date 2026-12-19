"""Relativistic radial Dirac scattering solver in Rydberg atomic units.

Physics formulation
-------------------
For a spherical muffin-tin potential ``V(r)`` (Rydberg) and positive kinetic
energy ``E`` (Rydberg, with ``k^2 = E (1 + E / c^2)``), the Dirac equation
separates into coupled first-order ODEs for the large radial component
``g(r) = r G(r)`` and small radial component ``f(r) = r F(r)``, labelled by
the spin-orbit quantum number ``kappa``:

- ``kappa = -(l + 1)`` gives ``j = l + 1/2`` (``l_bar = l + 1``)
- ``kappa = +l``       gives ``j = l - 1/2`` (``l_bar = l - 1``, ``l >= 1``)

In Rydberg atomic units (``hbar = 1, 2m = 1, e^2 = 2``), the speed of light is
``C_RY_DEFAULT = 2 / alpha ≈ 274.071998`` (twice the Hartree value 137.036):

    dg/dr + (kappa / r) g = c [1 + (E - V(r)) / c^2] f
    df/dr - (kappa / r) f = -[(E - V(r)) / c] g

As ``c_au -> infinity``, ``k -> sqrt(E)`` and both ``j = l ± 1/2`` phase shifts
converge identically to the non-relativistic Schrodinger phase shift ``delta_l``.

At ``r = r_mt``, ``(g, f)`` is matched without dividing by ``g`` (safe near
radial nodes):

    tan delta_kappa = [g S_kappa eta j_{l_bar}(kR) - f j_l(kR)]
                    / [g S_kappa eta y_{l_bar}(kR) - f y_l(kR)]

where ``S_kappa = sign(kappa)`` and ``eta = k / [c (1 + E / c^2)]``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import spherical_jn, spherical_yn

ALPHA_FS: float = 1.0 / 137.035999084
C_HARTREE: float = 1.0 / ALPHA_FS
C_RY_DEFAULT: float = 2.0 * C_HARTREE  # ~274.071998 in Rydberg a.u.
C_RYDBERG: float = C_RY_DEFAULT        # convenient alias


@dataclass(frozen=True)
class DiracResult:
    """Single-channel relativistic Dirac scattering solution."""

    l: int
    kappa: int        # -(l + 1) or +l
    j: float          # l + 0.5 or l - 0.5
    delta: float      # phase shift in (-pi/2, pi/2] (rad)
    t_kappa: complex  # sin(delta) * exp(1j * delta)
    r: np.ndarray     # radial grid [n_grid] (bohr)
    g: np.ndarray     # large component g(r) = r * G(r) [n_grid]
    f: np.ndarray     # small component f(r) = r * F(r) [n_grid]


def _kappa_to_ljlbar(kappa: int) -> tuple[int, float, int]:
    if not isinstance(kappa, (int, np.integer)) or int(kappa) == 0:
        raise ValueError(f"kappa must be a non-zero integer, got {kappa!r}.")
    k = int(kappa)
    if k < 0:
        l = -k - 1
        return l, l + 0.5, l + 1
    l = k
    return l, l - 0.5, l - 1


def kappa_to_lj(kappa: int) -> tuple[int, float]:
    """Return ``(l, j)`` from nonzero integer Dirac quantum number ``kappa``."""
    l, j, _ = _kappa_to_ljlbar(kappa)
    return l, j


def lj_to_kappa(l: int, j: float) -> int:
    """Return Dirac ``kappa`` for valid ``(l, j = l ± 0.5)``."""
    if l < 0:
        raise ValueError(f"l must be non-negative, got {l}.")
    if abs(j - (l + 0.5)) < 1e-12:
        return -(l + 1)
    if l >= 1 and abs(j - (l - 0.5)) < 1e-12:
        return l
    raise ValueError(f"Invalid relativistic quantum numbers (l={l}, j={j}).")


def dirac_wavevector(energy_ry: float, c_au: float = C_RY_DEFAULT) -> tuple[float, float, float]:
    """Return ``(k_rel, M_rel, eta)`` in Rydberg a.u. for positive ``energy_ry``."""
    e = float(energy_ry)
    c = float(c_au)
    if e <= 0.0:
        raise ValueError(f"energy_ry must be positive, got {e}.")
    if c <= 0.0:
        raise ValueError(f"c_au must be positive, got {c}.")
    m_rel = 1.0 + e / (c * c)
    k_rel = math.sqrt(e * m_rel)
    eta = k_rel / (c * m_rel)
    return k_rel, m_rel, eta


def _dirac_initial_state(
    r0: float,
    kappa: int,
    l: int,
    l_bar: int,
    energy_ry: float,
    rv0: float,
    z_nuc: float,
    c_au: float,
) -> tuple[float, float]:
    """Regular initial state ``(g(r0), f(r0))`` valid for both relativistic and NR limits."""
    s_kappa = -1.0 if kappa < 0 else 1.0
    if z_nuc == 0.0:
        v0 = rv0 / r0
        e_eff = energy_ry - v0
        m_i = 1.0 + e_eff / (c_au * c_au)
        if e_eff > 0.0:
            ki = math.sqrt(e_eff * m_i)
            eta_i = ki / (c_au * m_i)
            g0 = float(r0 * spherical_jn(l, ki * r0))
            f0 = float(s_kappa * eta_i * r0 * spherical_jn(l_bar, ki * r0))
            norm = max(abs(g0), abs(f0))
            if norm > 0.0:
                return g0 / norm, f0 / norm
        return 1.0, s_kappa * e_eff * r0 / (c_au * (2 * l + 3))

    z_alpha = 2.0 * float(z_nuc) / c_au
    # Compare nuclear Coulomb coupling 2Z/(c*r0) against rest mass c.
    # For r0 >> 2Z/c^2 (NR limit c -> inf), use the Schrodinger series start;
    # for r0 << 2Z/c^2 (physical heavy-atom cusp), use the Dirac Frobenius power r^gamma.
    if z_alpha / r0 < 0.05 * c_au:
        a1 = -float(z_nuc) / (l + 1)
        g0 = 1.0 + a1 * r0
        dg0_plus_kg = ((l + 1 + kappa) + a1 * r0 * (l + 2 + kappa)) / r0
        m_loc = 1.0 + (energy_ry - rv0 / r0) / (c_au * c_au)
        f0 = dg0_plus_kg / (c_au * m_loc)
        norm = max(abs(g0), abs(f0))
        return g0 / norm, f0 / norm

    if abs(z_alpha) >= abs(kappa):
        raise ValueError(
            f"Point-nucleus Dirac singularity: |Z*alpha|={z_alpha:.3f} >= |kappa|={abs(kappa)}."
        )
    gamma = math.sqrt(kappa * kappa - z_alpha * z_alpha)
    if kappa < 0:
        a_coef, b_coef = 1.0, -z_alpha / (gamma - kappa)
    else:
        a_coef, b_coef = z_alpha / (gamma + kappa), 1.0
    norm = max(abs(a_coef), abs(b_coef))
    return a_coef / norm, b_coef / norm


def solve_dirac_radial(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    kappa: int,
    *,
    c_au: float = C_RY_DEFAULT,
    z_nuc: float = 0.0,
    n_grid: int = 2000,
    rtol: float = 1e-10,
) -> DiracResult:
    """Integrate the coupled radial Dirac equations from 0 to ``r_mt`` and match phase shift."""
    l, j, l_bar = _kappa_to_ljlbar(kappa)
    k_rel, _, eta = dirac_wavevector(energy_ry, c_au=c_au)
    s_kappa = -1.0 if kappa < 0 else 1.0

    r_mt_f = float(r_mt)
    if z_nuc > 0.0:
        r_cusp = 2.0 * float(z_nuc) / (c_au * c_au)
        r0 = min(1e-5, max(1e-10 / max(z_nuc, 1.0), 1e-3 * r_cusp))
        if r_cusp < 1e-8:
            r0 = 1e-6
    else:
        r0 = 1e-5
    if r_mt_f <= r0:
        raise ValueError(f"r_mt ({r_mt_f}) must exceed starting radius r0 ({r0}).")

    x0 = math.log(r0)
    x1 = math.log(r_mt_f)
    g0, f0 = _dirac_initial_state(
        r0, int(kappa), l, l_bar, energy_ry, float(rv_func(r0)), z_nuc, c_au
    )
    c_f = float(c_au)
    inv_c = 1.0 / c_f
    e_f = float(energy_ry)
    k_f = float(kappa)

    def rhs_log(x: float, y: list[float]) -> list[float]:
        r = math.exp(x)
        rv = float(rv_func(r))
        r_ev = r * e_f - rv
        g, f = y[0], y[1]
        return [
            -k_f * g + (c_f * r + inv_c * r_ev) * f,
            k_f * f - inv_c * r_ev * g,
        ]

    sol = solve_ivp(
        rhs_log,
        (x0, x1),
        [g0, f0],
        method="DOP853",
        rtol=rtol,
        atol=1e-13,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"Dirac radial ODE failed for kappa={kappa}: {sol.message}")

    x_eval = np.linspace(x0, x1, max(int(n_grid), 10))
    y_eval = sol.sol(x_eval)
    r_eval = np.exp(x_eval)
    g_arr = y_eval[0]
    f_arr = y_eval[1]

    g_end = float(g_arr[-1])
    f_end = float(f_arr[-1])

    xr = k_rel * r_mt_f
    jl = float(spherical_jn(l, xr))
    jlb = float(spherical_jn(l_bar, xr))
    yl = float(spherical_yn(l, xr))
    ylb = float(spherical_yn(l_bar, xr))

    num = g_end * s_kappa * eta * jlb - f_end * jl
    den = g_end * s_kappa * eta * ylb - f_end * yl
    if den == 0.0:
        delta = math.pi / 2.0 if num >= 0.0 else -math.pi / 2.0
    else:
        delta = float(math.atan(num / den))

    t_kappa = complex(np.sin(delta) * np.exp(1j * delta))
    return DiracResult(
        l=l,
        kappa=int(kappa),
        j=j,
        delta=delta,
        t_kappa=t_kappa,
        r=r_eval,
        g=g_arr,
        f=f_arr,
    )


def dirac_phase_shift(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    kappa: int,
    *,
    c_au: float = C_RY_DEFAULT,
    z_nuc: float = 0.0,
    n_grid: int = 2000,
    rtol: float = 1e-10,
) -> float:
    """Return relativistic scattering phase shift ``delta_kappa`` (rad)."""
    return solve_dirac_radial(
        rv_func, r_mt, energy_ry, kappa, c_au=c_au, z_nuc=z_nuc, n_grid=n_grid, rtol=rtol
    ).delta


def spin_averaged_tl(t_plus: np.ndarray, t_minus: np.ndarray) -> np.ndarray:
    """Compute ``((l + 1) * t_plus[l] + l * t_minus[l]) / (2 * l + 1)`` for ``l = 0..lmax``."""
    tp = np.asarray(t_plus, dtype=np.complex128)
    tm = np.asarray(t_minus, dtype=np.complex128)
    ls = np.arange(len(tp), dtype=float)
    return ((ls + 1.0) * tp + ls * tm) / (2.0 * ls + 1.0)


def dirac_phase_shifts(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    lmax: int,
    *,
    c_au: float = C_RY_DEFAULT,
    z_nuc: float = 0.0,
    n_grid: int = 2000,
    rtol: float = 1e-10,
) -> dict[str, np.ndarray]:
    """Compute relativistic phase shifts and ``t``-matrices up to ``lmax``.

    Returns dict with keys:
      ``'delta_plus'``  : float64 ``[lmax+1]`` for ``j = l + 1/2`` (``kappa = -(l+1)``)
      ``'delta_minus'`` : float64 ``[lmax+1]`` for ``j = l - 1/2`` (``kappa = +l``); index 0 equals ``delta_plus[0]``
      ``'t_plus'``      : complex128 ``[lmax+1]``
      ``'t_minus'``     : complex128 ``[lmax+1]``
      ``'t_avg'``       : complex128 ``[lmax+1]`` spin-averaged ``t_l``
      ``'delta_avg'``   : float64 ``[lmax+1]`` spin-averaged phase shift
      ``'splitting'``   : float64 ``[lmax+1]`` ``delta_plus - delta_minus``
    """
    delta_plus = np.zeros(lmax + 1, dtype=float)
    delta_minus = np.zeros(lmax + 1, dtype=float)
    t_plus = np.zeros(lmax + 1, dtype=np.complex128)
    t_minus = np.zeros(lmax + 1, dtype=np.complex128)

    for l in range(lmax + 1):
        res_p = solve_dirac_radial(
            rv_func, r_mt, energy_ry, -(l + 1), c_au=c_au, z_nuc=z_nuc, n_grid=n_grid, rtol=rtol
        )
        delta_plus[l] = res_p.delta
        t_plus[l] = res_p.t_kappa
        if l == 0:
            delta_minus[0] = res_p.delta
            t_minus[0] = res_p.t_kappa
        else:
            res_m = solve_dirac_radial(
                rv_func, r_mt, energy_ry, l, c_au=c_au, z_nuc=z_nuc, n_grid=n_grid, rtol=rtol
            )
            delta_minus[l] = res_m.delta
            t_minus[l] = res_m.t_kappa

    ls = np.arange(lmax + 1, dtype=float)
    delta_avg = ((ls + 1.0) * delta_plus + ls * delta_minus) / (2.0 * ls + 1.0)
    t_avg = spin_averaged_tl(t_plus, t_minus)
    return {
        "delta_plus": delta_plus,
        "delta_minus": delta_minus,
        "t_plus": t_plus,
        "t_minus": t_minus,
        "t_avg": t_avg,
        "delta_avg": delta_avg,
        "splitting": delta_plus - delta_minus,
    }

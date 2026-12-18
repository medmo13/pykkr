"""Thermal damping: full Debye-Waller MSD, correlated pairs, and Pendry averaged t_l."""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import eval_legendre

from ..conventions import BOHR_TO_ANG

# Physical constants (SI 2019 exact / CODATA 2018)
_HBAR_SI = 1.054571817e-34      # J * s
_KB_SI = 1.380649e-23           # J / K
_AMU_SI = 1.66053906660e-27     # kg
_BOHR_M = BOHR_TO_ANG * 1e-10   # m

# Prefactor 3 * hbar^2 / (u * k_B * a_0^2) in [K * amu * bohr^2]
_DEBYE_PREFACTOR_BOHR2 = (3.0 * _HBAR_SI ** 2) / (_AMU_SI * _KB_SI * _BOHR_M ** 2)


def _debye_integrand(x: float) -> float:
    """Stable evaluation of x / (exp(x) - 1) for x >= 0."""
    if x == 0.0:
        return 1.0
    if x < 1e-4:
        return 1.0 - 0.5 * x + (x * x) / 12.0
    if x > 700.0:
        return 0.0
    return x / math.expm1(x)


def _debye_msd_scalar(temp_k: float, theta_debye_k: float, mass_amu: float) -> float:
    """1D isotropic Debye mean-square displacement <u_x^2> in bohr^2."""
    pref = _DEBYE_PREFACTOR_BOHR2 / (mass_amu * theta_debye_k)
    if temp_k == 0.0:
        return pref * 0.25
    ratio = temp_k / theta_debye_k
    upper = theta_debye_k / temp_k
    integral, _ = quad(_debye_integrand, 0.0, upper, epsabs=1e-13, epsrel=1e-13)
    return pref * (0.25 + (ratio ** 2) * integral)


def debye_waller_msd(
    temp_k: float | np.ndarray,
    theta_debye_k: float,
    mass_amu: float,
) -> float | np.ndarray:
    """1D isotropic mean-square displacement <u_x^2> in bohr^2 using the full Debye integral.

    Includes the quantum zero-point motion term (1/4) at T = 0 K:
        <u_x^2>(T) = [3 hbar^2 / (M k_B Theta_D)] * [1/4 + (T/Theta_D)^2 * int_0^{Theta_D/T} x/(e^x - 1) dx]

    For a 3D isotropic crystal, the total mean-square displacement is <|u|^2> = 3 <u_x^2>,
    while the Debye-Waller amplitude factor along momentum transfer Delta_k is
    exp(-0.5 * |Delta_k|^2 * <u_x^2>).
    """
    theta_d = float(theta_debye_k)
    mass = float(mass_amu)
    if theta_d <= 0.0:
        raise ValueError(f"theta_debye_k must be positive, got {theta_d}.")
    if mass <= 0.0:
        raise ValueError(f"mass_amu must be positive, got {mass}.")

    if np.ndim(temp_k) == 0:
        t_val = float(temp_k)
        if t_val < 0.0:
            raise ValueError(f"Temperature must be non-negative, got {t_val}.")
        return float(_debye_msd_scalar(t_val, theta_d, mass))

    t_arr = np.asarray(temp_k, dtype=float)
    if np.any(t_arr < 0.0):
        raise ValueError("All temperatures in temp_k must be non-negative.")
    flat = np.array([_debye_msd_scalar(float(tv), theta_d, mass) for tv in t_arr.ravel()], dtype=float)
    return flat.reshape(t_arr.shape)


def correlated_msd_pair(
    r_ij_bohr: float,
    temp_k: float,
    theta_debye_k: float,
    mass_amu: float,
    correlation_length_bohr: float | None = None,
) -> float:
    """Correlated pair mean-square relative displacement sigma_ij^2(T) in bohr^2.

    Smoothly interpolates from 0 (perfectly correlated motion at r_ij = 0)
    to the uncorrelated limit 2 * <u_x^2>(T) as r_ij -> infinity:
        sigma_ij^2(T) = 2 * <u_x^2>(T) * (1 - exp(-r_ij / r_c))
    """
    r_ij = float(r_ij_bohr)
    if r_ij < 0.0:
        raise ValueError(f"r_ij_bohr must be non-negative, got {r_ij}.")
    r_c = 4.5 if correlation_length_bohr is None else float(correlation_length_bohr)
    if r_c <= 0.0:
        raise ValueError(f"correlation_length_bohr must be positive, got {r_c}.")
    msd = float(debye_waller_msd(temp_k, theta_debye_k, mass_amu))
    if r_ij == 0.0:
        return 0.0
    return float(2.0 * msd * (1.0 - math.exp(-r_ij / r_c)))


def damp_t_matrix(
    tl: np.ndarray,
    k: float | complex,
    msd_bohr2: float,
    nq: int = 96,
) -> np.ndarray:
    """Pendry thermally averaged t-matrix t_l(T) via Gauss-Legendre projection.

    Projects f(mu) * exp(-msd_bohr2 * Re(k)^2 * (1 - mu)) onto Legendre polynomials P_l(mu),
    where mu = cos(theta) and f(mu) = sum_l (2l + 1) t_l P_l(mu).

    Preserves the shape of tl ([..., lmax + 1]).
    """
    t_arr = np.asarray(tl, dtype=np.complex128)
    if t_arr.ndim < 1:
        raise ValueError(f"tl must have at least 1 dimension [..., lmax+1], got shape {t_arr.shape}.")
    msd = float(msd_bohr2)
    if msd < 0.0:
        raise ValueError(f"msd_bohr2 must be non-negative, got {msd}.")
    if msd == 0.0:
        return t_arr.copy()

    lmax = t_arr.shape[-1] - 1
    k_real = float(np.real(k))
    mu, w = leggauss(nq)
    legendre_p = np.stack([eval_legendre(l, mu) for l in range(lmax + 1)], axis=0)  # [lmax+1, nq]
    lfac = 2.0 * np.arange(lmax + 1, dtype=float) + 1.0
    f_mu = np.einsum("...l,lq->...q", t_arr * lfac, legendre_p)
    damp = np.exp(-msd * (k_real ** 2) * (1.0 - mu))
    return 0.5 * np.einsum("...q,q,lq->...l", f_mu * damp, w, legendre_p)


def debye_waller_factor(delta_k_vec: np.ndarray, msd_bohr2: float) -> np.ndarray:
    """Debye-Waller amplitude attenuation exp(-0.5 * |delta_k|^2 * msd_bohr2).

    Accepts either momentum-transfer vectors of shape [..., 3] (in bohr^-1)
    or scalar/array magnitudes |delta_k| (in bohr^-1).
    """
    msd = float(msd_bohr2)
    if msd < 0.0:
        raise ValueError(f"msd_bohr2 must be non-negative, got {msd}.")
    dk = np.asarray(delta_k_vec)
    if dk.ndim >= 1 and dk.shape[-1] == 3:
        dk2 = np.sum(np.abs(dk) ** 2, axis=-1)
    else:
        dk2 = np.abs(dk) ** 2
    return np.asarray(np.exp(-0.5 * dk2 * msd), dtype=float)

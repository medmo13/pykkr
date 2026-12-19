"""Special functions and exact Gaunt coefficients for multiple-scattering theory.

All conventions follow :mod:`pykkr.conventions` and ``docs/ARCHITECTURE_CONTRACT.md``:

* 0-based angular-momentum index ``L = l * (l + 1) + m`` for ``0 <= L < (lmax + 1)**2``.
* Complex spherical harmonics ``Y_{l, m}`` with the Condon-Shortley phase:
  ``Y_{0, 0} = 1 / sqrt(4 * pi)`` and ``Y_{l, -m} = (-1)^m conj(Y_{l, m})``.
* Outgoing spherical Hankel functions ``h_l^(1)(z) = j_l(z) + i * y_l(z)`` for complex ``z``,
  with ``h_0^(1)(z) = -i * exp(i * z) / z``.
* Real Gaunt integrals ``G(L1, L2, L3) = integral Y_{L1} Y_{L2} Y_{L3} dOmega``,
  computed from exact rational Wigner 3j symbols (cached).
* Free-electron propagator block (from atom ``j`` to atom ``i``, bond ``R = R_i - R_j``):

  .. math::

      G_{iL, jL'}(\\mathbf{R}) = 4\\pi i \\sum_{L''} i^{\\ell''} h_{\\ell''}^{(1)}(kr)
      Y_{L''}(\\hat{\\mathbf{R}}) \\int Y_{L'} Y_L^* Y_{L''}^* \\, d\\Omega

  with selection rule ``m'' = m' - m`` and ``G_{00, 00}(R) = exp(ikr) / (kr)``.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import factorial, pi, sqrt

import numpy as np


def lm_index(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Return integer arrays ``(l, m)`` of shape ``[(lmax + 1)**2]`` for ``L = l*(l+1) + m``."""
    if not (isinstance(lmax, (int, np.integer)) and int(lmax) >= 0):
        raise ValueError(f"lmax must be a non-negative integer, got {lmax!r}.")
    lmax = int(lmax)
    ls = np.concatenate([[l] * (2 * l + 1) for l in range(lmax + 1)])
    ms = np.concatenate([np.arange(-l, l + 1) for l in range(lmax + 1)])
    return ls.astype(int), ms.astype(int)


def ylm(lmax: int, vecs: np.ndarray) -> np.ndarray:
    """Evaluate complex Condon-Shortley spherical harmonics ``Y_L(vecs^)``.

    Parameters
    ----------
    lmax:
        Maximum angular momentum quantum number (``>= 0``).
    vecs:
        Real Cartesian direction vectors of shape ``[..., 3]`` (need not be unit length).

    Returns
    -------
    np.ndarray
        Complex128 array of shape ``[..., (lmax + 1)**2]`` indexed by ``L = l*(l+1) + m``.
        For the zero vector, returns ``Y_00 = 1/sqrt(4*pi)`` and zero for ``l > 0``.
    """
    if not (isinstance(lmax, (int, np.integer)) and int(lmax) >= 0):
        raise ValueError(f"lmax must be a non-negative integer, got {lmax!r}.")
    lmax = int(lmax)
    v = np.asarray(vecs, dtype=np.float64)
    if v.ndim == 0 or v.shape[-1] != 3:
        raise ValueError(f"vecs must have shape [..., 3], got {v.shape}.")

    r = np.linalg.norm(v, axis=-1)
    safe_r = np.where(r > 0.0, r, 1.0)
    x = v[..., 2] / safe_r                            # cos(theta)
    s = (v[..., 0] + 1j * v[..., 1]) / safe_r         # sin(theta) * exp(i * phi)

    nL = (lmax + 1) ** 2
    out = np.zeros(v.shape[:-1] + (nL,), dtype=np.complex128)

    # Sectoral recursion for P_m^m with Condon-Shortley phase (-1)^m folded in.
    pmm = np.full(x.shape, 1.0 / sqrt(4.0 * pi), dtype=np.complex128)
    for m in range(lmax + 1):
        if m > 0:
            pmm = -sqrt((2 * m + 1) / (2 * m)) * s * pmm
        p_lm2: np.ndarray | None = None
        p_lm1 = pmm
        out[..., m * m + m + m] = p_lm1
        for l in range(m + 1, lmax + 1):
            a = sqrt((4 * l * l - 1) / (l * l - m * m))
            if l == m + 1:
                p = sqrt(2 * m + 3) * x * p_lm1
            else:
                a1 = sqrt((4 * (l - 1) ** 2 - 1) / ((l - 1) ** 2 - m * m))
                p = a * (x * p_lm1 - p_lm2 / a1)
            out[..., l * l + l + m] = p
            p_lm2, p_lm1 = p_lm1, p

    # Negative m from Condon-Shortley conjugation symmetry.
    for l in range(1, lmax + 1):
        for m in range(1, l + 1):
            out[..., l * l + l - m] = ((-1) ** m) * np.conj(out[..., l * l + l + m])

    # Keep Y_00 exact and zero out higher l if a vector has zero norm.
    if np.any(r == 0.0):
        zero_mask = r == 0.0
        out[zero_mask, :] = 0.0
        out[zero_mask, 0] = 1.0 / sqrt(4.0 * pi)
    return out


def hankel1(lmax: int, z: complex | np.ndarray) -> np.ndarray:
    """Compute outgoing spherical Hankel functions ``h_l^(1)(z)`` for ``l = 0..lmax``.

    Uses exact upward recurrence, which is numerically stable for outgoing Hankel
    functions across both real and complex arguments ``z`` (with ``Im(z) >= 0``).

    Returns
    -------
    np.ndarray
        Complex128 array of shape ``np.asarray(z).shape + (lmax + 1,)``.
    """
    if not (isinstance(lmax, (int, np.integer)) and int(lmax) >= 0):
        raise ValueError(f"lmax must be a non-negative integer, got {lmax!r}.")
    lmax = int(lmax)
    zc = np.asarray(z, dtype=np.complex128)
    out = np.zeros(zc.shape + (lmax + 1,), dtype=np.complex128)
    e = np.exp(1j * zc)
    out[..., 0] = -1j * e / zc
    if lmax >= 1:
        out[..., 1] = -(zc + 1j) * e / (zc * zc)
    for l in range(1, lmax):
        out[..., l + 1] = ((2 * l + 1) / zc) * out[..., l] - out[..., l - 1]
    return out


@lru_cache(maxsize=None)
def _w3j_exact(
    j1: int, j2: int, j3: int, m1: int, m2: int, m3: int
) -> tuple[Fraction, Fraction]:
    """Exact rational Wigner 3j representation ``(S, Q)`` with value ``S * sqrt(Q)``."""
    if m1 + m2 + m3 != 0 or j3 < abs(j1 - j2) or j3 > j1 + j2:
        return Fraction(0), Fraction(0)
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return Fraction(0), Fraction(0)

    f = factorial
    q = Fraction(
        f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3),
        f(j1 + j2 + j3 + 1),
    )
    q *= (
        f(j1 + m1) * f(j1 - m1)
        * f(j2 + m2) * f(j2 - m2)
        * f(j3 + m3) * f(j3 - m3)
    )

    s = Fraction(0)
    kmin = max(0, j2 - j3 - m1, j1 - j3 + m2)
    kmax = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    for k in range(kmin, kmax + 1):
        denom = (
            f(k)
            * f(j1 + j2 - j3 - k)
            * f(j1 - m1 - k)
            * f(j2 + m2 - k)
            * f(j3 - j2 + m1 + k)
            * f(j3 - j1 - m2 + k)
        )
        s += Fraction((-1) ** k, denom)
    s *= (-1) ** (j1 - j2 - m3)
    return s, q


def w3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """Return the exact Wigner 3j symbol ``(j1 j2 j3 / m1 m2 m3)`` as a float."""
    s, q = _w3j_exact(int(j1), int(j2), int(j3), int(m1), int(m2), int(m3))
    return float(s) * sqrt(float(q)) if s != 0 else 0.0


@lru_cache(maxsize=None)
def gaunt(l1: int, m1: int, l2: int, m2: int, l3: int, m3: int) -> float:
    """Return the real Gaunt integral ``int Y_{l1, m1} Y_{l2, m2} Y_{l3, m3} dOmega``."""
    l1, m1, l2, m2, l3, m3 = int(l1), int(m1), int(l2), int(m2), int(l3), int(m3)
    if (l1 + l2 + l3) % 2 != 0 or m1 + m2 + m3 != 0:
        return 0.0
    s0, q0 = _w3j_exact(l1, l2, l3, 0, 0, 0)
    s1, q1 = _w3j_exact(l1, l2, l3, m1, m2, m3)
    if s0 == 0 or s1 == 0:
        return 0.0
    pref = Fraction((2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1))
    return float(s0 * s1) * sqrt(float(pref * q0 * q1)) / sqrt(4.0 * pi)


@lru_cache(maxsize=None)
def propagator_gaunt_table(
    lmax: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the cached sparse Gaunt coupling table for the free propagator ``G(R)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(rows, cols, lpp_idx, coef)`` where each entry represents

        .. math::

            \\text{coef} = 4\\pi i \\, i^{\\ell''} \\int Y_{L'} Y_L^* Y_{L''}^* \\, d\\Omega

        with ``m'' = m' - m`` and ``L'' = l''*(l''+1) + m''``.
    """
    if not (isinstance(lmax, (int, np.integer)) and int(lmax) >= 0):
        raise ValueError(f"lmax must be a non-negative integer, got {lmax!r}.")
    lmax = int(lmax)
    ls, ms = lm_index(lmax)
    rows: list[int] = []
    cols: list[int] = []
    lpp_idx: list[int] = []
    coef: list[complex] = []
    for L in range(len(ls)):
        l, m = int(ls[L]), int(ms[L])
        for Lp in range(len(ls)):
            lp, mp = int(ls[Lp]), int(ms[Lp])
            mpp = mp - m
            for lpp in range(abs(l - lp), l + lp + 1, 2):
                if abs(mpp) > lpp:
                    continue
                # int Y_{L'} Y_L^* Y_{L''}^* = (-1)^{m + m''} int Y_{L'} Y_{l,-m} Y_{l'',-m''}
                g = ((-1) ** (m + mpp)) * gaunt(lp, mp, l, -m, lpp, -mpp)
                if g == 0.0:
                    continue
                rows.append(L)
                cols.append(Lp)
                lpp_idx.append(lpp * lpp + lpp + mpp)
                coef.append(4.0 * pi * 1j * (1j ** lpp) * g)
    return (
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.asarray(lpp_idx, dtype=np.int64),
        np.asarray(coef, dtype=np.complex128),
    )

"""Energy-dependent optical potential (Hedin-Lundqvist self-energy) and IMFP.

All energies are in Rydberg atomic units (hbar = 1, 2m = 1, e^2 = 2), lengths
in bohr.

Sign conventions
----------------
- ``Re Sigma_HL < 0`` (attractive inner potential shifting the continuum down).
- ``Im Sigma_HL <= 0`` (damping for outgoing photoelectron waves ``exp(i k r)``
  with ``k^2 = E - V_opt`` giving ``Im(k) > 0`` and intensity decay length
  ``lambda = 1 / (2 Im k) = Re(k) / |Im Sigma|``).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from ..conventions import BOHR_TO_ANG, EV_TO_RY

A_HL = (4.0 / (9.0 * np.pi)) ** (1.0 / 3.0)
_OT = 1.0 / 3.0
_ETA2 = 1e-6


def _wq(q: float | np.ndarray, wp2: float) -> float | np.ndarray:
    return np.sqrt(wp2 + _OT * q * q + (0.5 * q * q) ** 2)


def _f1(y: float, xk: float, wp2: float, e: float) -> float:
    yi = 1.0 / y
    yi2 = yi * yi
    wq = math.sqrt(wp2 + _OT * yi2 + (0.5 * yi2) ** 2)
    t1 = 0.5 * (xk + yi) ** 2 - e + wq
    t2 = 0.5 * (xk - yi) ** 2 - e + wq
    return 0.5 * math.log((t1 * t1 + _ETA2) / (t2 * t2 + _ETA2)) * yi / wq


def _f2(q: float, xk: float, wp2: float, e: float) -> float:
    wq = math.sqrt(wp2 + _OT * q * q + (0.5 * q * q) ** 2)
    t1 = 0.5 - e - wq
    t2 = 0.5 * (xk - q) ** 2 - e - wq
    t3 = t2 + 2.0 * wq
    t4 = 0.5 - e + wq
    num = (t1 * t1 + _ETA2) * (t3 * t3 + _ETA2)
    den = (t2 * t2 + _ETA2) * (t4 * t4 + _ETA2)
    return 0.5 * math.log(num / den) / (wq * q)


def _f3(q: float, xk: float, wp2: float, e: float) -> float:
    wq = math.sqrt(wp2 + _OT * q * q + (0.5 * q * q) ** 2)
    t1 = 0.5 * (xk + q) ** 2 - e + wq
    t2 = 0.5 * (xk - q) ** 2 - e + wq
    return 0.5 * math.log((t1 * t1 + _ETA2) / (t2 * t2 + _ETA2)) / (wq * q)


def _breakpoints(tfuns: list, a: float, b: float, n: int = 4000) -> list[float]:
    q = np.linspace(a, b, n + 1)[1:-1]
    pts: list[float] = []
    for t in tfuns:
        v = t(q)
        for k in np.nonzero(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]:
            pts.append(float(brentq(t, q[k], q[k + 1], xtol=1e-14)))
    return sorted(pts)


def sigma_hl(rs: float, ekin_ry: float, part: str = "hl") -> float:
    """Real part of Hedin-Lundqvist self-energy ``Re Sigma(rs, ekin)`` in Ry.

    ``part`` in ``{'hl', 'dh'}`` (``'dh'`` = Dirac-Hara exchange only).
    """
    rs_f = float(rs)
    if rs_f <= 0.0:
        raise ValueError(f"Wigner-Seitz radius rs must be positive, got {rs_f}.")
    ef = 1.0 / (A_HL * rs_f) ** 2
    xk = math.sqrt(1.0 + float(ekin_ry) / ef) if ekin_ry > 0.0 else 1.0
    wp2 = 4.0 * A_HL * rs_f / (3.0 * math.pi)
    e = 0.5 * xk * xk

    flg = math.log((xk + 1.0 + _ETA2) / (xk - 1.0 + _ETA2))
    vedx = 1.5 * wp2 * (1.0 + (1.0 - xk * xk) / xk * 0.5 * flg)
    if part == "dh":
        return float(-ef * vedx)
    if part != "hl":
        raise ValueError(f"Unknown self-energy part {part!r}. Expected 'hl' or 'dh'.")

    args = (xk, wp2, e)
    kw = dict(limit=800, epsabs=1e-13, epsrel=1e-11)
    w = lambda q: _wq(q, wp2)
    t2 = [
        lambda q: 0.5 - e - w(q),
        lambda q: 0.5 * (xk - q) ** 2 - e - w(q),
        lambda q: 0.5 * (xk - q) ** 2 - e + w(q),
        lambda q: 0.5 - e + w(q),
    ]
    t3 = [
        lambda q: 0.5 * (xk + q) ** 2 - e + w(q),
        lambda q: 0.5 * (xk - q) ** 2 - e + w(q),
    ]
    t1 = [
        lambda y: 0.5 * (xk + 1.0 / y) ** 2 - e + w(1.0 / y),
        lambda y: 0.5 * (xk - 1.0 / y) ** 2 - e + w(1.0 / y),
    ]

    a2, b2 = xk - 1.0, xk + 1.0
    i2 = quad(_f2, a2, b2, args=args, points=_breakpoints(t2, a2, b2) or None, **kw)[0]
    i3 = quad(_f3, 1e-300, b2, args=args, points=_breakpoints(t3, 1e-12, b2) or None, **kw)[0]
    b1 = 1.0 / (xk + 1.0)
    i1 = quad(_f1, 1e-300, b1, args=args, points=_breakpoints(t1, 1e-12, b1) or None, **kw)[0]
    vsex = 0.75 * wp2**2 / xk * i2
    vch = 0.75 * wp2**2 / xk * (i3 + i1)
    return float(-ef * (vedx + vsex + vch))


def im_sigma_hl(rs: float, ekin_ry: float) -> float:
    """Imaginary part ``Im Sigma_HL(rs, ekin) <= 0`` (Ry) from plasmon emission."""
    rs_f = float(rs)
    if rs_f <= 0.0:
        raise ValueError(f"Wigner-Seitz radius rs must be positive, got {rs_f}.")
    if ekin_ry <= 0.0:
        return 0.0

    kf = 1.0 / (A_HL * rs_f)
    ef = kf * kf
    xk = math.sqrt(1.0 + float(ekin_ry) / ef)
    wp2 = 4.0 * A_HL * rs_f / (3.0 * math.pi)
    omega_max = 0.5 * (xk * xk - 1.0)
    if omega_max * omega_max <= wp2:
        return 0.0

    disc_q = _OT * _OT - (wp2 - omega_max * omega_max)
    q_wmax = math.sqrt(2.0 * (-_OT + math.sqrt(disc_q)))

    def kin(q: float) -> float:
        wq = math.sqrt(wp2 + _OT * q * q + 0.25 * q * q * q * q)
        return xk * xk - (xk - q) ** 2 - 2.0 * wq

    qs = np.geomspace(1e-6, max(q_wmax, 1e-5), 2000)
    vals = np.array([kin(float(q)) for q in qs])
    pos = np.nonzero(vals > 0.0)[0]
    if len(pos) == 0:
        return 0.0

    lo_idx, hi_idx = int(pos[0]), int(pos[-1])
    q_lo = float(qs[0]) if lo_idx == 0 else float(brentq(kin, float(qs[lo_idx - 1]), float(qs[lo_idx]), xtol=1e-13))
    q_hi = q_wmax if hi_idx == len(qs) - 1 else float(brentq(kin, float(qs[hi_idx]), float(qs[hi_idx + 1]), xtol=1e-13))
    q_hi = min(q_hi, q_wmax)
    if q_hi <= q_lo:
        return 0.0

    def integrand_log(t: float) -> float:
        q = math.exp(t)
        wq = math.sqrt(wp2 + _OT * q * q + 0.25 * q * q * q * q)
        return 1.0 / wq

    val, _ = quad(integrand_log, math.log(q_lo), math.log(q_hi), epsabs=1e-12, epsrel=1e-10, limit=200)
    return float(-(kf / xk) * wp2 * val)


def hedin_lundqvist_potential(
    energy_ry: float | np.ndarray,
    rs: float | np.ndarray,
    *,
    e_fermi_ry: float = 0.0,
    include_imag: bool = True,
) -> complex | np.ndarray:
    """Complex Hedin-Lundqvist optical potential ``Sigma = Re Sigma + i Im Sigma`` (Ry).

    Sign convention: ``Re Sigma < 0`` (attractive inner potential), ``Im Sigma <= 0``
    (inelastic damping for outgoing waves ``exp(i k r)`` with ``Im(k) > 0``).
    """
    e_b, rs_b = np.broadcast_arrays(np.asarray(energy_ry, dtype=float), np.asarray(rs, dtype=float))
    scalar = (np.ndim(energy_ry) == 0) and (np.ndim(rs) == 0)
    out = np.empty(e_b.shape, dtype=np.complex128)
    for idx in np.ndindex(e_b.shape):
        ekin = float(e_b[idx]) - float(e_fermi_ry)
        rsv = float(rs_b[idx])
        re_s = sigma_hl(rsv, ekin, part="hl")
        im_s = im_sigma_hl(rsv, ekin) if include_imag else 0.0
        out[idx] = complex(re_s, im_s)
    return complex(out.item()) if scalar else out


def fermi_level(vc_int_ry: float, rs_int: float) -> float:
    """Interstitial Fermi energy ``E_F = V_c,int + k_F (k_F - 2.16 / pi)`` in Ry."""
    kf = 1.0 / (A_HL * float(rs_int))
    return float(vc_int_ry) + kf * (kf - 2.16 / np.pi)


def vxalpha(rho: float | np.ndarray, alpha: float = 0.707) -> float | np.ndarray:
    """Slater X-alpha exchange potential ``-6 alpha (3 rho / 8 pi)^(1/3)`` in Ry."""
    rho_arr = np.maximum(np.asarray(rho, dtype=float), 0.0)
    val = -6.0 * float(alpha) * (3.0 * rho_arr / (8.0 * np.pi)) ** (1.0 / 3.0)
    return float(val) if np.ndim(rho) == 0 else val


def imfp_bohr(
    energy_ev: float | np.ndarray,
    rs: float | None = None,
    model: str = "universal",
) -> float | np.ndarray:
    """Inelastic mean free path ``lambda`` in bohr.

    ``model`` in ``{'universal', 'seah_dench', 'hl'}``.
    - ``'universal'`` / ``'seah_dench'``: Seah-Dench (1979) universal curve
      ``lambda_nm = 143 / E^2 + 0.054 * sqrt(E)`` (E in eV), converted to bohr.
    - ``'hl'`` (or ``rs`` supplied with default ``model='universal'``): derived
      from ``Im Sigma_HL`` via ``lambda = Re(k) / |Im Sigma|``.
    """
    e_arr = np.asarray(energy_ev, dtype=float)
    scalar = np.ndim(energy_ev) == 0

    def _universal(e_ev: float) -> float:
        e_pos = max(float(e_ev), 1e-3)
        lam_ang = 1430.0 / (e_pos * e_pos) + 0.54 * math.sqrt(e_pos)
        return lam_ang / BOHR_TO_ANG

    key = model.lower()
    use_hl = (key == "hl") or (key == "universal" and rs is not None)
    if key not in ("universal", "seah_dench", "hl"):
        raise ValueError(f"Unknown IMFP model {model!r}. Expected 'universal', 'seah_dench', or 'hl'.")
    if key == "hl" and rs is None:
        raise ValueError("Parameter 'rs' is required when model='hl'.")

    if not use_hl:
        out = np.vectorize(_universal, otypes=[float])(e_arr)
        return float(out.item()) if scalar else out

    rs_f = float(rs)  # type: ignore[arg-type]
    out = np.empty(e_arr.shape, dtype=float)
    for idx in np.ndindex(e_arr.shape):
        e_ev = float(e_arr[idx])
        e_ry = e_ev * EV_TO_RY
        im_s = im_sigma_hl(rs_f, e_ry)
        if im_s < -1e-12:
            k_cplx = np.sqrt(complex(max(e_ry, 1e-6), -im_s))
            out[idx] = float(k_cplx.real / abs(im_s))
        else:
            out[idx] = _universal(e_ev)
    return float(out.item()) if scalar else out


class SigmaTable:
    """Cubic spline of ``Re Sigma_HL(rs)`` in ``ln(rs)`` at fixed energy (Ry)."""

    def __init__(
        self,
        energy_ry: float,
        e_fermi_ry: float,
        rs_min: float = 1e-3,
        rs_max: float = 20.0,
        n: int = 600,
        part: str = "hl",
    ) -> None:
        self.lr = np.linspace(np.log(rs_min), np.log(rs_max), n)
        vals = np.array([sigma_hl(float(np.exp(l)), energy_ry - e_fermi_ry, part) for l in self.lr])
        self.spl = CubicSpline(self.lr, vals)
        self.rs_min = rs_min
        self.rs_max = rs_max

    def __call__(self, rs: float | np.ndarray) -> np.ndarray:
        return self.spl(np.log(np.clip(rs, self.rs_min, self.rs_max)))

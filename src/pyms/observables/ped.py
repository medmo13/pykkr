"""Photoelectron diffraction (PED) observables: dipole channels, polarization, refraction, and CDAD.

For a core level (l_i, m_i), photon polarization vector eps, and detection direction k^:
    f(m_i, eps, k^) = sum_{L_F} S(m_i, L_F, eps)
                      sum_j att_j exp(-i k R_j . k^)
                      sum_L Y_L(k^) X[j L, L_F] t^0_{l_f}
    I(k^) = sum_{m_i, eps} |f(m_i, eps, k^)|^2

The matrix X solves (I - T G) X = E_emit, where E_emit holds unit columns on the
dipole-allowed emitter channels L_F = (l_f, m_f) with l_f = l_i +/- 1.
"""

from __future__ import annotations

import math

import numpy as np

from ..backends import get_backend
from ..operator.gfun import gaunt, ylm


def final_channels(li: int, lmax: int) -> list[tuple[int, int]]:
    """Return dipole-allowed (lf, mf) pairs with lf = li +/- 1 and 0 <= lf <= lmax."""
    if li < 0 or lmax < 0:
        raise ValueError(f"Expected li >= 0 and lmax >= 0, got li={li}, lmax={lmax}.")
    channels: list[tuple[int, int]] = []
    for lf in (li - 1, li + 1):
        if 0 <= lf <= lmax:
            channels.extend((lf, mf) for mf in range(-lf, lf + 1))
    return channels


def _normalize_vectors(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Direction vectors must be non-zero.")
    return vecs / norms


def dipole_polarization_vectors(
    mode: str,
    kdir: np.ndarray,
    light_dir: np.ndarray | None = None,
) -> np.ndarray:
    """Construct complex polarization vectors eps of shape [nd, neps, 3].

    Supported modes:
      - 'linear':         neps = 1 real unit vector in the scattering plane (perp to light_dir)
      - 'unpolarized':    neps = 2 orthogonal real unit vectors perpendicular to light_dir
      - 'circular_plus':  neps = 1 complex helical unit vector (e1 + i e2) / sqrt(2)
      - 'circular_minus': neps = 1 complex helical unit vector (e1 - i e2) / sqrt(2)
    """
    valid_modes = {"linear", "unpolarized", "circular_plus", "circular_minus"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown polarization mode {mode!r}. Expected one of {sorted(valid_modes)}.")

    kd = np.atleast_2d(np.asarray(kdir, dtype=float))
    if kd.shape[-1] != 3:
        raise ValueError(f"kdir must have last dimension 3, got shape {kd.shape}.")
    kd_hat = _normalize_vectors(kd)
    nd = kd_hat.shape[0]

    if light_dir is None:
        u = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (nd, 3)).copy()
    else:
        ld = np.asarray(light_dir, dtype=float)
        if ld.ndim == 1:
            if ld.shape != (3,):
                raise ValueError(f"light_dir must have shape (3,) or (nd, 3), got {ld.shape}.")
            u = np.broadcast_to(_normalize_vectors(ld), (nd, 3)).copy()
        elif ld.ndim == 2 and ld.shape == (nd, 3):
            u = _normalize_vectors(ld)
        else:
            raise ValueError(f"light_dir must have shape (3,) or ({nd}, 3), got {ld.shape}.")

    # Build a right-handed orthonormal triad (e1, e2, u) with e1 in the (u, kdir) plane when possible.
    e2 = np.cross(u, kd_hat)
    e2_norm = np.linalg.norm(e2, axis=-1, keepdims=True)
    collinear = e2_norm[:, 0] < 1e-10
    if np.any(collinear):
        u_col = u[collinear]
        ref = np.where(np.abs(u_col[:, 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        e2[collinear] = np.cross(u_col, ref)
        e2_norm = np.linalg.norm(e2, axis=-1, keepdims=True)
    e2 = e2 / e2_norm
    e1 = _normalize_vectors(np.cross(e2, u))

    if mode == "linear":
        return e1[:, None, :].astype(np.complex128)
    if mode == "unpolarized":
        return np.stack([e1, e2], axis=1).astype(np.complex128)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    if mode == "circular_plus":
        return ((e1 + 1j * e2) * inv_sqrt2)[:, None, :]
    return ((e1 - 1j * e2) * inv_sqrt2)[:, None, :]


def _spherical_dipole_components(eps: np.ndarray) -> np.ndarray:
    """Evaluate tilde_Y_{1, M}(eps) for M = -1, 0, +1 (linear in complex eps!).

    Satisfies the exact dipole expansion for BOTH real and complex polarization vectors:
        eps . r_hat = (4*pi / 3) * sum_{M=-1}^{1} Y_{1,M}(r_hat) * tilde_Y_{1,M}(eps).

    For real eps, tilde_Y_{1,M}(eps) == conj(Y_{1,M}(eps)).
    """
    ex, ey, ez = eps[:, 0], eps[:, 1], eps[:, 2]
    c1 = math.sqrt(3.0 / (8.0 * math.pi))
    c0 = math.sqrt(3.0 / (4.0 * math.pi))
    out = np.empty((len(eps), 3), dtype=np.complex128)
    out[:, 0] = c1 * (ex + 1j * ey)    # M = -1
    out[:, 1] = c0 * ez                 # M = 0
    out[:, 2] = -c1 * (ex - 1j * ey)   # M = +1
    return out


def source_weights(
    li: int,
    channels: list[tuple[int, int]],
    eps: np.ndarray,
    radial: dict[int, float],
) -> np.ndarray:
    """Compute dipole source weights S[n, 2*li + 1, nch] for real or complex polarization eps[n, 3].

    S(m_i, L_F, eps) = i^{l_f} R_{l_f} * int Y*_{l_f, m_f} Y_{1, M} Y_{l_i, m_i} dOmega
                       * tilde_Y_{1, M}(eps),   where M = m_f - m_i.
    """
    eps_arr = np.atleast_2d(np.asarray(eps, dtype=np.complex128))
    if eps_arr.shape[-1] != 3:
        raise ValueError(f"eps must have last dimension 3, got shape {eps_arr.shape}.")
    y1_tilde = _spherical_dipole_components(eps_arr)  # [n, 3] for M = -1, 0, +1
    S = np.zeros((len(eps_arr), 2 * li + 1, len(channels)), dtype=np.complex128)
    for imi, mi in enumerate(range(-li, li + 1)):
        for c, (lf, mf) in enumerate(channels):
            M = mf - mi
            if abs(M) > 1:
                continue
            r_val = radial[lf]
            # int Y*_{lf, mf} Y_{1, M} Y_{li, mi} = (-1)^mf * int Y_{lf, -mf} Y_{1, M} Y_{li, mi}
            g = ((-1) ** mf) * gaunt(lf, -mf, 1, M, li, mi)
            S[:, imi, c] = (1j ** lf) * r_val * g * y1_tilde[:, M + 1]
    return S


def refract_angles(
    theta_ext_deg: float | np.ndarray,
    energy_ev: float,
    v0_ev: float,
) -> float | np.ndarray:
    """Snell's law refraction across an inner-potential step V_0 (eV).

    For an attractive inner potential V_0 > 0, the kinetic energy inside the solid is
    E_int = E_ext + V_0 > E_ext, so the polar angle bends toward the surface normal:
        sin(theta_int) = sin(theta_ext) * sqrt(E / (E + V_0)).

    Returns theta_int_deg with the same scalar or array shape as theta_ext_deg.
    """
    e_ext = float(energy_ev)
    v0 = float(v0_ev)
    e_int = e_ext + v0
    if e_ext < 0.0:
        raise ValueError(f"energy_ev must be non-negative, got {e_ext}.")
    if e_int <= 0.0:
        raise ValueError(f"Internal kinetic energy energy_ev + v0_ev must be positive, got {e_int}.")
    scale = math.sqrt(e_ext / e_int) if e_ext > 0.0 else 0.0
    th_rad = np.radians(np.asarray(theta_ext_deg, dtype=float))
    sin_int = np.clip(np.sin(th_rad) * scale, -1.0, 1.0)
    th_int_deg = np.degrees(np.arcsin(sin_int))
    return float(th_int_deg) if np.ndim(theta_ext_deg) == 0 else th_int_deg


def angle_grid_hemisphere(
    n_theta: int,
    n_phi: int,
    theta_max_deg: float = 80.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D meshgrids (theta_deg, phi_deg) each of shape [n_theta, n_phi]."""
    if n_theta < 1 or n_phi < 1:
        raise ValueError(f"n_theta and n_phi must be >= 1, got ({n_theta}, {n_phi}).")
    theta = np.linspace(0.0, float(theta_max_deg), n_theta)
    phi = np.linspace(0.0, 360.0, n_phi, endpoint=False)
    return np.meshgrid(theta, phi, indexing="ij")


def theta_scan_geometry(
    theta_deg: np.ndarray,
    phi_deg: float = 0.0,
    th_light_deg: float = -55.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample-rotation geometry (fixed light-analyser angle), unpolarized light.

    Returns (kdir [nd, 3], eps_sets [nd, 2, 3]).
    """
    th = np.radians(np.asarray(theta_deg, dtype=float))
    ph = np.radians(np.asarray(phi_deg, dtype=float))
    th, ph = np.broadcast_arrays(th, ph)
    th_f = th.ravel()
    ph_f = ph.ravel()

    kdir = np.stack([np.sin(th_f) * np.cos(ph_f), np.sin(th_f) * np.sin(ph_f), np.cos(th_f)], axis=-1)
    tl = th_f + np.radians(float(th_light_deg))
    eps1 = np.stack([np.cos(tl) * np.cos(ph_f), np.cos(tl) * np.sin(ph_f), -np.sin(tl)], axis=-1)
    eps2 = np.stack([-np.sin(ph_f), np.cos(ph_f), np.zeros_like(ph_f)], axis=-1)
    return kdir, np.stack([eps1, eps2], axis=1)


def amplitudes_to_intensity(
    X: np.ndarray,
    pos: np.ndarray,
    iem: int,
    t0: np.ndarray,
    k: complex,
    lmax: int,
    li: int,
    kdir: np.ndarray,
    eps_sets: np.ndarray,
    radial: dict[int, float],
    depth: np.ndarray,
    gamma: float,
    channels: list[tuple[int, int]] | None = None,
    backend: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute total and direct PED intensities (I_total[nd], I_direct[nd]).

    Parameters
    ----------
    X : ndarray [N * nL, nch]
        Solution of (I - T G) X = E_emit.
    pos : ndarray [N, 3]
        Atomic positions in bohr.
    iem : int
        Index of the emitter atom.
    t0 : ndarray [lmax + 1] or [N, lmax + 1]
        Single-site t-matrix values (if 2D, row iem is used).
    k : complex
        Electron wavenumber in bohr^-1.
    lmax : int
        Maximum angular momentum quantum number.
    li : int
        Initial core-level angular momentum quantum number (0=s, 1=p, 2=d, 3=f).
    kdir : ndarray [nd, 3]
        Detection unit vectors (inside the solid after refraction if applicable).
    eps_sets : ndarray [nd, neps, 3]
        Real or complex photon polarization vectors.
    radial : dict[int, float]
        Radial dipole integrals {lf: R_lf}.
    depth : ndarray [N]
        Atomic depths below the surface plane (bohr).
    gamma : float
        Imaginary wavenumber damping Im(k) = 1 / (2 * lambda) in bohr^-1.
    channels : list[tuple[int, int]] | None
        Optional explicit final-state channel list [(lf, mf), ...].
    backend : str
        Backend name ('cpu', 'gpu', or 'auto'). Uses backend.far_field_project when available.

    Notes
    -----
    The phase factor uses complex ``k``: ``exp(-1j * k * (kdir . R_j))``, matching the
    ``newped`` reference convention. For forward scatterers along ``+kdir`` this cancels
    the escape-depth attenuation cleanly; for atoms behind the emitter it introduces extra
    exponential damping. When ``gamma > 0``, directions at or below the horizon
    (``cos(theta) <= 0``) attenuate buried atoms (``depth > 0``) to zero instead of
    overflowing.
    """
    pos_arr = np.asarray(pos, dtype=float)
    n_atoms = len(pos_arr)
    nL = (lmax + 1) ** 2
    if channels is None:
        channels = final_channels(li, lmax)
    nch = len(channels)
    lf_arr = np.array([c[0] for c in channels], dtype=int)
    LF_idx = np.array([lf * lf + lf + mf for lf, mf in channels], dtype=int)

    t0_arr = np.asarray(t0, dtype=np.complex128)
    t0_em = t0_arr[iem] if t0_arr.ndim == 2 else t0_arr
    t0_lf = t0_em[lf_arr]

    kdir_arr = np.atleast_2d(np.asarray(kdir, dtype=float))
    nd = len(kdir_arr)
    eps_arr = np.asarray(eps_sets, dtype=np.complex128)
    if eps_arr.ndim == 2:
        eps_arr = eps_arr[:, None, :]

    X_atoms = np.asarray(X, dtype=np.complex128).reshape(n_atoms, nL, nch)
    Yk = ylm(lmax, kdir_arr)  # [nd, nL]
    depth_arr = np.asarray(depth, dtype=float)

    gamma_val = float(gamma)
    if gamma_val == 0.0:
        att = np.ones((nd, n_atoms), dtype=float)
    else:
        cos_t = kdir_arr[:, 2][:, None]
        dep = depth_arr[None, :]
        above = cos_t > 1e-12
        safe_cos = np.where(above, cos_t, 1.0)
        att_above = np.exp(-gamma_val * np.maximum(dep, 0.0) / safe_cos)
        att_horizon = np.where(dep <= 0.0, 1.0, 0.0)
        att = np.where(above, att_above, att_horizon)

    Rj = pos_arr - pos_arr[iem]
    phases = np.exp(-1j * k * (kdir_arr @ Rj.T))  # [nd, N]

    be = get_backend(backend)
    if hasattr(be, "far_field_project"):
        D = be.far_field_project(X_atoms, Yk, phases, att, t0_lf)
    else:
        w = att * phases
        Xr = X_atoms * t0_lf[None, None, :]
        D = np.einsum("dj,dl,jlc->dc", w, Yk, Xr)

    Ddir = att[:, iem, None] * Yk[:, LF_idx] * t0_lf[None, :]

    i_total = np.zeros(nd, dtype=float)
    i_direct = np.zeros(nd, dtype=float)
    for ie in range(eps_arr.shape[1]):
        S = source_weights(li, channels, eps_arr[:, ie, :], radial)  # [nd, nmi, nch]
        f_tot = np.einsum("dmc,dc->dm", S, D)
        f_dir = np.einsum("dmc,dc->dm", S, Ddir)
        i_total += np.sum(np.abs(f_tot) ** 2, axis=1)
        i_direct += np.sum(np.abs(f_dir) ** 2, axis=1)
    return i_total, i_direct


def cdad_asymmetry(i_plus: np.ndarray, i_minus: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    """Circular dichroism in angular distribution: (I+ - I-) / (I+ + I- + eps)."""
    ip = np.asarray(i_plus, dtype=float)
    im = np.asarray(i_minus, dtype=float)
    return (ip - im) / (ip + im + float(eps))

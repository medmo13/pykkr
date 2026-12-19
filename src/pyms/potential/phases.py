"""Phase shifts, t-matrices, continuum waves, and radial dipole integrals."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.integrate import simpson
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from ..atoms.radial import solve_radial_ivp, solve_radial_numerov


def _solve_inner(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    l: int,
    z_nuc: float,
    method: str,
    n_grid: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    if method == "numerov":
        return solve_radial_numerov(rv_func, r_mt, energy_ry, l, z_nuc=z_nuc, n_grid=n_grid)
    if method == "dop853":
        return solve_radial_ivp(rv_func, r_mt, energy_ry, l, z_nuc=z_nuc, n_eval=n_grid)
    raise ValueError(f"Unknown radial method {method!r}. Expected 'numerov' or 'dop853'.")


def phase_shift(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    l: int,
    k: float | None = None,
    z_nuc: float = 0.0,
    method: str = "numerov",
    n_grid: int = 2000,
) -> float:
    """Compute scattering phase shift delta_l in (-pi/2, pi/2] by muffin-tin matching."""
    k_val = math.sqrt(float(energy_ry)) if k is None else float(k)
    if k_val <= 0.0:
        raise ValueError(f"Wavenumber k must be positive, got {k_val}.")

    _, u, u_prime_end = _solve_inner(rv_func, r_mt, energy_ry, l, z_nuc, method, n_grid)
    u_end = float(u[-1])

    x = k_val * float(r_mt)
    j = float(spherical_jn(l, x))
    jp = k_val * float(spherical_jn(l, x, True))
    y = float(spherical_yn(l, x))
    yp = k_val * float(spherical_yn(l, x, True))

    # Avoid dividing by u_end so radial nodes near r_mt remain well-conditioned.
    num = u_end * (jp + j / float(r_mt)) - u_prime_end * j
    den = u_end * (yp + y / float(r_mt)) - u_prime_end * y
    if den == 0.0:
        return math.pi / 2.0 if num >= 0.0 else -math.pi / 2.0
    return float(math.atan(num / den))


def phase_shifts(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    lmax: int,
    k: float | None = None,
    z_nuc: float = 0.0,
    method: str = "numerov",
    n_grid: int = 2000,
) -> np.ndarray:
    """Compute phase shifts [delta_0, ..., delta_lmax] for a spherical potential."""
    return np.array(
        [
            phase_shift(
                rv_func,
                r_mt,
                energy_ry,
                l,
                k=k,
                z_nuc=z_nuc,
                method=method,
                n_grid=n_grid,
            )
            for l in range(lmax + 1)
        ],
        dtype=float,
    )


def solve_continuum_wave(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    l: int,
    r_max: float | None = None,
    k: float | None = None,
    z_nuc: float = 0.0,
    method: str = "numerov",
    n_grid: int = 2000,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute energy-normalized continuum radial wavefunction R_{kl}(r) and delta_l.

    Outside r_mt, R_{kl}(r) = cos(delta_l) j_l(kr) - sin(delta_l) y_l(kr).
    """
    k_val = math.sqrt(float(energy_ry)) if k is None else float(k)
    r_in, u_in, u_prime_end = _solve_inner(rv_func, r_mt, energy_ry, l, z_nuc, method, n_grid)

    delta = phase_shift(
        rv_func,
        r_mt,
        energy_ry,
        l,
        k=k_val,
        z_nuc=z_nuc,
        method=method,
        n_grid=n_grid,
    )

    x_mt = k_val * float(r_mt)
    j_mt = float(spherical_jn(l, x_mt))
    jp_mt = k_val * float(spherical_jn(l, x_mt, True))
    y_mt = float(spherical_yn(l, x_mt))
    yp_mt = k_val * float(spherical_yn(l, x_mt, True))

    r_free_mt = math.cos(delta) * j_mt - math.sin(delta) * y_mt
    r_free_p_mt = math.cos(delta) * jp_mt - math.sin(delta) * yp_mt

    r_in_mt = float(u_in[-1]) / float(r_mt)
    r_in_p_mt = (u_prime_end - r_in_mt) / float(r_mt)

    denom = r_in_mt * r_in_mt + (r_in_p_mt / k_val) ** 2
    scale = (r_free_mt * r_in_mt + (r_free_p_mt / k_val) * (r_in_p_mt / k_val)) / denom

    r_wave_in = np.empty_like(r_in)
    if r_in[0] == 0.0:
        r_wave_in[1:] = scale * u_in[1:] / r_in[1:]
        r_wave_in[0] = (2.0 * r_wave_in[1] - r_wave_in[2]) if l == 0 else 0.0
    else:
        r_wave_in[:] = scale * u_in / r_in

    if r_max is None or r_max <= r_mt:
        return r_in, r_wave_in, delta

    h = float(r_mt) / n_grid
    n_out = max(10, int(math.ceil((float(r_max) - float(r_mt)) / h)))
    r_out = np.linspace(float(r_mt), float(r_max), n_out + 1)[1:]
    x_out = k_val * r_out
    r_wave_out = math.cos(delta) * spherical_jn(l, x_out) - math.sin(delta) * spherical_yn(l, x_out)

    return np.concatenate([r_in, r_out]), np.concatenate([r_wave_in, r_wave_out]), delta


def tl_from_delta(delta: float | np.ndarray) -> complex | np.ndarray:
    """Compute single-site t-matrix t_l = sin(delta_l) * exp(i * delta_l)."""
    d = np.asarray(delta)
    val = np.sin(d) * np.exp(1j * d)
    return complex(val) if np.ndim(delta) == 0 else val


def scattering_amplitude(tl: np.ndarray, k: float, theta_rad: float | np.ndarray) -> np.ndarray:
    """Compute the atomic scattering amplitude f(theta) from partial-wave t_l."""
    k_val = float(k)
    if k_val <= 0.0:
        raise ValueError(f"Wavenumber k must be positive, got {k_val}.")
    tl_arr = np.asarray(tl, dtype=np.complex128)
    cos_t = np.cos(theta_rad)
    amp = np.zeros_like(cos_t, dtype=np.complex128)
    for l, t_val in enumerate(tl_arr):
        amp = amp + (2 * l + 1) * t_val * eval_legendre(l, cos_t)
    return amp / k_val


def total_cross_section(delta: float | np.ndarray, k: float) -> float:
    """Compute total elastic scattering cross section sigma_tot in bohr^2."""
    k_val = float(k)
    if k_val <= 0.0:
        raise ValueError(f"Wavenumber k must be positive, got {k_val}.")
    d_arr = np.atleast_1d(np.asarray(delta, dtype=float))
    ls = np.arange(d_arr.size, dtype=float)
    return float((4.0 * math.pi / (k_val ** 2)) * np.sum((2.0 * ls + 1.0) * (np.sin(d_arr) ** 2)))


def square_well_exact_phase_shift(v0_ry: float, r_mt: float, energy_ry: float, l: int) -> float:
    """Return the exact analytical phase shift delta_l in (-pi/2, pi/2] for a square well."""
    k = math.sqrt(float(energy_ry))
    kappa = math.sqrt(float(energy_ry) + float(v0_ry))
    xk = k * float(r_mt)
    xkap = kappa * float(r_mt)

    j_in = float(spherical_jn(l, xkap))
    jp_in = kappa * float(spherical_jn(l, xkap, True))

    j_out = float(spherical_jn(l, xk))
    jp_out = k * float(spherical_jn(l, xk, True))
    y_out = float(spherical_yn(l, xk))
    yp_out = k * float(spherical_yn(l, xk, True))

    num = j_in * jp_out - jp_in * j_out
    den = j_in * yp_out - jp_in * y_out
    if den == 0.0:
        return math.pi / 2.0 if num >= 0.0 else -math.pi / 2.0
    return float(math.atan(num / den))


def radial_dipole_integral(r_grid: np.ndarray, r_core: np.ndarray, r_cont: np.ndarray) -> float:
    """Compute the radial dipole integral int R_cont(r) r^3 R_core(r) dr via Simpson's rule."""
    integrand = np.asarray(r_cont, dtype=float) * (np.asarray(r_grid, dtype=float) ** 3) * np.asarray(r_core, dtype=float)
    return float(simpson(integrand, x=r_grid))


def hydrogenic_1s_to_kp_exact(k: float | np.ndarray, z_eff: float) -> float | np.ndarray:
    """Exact analytical radial dipole integral int_0^inf j_1(kr) r^3 R_1s(r) dr."""
    ze = float(z_eff)
    k_arr = np.asarray(k, dtype=float)
    val = 16.0 * (ze ** 2.5) * k_arr / ((ze ** 2 + k_arr ** 2) ** 3)
    return float(val) if np.ndim(k) == 0 else val

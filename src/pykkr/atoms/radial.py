"""Radial Schrodinger solvers (Numerov and adaptive DOP853) in Rydberg units."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_ivp


def _eval_rv(rv_func: Callable, r: np.ndarray) -> np.ndarray:
    """Evaluate r * V(r) safely for vectorized or scalar-only callables."""
    try:
        vals = np.asarray(rv_func(r), dtype=float)
        if vals.ndim == 0:
            return np.full_like(r, float(vals), dtype=float)
        return vals
    except (TypeError, ValueError):
        return np.array([float(rv_func(float(ri))) for ri in r], dtype=float)


def solve_radial_numerov(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    l: int,
    z_nuc: float = 0.0,
    n_grid: int = 2000,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrate u''(r) = [l(l+1)/r^2 + V(r) - E] u(r) from 0 to r_mt via Numerov.

    Returns (r_grid, u, u_prime_end) where u_prime_end = du/dr at r = r_mt.
    """
    if n_grid < 10:
        raise ValueError(f"n_grid must be at least 10, got {n_grid}.")
    if r_mt <= 0.0:
        raise ValueError(f"r_mt must be positive, got {r_mt}.")

    r = np.linspace(0.0, float(r_mt), n_grid + 1)
    h = float(r_mt) / n_grid
    r_pos = r[1:]
    rv_pos = _eval_rv(rv_func, r_pos)

    f = np.zeros_like(r)
    f[1:] = l * (l + 1) / (r_pos ** 2) + rv_pos / r_pos - float(energy_ry)

    # Series start u(r) ~ r^(l+1) * (1 + a1 * r + a2 * r^2) avoids evaluating f(0).
    a1 = -float(z_nuc) / (l + 1)
    v0 = (rv_pos[0] + 2.0 * float(z_nuc)) / r_pos[0]
    a2 = (-2.0 * float(z_nuc) * a1 + v0 - float(energy_ry)) / (4 * l + 6)

    u = np.zeros_like(r)
    for j in (1, 2):
        rj = r[j]
        u[j] = (rj ** (l + 1)) * (1.0 + a1 * rj + a2 * (rj ** 2))

    h2_12 = (h * h) / 12.0
    for j in range(2, n_grid):
        c_prev = 1.0 - h2_12 * f[j - 1]
        c_curr = 2.0 * (1.0 + 5.0 * h2_12 * f[j])
        c_next = 1.0 - h2_12 * f[j + 1]
        u[j + 1] = (c_curr * u[j] - c_prev * u[j - 1]) / c_next
        if abs(u[j + 1]) > 1e100:
            u[: j + 2] *= 1e-100

    # 5-point 4th-order one-sided derivative stays strictly inside [0, r_mt].
    u_prime_end = float(
        (25.0 * u[-1] - 48.0 * u[-2] + 36.0 * u[-3] - 16.0 * u[-4] + 3.0 * u[-5])
        / (12.0 * h)
    )
    return r, u, u_prime_end


def solve_radial_ivp(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    l: int,
    z_nuc: float = 0.0,
    r0: float = 1e-5,
    rtol: float = 1e-11,
    n_eval: int = 2000,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrate the radial Schrodinger equation with adaptive DOP853."""
    if r_mt <= r0:
        raise ValueError(f"r_mt ({r_mt}) must exceed r0 ({r0}).")

    def rhs(r_val: float, y: list[float]) -> list[float]:
        rv_val = float(rv_func(r_val))
        return [y[1], (l * (l + 1) / (r_val * r_val) + rv_val / r_val - energy_ry) * y[0]]

    a1 = -float(z_nuc) / (l + 1)
    u0 = (r0 ** (l + 1)) * (1.0 + a1 * r0)
    du0 = (l + 1) * (r0 ** l) * (1.0 + a1 * r0 * (l + 2) / (l + 1))

    sol = solve_ivp(
        rhs,
        (r0, float(r_mt)),
        [u0, du0],
        method="DOP853",
        rtol=rtol,
        atol=1e-300,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"Radial DOP853 solver failed: {sol.message}")

    r_eval = np.linspace(r0, float(r_mt), n_eval + 1)
    u_eval = sol.sol(r_eval)[0]
    u_prime_end = float(sol.y[1, -1])
    return r_eval, u_eval, u_prime_end

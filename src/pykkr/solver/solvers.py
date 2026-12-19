"""Pure numerical linear solvers for the multiple-scattering equation (I - T G) X = B.

This module has zero dependency on atomic orbitals, polarization, files, or plotting.
All solvers accept either 1D RHS vectors B [n] or 2D batched RHS matrices B [n, nrhs].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from pykkr.backends import get_backend


@dataclass
class SolveInfo:
    """Structured diagnostic report returned by linear solvers."""

    method: str
    backend: str
    dtype: str
    converged: bool
    iterations: int
    residuals: np.ndarray
    history: list[float] = field(default_factory=list)
    spectral_radius: float | None = None


def relative_residual(
    matvec: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    B: np.ndarray,
) -> np.ndarray:
    """Compute column-wise relative residual ||matvec(X[:, c]) - B[:, c]|| / ||B[:, c]||.

    Always returns a 1D float64 array of length nrhs (length 1 for 1D inputs).
    """
    X_arr = np.asarray(X, dtype=np.complex128)
    B_arr = np.asarray(B, dtype=np.complex128)
    X2 = X_arr[:, None] if X_arr.ndim == 1 else X_arr
    B2 = B_arr[:, None] if B_arr.ndim == 1 else B_arr
    if X2.shape != B2.shape:
        raise ValueError(f"X shape {X_arr.shape} does not match B shape {B_arr.shape}.")

    nrhs = B2.shape[1]
    res = np.zeros(nrhs, dtype=np.float64)
    for c in range(nrhs):
        b_norm = float(np.linalg.norm(B2[:, c]))
        diff = np.asarray(matvec(X2[:, c]), dtype=np.complex128) - B2[:, c]
        diff_norm = float(np.linalg.norm(diff))
        res[c] = diff_norm / b_norm if b_norm > 0.0 else diff_norm
    return res


def estimate_spectral_radius(
    apply_TG: Callable[[np.ndarray], np.ndarray],
    n: int,
    n_iter: int = 30,
    seed: int = 0,
) -> float:
    """Estimate spectral radius rho(T G) via deterministic complex power iteration.

    The Born/Neumann series sum_{m=0}^inf (T G)^m B converges if and only if
    rho(T G) < 1. When rho(T G) >= 1, full multiple scattering requires a direct
    or Krylov solver (LU or GMRES).
    """
    if n <= 0:
        raise ValueError(f"Dimension n must be positive, got {n}.")
    if n_iter <= 0:
        raise ValueError(f"n_iter must be positive, got {n_iter}.")

    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    v_norm = float(np.linalg.norm(v))
    if v_norm == 0.0:
        return 0.0
    v = v / v_norm

    rho = 0.0
    for _ in range(n_iter):
        w = np.asarray(apply_TG(v), dtype=np.complex128)
        w_norm = float(np.linalg.norm(w))
        if w_norm == 0.0 or not np.isfinite(w_norm):
            return w_norm
        # Rayleigh-quotient magnitude closely tracks the dominant eigenvalue modulus.
        rho = float(abs(np.vdot(v, w)))
        v = w / w_norm
    # Use final operator growth norm if complex eigenvalues cause Rayleigh cancellation.
    w_final = np.asarray(apply_TG(v), dtype=np.complex128)
    growth = float(np.linalg.norm(w_final))
    return max(rho, growth) if np.isfinite(growth) else growth


def solve_series(
    apply_TG: Callable[[np.ndarray], np.ndarray],
    B: np.ndarray,
    max_order: int = 1,
    return_orders: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Neumann / Born path expansion X = sum_{m=0}^{max_order} (T G)^m B.

    - max_order = 0: direct emission only (X = B)
    - max_order = 1: single scattering (Born approximation, X = B + T G B)
    - max_order = 2: double scattering, etc.

    If return_orders=True, returns (X, info) where info contains:
      'orders':       list of per-order arrays (T G)^m B
      'norms':        list of Frobenius norms ||(T G)^m B||_F
      'partial_sums': list of cumulative sums sum_{k=0}^m (T G)^k B
    """
    if max_order < 0:
        raise ValueError(f"max_order must be non-negative, got {max_order}.")

    B_arr = np.asarray(B, dtype=np.complex128)
    term = B_arr.copy()
    total = term.copy()

    orders: list[np.ndarray] = [term.copy()]
    norms: list[float] = [float(np.linalg.norm(term))]
    partial_sums: list[np.ndarray] = [total.copy()]

    for _order in range(1, max_order + 1):
        term = np.asarray(apply_TG(term), dtype=np.complex128)
        total = total + term
        if return_orders:
            orders.append(term.copy())
            norms.append(float(np.linalg.norm(term)))
            partial_sums.append(total.copy())

    if not return_orders:
        return total
    return total, {
        "orders": orders,
        "norms": norms,
        "partial_sums": partial_sums,
    }


def solve_dense_lu(
    A: np.ndarray,
    B: np.ndarray,
    backend: str = "auto",
    dtype: str = "complex128",
) -> np.ndarray:
    """Solve A X = B via SciPy LU (CPU) or torch.linalg.solve (CUDA GPU).

    Supports 1D [n] or 2D [n, nrhs] B and returns a host NumPy array matching B's shape.
    """
    be = get_backend(backend)
    return be.dense_solve(A, B, dtype=dtype)


def solve_gmres(
    matvec: Callable[[Any], Any],
    B: np.ndarray,
    tol: float = 1e-8,
    restart: int = 50,
    maxiter: int = 200,
    backend: str = "auto",
    dtype: str = "complex128",
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Solve matvec(X) = B via restarted Arnoldi GMRES on CPU or GPU.

    Supports 1D [n] or 2D [n, nrhs] B and returns a host NumPy array matching B's shape.
    If return_info=True, returns (X, info_dict) with keys:
      'residuals', 'history', 'iterations', 'converged', 'backend', 'dtype'.
    """
    be = get_backend(backend)
    return be.gmres(
        matvec,
        B,
        tol=tol,
        restart=restart,
        maxiter=maxiter,
        dtype=dtype,
        return_info=return_info,
    )

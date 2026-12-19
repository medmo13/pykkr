"""Dense reference construction of the free propagator ``G(R)`` and master matrix ``A = I - T G``.

This module is intentionally direct and readable: it evaluates the exact Gaunt-sum
propagator directly from :mod:`pykkr.operator.gfun` and serves as the gold-standard
outside judge for matrix-free operators (:mod:`pykkr.operator.rtr`,
:mod:`pykkr.operator.rehr_albers`) and GPU backends.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sps

from .gfun import hankel1, lm_index, propagator_gaunt_table, ylm


@lru_cache(maxsize=None)
def _gaunt_sparse(lmax: int) -> sps.csr_matrix:
    """Sparse matrix mapping ``h_{l''}(kr) * Y_{L''}(R^)`` to flattened ``G[L, L']``."""
    rows, cols, lpp, coef = propagator_gaunt_table(lmax)
    nL = (lmax + 1) ** 2
    nLL = (2 * lmax + 1) ** 2
    return sps.csr_matrix((coef, (rows * nL + cols, lpp)), shape=(nL * nL, nLL))


def g_blocks(
    R: np.ndarray,
    k: complex,
    lmax: int,
    damping: str = "complex",
) -> np.ndarray:
    """Evaluate exact free-electron propagator blocks ``G(R)`` for bond vectors ``R = R_i - R_j``.

    Parameters
    ----------
    R:
        Bond vectors in bohr, shape ``[3]`` or ``[p, 3]``.
    k:
        Complex wavenumber in bohr``^-1`` (``Im(k) >= 0`` for outgoing damping).
    lmax:
        Maximum angular momentum quantum number.
    damping:
        ``"complex"`` evaluates ``h_l^(1)(k * r)`` at complex ``k`` (exact).
        ``"msspec"`` evaluates ``h_l^(1)(Re(k) * r) * exp(-Im(k) * r)`` (MsSpec convention).

    Returns
    -------
    np.ndarray
        Complex128 array of shape ``[p, nL, nL]`` where ``nL = (lmax + 1)**2``.
    """
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.ndim == 1:
        if R_arr.shape != (3,):
            raise ValueError(f"Expected bond vector of shape [3], got {R_arr.shape}.")
        R_arr = R_arr[None, :]
    elif R_arr.ndim != 2 or R_arr.shape[1] != 3:
        raise ValueError(f"Expected R of shape [3] or [p, 3], got {R_arr.shape}.")

    kc = complex(k)
    r = np.linalg.norm(R_arr, axis=1)
    if np.any(r == 0.0):
        raise ValueError("Bond vector length r must be strictly positive (G_{ii} = 0).")

    if damping == "complex":
        h = hankel1(2 * lmax, kc * r)
    elif damping == "msspec":
        h = hankel1(2 * lmax, kc.real * r) * np.exp(-kc.imag * r)[:, None]
    else:
        raise ValueError(f"Unknown damping mode {damping!r}; expected 'complex' or 'msspec'.")

    Y = ylm(2 * lmax, R_arr)
    lpp, _ = lm_index(2 * lmax)
    c = h[:, lpp] * Y                                  # [p, (2*lmax+1)**2]
    S = _gaunt_sparse(lmax)
    nL = (lmax + 1) ** 2
    return (S @ c.T).T.reshape(len(R_arr), nL, nL).astype(np.complex128, copy=False)


def build_A(
    pos: np.ndarray,
    tl: np.ndarray,
    k: complex,
    lmax: int,
    damping: str = "complex",
) -> np.ndarray:
    """Assemble the dense multiple-scattering master matrix ``A = I - T G``.

    Parameters
    ----------
    pos:
        Atomic positions in bohr, shape ``[N, 3]``.
    tl:
        Single-site dimensionless t-matrix ``t_l = sin(delta_l) * exp(1j * delta_l)``.
        Either shape ``[N, lmax + 1]`` or ``[lmax + 1]`` (broadcast to all atoms).
    k:
        Complex wavenumber in bohr``^-1``.
    lmax:
        Maximum angular momentum quantum number.
    damping:
        ``"complex"`` or ``"msspec"``.

    Returns
    -------
    np.ndarray
        Complex128 matrix ``A`` of shape ``[N * nL, N * nL]``.
    """
    pos_arr = np.asarray(pos, dtype=np.float64)
    if pos_arr.ndim != 2 or pos_arr.shape[1] != 3:
        raise ValueError(f"pos must have shape [N, 3], got {pos_arr.shape}.")
    N = pos_arr.shape[0]

    tl_arr = np.asarray(tl, dtype=np.complex128)
    if tl_arr.ndim == 1:
        if tl_arr.shape != (lmax + 1,):
            raise ValueError(f"Expected tl of shape [{lmax + 1}] or [{N}, {lmax + 1}], got {tl_arr.shape}.")
        tl_arr = np.broadcast_to(tl_arr[None, :], (N, lmax + 1))
    elif tl_arr.shape != (N, lmax + 1):
        raise ValueError(f"Expected tl of shape [{N}, {lmax + 1}], got {tl_arr.shape}.")

    nL = (lmax + 1) ** 2
    ls, _ = lm_index(lmax)
    A = np.zeros((N * nL, N * nL), dtype=np.complex128)

    for i in range(N):
        if N == 1:
            break
        others = [j for j in range(N) if j != i]
        G_ij = g_blocks(pos_arr[i] - pos_arr[others], k, lmax, damping=damping)
        TG_ij = -tl_arr[i, ls][None, :, None] * G_ij
        row_slice = slice(i * nL, (i + 1) * nL)
        for p, j in enumerate(others):
            A[row_slice, j * nL:(j + 1) * nL] = TG_ij[p]

    A[np.diag_indices_from(A)] += 1.0
    return A

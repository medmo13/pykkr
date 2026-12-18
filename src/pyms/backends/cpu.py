"""Reference CPU backend powered by NumPy and SciPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.linalg import solve as scipy_solve

from . import Backend


def normalize_complex_dtype(dtype: str | np.dtype) -> tuple[str, np.dtype]:
    """Validate and normalize a complex dtype string or NumPy dtype."""
    if isinstance(dtype, np.dtype):
        name = dtype.name
    elif isinstance(dtype, str):
        name = dtype.lower()
    else:
        name = np.dtype(dtype).name

    if name in ("complex128", "c16", "cdouble"):
        return "complex128", np.dtype(np.complex128)
    if name in ("complex64", "c8", "csingle"):
        return "complex64", np.dtype(np.complex64)
    raise ValueError(f"Unsupported complex dtype {dtype!r}. Expected 'complex128' or 'complex64'.")


def _apply_givens(cs: np.ndarray, sn: np.ndarray, h_col: np.ndarray, j: int) -> None:
    """Apply previous Givens rotations (0..j-1) to column j of the Hessenberg matrix."""
    for i in range(j):
        temp = cs[i] * h_col[i] + sn[i] * h_col[i + 1]
        h_col[i + 1] = -np.conj(sn[i]) * h_col[i] + cs[i] * h_col[i + 1]
        h_col[i] = temp


def _generate_givens(a: complex, b: complex) -> tuple[float, complex]:
    """Compute complex Givens rotation (c, s) such that [[c, s], [-conj(s), c]] [a, b]^T = [r, 0]^T."""
    if b == 0:
        return 1.0, 0.0j
    if a == 0:
        return 0.0, np.conj(b) / abs(b)
    r = float(np.hypot(abs(a), abs(b)))
    c = float(abs(a) / r)
    s = (a / abs(a)) * np.conj(b) / r
    return c, complex(s)


def _solve_upper_triangular(H: np.ndarray, g: np.ndarray, m: int, dtype: np.dtype) -> np.ndarray:
    """Solve m x m upper triangular system H[:m, :m] y = g[:m] by back-substitution."""
    y = np.zeros(m, dtype=dtype)
    for i in range(m - 1, -1, -1):
        rhs = g[i] - np.dot(H[i, i + 1 : m], y[i + 1 : m])
        diag = H[i, i]
        if abs(diag) == 0.0:
            y[i] = 0.0
        else:
            y[i] = rhs / diag
    return y


def _gmres_single_column_cpu(
    matvec: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    *,
    tol: float,
    restart: int,
    maxiter: int,
    np_dtype: np.dtype,
) -> tuple[np.ndarray, float, list[float], int, bool]:
    """Restarted Arnoldi GMRES with MGS2 re-orthogonalization for one RHS vector."""
    n = b.shape[0]
    m_max = min(int(restart), n)
    b_vec = np.asarray(b, dtype=np_dtype)
    b_norm = float(np.linalg.norm(b_vec))
    if b_norm == 0.0:
        return np.zeros(n, dtype=np_dtype), 0.0, [0.0], 0, True

    x = np.zeros(n, dtype=np_dtype)
    history: list[float] = [1.0]
    total_iters = 0
    eps_breakdown = 1e-14 if np_dtype == np.complex128 else 1e-6

    for _cycle in range(maxiter):
        r = b_vec - np.asarray(matvec(x), dtype=np_dtype)
        beta = float(np.linalg.norm(r))
        rel = beta / b_norm
        if rel <= tol:
            return x, rel, history, total_iters, True

        V = np.zeros((n, m_max + 1), dtype=np_dtype)
        H = np.zeros((m_max + 1, m_max), dtype=np_dtype)
        cs = np.zeros(m_max, dtype=np_dtype.type(0).real.dtype)
        sn = np.zeros(m_max, dtype=np_dtype)
        g = np.zeros(m_max + 1, dtype=np_dtype)

        V[:, 0] = r / beta
        g[0] = beta
        k_done = 0

        for j in range(m_max):
            w = np.asarray(matvec(V[:, j]), dtype=np_dtype)
            total_iters += 1
            w_norm_orig = float(np.linalg.norm(w))

            # Modified Gram-Schmidt (vectorized pass 1)
            Vj = V[:, : j + 1]
            h1 = Vj.conj().T @ w
            H[: j + 1, j] += h1
            w = w - Vj @ h1

            # Selective re-orthogonalization (DGKS / MGS2) for numerical stability
            if float(np.linalg.norm(w)) < 0.5 * w_norm_orig:
                h2 = Vj.conj().T @ w
                H[: j + 1, j] += h2
                w = w - Vj @ h2

            h_next = float(np.linalg.norm(w))
            H[j + 1, j] = h_next

            if h_next > eps_breakdown * max(w_norm_orig, 1.0):
                V[:, j + 1] = w / h_next
            else:
                # Lucky breakdown: exact Krylov invariant subspace reached
                H[j + 1, j] = 0.0

            _apply_givens(cs, sn, H[:, j], j)
            c, s = _generate_givens(H[j, j], H[j + 1, j])
            cs[j] = c
            sn[j] = s
            H[j, j] = c * H[j, j] + s * H[j + 1, j]
            H[j + 1, j] = 0.0

            g_j = g[j]
            g[j] = c * g_j
            g[j + 1] = -np.conj(s) * g_j

            k_done = j + 1
            rel = float(abs(g[j + 1]) / b_norm)
            history.append(rel)

            if rel <= tol or h_next <= eps_breakdown * max(w_norm_orig, 1.0):
                break

        y = _solve_upper_triangular(H, g, k_done, np_dtype)
        x = x + V[:, :k_done] @ y

        # Check true residual after cycle update
        r_true = b_vec - np.asarray(matvec(x), dtype=np_dtype)
        rel_true = float(np.linalg.norm(r_true) / b_norm)
        if not np.isfinite(rel_true):
            return x, rel_true, history, total_iters, False
        if rel_true <= tol:
            history[-1] = rel_true
            return x, rel_true, history, total_iters, True

    r_final = b_vec - np.asarray(matvec(x), dtype=np_dtype)
    rel_final = float(np.linalg.norm(r_final) / b_norm)
    return x, rel_final, history, total_iters, bool(rel_final <= tol)


def _pad_flat_cpu(
    x: np.ndarray,
    n_atoms: int,
    lmax: int,
    ls: np.ndarray,
    ms: np.ndarray,
    np_dtype: np.dtype,
) -> tuple[np.ndarray, bool]:
    """Convert flat [N*nL] or [N*nL, nrhs] to padded [nrhs, N, lmax+1, 2*lmax+1]."""
    was_1d = x.ndim == 1
    x2 = x[:, None] if was_1d else x
    nrhs = x2.shape[1]
    nL = (lmax + 1) ** 2
    x_atom = x2.reshape(n_atoms, nL, nrhs).transpose(2, 0, 1)  # [nrhs, N, nL]
    padded = np.zeros((nrhs, n_atoms, lmax + 1, 2 * lmax + 1), dtype=np_dtype)
    padded[:, :, ls, ms + lmax] = x_atom
    return padded, was_1d


def _unpad_flat_cpu(
    padded: np.ndarray,
    ls: np.ndarray,
    ms: np.ndarray,
    was_1d: bool,
) -> np.ndarray:
    """Convert padded [nrhs, N, lmax+1, 2*lmax+1] back to [N*nL] or [N*nL, nrhs]."""
    nrhs = padded.shape[0]
    lmax = padded.shape[2] - 1
    flat = padded[:, :, ls, ms + lmax].reshape(nrhs, -1).T  # [N*nL, nrhs]
    return flat[:, 0] if was_1d else np.ascontiguousarray(flat)


def _rot_cpu(W: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Apply block-diagonal Wigner matrix W[l, a, b] to z[..., l, b] -> [..., l, a]."""
    return np.einsum("lab,...lb->...la", W, z)


def rtr_matvec_cpu(
    x: np.ndarray,
    geo: dict[str, Any],
    pairs: tuple[np.ndarray, np.ndarray],
    n_atoms: int,
    tl: np.ndarray,
    tables: dict[str, Any],
    dtype: str = "complex128",
) -> np.ndarray:
    """Evaluate (I - T G) x on CPU using the exact Axial R-T-R factorization."""
    _, np_dtype = normalize_complex_dtype(dtype)
    x_arr = np.asarray(x, dtype=np_dtype)
    lmax = int(tables["lmax"])
    ls = np.asarray(tables["ls"], dtype=np.int64)
    ms = np.asarray(tables["ms"], dtype=np.int64)

    W0 = np.asarray(tables["W0"], dtype=np_dtype)
    W0h = np.asarray(tables["W0h"], dtype=np_dtype)
    WQ = np.asarray(tables["WQ"], dtype=np_dtype)
    WQh = np.asarray(tables["WQh"], dtype=np_dtype)

    A = np.asarray(geo["A"], dtype=np_dtype)
    ea = np.asarray(geo["ea"], dtype=np_dtype)
    eb = np.asarray(geo["eb"], dtype=np_dtype)
    i_idx = np.asarray(pairs[0], dtype=np.int64)
    j_idx = np.asarray(pairs[1], dtype=np.int64)

    tl_arr = np.asarray(tl, dtype=np_dtype)
    if tl_arr.ndim == 1:
        tl_arr = np.broadcast_to(tl_arr[None, :], (n_atoms, lmax + 1))

    x_pad, was_1d = _pad_flat_cpu(x_arr, n_atoms, lmax, ls, ms, np_dtype)
    nrhs = x_pad.shape[0]

    # 1. Rotate into generic frame avoiding +-z poles, then gather source atoms j.
    xj = _rot_cpu(WQ, x_pad)[:, j_idx, :, :]  # [nrhs, p, lmax+1, 2*lmax+1]

    # 2. Apply U^H = W0 diag(conj eb) W0^H diag(conj ea)
    z = xj * np.conj(ea)[None, :, None, :]
    z = _rot_cpu(W0h, z)
    z = z * np.conj(eb)[None, :, None, :]
    z = _rot_cpu(W0, z)

    # 3. Axial translation along z using A^{-m} = A^{m}
    z_pos = z[..., lmax:].transpose(0, 1, 3, 2)       # [nrhs, p, |m|, l']
    z_neg = z[..., lmax::-1].transpose(0, 1, 3, 2)    # [nrhs, p, |m|, l']
    z_pos = np.einsum("pmab,rpmb->rpma", A, z_pos).transpose(0, 1, 3, 2)
    z_neg = np.einsum("pmab,rpmb->rpma", A, z_neg).transpose(0, 1, 3, 2)
    z = np.concatenate([z_neg[..., :0:-1], z_pos], axis=-1)

    # 4. Apply U = diag(ea) W0 diag(eb) W0^H
    z = _rot_cpu(W0h, z)
    z = z * eb[None, :, None, :]
    z = _rot_cpu(W0, z)
    z = z * ea[None, :, None, :]

    # 5. Scatter-add to target atoms i and rotate back to cluster frame.
    out_q = np.zeros((nrhs, n_atoms, lmax + 1, 2 * lmax + 1), dtype=np_dtype)
    np.add.at(out_q, (slice(None), i_idx), z)
    gx_pad = _rot_cpu(WQh, out_q)

    y_pad = x_pad - tl_arr[None, :, :, None] * gx_pad
    return _unpad_flat_cpu(y_pad, ls, ms, was_1d)


@dataclass(frozen=True)
class NumPyBackend(Backend):
    """Reference CPU backend powered by NumPy and SciPy."""

    name: str = "cpu"
    device: str = "cpu"

    def to_device(self, array: Any) -> np.ndarray:
        return np.asarray(array)

    def to_numpy(self, array: Any) -> np.ndarray:
        return np.asarray(array)

    def dense_solve(
        self,
        A: np.ndarray,
        B: np.ndarray,
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Solve A X = B exactly with SciPy LU factorization."""
        _, np_dtype = normalize_complex_dtype(dtype)
        A_arr = np.asarray(A, dtype=np_dtype)
        B_arr = np.asarray(B, dtype=np_dtype)
        if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
            raise ValueError(f"A must be a square 2D matrix, got shape {A_arr.shape}.")
        if B_arr.ndim not in (1, 2) or B_arr.shape[0] != A_arr.shape[0]:
            raise ValueError(f"B shape {B_arr.shape} is incompatible with A shape {A_arr.shape}.")
        X = scipy_solve(A_arr, B_arr, check_finite=False)
        return np.asarray(X, dtype=np_dtype)

    def gmres(
        self,
        matvec: Callable[[np.ndarray], np.ndarray],
        B: np.ndarray,
        tol: float = 1e-8,
        restart: int = 50,
        maxiter: int = 200,
        dtype: str = "complex128",
        return_info: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """Restarted Arnoldi GMRES supporting 1D [n] or 2D [n, nrhs] RHS."""
        dtype_name, np_dtype = normalize_complex_dtype(dtype)
        B_arr = np.asarray(B, dtype=np_dtype)
        if B_arr.ndim not in (1, 2):
            raise ValueError(f"B must be 1D or 2D, got shape {B_arr.shape}.")

        was_1d = B_arr.ndim == 1
        B2 = B_arr[:, None] if was_1d else B_arr
        n, nrhs = B2.shape
        X2 = np.zeros((n, nrhs), dtype=np_dtype)
        residuals = np.zeros(nrhs, dtype=np.float64)
        histories: list[list[float]] = []
        max_iters = 0
        all_converged = True

        for col in range(nrhs):
            x_c, res_c, hist_c, it_c, conv_c = _gmres_single_column_cpu(
                matvec,
                B2[:, col],
                tol=tol,
                restart=restart,
                maxiter=maxiter,
                np_dtype=np_dtype,
            )
            X2[:, col] = x_c
            residuals[col] = res_c
            histories.append(hist_c)
            max_iters = max(max_iters, it_c)
            all_converged = all_converged and conv_c

        max_len = max(len(h) for h in histories)
        history = [
            max(h[k] if k < len(h) else h[-1] for h in histories)
            for k in range(max_len)
        ]

        X_out = X2[:, 0] if was_1d else X2
        if not return_info:
            return X_out
        info: dict[str, Any] = {
            "residuals": residuals,
            "history": history,
            "iterations": int(max_iters),
            "converged": bool(all_converged),
            "backend": self.name,
            "dtype": dtype_name,
        }
        return X_out, info

    def rtr_matvec(
        self,
        x: np.ndarray,
        geo: dict[str, Any],
        pairs: tuple[np.ndarray, np.ndarray],
        n_atoms: int,
        tl: np.ndarray,
        tables: dict[str, Any],
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Evaluate (I - T G) x using the exact Axial R-T-R factorization."""
        return rtr_matvec_cpu(x, geo, pairs, n_atoms, tl, tables, dtype=dtype)

    def far_field_project(
        self,
        X_atoms: np.ndarray,
        Yk: np.ndarray,
        phases: np.ndarray,
        att: np.ndarray,
        t0_lf: np.ndarray,
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Project atom wavefield amplitudes to detector directions on CPU."""
        _, np_dtype = normalize_complex_dtype(dtype)
        X = np.asarray(X_atoms, dtype=np_dtype)       # [N, nL, nch]
        Y = np.asarray(Yk, dtype=np_dtype)            # [nd, nL]
        P = np.asarray(phases, dtype=np_dtype)        # [nd, N]
        A = np.asarray(att, dtype=np_dtype)           # [nd, N]
        t0 = np.asarray(t0_lf, dtype=np_dtype)        # [nch]

        W = A * P                                     # [nd, N]
        # Factorized sum: first contract over L for each (d, j, c), then sum over j.
        # Process direction chunks if the intermediate [chunk, N, nch] would be large.
        nd, n_atoms, nch = Y.shape[0], X.shape[0], X.shape[2]
        nL = X.shape[1]
        X_flat = X.transpose(1, 0, 2).reshape(nL, n_atoms * nch)
        D = np.empty((nd, nch), dtype=np_dtype)
        chunk = max(1, min(nd, (16 * 1024 * 1024) // max(1, n_atoms * nch)))
        for start in range(0, nd, chunk):
            stop = min(nd, start + chunk)
            proj = (Y[start:stop] @ X_flat).reshape(stop - start, n_atoms, nch)
            D[start:stop] = np.einsum("dj,djc->dc", W[start:stop], proj)
        return D * t0[None, :]

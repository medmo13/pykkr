"""GPU compute backend powered by PyTorch CUDA (complex128 and complex64)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import Backend
from .cpu import normalize_complex_dtype

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _require_torch_cuda() -> None:
    if not _HAS_TORCH or not torch.cuda.is_available():
        raise RuntimeError("GPU backend requested, but PyTorch with CUDA is not available.")


def _torch_dtypes(dtype: str | np.dtype) -> tuple[str, np.dtype, Any, Any]:
    """Return (name, numpy_complex_dtype, torch_complex_dtype, torch_real_dtype)."""
    if isinstance(dtype, str) and dtype.lower() in ("complex128", "complex64"):
        name, np_dtype = normalize_complex_dtype(dtype)
    elif _HAS_TORCH and dtype == torch.complex128:
        name, np_dtype = "complex128", np.dtype(np.complex128)
    elif _HAS_TORCH and dtype == torch.complex64:
        name, np_dtype = "complex64", np.dtype(np.complex64)
    else:
        name, np_dtype = normalize_complex_dtype(dtype)

    if name == "complex128":
        return name, np_dtype, torch.complex128, torch.float64
    return name, np_dtype, torch.complex64, torch.float32


def _rot_torch(W: Any, z: Any) -> Any:
    """Apply block-diagonal Wigner matrix W[l, a, b] to z[nrhs, cnt, l, b] -> [nrhs, cnt, l, a]."""
    nrhs, cnt, l1, l2 = z.shape
    z_l = z.permute(2, 0, 1, 3).reshape(l1, nrhs * cnt, l2)
    out = torch.bmm(z_l, W.transpose(-1, -2))
    return out.reshape(l1, nrhs, cnt, l2).permute(1, 2, 0, 3)


def _apply_givens_torch(cs: Any, sn: Any, h_col: Any, j: int) -> None:
    """Apply Givens rotations 0..j-1 in-place to column j of Hessenberg matrix."""
    for i in range(j):
        hi = h_col[i].clone()
        hip1 = h_col[i + 1].clone()
        c = cs[i]
        s = sn[i]
        h_col[i] = c * hi + s * hip1
        h_col[i + 1] = -torch.conj(s) * hi + c * hip1


def _generate_givens_torch(a: Any, b: Any, real_dtype: Any, cplx_dtype: Any) -> tuple[Any, Any]:
    """Compute complex Givens rotation (c, s) annihilating b."""
    abs_b = torch.abs(b)
    if float(abs_b.item()) == 0.0:
        return (
            torch.tensor(1.0, device=a.device, dtype=real_dtype),
            torch.tensor(0.0, device=a.device, dtype=cplx_dtype),
        )
    abs_a = torch.abs(a)
    if float(abs_a.item()) == 0.0:
        return (
            torch.tensor(0.0, device=a.device, dtype=real_dtype),
            torch.conj(b) / abs_b,
        )
    r = torch.hypot(abs_a, abs_b)
    c = abs_a / r
    s = (a / abs_a) * torch.conj(b) / r
    return c, s


def _solve_upper_triangular_torch(H: Any, g: Any, m: int, cplx_dtype: Any) -> Any:
    """Solve m x m upper triangular system H[:m, :m] y = g[:m] on device."""
    H_sub = H[:m, :m]
    g_sub = g[:m].unsqueeze(-1)
    y = torch.linalg.solve_triangular(H_sub, g_sub, upper=True).squeeze(-1)
    return y.to(cplx_dtype)


def _make_torch_matvec(
    matvec: Callable[[Any], Any],
    sample: Any,
    device: str,
    cplx_dtype: Any,
) -> Callable[[Any], Any]:
    """Return a callable mapping device tensors to device tensors.

    Device-native operators (e.g. TorchRTROperator or CUDA matrix lambdas) execute
    entirely on GPU with zero host copies. Host-only NumPy callables are cleanly
    bridged once detected.
    """
    if getattr(matvec, "is_torch_operator", False):
        return lambda v: matvec(v).to(device=device, dtype=cplx_dtype)

    try:
        out = matvec(sample)
        if isinstance(out, torch.Tensor):
            return lambda v: matvec(v).to(device=device, dtype=cplx_dtype)
        # Host callable that silently converted or returned NumPy array.
        return lambda v: torch.as_tensor(
            matvec(v.detach().cpu().numpy()), device=device, dtype=cplx_dtype
        )
    except TypeError:
        return lambda v: torch.as_tensor(
            matvec(v.detach().cpu().numpy()), device=device, dtype=cplx_dtype
        )


def _gmres_single_column_gpu(
    apply_mv: Callable[[Any], Any],
    b_vec: Any,
    *,
    tol: float,
    restart: int,
    maxiter: int,
    cplx_dtype: Any,
    real_dtype: Any,
) -> tuple[Any, float, list[float], int, bool]:
    """Restarted Arnoldi GMRES with MGS2 re-orthogonalization on CUDA."""
    device = b_vec.device
    n = b_vec.shape[0]
    m_max = min(int(restart), n)
    b_norm = float(torch.linalg.norm(b_vec).item())
    if b_norm == 0.0:
        return torch.zeros(n, device=device, dtype=cplx_dtype), 0.0, [0.0], 0, True

    x = torch.zeros(n, device=device, dtype=cplx_dtype)
    history: list[float] = [1.0]
    total_iters = 0
    eps_breakdown = 1e-14 if cplx_dtype == torch.complex128 else 1e-6

    for _cycle in range(maxiter):
        r = b_vec - apply_mv(x)
        beta = float(torch.linalg.norm(r).item())
        rel = beta / b_norm
        if rel <= tol:
            return x, rel, history, total_iters, True

        V = torch.zeros((n, m_max + 1), device=device, dtype=cplx_dtype)
        H = torch.zeros((m_max + 1, m_max), device=device, dtype=cplx_dtype)
        cs = torch.zeros(m_max, device=device, dtype=real_dtype)
        sn = torch.zeros(m_max, device=device, dtype=cplx_dtype)
        g = torch.zeros(m_max + 1, device=device, dtype=cplx_dtype)

        V[:, 0] = r / beta
        g[0] = beta
        k_done = 0

        for j in range(m_max):
            w = apply_mv(V[:, j])
            total_iters += 1
            w_norm_orig = float(torch.linalg.norm(w).item())

            # Vectorized Gram-Schmidt (pass 1) — single cuBLAS GEMV instead of j+1 launches
            Vj = V[:, : j + 1]
            h1 = torch.matmul(Vj.conj().transpose(0, 1), w)
            H[: j + 1, j] = H[: j + 1, j] + h1
            w = w - torch.matmul(Vj, h1)

            # Selective DGKS re-orthogonalization
            if float(torch.linalg.norm(w).item()) < 0.5 * w_norm_orig:
                h2 = torch.matmul(Vj.conj().transpose(0, 1), w)
                H[: j + 1, j] = H[: j + 1, j] + h2
                w = w - torch.matmul(Vj, h2)

            h_next = float(torch.linalg.norm(w).item())
            H[j + 1, j] = h_next

            if h_next > eps_breakdown * max(w_norm_orig, 1.0):
                V[:, j + 1] = w / h_next
            else:
                H[j + 1, j] = 0.0

            _apply_givens_torch(cs, sn, H[:, j], j)
            c, s = _generate_givens_torch(H[j, j], H[j + 1, j], real_dtype, cplx_dtype)
            cs[j] = c
            sn[j] = s
            H[j, j] = c * H[j, j] + s * H[j + 1, j]
            H[j + 1, j] = 0.0

            g_j = g[j].clone()
            g[j] = c * g_j
            g[j + 1] = -torch.conj(s) * g_j

            k_done = j + 1
            rel = float(torch.abs(g[j + 1]).item() / b_norm)
            history.append(rel)

            if rel <= tol or h_next <= eps_breakdown * max(w_norm_orig, 1.0):
                break

        y = _solve_upper_triangular_torch(H, g, k_done, cplx_dtype)
        x = x + V[:, :k_done] @ y

        r_true = b_vec - apply_mv(x)
        rel_true = float(torch.linalg.norm(r_true).item() / b_norm)
        if not np.isfinite(rel_true):
            return x, rel_true, history, total_iters, False
        if rel_true <= tol:
            history[-1] = rel_true
            return x, rel_true, history, total_iters, True

    r_final = b_vec - apply_mv(x)
    rel_final = float(torch.linalg.norm(r_final).item() / b_norm)
    return x, rel_final, history, total_iters, bool(rel_final <= tol)


class TorchRTROperator:
    """Stateful PyTorch CUDA wrapper for the exact Axial R-T-R operator (I - T G).

    Caches all Wigner matrices, axial translation blocks, pair indices, and t-matrices
    on the GPU so GMRES iterations incur zero host-to-device transfers.
    """

    is_torch_operator: bool = True

    def __init__(
        self,
        geo: dict[str, Any],
        pairs: tuple[np.ndarray, np.ndarray],
        n_atoms: int,
        tl: np.ndarray,
        tables: dict[str, Any],
        *,
        dtype: str = "complex128",
        device: str = "cuda",
    ) -> None:
        _require_torch_cuda()
        self.dtype_name, self.np_dtype, self.cplx_dtype, self.real_dtype = _torch_dtypes(dtype)
        self.device = device
        self.n_atoms = int(n_atoms)
        self.lmax = int(tables["lmax"])
        self.nL = (self.lmax + 1) ** 2

        self.W0 = torch.as_tensor(tables["W0"], device=device, dtype=self.cplx_dtype).contiguous()
        self.W0h = torch.as_tensor(tables["W0h"], device=device, dtype=self.cplx_dtype).contiguous()
        self.WQ = torch.as_tensor(tables["WQ"], device=device, dtype=self.cplx_dtype).contiguous()
        self.WQh = torch.as_tensor(tables["WQh"], device=device, dtype=self.cplx_dtype).contiguous()
        self.ls = torch.as_tensor(tables["ls"], device=device, dtype=torch.long)
        self.ms = torch.as_tensor(tables["ms"], device=device, dtype=torch.long)
        self.m_idx = self.ms + self.lmax

        A_t = torch.as_tensor(geo["A"], device=device, dtype=self.cplx_dtype).contiguous()
        p, l1 = A_t.shape[0], A_t.shape[1]
        self.n_pairs = p
        # Pre-transpose [p * (lmax+1), l', l] for single batched matmul per m-sign.
        self.A_T_bmm = A_t.reshape(p * l1, l1, l1).transpose(-1, -2).contiguous()

        self.ea = torch.as_tensor(geo["ea"], device=device, dtype=self.cplx_dtype).contiguous()
        self.eb = torch.as_tensor(geo["eb"], device=device, dtype=self.cplx_dtype).contiguous()
        self.ea_conj = torch.conj(self.ea).contiguous()
        self.eb_conj = torch.conj(self.eb).contiguous()

        self.i_idx = torch.as_tensor(pairs[0], device=device, dtype=torch.long)
        self.j_idx = torch.as_tensor(pairs[1], device=device, dtype=torch.long)

        tl_t = torch.as_tensor(tl, device=device, dtype=self.cplx_dtype)
        if tl_t.ndim == 1:
            tl_t = tl_t.unsqueeze(0).expand(self.n_atoms, self.lmax + 1).contiguous()
        self.tl = tl_t

    def _pad(self, x: Any) -> tuple[Any, bool]:
        was_1d = x.ndim == 1
        x2 = x.unsqueeze(1) if was_1d else x
        nrhs = x2.shape[1]
        x_atom = x2.reshape(self.n_atoms, self.nL, nrhs).permute(2, 0, 1)
        padded = torch.zeros(
            (nrhs, self.n_atoms, self.lmax + 1, 2 * self.lmax + 1),
            device=self.device,
            dtype=self.cplx_dtype,
        )
        padded[:, :, self.ls, self.m_idx] = x_atom
        return padded, was_1d

    def _unpad(self, padded: Any, was_1d: bool) -> Any:
        nrhs = padded.shape[0]
        flat = padded[:, :, self.ls, self.m_idx].reshape(nrhs, -1).transpose(0, 1).contiguous()
        return flat[:, 0] if was_1d else flat

    def _axial_translate(self, z_half: Any) -> Any:
        """Apply A^{|m|}_{l, l'} to z_half[nrhs, p, l', |m|] -> [nrhs, p, l, |m|]."""
        nrhs, p, l1, _ = z_half.shape
        # Permute to [p * |m|, nrhs, l']
        z_b = z_half.permute(1, 3, 0, 2).reshape(p * l1, nrhs, l1)
        out = torch.bmm(z_b, self.A_T_bmm)
        return out.reshape(p, l1, nrhs, l1).permute(2, 0, 3, 1)

    def apply_G_tensor(self, x_tensor: Any) -> Any:
        """Apply G on a CUDA tensor of shape [N*nL] or [N*nL, nrhs]."""
        x_t = x_tensor.to(device=self.device, dtype=self.cplx_dtype)
        x_pad, was_1d = self._pad(x_t)
        nrhs = x_pad.shape[0]
        L = self.lmax

        # 1. Rotate into generic frame avoiding +-z poles, then gather source atoms j.
        xj = _rot_torch(self.WQ, x_pad)[:, self.j_idx, :, :]

        # 2. Apply U^H = W0 diag(conj eb) W0^H diag(conj ea)
        z = xj * self.ea_conj[None, :, None, :]
        z = _rot_torch(self.W0h, z)
        z = z * self.eb_conj[None, :, None, :]
        z = _rot_torch(self.W0, z)

        # 3. Axial translation along z using A^{-m} = A^{m}
        z_pos = self._axial_translate(z[..., L:])
        z_neg = self._axial_translate(torch.flip(z[..., : L + 1], dims=(-1,)))
        z = torch.cat([torch.flip(z_neg[..., 1:], dims=(-1,)), z_pos], dim=-1)

        # 4. Apply U = diag(ea) W0 diag(eb) W0^H
        z = _rot_torch(self.W0h, z)
        z = z * self.eb[None, :, None, :]
        z = _rot_torch(self.W0, z)
        z = z * self.ea[None, :, None, :]

        # 5. Scatter-add onto target atoms i and rotate back to cluster frame.
        out_q = torch.zeros(
            (nrhs, self.n_atoms, L + 1, 2 * L + 1),
            device=self.device,
            dtype=self.cplx_dtype,
        )
        out_q.index_add_(1, self.i_idx, z)
        gx_pad = _rot_torch(self.WQh, out_q)
        return self._unpad(gx_pad, was_1d)

    def matvec_tensor(self, x_tensor: Any) -> Any:
        """Apply (I - T G) on a CUDA tensor of shape [N*nL] or [N*nL, nrhs]."""
        x_t = x_tensor.to(device=self.device, dtype=self.cplx_dtype)
        x_pad, was_1d = self._pad(x_t)
        nrhs = x_pad.shape[0]
        L = self.lmax

        xj = _rot_torch(self.WQ, x_pad)[:, self.j_idx, :, :]

        z = xj * self.ea_conj[None, :, None, :]
        z = _rot_torch(self.W0h, z)
        z = z * self.eb_conj[None, :, None, :]
        z = _rot_torch(self.W0, z)

        z_pos = self._axial_translate(z[..., L:])
        z_neg = self._axial_translate(torch.flip(z[..., : L + 1], dims=(-1,)))
        z = torch.cat([torch.flip(z_neg[..., 1:], dims=(-1,)), z_pos], dim=-1)

        z = _rot_torch(self.W0h, z)
        z = z * self.eb[None, :, None, :]
        z = _rot_torch(self.W0, z)
        z = z * self.ea[None, :, None, :]

        out_q = torch.zeros(
            (nrhs, self.n_atoms, L + 1, 2 * L + 1),
            device=self.device,
            dtype=self.cplx_dtype,
        )
        out_q.index_add_(1, self.i_idx, z)
        gx_pad = _rot_torch(self.WQh, out_q)

        y_pad = x_pad - self.tl[None, :, :, None] * gx_pad
        return self._unpad(y_pad, was_1d)

    def __call__(self, x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return self.matvec_tensor(x)
        x_t = torch.as_tensor(x, device=self.device, dtype=self.cplx_dtype)
        return self.matvec_tensor(x_t).detach().cpu().numpy()

    def matvec(self, x: Any) -> Any:
        return self.__call__(x)

    def apply_G(self, x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return self.apply_G_tensor(x)
        x_t = torch.as_tensor(x, device=self.device, dtype=self.cplx_dtype)
        return self.apply_G_tensor(x_t).detach().cpu().numpy()

    @classmethod
    def from_rtr_operator(
        cls,
        op: Any,
        *,
        dtype: str = "complex128",
        device: str = "cuda",
    ) -> "TorchRTROperator":
        """Build a TorchRTROperator directly from a CPU pykkr.operator.rtr.RTROperator."""
        tables = {
            "lmax": op.lmax,
            "W0": op.W0,
            "W0h": op.W0h,
            "WQ": op.WQ,
            "WQh": op.WQh,
            "ls": op.ls,
            "ms": op.ms,
        }
        return cls(op.geo, op.pairs, op.n_atoms, op.tl, tables, dtype=dtype, device=device)


def rtr_matvec_gpu(
    x: np.ndarray | Any,
    geo: dict[str, Any],
    pairs: tuple[np.ndarray, np.ndarray],
    n_atoms: int,
    tl: np.ndarray,
    tables: dict[str, Any],
    dtype: str = "complex128",
    device: str = "cuda",
) -> np.ndarray | Any:
    """Evaluate (I - T G) x on CUDA using the exact Axial R-T-R factorization.

    Returns a torch.Tensor if `x` is already a torch.Tensor, else a host NumPy array.
    """
    op = TorchRTROperator(geo, pairs, n_atoms, tl, tables, dtype=dtype, device=device)
    return op(x)


@dataclass(frozen=True)
class TorchGPUBackend(Backend):
    """GPU compute backend powered by PyTorch CUDA."""

    name: str = "gpu"
    device: str = "cuda"

    def __post_init__(self) -> None:
        _require_torch_cuda()

    def to_device(self, array: Any) -> Any:
        return torch.as_tensor(array, device=self.device)

    def to_numpy(self, array: Any) -> np.ndarray:
        if _HAS_TORCH and isinstance(array, torch.Tensor):
            return array.detach().cpu().numpy()
        return np.asarray(array)

    def dense_solve(
        self,
        A: np.ndarray,
        B: np.ndarray,
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Solve A X = B exactly on CUDA via torch.linalg.solve."""
        _, _, cplx_dtype, _ = _torch_dtypes(dtype)
        A_t = torch.as_tensor(A, device=self.device, dtype=cplx_dtype)
        B_t = torch.as_tensor(B, device=self.device, dtype=cplx_dtype)
        if A_t.ndim != 2 or A_t.shape[0] != A_t.shape[1]:
            raise ValueError(f"A must be a square 2D matrix, got shape {tuple(A_t.shape)}.")
        if B_t.ndim not in (1, 2) or B_t.shape[0] != A_t.shape[0]:
            raise ValueError(
                f"B shape {tuple(B_t.shape)} is incompatible with A shape {tuple(A_t.shape)}."
            )
        X_t = torch.linalg.solve(A_t, B_t)
        return X_t.detach().cpu().numpy()

    def gmres(
        self,
        matvec: Callable[[Any], Any],
        B: np.ndarray,
        tol: float = 1e-8,
        restart: int = 50,
        maxiter: int = 200,
        dtype: str = "complex128",
        return_info: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """Restarted Arnoldi GMRES on CUDA supporting 1D [n] or 2D [n, nrhs] RHS."""
        dtype_name, _, cplx_dtype, real_dtype = _torch_dtypes(dtype)
        B_t = torch.as_tensor(B, device=self.device, dtype=cplx_dtype)
        if B_t.ndim not in (1, 2):
            raise ValueError(f"B must be 1D or 2D, got shape {tuple(B_t.shape)}.")

        was_1d = B_t.ndim == 1
        B2 = B_t.unsqueeze(1) if was_1d else B_t
        n, nrhs = B2.shape
        X2 = torch.zeros((n, nrhs), device=self.device, dtype=cplx_dtype)
        residuals = np.zeros(nrhs, dtype=np.float64)
        histories: list[list[float]] = []
        max_iters = 0
        all_converged = True

        apply_mv = _make_torch_matvec(matvec, B2[:, 0], self.device, cplx_dtype)

        for col in range(nrhs):
            x_c, res_c, hist_c, it_c, conv_c = _gmres_single_column_gpu(
                apply_mv,
                B2[:, col],
                tol=tol,
                restart=restart,
                maxiter=maxiter,
                cplx_dtype=cplx_dtype,
                real_dtype=real_dtype,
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

        X_out = (X2[:, 0] if was_1d else X2).detach().cpu().numpy()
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
        """Evaluate (I - T G) x on CUDA using the exact Axial R-T-R factorization."""
        return rtr_matvec_gpu(x, geo, pairs, n_atoms, tl, tables, dtype=dtype, device=self.device)

    def far_field_project(
        self,
        X_atoms: np.ndarray,
        Yk: np.ndarray,
        phases: np.ndarray,
        att: np.ndarray,
        t0_lf: np.ndarray,
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Project atom wavefield amplitudes to detector directions on CUDA."""
        _, _, cplx_dtype, _ = _torch_dtypes(dtype)
        X = torch.as_tensor(X_atoms, device=self.device, dtype=cplx_dtype)   # [N, nL, nch]
        Y = torch.as_tensor(Yk, device=self.device, dtype=cplx_dtype)        # [nd, nL]
        P = torch.as_tensor(phases, device=self.device, dtype=cplx_dtype)    # [nd, N]
        A = torch.as_tensor(att, device=self.device, dtype=cplx_dtype)       # [nd, N]
        t0 = torch.as_tensor(t0_lf, device=self.device, dtype=cplx_dtype)    # [nch]

        W = A * P
        nd, n_atoms, nch = Y.shape[0], X.shape[0], X.shape[2]
        nL = X.shape[1]
        X_flat = X.permute(1, 0, 2).reshape(nL, n_atoms * nch)
        D = torch.empty((nd, nch), device=self.device, dtype=cplx_dtype)
        chunk = max(1, min(nd, (16 * 1024 * 1024) // max(1, n_atoms * nch)))
        for start in range(0, nd, chunk):
            stop = min(nd, start + chunk)
            proj = torch.matmul(Y[start:stop], X_flat).reshape(stop - start, n_atoms, nch)
            D[start:stop] = torch.sum(W[start:stop].unsqueeze(-1) * proj, dim=1)
        return (D * t0.unsqueeze(0)).detach().cpu().numpy()

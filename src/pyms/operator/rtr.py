"""Exact matrix-free Axial Rotation-Translation (R-T-R) operator in pure NumPy.

For a bond vector ``R = R_i - R_j`` with spherical angles ``(beta, alpha)``, the
exact free-electron propagator block factors as

.. math::

    G(\\mathbf{R}) = W(\\mathbf{Q})^\\dagger \\, U \\, A(r) \\, U^\\dagger \\, W(\\mathbf{Q}),
    \\qquad U = W(R_z(\\alpha) R_y(\\beta)),

where ``W(R_y(\\beta)) = W_0 \\operatorname{diag}(e^{-im\\beta}) W_0^\\dagger`` with
``W_0 = W(R_x(-\\pi/2))``, and ``A(r) = G(r\\hat{\\mathbf{z}})`` is block-diagonal in
the azimuthal quantum number ``m`` (with ``A^{-m} = A^m``).

Pre-rotating all bonds into a fixed generic orthogonal frame ``FRAME_Q`` keeps
every bond away from the ``+-z`` poles, so bonds along ``+z`` and ``-z`` work
without coordinate singularities or special cases.

Cost per atom pair per matrix-vector product is ``O(lmax^3)`` instead of
``O(lmax^4)`` for the dense Gaunt-sum propagator.
"""

from __future__ import annotations

from functools import lru_cache
from math import pi, sqrt

import numpy as np

from .gfun import gaunt, hankel1, lm_index, ylm


def rot_x(theta: float) -> np.ndarray:
    """3x3 right-handed rotation matrix about the x-axis by ``theta`` radians."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_z(theta: float) -> np.ndarray:
    """3x3 right-handed rotation matrix about the z-axis by ``theta`` radians."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# Fixed generic rotation frame: crystallographic bonds along +/-x, +/-y, +/-z
# never lie on its poles, keeping (alpha, beta) smooth everywhere.
FRAME_Q: np.ndarray = rot_z(0.4123) @ rot_x(0.7311) @ rot_z(1.1291)


def wigner_quad(lmax: int, Q: np.ndarray) -> np.ndarray:
    """Compute Wigner rotation matrices ``W(Q)_{m m'} = int Y*_lm(v) Y_lm'(Q^-1 v) dOmega``.

    Uses exact Gauss-Legendre + uniform azimuthal quadrature (exact for degree
    ``<= 2 * lmax``). Returned array is padded to shape
    ``[lmax + 1, 2 * lmax + 1, 2 * lmax + 1]`` with index ``m + lmax``.
    """
    Q_arr = np.asarray(Q, dtype=np.float64)
    n = 2 * lmax + 2
    x, w = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2 * n) * pi / n
    X, P = np.meshgrid(x, phi, indexing="ij")
    wt = (w[:, None] * np.ones_like(P)) * (pi / n)
    s = np.sqrt(np.maximum(1.0 - X * X, 0.0))
    v = np.stack([s * np.cos(P), s * np.sin(P), X], axis=-1)
    vq = v @ Q_arr                                  # rows: (Q^T v)^T = Q^-1 v

    Y = ylm(lmax, v)
    Yq = ylm(lmax, vq)
    W = np.zeros((lmax + 1, 2 * lmax + 1, 2 * lmax + 1), dtype=np.complex128)
    for l in range(lmax + 1):
        idx = np.arange(l * l, (l + 1) ** 2)
        blk = np.einsum("ab,abm,abn->mn", wt, np.conj(Y[..., idx]), Yq[..., idx])
        W[l, lmax - l:lmax + l + 1, lmax - l:lmax + l + 1] = blk
    return W


@lru_cache(maxsize=None)
def w0_matrix(lmax: int) -> np.ndarray:
    """Cached ``W(R_x(-pi/2))`` per ``l``, padded to ``[lmax+1, 2*lmax+1, 2*lmax+1]``."""
    return wigner_quad(int(lmax), rot_x(-0.5 * pi))


@lru_cache(maxsize=None)
def frame_matrix(lmax: int) -> np.ndarray:
    """Cached ``W(FRAME_Q)`` per ``l``, padded to ``[lmax+1, 2*lmax+1, 2*lmax+1]``."""
    return wigner_quad(int(lmax), FRAME_Q)


@lru_cache(maxsize=None)
def axial_table(lmax: int) -> np.ndarray:
    """Cached table ``C[m + lmax, l, l', l'']`` so ``A^m_{l l'}(r) = sum_{l''} C h_{l''}(kr)``.

    Shape is ``[2 * lmax + 1, lmax + 1, lmax + 1, 2 * lmax + 1]``, complex128.
    """
    lmax = int(lmax)
    C = np.zeros((2 * lmax + 1, lmax + 1, lmax + 1, 2 * lmax + 1), dtype=np.complex128)
    for m in range(-lmax, lmax + 1):
        for l in range(abs(m), lmax + 1):
            for lp in range(abs(m), lmax + 1):
                for lpp in range(abs(l - lp), l + lp + 1, 2):
                    g = ((-1) ** m) * gaunt(lp, m, l, -m, lpp, 0)
                    if g == 0.0:
                        continue
                    y0 = sqrt((2 * lpp + 1) / (4.0 * pi))
                    C[m + lmax, l, lp, lpp] = 4.0 * pi * 1j * (1j ** lpp) * y0 * g
    return C


def pair_list(n_atoms: int) -> tuple[np.ndarray, np.ndarray]:
    """Return all directed off-diagonal pair indices ``(i, j)`` of shape ``[N*(N-1)]``."""
    i, j = np.where(~np.eye(int(n_atoms), dtype=bool))
    return i.astype(np.int64), j.astype(np.int64)


def taper(r: np.ndarray, rc: float | None, width: float) -> np.ndarray:
    """C^2 smooth cutoff switch: 1 for ``r < rc - width``, 0 for ``r > rc``."""
    if rc is None:
        return np.ones_like(r, dtype=np.float64)
    s = np.clip((rc - r) / width, 0.0, 1.0)
    return s ** 3 * (10.0 - 15.0 * s + 6.0 * s ** 2)


def _rot_single(W: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Apply block-diagonal Wigner rotation ``W[l, a, b]`` to ``z[..., l, b]``."""
    return np.einsum("lab,...lb->...la", W, z)


def _eval_axial_blocks(
    r: np.ndarray,
    k: complex,
    lmax: int,
    C_pos: np.ndarray,
    damping: str,
    rc: float | None = None,
    width: float = 1.0,
) -> np.ndarray:
    """Evaluate axial propagator blocks ``A[p, |m|, l, l']`` for bond lengths ``r[p]``."""
    kc = complex(k)
    if damping == "complex":
        h = hankel1(2 * lmax, kc * r)
    elif damping == "msspec":
        h = hankel1(2 * lmax, kc.real * r) * np.exp(-kc.imag * r)[:, None]
    else:
        raise ValueError(f"Unknown damping mode {damping!r}; expected 'complex' or 'msspec'.")
    A = np.einsum("mabn,pn->pmab", C_pos, h)
    if rc is not None:
        A = A * taper(r, rc, width)[:, None, None, None]
    return A


class RTROperator:
    """Exact matrix-free Axial Rotation-Translation operator for ``A = I - T G``.

    Supports two initialization modes:

    1. **Geometry mode** (for direct :meth:`apply_G`, :meth:`apply_TG`, :meth:`matvec`)::

           op = RTROperator(pos, tl, k, lmax, damping="complex")
           y = op.matvec(x)

    2. **Table-only mode** (reusable Wigner/Gaunt tables, e.g. for GPU backends)::

           op = RTROperator(lmax=lmax, damping="complex")
           geo = op.build_geometry(pos, k)
    """

    def __init__(
        self,
        pos: np.ndarray | None = None,
        tl: np.ndarray | None = None,
        k: complex | None = None,
        lmax: int = 0,
        *,
        damping: str = "complex",
        rc: float | None = None,
        width: float = 1.0,
    ) -> None:
        if not (isinstance(lmax, (int, np.integer)) and int(lmax) >= 0):
            raise ValueError(f"lmax must be a non-negative integer, got {lmax!r}.")
        if damping not in ("complex", "msspec"):
            raise ValueError(f"Unknown damping mode {damping!r}; expected 'complex' or 'msspec'.")

        self.lmax: int = int(lmax)
        self.nL: int = (self.lmax + 1) ** 2
        self.damping: str = damping
        self.rc: float | None = rc
        self.width: float = float(width)

        # Cached rotation and axial tables (exposed as NumPy arrays for GPU backend reuse).
        self.W0: np.ndarray = w0_matrix(self.lmax)
        self.W0h: np.ndarray = np.conj(self.W0).transpose(0, 2, 1).copy()
        self.Q: np.ndarray = FRAME_Q.copy()
        self.WQ: np.ndarray = frame_matrix(self.lmax)
        self.WQh: np.ndarray = np.conj(self.WQ).transpose(0, 2, 1).copy()
        self.C: np.ndarray = axial_table(self.lmax)
        self.mvec: np.ndarray = np.arange(-self.lmax, self.lmax + 1, dtype=np.int64)
        self.ls, self.ms = lm_index(self.lmax)

        # Geometry-dependent state (None in table-only mode).
        self.pairs: tuple[np.ndarray, np.ndarray] | None = None
        self.n_atoms: int | None = None
        self.tl: np.ndarray | None = None
        self.geo: dict[str, np.ndarray] | None = None

        if pos is not None or tl is not None or k is not None:
            if pos is None or tl is None or k is None:
                raise ValueError("Provide all three of (pos, tl, k), or none for table-only mode.")
            pos_arr = np.asarray(pos, dtype=np.float64)
            if pos_arr.ndim != 2 or pos_arr.shape[1] != 3:
                raise ValueError(f"pos must have shape [N, 3], got {pos_arr.shape}.")
            N = pos_arr.shape[0]
            tl_arr = np.asarray(tl, dtype=np.complex128)
            if tl_arr.ndim == 1:
                if tl_arr.shape != (self.lmax + 1,):
                    raise ValueError(
                        f"Expected tl of shape [{self.lmax + 1}] or [{N}, {self.lmax + 1}], got {tl_arr.shape}."
                    )
                tl_arr = np.broadcast_to(tl_arr[None, :], (N, self.lmax + 1)).copy()
            elif tl_arr.shape != (N, self.lmax + 1):
                raise ValueError(
                    f"Expected tl of shape [{N}, {self.lmax + 1}], got {tl_arr.shape}."
                )
            self.n_atoms = N
            self.tl = tl_arr
            self.pairs = pair_list(N)
            self.geo = self.build_geometry(pos_arr, k, self.pairs)

    def tables(self) -> dict[str, np.ndarray]:
        """Return a dict of cached NumPy arrays suitable for backend reuse."""
        return {
            "W0": self.W0,
            "W0h": self.W0h,
            "Q": self.Q,
            "WQ": self.WQ,
            "WQh": self.WQh,
            "C": self.C,
            "mvec": self.mvec,
            "ls": self.ls,
            "ms": self.ms,
        }

    def build_geometry(
        self,
        pos: np.ndarray,
        k: complex,
        pairs: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Precompute bond-dependent axial blocks and Euler phase factors.

        Returns
        -------
        dict[str, np.ndarray]
            ``{'A': [p, lmax+1, lmax+1, lmax+1], 'ea': [p, 2*lmax+1], 'eb': [p, 2*lmax+1]}``,
            all ``complex128``.
        """
        pos_arr = np.asarray(pos, dtype=np.float64)
        if pairs is None:
            pairs = pair_list(pos_arr.shape[0])
        i, j = pairs
        L = self.lmax
        if len(i) == 0:
            return {
                "A": np.zeros((0, L + 1, L + 1, L + 1), dtype=np.complex128),
                "ea": np.zeros((0, 2 * L + 1), dtype=np.complex128),
                "eb": np.zeros((0, 2 * L + 1), dtype=np.complex128),
            }
        R = (pos_arr[i] - pos_arr[j]) @ self.Q.T         # rotate bonds into generic frame
        r = np.linalg.norm(R, axis=1)
        if np.any(r == 0.0):
            raise ValueError("Bond vector length r must be strictly positive (distinct atom positions).")
        rho = np.hypot(R[:, 0], R[:, 1])
        beta = np.arctan2(rho, R[:, 2])
        alpha = np.arctan2(R[:, 1], R[:, 0])

        A = _eval_axial_blocks(r, k, L, self.C[L:], self.damping, rc=self.rc, width=self.width)
        ea = np.exp(-1j * self.mvec[None, :] * alpha[:, None])
        eb = np.exp(-1j * self.mvec[None, :] * beta[:, None])
        return {"A": A, "ea": ea, "eb": eb}

    def to_pad(self, v: np.ndarray, n_atoms: int | None = None) -> np.ndarray:
        """Convert flat vector ``[N*nL]`` -> ``[N, lmax+1, 2*lmax+1]`` or
        batch ``[N*nL, nrhs]`` -> ``[nrhs, N, lmax+1, 2*lmax+1]``.
        """
        arr = np.asarray(v, dtype=np.complex128)
        if n_atoms is None:
            if self.n_atoms is not None:
                n_atoms = self.n_atoms
            else:
                if arr.shape[0] % self.nL != 0:
                    raise ValueError(f"First dimension {arr.shape[0]} not divisible by nL={self.nL}.")
                n_atoms = arr.shape[0] // self.nL
        L = self.lmax
        if arr.ndim == 1:
            if arr.shape != (n_atoms * self.nL,):
                raise ValueError(f"Expected shape [{n_atoms * self.nL}], got {arr.shape}.")
            out = np.zeros((n_atoms, L + 1, 2 * L + 1), dtype=np.complex128)
            out[:, self.ls, self.ms + L] = arr.reshape(n_atoms, self.nL)
            return out
        if arr.ndim == 2:
            if arr.shape[0] != n_atoms * self.nL:
                raise ValueError(f"Expected shape [{n_atoms * self.nL}, nrhs], got {arr.shape}.")
            nrhs = arr.shape[1]
            out = np.zeros((nrhs, n_atoms, L + 1, 2 * L + 1), dtype=np.complex128)
            out[:, :, self.ls, self.ms + L] = arr.reshape(n_atoms, self.nL, nrhs).transpose(2, 0, 1)
            return out
        raise ValueError(f"Expected 1D or 2D array, got {arr.ndim}D array with shape {arr.shape}.")

    def from_pad(self, x: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`to_pad`."""
        L = self.lmax
        if x.ndim == 3:
            return x[:, self.ls, self.ms + L].reshape(-1)
        if x.ndim == 4:
            # [nrhs, N, l, m] -> [N, nL, nrhs] -> [N*nL, nrhs]
            return x[:, :, self.ls, self.ms + L].transpose(1, 2, 0).reshape(-1, x.shape[0])
        raise ValueError(f"Expected 3D or 4D padded array, got shape {x.shape}.")

    def _require_geometry(self) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray], int, np.ndarray]:
        if self.geo is None or self.pairs is None or self.n_atoms is None or self.tl is None:
            raise RuntimeError(
                "RTROperator was initialized in table-only mode. "
                "Pass (pos, tl, k, lmax) to call apply_G / apply_TG / matvec."
            )
        return self.geo, self.pairs, self.n_atoms, self.tl

    def _apply_G_pad(self, x_pad: np.ndarray) -> np.ndarray:
        """Apply ``G`` to padded array ``[nrhs, N, lmax+1, 2*lmax+1]``."""
        geo, (i, j), n_atoms, _ = self._require_geometry()
        nrhs = x_pad.shape[0]
        L = self.lmax
        if len(i) == 0:
            return np.zeros_like(x_pad)

        # Rotate into the generic frame once per atom.
        x_q = _rot_single(self.WQ, x_pad)                # [nrhs, N, l, m]
        xj = x_q[:, j, :, :]                              # [nrhs, p, l, m]

        # U^H x = W0 diag(conj eb) W0^H diag(conj ea) x
        z = xj * np.conj(geo["ea"])[None, :, None, :]
        z = _rot_single(self.W0h, z)
        z = z * np.conj(geo["eb"])[None, :, None, :]
        z = _rot_single(self.W0, z)

        # Translate along local z: A^{-m} = A^m, so fold m >= 0 and m <= 0 together.
        # z_pos: m = 0..L; z_neg: m = 0, -1, ..., -L (reversed).
        z_pos = z[:, :, :, L:].transpose(0, 1, 3, 2)      # [nrhs, p, |m|, l']
        z_neg = z[:, :, :, L::-1].transpose(0, 1, 3, 2)   # [nrhs, p, |m|, l']
        A = geo["A"]                                      # [p, |m|, l, l']
        z_pos = np.einsum("pmab,rpmb->rpma", A, z_pos)
        z_neg = np.einsum("pmab,rpmb->rpma", A, z_neg)
        z = np.concatenate(
            [z_neg[:, :, L:0:-1, :].transpose(0, 1, 3, 2), z_pos.transpose(0, 1, 3, 2)],
            axis=-1,
        )                                                 # [nrhs, p, l, m]

        # U z = diag(ea) W0 diag(eb) W0^H z
        z = _rot_single(self.W0h, z)
        z = z * geo["eb"][None, :, None, :]
        z = _rot_single(self.W0, z)
        z = z * geo["ea"][None, :, None, :]

        # Scatter-add contributions from all neighbors j into receiving atom i.
        acc = np.zeros((nrhs, n_atoms, L + 1, 2 * L + 1), dtype=np.complex128)
        np.add.at(acc, (slice(None), i), z)
        return _rot_single(self.WQh, acc)

    def apply_G(self, x: np.ndarray) -> np.ndarray:
        """Apply ``G`` to flat vector ``[N*nL]`` or batch ``[N*nL, nrhs]``."""
        arr = np.asarray(x, dtype=np.complex128)
        is_1d = arr.ndim == 1
        x_pad = self.to_pad(arr)
        if is_1d:
            x_pad = x_pad[None, ...]
        y_pad = self._apply_G_pad(x_pad)
        if is_1d:
            y_pad = y_pad[0]
        return self.from_pad(y_pad)

    def apply_TG(self, x: np.ndarray) -> np.ndarray:
        """Apply ``T G`` to flat vector ``[N*nL]`` or batch ``[N*nL, nrhs]``."""
        _, _, _, tl = self._require_geometry()
        arr = np.asarray(x, dtype=np.complex128)
        is_1d = arr.ndim == 1
        x_pad = self.to_pad(arr)
        if is_1d:
            x_pad = x_pad[None, ...]
        y_pad = tl[None, :, :, None] * self._apply_G_pad(x_pad)
        if is_1d:
            y_pad = y_pad[0]
        return self.from_pad(y_pad)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply ``A = I - T G`` to flat vector ``[N*nL]`` or batch ``[N*nL, nrhs]``."""
        arr = np.asarray(x, dtype=np.complex128)
        return arr - self.apply_TG(arr)

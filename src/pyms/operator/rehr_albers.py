"""Separable Rehr-Albers propagator factorization (orders ``N_RA = 1..6`` and beyond).

In the axial frame along the bond vector ``R = r * z^``, the exact free-electron
propagator block ``A^m_{l l'}(r)`` decays rapidly with azimuthal index ``|m|`` and
radial curvature order ``nu`` as ``O((1 / kr)^{|m| + 2*nu})``.

Keeping only the triangular set of separable modes with ``|m| + 2 * nu < order``
gives the classic Rehr-Albers (1990) mode count independent of ``lmax``:

* ``order = 1``: ``Q =  1`` mode  (``m = 0, nu = 0`` — exact curved-wave monopole)
* ``order = 2``: ``Q =  3`` modes (``+ m = +/-1, nu = 0``)
* ``order = 3``: ``Q =  6`` modes (``+ (0,1), (+/-2,0)`` — standard FEFF/MsSpec workhorse)
* ``order = 4``: ``Q = 10`` modes
* ``order = 5``: ``Q = 15`` modes
* ``order = 6``: ``Q = 21`` modes

For ``m = 0``, the module also provides the exact closed-form Bessel-polynomial
derivative factors :func:`ra_bessel_poly` and :func:`ra_m0_gamma` from
Rehr & Albers, *Phys. Rev. B* **41**, 8139 (1990):

.. math::

    A^0_{\\ell\\ell'}(\\rho) = \\sqrt{(2\\ell+1)(2\\ell'+1)} \\frac{e^{i\\rho}}{\\rho}
    \\sum_{\\nu=0}^{\\min(\\ell,\\ell')} \\gamma^0_{\\ell,\\nu}(z) \\, \\gamma^0_{\\ell',\\nu}(z),
    \\qquad z = \\frac{i}{\\rho},
    \\quad \\gamma^0_{\\ell,\\nu}(z) = \\frac{z^\\nu}{\\nu!} \\frac{d^\\nu c_\\ell(z)}{dz^\\nu}.

For general ``m >= 0`` and complex wavenumber ``k``, the triangular mode truncation
uses the optimal low-rank factorization (via SVD) of each axial block ``A^m(r)``,
retaining ``K_m = (order - 1 - m) // 2 + 1`` modes for ``m < order``. This matches
the exact triangular rank ``Q = order*(order+1)/2``, exhibits asymptotic error
``O((kr)^{-order})`` as ``|kr|`` grows, and becomes exact to machine precision when
``order >= 2 * lmax + 1``.
"""

from __future__ import annotations

from math import comb, factorial, sqrt

import numpy as np

from .rtr import (
    FRAME_Q,
    axial_table,
    frame_matrix,
    lm_index,
    pair_list,
    rot_x,
    rot_z,
    taper,
    w0_matrix,
    wigner_quad,
    _eval_axial_blocks,
    _rot_single,
)


def ra_bessel_poly(l: int, z: complex | np.ndarray) -> complex | np.ndarray:
    """Evaluate the Rehr-Albers Bessel polynomial ``c_l(z)`` for ``z = i / (k * r)``.

    Satisfies ``h_l^(1)(rho) = (-i)^{l+1} (exp(i*rho) / rho) * c_l(i / rho)``
    with ``c_0(z) = 1``, ``c_1(z) = 1 + z``, and ``c_2(z) = 1 + 3*z + 3*z^2``.
    """
    if not (isinstance(l, (int, np.integer)) and int(l) >= 0):
        raise ValueError(f"l must be a non-negative integer, got {l!r}.")
    l = int(l)
    zc = np.asarray(z, dtype=np.complex128)
    out = np.zeros_like(zc, dtype=np.complex128)
    for k in range(l + 1):
        coef = factorial(l + k) / (factorial(k) * factorial(l - k) * (2 ** k))
        out = out + coef * (zc ** k)
    return complex(out) if np.ndim(z) == 0 else out


def ra_m0_gamma(l: int, nu: int, z: complex | np.ndarray) -> complex | np.ndarray:
    """Exact ``m = 0`` Rehr-Albers factor ``gamma^0_{l, nu}(z) = (z^nu / nu!) d^nu c_l / dz^nu``.

    For ``m = 0``, the axial propagator satisfies the exact identity::

        A^0_{l, l'}(rho) = sqrt((2*l+1)*(2*l'+1)) * (exp(i*rho)/rho)
                           * sum_{nu=0}^{min(l, l')} ra_m0_gamma(l, nu, z) * ra_m0_gamma(l', nu, z)
    """
    if nu < 0 or nu > l:
        return 0.0j if np.ndim(z) == 0 else np.zeros_like(np.asarray(z, dtype=np.complex128))
    zc = np.asarray(z, dtype=np.complex128)
    out = np.zeros_like(zc, dtype=np.complex128)
    for k in range(nu, l + 1):
        coef = comb(k, nu) * factorial(l + k) / (factorial(k) * factorial(l - k) * (2 ** k))
        out = out + coef * (zc ** k)
    return complex(out) if np.ndim(z) == 0 else out


def ra_mode_count(order: int, lmax: int | None = None) -> int:
    """Total number of separable ``(m, nu)`` modes retained at Rehr-Albers ``order``."""
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order!r}.")
    max_m = order - 1 if lmax is None else min(order - 1, lmax)
    total = 0
    for m in range(max_m + 1):
        km = (order - 1 - m) // 2 + 1
        if lmax is not None:
            km = min(km, lmax - m + 1)
        total += km * (1 if m == 0 else 2)
    return total


def _truncate_axial_blocks(A_full: np.ndarray, order: int) -> np.ndarray:
    """Apply the triangular Rehr-Albers mode truncation to ``A_full[p, |m|, l, l']``.

    For each ``m = 0..lmax``, retains ``K_m = (order - 1 - m) // 2 + 1`` leading
    separable modes (``0`` if ``m >= order``) via truncated SVD on the active
    subblock ``A^m[m:, m:]``.
    """
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order!r}.")
    p_count, n_m, _, _ = A_full.shape
    lmax = n_m - 1
    out = np.zeros_like(A_full)
    for m in range(min(order, lmax + 1)):
        km = (order - 1 - m) // 2 + 1
        block = A_full[:, m, m:, m:]                        # [p, d, d]
        dim = block.shape[-1]
        if km >= dim:
            out[:, m, m:, m:] = block
        else:
            u, s, vh = np.linalg.svd(block, full_matrices=False)
            u_k = u[:, :, :km] * s[:, None, :km]
            out[:, m, m:, m:] = u_k @ vh[:, :km, :]
    return out


def rehr_albers_block(
    R: np.ndarray,
    k: complex,
    lmax: int,
    order: int = 3,
    damping: str = "complex",
) -> np.ndarray:
    """Compute the separable Rehr-Albers approximation to ``G(R)``.

    Parameters
    ----------
    R:
        Bond vector(s) in bohr, shape ``[3]`` or ``[p, 3]``.
    k:
        Complex wavenumber in bohr``^-1``.
    lmax:
        Maximum angular momentum quantum number.
    order:
        Rehr-Albers truncation order (standard pedagogical range ``1..6``; larger
        values continue converging until exact at ``order >= 2 * lmax + 1``).
    damping:
        ``"complex"`` or ``"msspec"``.

    Returns
    -------
    np.ndarray
        Complex128 array of shape ``[nL, nL]`` if ``R.ndim == 1``, else ``[p, nL, nL]``.
    """
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order!r}.")
    R_arr = np.asarray(R, dtype=np.float64)
    is_1d = R_arr.ndim == 1
    if is_1d:
        if R_arr.shape != (3,):
            raise ValueError(f"Expected bond vector of shape [3], got {R_arr.shape}.")
        R_arr = R_arr[None, :]
    elif R_arr.ndim != 2 or R_arr.shape[1] != 3:
        raise ValueError(f"Expected R of shape [3] or [p, 3], got {R_arr.shape}.")

    r = np.linalg.norm(R_arr, axis=1)
    if np.any(r == 0.0):
        raise ValueError("Bond vector length r must be strictly positive (G_{ii} = 0).")

    L = int(lmax)
    nL = (L + 1) ** 2
    C_pos = axial_table(L)[L:]
    A_full = _eval_axial_blocks(r, k, L, C_pos, damping)
    A_ra = _truncate_axial_blocks(A_full, int(order))

    # Rotate each truncated axial block back into the lab frame via the pole-safe generic frame.
    R_q = R_arr @ FRAME_Q.T
    rho = np.hypot(R_q[:, 0], R_q[:, 1])
    beta = np.arctan2(rho, R_q[:, 2])
    alpha = np.arctan2(R_q[:, 1], R_q[:, 0])

    W0 = w0_matrix(L)
    W0h = np.conj(W0).transpose(0, 2, 1)
    WQ = frame_matrix(L)
    WQh = np.conj(WQ).transpose(0, 2, 1)
    mvec = np.arange(-L, L + 1, dtype=np.int64)
    ls, ms = lm_index(L)

    p_count = len(R_arr)
    ea = np.exp(-1j * mvec[None, :] * alpha[:, None])
    eb = np.exp(-1j * mvec[None, :] * beta[:, None])

    # Build dense [p, nL, nL] by applying G_RA to the identity matrix in the padded basis.
    blocks = np.zeros((p_count, nL, nL), dtype=np.complex128)
    for col in range(nL):
        lc, mc = int(ls[col]), int(ms[col])
        x_pad = np.zeros((p_count, L + 1, 2 * L + 1), dtype=np.complex128)
        x_pad[:, lc, mc + L] = 1.0
        # W(Q) x
        z = _rot_single(WQ, x_pad)
        # U^H z
        z = z * np.conj(ea)[:, None, :]
        z = _rot_single(W0h, z)
        z = z * np.conj(eb)[:, None, :]
        z = _rot_single(W0, z)
        # Axial truncated translation
        z_pos = z[:, :, L:].transpose(0, 2, 1)
        z_neg = z[:, :, L::-1].transpose(0, 2, 1)
        z_pos = np.einsum("pmab,pmb->pma", A_ra, z_pos)
        z_neg = np.einsum("pmab,pmb->pma", A_ra, z_neg)
        z = np.concatenate(
            [z_neg[:, L:0:-1, :].transpose(0, 2, 1), z_pos.transpose(0, 2, 1)],
            axis=-1,
        )
        # U z
        z = _rot_single(W0h, z)
        z = z * eb[:, None, :]
        z = _rot_single(W0, z)
        z = z * ea[:, None, :]
        # W(Q)^H z
        z = _rot_single(WQh, z)
        blocks[:, :, col] = z[:, ls, ms + L]

    return blocks[0] if is_1d else blocks


class RehrAlbersOperator:
    """Matrix-free Rehr-Albers operator for ``A = I - T G_RA`` (same interface as :class:`RTROperator`)."""

    def __init__(
        self,
        pos: np.ndarray,
        tl: np.ndarray,
        k: complex,
        lmax: int,
        *,
        order: int = 3,
        damping: str = "complex",
        rc: float | None = None,
        width: float = 1.0,
    ) -> None:
        if not (isinstance(lmax, (int, np.integer)) and int(lmax) >= 0):
            raise ValueError(f"lmax must be a non-negative integer, got {lmax!r}.")
        if order < 1:
            raise ValueError(f"order must be >= 1, got {order!r}.")
        if damping not in ("complex", "msspec"):
            raise ValueError(f"Unknown damping mode {damping!r}; expected 'complex' or 'msspec'.")

        pos_arr = np.asarray(pos, dtype=np.float64)
        if pos_arr.ndim != 2 or pos_arr.shape[1] != 3:
            raise ValueError(f"pos must have shape [N, 3], got {pos_arr.shape}.")
        N = pos_arr.shape[0]
        L = int(lmax)
        tl_arr = np.asarray(tl, dtype=np.complex128)
        if tl_arr.ndim == 1:
            if tl_arr.shape != (L + 1,):
                raise ValueError(
                    f"Expected tl of shape [{L + 1}] or [{N}, {L + 1}], got {tl_arr.shape}."
                )
            tl_arr = np.broadcast_to(tl_arr[None, :], (N, L + 1)).copy()
        elif tl_arr.shape != (N, L + 1):
            raise ValueError(f"Expected tl of shape [{N}, {L + 1}], got {tl_arr.shape}.")

        self.lmax: int = L
        self.nL: int = (L + 1) ** 2
        self.order: int = int(order)
        self.damping: str = damping
        self.rc: float | None = rc
        self.width: float = float(width)
        self.n_atoms: int = N
        self.tl: np.ndarray = tl_arr
        self.mode_count: int = ra_mode_count(self.order, L)

        self.W0 = w0_matrix(L)
        self.W0h = np.conj(self.W0).transpose(0, 2, 1).copy()
        self.Q = FRAME_Q.copy()
        self.WQ = frame_matrix(L)
        self.WQh = np.conj(self.WQ).transpose(0, 2, 1).copy()
        self.mvec = np.arange(-L, L + 1, dtype=np.int64)
        self.ls, self.ms = lm_index(L)
        self.pairs = pair_list(N)

        i, j = self.pairs
        if len(i) == 0:
            self.geo = {
                "A": np.zeros((0, L + 1, L + 1, L + 1), dtype=np.complex128),
                "ea": np.zeros((0, 2 * L + 1), dtype=np.complex128),
                "eb": np.zeros((0, 2 * L + 1), dtype=np.complex128),
            }
        else:
            R_q = (pos_arr[i] - pos_arr[j]) @ self.Q.T
            r = np.linalg.norm(R_q, axis=1)
            if np.any(r == 0.0):
                raise ValueError("Bond vector length r must be strictly positive (distinct atom positions).")
            rho = np.hypot(R_q[:, 0], R_q[:, 1])
            beta = np.arctan2(rho, R_q[:, 2])
            alpha = np.arctan2(R_q[:, 1], R_q[:, 0])
            C_pos = axial_table(L)[L:]
            A_full = _eval_axial_blocks(r, k, L, C_pos, damping, rc=rc, width=width)
            A_ra = _truncate_axial_blocks(A_full, self.order)
            ea = np.exp(-1j * self.mvec[None, :] * alpha[:, None])
            eb = np.exp(-1j * self.mvec[None, :] * beta[:, None])
            self.geo = {"A": A_ra, "ea": ea, "eb": eb}

    def _to_pad(self, v: np.ndarray) -> tuple[np.ndarray, bool]:
        arr = np.asarray(v, dtype=np.complex128)
        L = self.lmax
        if arr.ndim == 1:
            if arr.shape != (self.n_atoms * self.nL,):
                raise ValueError(f"Expected shape [{self.n_atoms * self.nL}], got {arr.shape}.")
            out = np.zeros((1, self.n_atoms, L + 1, 2 * L + 1), dtype=np.complex128)
            out[:, :, self.ls, self.ms + L] = arr.reshape(1, self.n_atoms, self.nL)
            return out, True
        if arr.ndim == 2:
            if arr.shape[0] != self.n_atoms * self.nL:
                raise ValueError(f"Expected shape [{self.n_atoms * self.nL}, nrhs], got {arr.shape}.")
            nrhs = arr.shape[1]
            out = np.zeros((nrhs, self.n_atoms, L + 1, 2 * L + 1), dtype=np.complex128)
            out[:, :, self.ls, self.ms + L] = arr.reshape(self.n_atoms, self.nL, nrhs).transpose(2, 0, 1)
            return out, False
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")

    def _from_pad(self, x: np.ndarray, is_1d: bool) -> np.ndarray:
        L = self.lmax
        if is_1d:
            return x[:, :, self.ls, self.ms + L][0].reshape(-1)
        return x[:, :, self.ls, self.ms + L].transpose(1, 2, 0).reshape(-1, x.shape[0])

    def _apply_G_pad(self, x_pad: np.ndarray) -> np.ndarray:
        i, j = self.pairs
        if len(i) == 0:
            return np.zeros_like(x_pad)
        nrhs = x_pad.shape[0]
        L = self.lmax
        geo = self.geo

        x_q = _rot_single(self.WQ, x_pad)
        z = x_q[:, j, :, :]
        z = z * np.conj(geo["ea"])[None, :, None, :]
        z = _rot_single(self.W0h, z)
        z = z * np.conj(geo["eb"])[None, :, None, :]
        z = _rot_single(self.W0, z)

        z_pos = z[:, :, :, L:].transpose(0, 1, 3, 2)
        z_neg = z[:, :, :, L::-1].transpose(0, 1, 3, 2)
        A = geo["A"]
        z_pos = np.einsum("pmab,rpmb->rpma", A, z_pos)
        z_neg = np.einsum("pmab,rpmb->rpma", A, z_neg)
        z = np.concatenate(
            [z_neg[:, :, L:0:-1, :].transpose(0, 1, 3, 2), z_pos.transpose(0, 1, 3, 2)],
            axis=-1,
        )

        z = _rot_single(self.W0h, z)
        z = z * geo["eb"][None, :, None, :]
        z = _rot_single(self.W0, z)
        z = z * geo["ea"][None, :, None, :]

        acc = np.zeros((nrhs, self.n_atoms, L + 1, 2 * L + 1), dtype=np.complex128)
        np.add.at(acc, (slice(None), i), z)
        return _rot_single(self.WQh, acc)

    def apply_G(self, x: np.ndarray) -> np.ndarray:
        """Apply ``G_RA`` to flat vector ``[N*nL]`` or batch ``[N*nL, nrhs]``."""
        x_pad, is_1d = self._to_pad(x)
        return self._from_pad(self._apply_G_pad(x_pad), is_1d)

    def apply_TG(self, x: np.ndarray) -> np.ndarray:
        """Apply ``T G_RA`` to flat vector ``[N*nL]`` or batch ``[N*nL, nrhs]``."""
        x_pad, is_1d = self._to_pad(x)
        return self._from_pad(self.tl[None, :, :, None] * self._apply_G_pad(x_pad), is_1d)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply ``(I - T G_RA)`` to flat vector ``[N*nL]`` or batch ``[N*nL, nrhs]``."""
        arr = np.asarray(x, dtype=np.complex128)
        return arr - self.apply_TG(arr)

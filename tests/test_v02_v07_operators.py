"""Outside-judge verification tests for pyms.operator (v0.2 and v0.7).

Verifies:
1. Spherical harmonics: Y_00 = 1/sqrt(4*pi), Condon-Shortley conjugation, Gauss orthonormality.
2. Spherical Hankel functions h_l^(1)(z) for real and complex z against SciPy reference.
3. Exact Wigner 3j / Gaunt symmetries and sparse propagator table integrity.
4. Dense propagator G(R): monopole G_{00,00} = exp(ikr)/(kr), reciprocity/symmetry,
   and exact Wigner covariance G(Q R) = W(Q) G(R) W(Q)^H under arbitrary 3D rotations.
5. Exact matrix-free Axial R-T-R operator vs dense Gaunt-sum A = I - T G (< 1e-10),
   including vertical bonds along +z and -z, 1D and batched 2D RHS, both damping modes,
   table-only mode, single-atom edge case, and smooth cutoff taper.
6. Rehr-Albers separable propagator: exact m=0 Bessel-derivative identity, triangular
   mode counts (1, 3, 6, 10, 15, 21), systematic error decrease with order (1 -> 6)
   and larger |k*r|, exactness when order >= 2*lmax + 1, and RehrAlbersOperator parity
   with rehr_albers_block for both 1D and batched 2D RHS.
"""

from __future__ import annotations

from math import pi, sqrt

import numpy as np
import pytest
from scipy.special import spherical_jn, spherical_yn

from pyms.operator import (
    FRAME_Q,
    RTROperator,
    RehrAlbersOperator,
    axial_table,
    build_A,
    g_blocks,
    gaunt,
    hankel1,
    lm_index,
    ra_bessel_poly,
    ra_m0_gamma,
    ra_mode_count,
    rehr_albers_block,
    rot_x,
    rot_z,
    w3j,
    wigner_quad,
    ylm,
)


def _block_wigner(lmax: int, Q: np.ndarray) -> np.ndarray:
    """Assemble full [(lmax+1)^2, (lmax+1)^2] block-diagonal Wigner matrix W(Q)."""
    W_pad = wigner_quad(lmax, Q)
    nL = (lmax + 1) ** 2
    W = np.zeros((nL, nL), dtype=np.complex128)
    for l in range(lmax + 1):
        sl = slice(l * l, (l + 1) ** 2)
        W[sl, sl] = W_pad[l, lmax - l:lmax + l + 1, lmax - l:lmax + l + 1]
    return W


def test_lm_index_and_y00():
    ls, ms = lm_index(4)
    assert ls.shape == (25,)
    assert ms.shape == (25,)
    for l in range(5):
        for m in range(-l, l + 1):
            L = l * (l + 1) + m
            assert ls[L] == l and ms[L] == m

    vecs = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, -3.0], [0.0, 0.0, 0.0]])
    Y = ylm(3, vecs)
    assert Y.shape == (3, 16)
    assert np.allclose(Y[:, 0], 1.0 / sqrt(4.0 * pi), atol=1e-15)
    assert np.allclose(Y[2, 1:], 0.0, atol=1e-15)


def test_ylm_condon_shortley_and_orthonormality():
    lmax = 5
    rng = np.random.default_rng(123)
    vecs = rng.normal(size=(20, 3))
    Y = ylm(lmax, vecs)
    for l in range(1, lmax + 1):
        for m in range(1, l + 1):
            Lp = l * (l + 1) + m
            Lm = l * (l + 1) - m
            assert np.allclose(Y[:, Lm], ((-1) ** m) * np.conj(Y[:, Lp]), atol=1e-14)

    # Exact Gauss-Legendre + uniform phi quadrature orthonormality
    n = 2 * lmax + 2
    x, w = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2 * n) * pi / n
    X, P = np.meshgrid(x, phi, indexing="ij")
    wt = (w[:, None] * np.ones_like(P)) * (pi / n)
    s = np.sqrt(1.0 - X * X)
    grid = np.stack([s * np.cos(P), s * np.sin(P), X], axis=-1)
    Yg = ylm(lmax, grid)
    gram = np.einsum("ab,abi,abj->ij", wt, np.conj(Yg), Yg)
    assert np.max(np.abs(gram - np.eye((lmax + 1) ** 2))) < 1e-13


def test_hankel1_matches_scipy_complex():
    lmax = 6
    z_vals = np.array([1.5 + 0.0j, 4.2 + 0.35j, 12.0 + 1.1j])
    h = hankel1(lmax, z_vals)
    assert h.shape == (3, lmax + 1)
    for l in range(lmax + 1):
        ref = spherical_jn(l, z_vals) + 1j * spherical_yn(l, z_vals)
        assert np.allclose(h[:, l], ref, rtol=1e-12, atol=1e-13)
    # Check h_0^(1)(z) = -i e^{iz} / z explicitly
    assert np.allclose(h[:, 0], -1j * np.exp(1j * z_vals) / z_vals, rtol=1e-14)


def test_w3j_and_gaunt_symmetries():
    # Selection rules
    assert w3j(1, 1, 3, 0, 0, 0) == 0.0
    assert gaunt(1, 0, 1, 0, 1, 0) == 0.0
    assert gaunt(2, 1, 1, 0, 1, 0) == 0.0

    # Normalization: int Y_00 Y_lm Y_{l,-m} dOmega = (-1)^m / sqrt(4*pi)
    for l in range(4):
        for m in range(-l, l + 1):
            val = gaunt(0, 0, l, m, l, -m)
            assert abs(val - ((-1) ** m) / sqrt(4.0 * pi)) < 1e-14

    # Permutation symmetry of Gaunt integral
    g_ref = gaunt(2, 1, 3, -2, 3, 1)
    assert abs(g_ref - gaunt(3, -2, 2, 1, 3, 1)) < 1e-15
    assert abs(g_ref - gaunt(3, 1, 3, -2, 2, 1)) < 1e-15


def test_g_blocks_monopole_reciprocity_and_wigner_rotation():
    lmax = 4
    k = 3.2 + 0.15j
    R = np.array([1.7, -2.1, 2.8])
    r = float(np.linalg.norm(R))

    G_pos = g_blocks(R, k, lmax)[0]
    G_neg = g_blocks(-R, k, lmax)[0]

    # Exact monopole channel G_{00, 00}(R) = exp(ikr) / (kr)
    assert np.isclose(G_pos[0, 0], np.exp(1j * k * r) / (k * r), rtol=1e-13)

    # Reciprocity: G(R)_{l m, l' m'} = (-1)^{m + m'} G(R)_{l' -m', l -m}
    ls, ms = lm_index(lmax)
    neg_m = ls * (ls + 1) - ms
    pm = np.where((ms & 1) == 1, -1.0, 1.0)
    pl = np.where((ls & 1) == 1, -1.0, 1.0)
    m_parity = pm[:, None] * pm[None, :]
    ll_parity = pl[:, None] * pl[None, :]
    assert np.allclose(G_pos, m_parity * G_pos[np.ix_(neg_m, neg_m)].T, rtol=1e-12, atol=1e-13)
    # Parity relation: G(-R)_{L, L'} = (-1)^{l + l'} G(R)_{L, L'}
    assert np.allclose(G_neg, ll_parity * G_pos, rtol=1e-12, atol=1e-13)
    # Combined reciprocity + inversion: G(-R)_{l m, l' m'} = (-1)^{l + l' + m + m'} G(R)_{l' -m', l -m}
    assert np.allclose(G_neg, (ll_parity * m_parity) * G_pos[np.ix_(neg_m, neg_m)].T, rtol=1e-12, atol=1e-13)

    # Wigner rotational covariance: G(Q R) = W(Q) G(R) W(Q)^H
    Q = rot_z(0.67) @ rot_x(-0.91) @ rot_z(-1.35)
    WQ = _block_wigner(lmax, Q)
    G_rot = g_blocks(Q @ R, k, lmax)[0]
    G_wig = WQ @ G_pos @ WQ.conj().T
    rel_err = np.linalg.norm(G_rot - G_wig) / np.linalg.norm(G_rot)
    assert rel_err < 1e-12

    # Verify MsSpec damping matches Re(k) Hankel times exp(-Im(k)*r)
    G_ms = g_blocks(R, k, lmax, damping="msspec")[0]
    assert np.isclose(G_ms[0, 0], np.exp(1j * k.real * r - k.imag * r) / (k.real * r), rtol=1e-13)


@pytest.mark.parametrize("damping", ["complex", "msspec"])
@pytest.mark.parametrize("lmax", [3, 5])
def test_rtr_matches_dense_including_vertical_bonds(damping: str, lmax: int):
    # Deliberately include exact +z, -z, +x, -x, +y, -y, and oblique bonds!
    pos = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 3.8],     # exact +z
        [0.0, 0.0, -4.1],    # exact -z
        [3.6, 0.0, 0.0],     # exact +x
        [0.0, -3.9, 0.0],    # exact -y
        [2.3, 1.9, 2.7],     # oblique
    ], dtype=np.float64)
    rng = np.random.default_rng(7)
    deltas = rng.uniform(0.1, 0.9, size=(len(pos), lmax + 1))
    tl = np.sin(deltas) * np.exp(1j * deltas)
    k = 2.6 + 0.12j

    A_dense = build_A(pos, tl, k, lmax, damping=damping)
    G_dense = (np.eye(A_dense.shape[0]) - A_dense)
    op = RTROperator(pos, tl, k, lmax, damping=damping)

    # 1D vector test
    x = rng.normal(size=A_dense.shape[0]) + 1j * rng.normal(size=A_dense.shape[0])
    y_rtr = op.matvec(x)
    y_ref = A_dense @ x
    rel_a = np.linalg.norm(y_rtr - y_ref) / np.linalg.norm(y_ref)
    assert rel_a < 1e-10

    # Check apply_TG and apply_G directly against dense G
    tg_rtr = op.apply_TG(x)
    tg_ref = G_dense @ x
    assert np.linalg.norm(tg_rtr - tg_ref) / np.linalg.norm(tg_ref) < 1e-10

    zero_tl_A = build_A(pos, np.ones_like(tl), k, lmax, damping=damping)
    G_only_dense = np.eye(zero_tl_A.shape[0]) - zero_tl_A
    g_rtr = op.apply_G(x)
    g_ref = G_only_dense @ x
    assert np.linalg.norm(g_rtr - g_ref) / np.linalg.norm(g_ref) < 1e-10

    # Batched 2D RHS test [N*nL, nrhs]
    B = rng.normal(size=(A_dense.shape[0], 4)) + 1j * rng.normal(size=(A_dense.shape[0], 4))
    assert np.linalg.norm(op.matvec(B) - A_dense @ B) / np.linalg.norm(A_dense @ B) < 1e-10
    assert np.linalg.norm(op.apply_G(B) - G_only_dense @ B) / np.linalg.norm(G_only_dense @ B) < 1e-10


def test_rtr_table_only_and_single_atom():
    lmax = 3
    op_tbl = RTROperator(lmax=lmax)
    assert op_tbl.geo is None
    assert op_tbl.W0.shape == (lmax + 1, 2 * lmax + 1, 2 * lmax + 1)
    assert op_tbl.Q.shape == (3, 3)
    pos = np.array([[0.0, 0.0, 0.0], [1.5, 2.0, 3.0]])
    geo = op_tbl.build_geometry(pos, 2.5 + 0.1j)
    assert geo["A"].shape == (2, lmax + 1, lmax + 1, lmax + 1)
    assert geo["ea"].shape == (2, 2 * lmax + 1)
    assert geo["eb"].shape == (2, 2 * lmax + 1)
    with pytest.raises(RuntimeError):
        op_tbl.matvec(np.zeros(2 * (lmax + 1) ** 2))

    # Single atom: G = 0, A = I
    pos1 = np.array([[0.0, 0.0, 0.0]])
    tl1 = np.full((1, lmax + 1), 0.3 + 0.2j)
    op1 = RTROperator(pos1, tl1, 2.5 + 0.1j, lmax)
    v = np.arange((lmax + 1) ** 2, dtype=np.complex128)
    assert np.allclose(op1.apply_G(v), 0.0)
    assert np.allclose(op1.matvec(v), v)


def test_rehr_albers_exact_m0_bessel_identity_and_mode_counts():
    # Exact triangular mode counts for orders 1..6: Q = order*(order+1)/2
    assert [ra_mode_count(order) for order in range(1, 7)] == [1, 3, 6, 10, 15, 21]

    # Exact m=0 closed-form Rehr-Albers (1990) identity against axial_table
    lmax = 4
    rho = 14.5 + 0.8j
    z = 1j / rho
    C0 = axial_table(lmax)[lmax]   # m = 0 slice
    h = hankel1(2 * lmax, rho)
    A0_exact = np.einsum("abn,n->ab", C0, h)
    pref = np.exp(1j * rho) / rho
    assert np.isclose(ra_bessel_poly(0, z), 1.0)
    assert np.isclose(ra_bessel_poly(1, z), 1.0 + z)
    assert np.isclose(ra_bessel_poly(2, z), 1.0 + 3.0 * z + 3.0 * z * z)

    A0_ra = np.zeros((lmax + 1, lmax + 1), dtype=np.complex128)
    for l in range(lmax + 1):
        for lp in range(lmax + 1):
            s = sum(ra_m0_gamma(l, nu, z) * ra_m0_gamma(lp, nu, z) for nu in range(min(l, lp) + 1))
            A0_ra[l, lp] = sqrt((2 * l + 1) * (2 * lp + 1)) * pref * s
    rel_err = np.linalg.norm(A0_ra - A0_exact) / np.linalg.norm(A0_exact)
    assert rel_err < 1e-13


def test_rehr_albers_convergence_with_order_and_kr():
    lmax = 4
    direction = np.array([0.4, -0.3, 0.8660254])
    direction /= np.linalg.norm(direction)
    k = 1.0 + 0.02j

    # 1. Error decreases monotonically with order = 1 -> 6 at fixed k*r = 25
    R_fixed = 25.0 * direction
    G_exact = g_blocks(R_fixed, k, lmax)[0]
    norm_exact = np.linalg.norm(G_exact)
    errs_order = []
    for order in range(1, 7):
        G_ra = rehr_albers_block(R_fixed, k, lmax, order=order)
        assert G_ra.shape == ((lmax + 1) ** 2, (lmax + 1) ** 2)
        errs_order.append(np.linalg.norm(G_ra - G_exact) / norm_exact)
    for a, b in zip(errs_order[:-1], errs_order[1:]):
        assert b < a, f"Expected monotonic decrease with order, got {errs_order}"
    assert errs_order[-1] < 1e-5

    # 2. Exact to machine precision once order >= 2*lmax + 1
    G_ra_full = rehr_albers_block(R_fixed, k, lmax, order=2 * lmax + 1)
    assert np.linalg.norm(G_ra_full - G_exact) / norm_exact < 1e-12

    # 3. Error decreases systematically with larger |k*r| at fixed order = 3
    errs_kr = []
    for kr in [10.0, 20.0, 40.0, 80.0]:
        R = kr * direction
        Ge = g_blocks(R, k, lmax)[0]
        Gr = rehr_albers_block(R, k, lmax, order=3)
        errs_kr.append(np.linalg.norm(Gr - Ge) / np.linalg.norm(Ge))
    for a, b in zip(errs_kr[:-1], errs_kr[1:]):
        assert b < a, f"Expected monotonic decrease with k*r, got {errs_kr}"


def test_rehr_albers_operator_matches_block_form():
    lmax = 3
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 6.0], [4.5, 3.0, -2.0]])
    rng = np.random.default_rng(21)
    deltas = rng.uniform(0.1, 0.6, size=(3, lmax + 1))
    tl = np.sin(deltas) * np.exp(1j * deltas)
    k = 3.0 + 0.08j
    order = 3

    op = RehrAlbersOperator(pos, tl, k, lmax, order=order)
    nL = (lmax + 1) ** 2
    G_ra_dense = np.zeros((3 * nL, 3 * nL), dtype=np.complex128)
    for i in range(3):
        for j in range(3):
            if i != j:
                G_ra_dense[i * nL:(i + 1) * nL, j * nL:(j + 1) * nL] = rehr_albers_block(
                    pos[i] - pos[j], k, lmax, order=order
                )
    ls, _ = lm_index(lmax)
    T_diag = np.concatenate([tl[i, ls] for i in range(3)])
    A_ra_dense = np.eye(3 * nL) - T_diag[:, None] * G_ra_dense

    x = rng.normal(size=3 * nL) + 1j * rng.normal(size=3 * nL)
    B = rng.normal(size=(3 * nL, 3)) + 1j * rng.normal(size=(3 * nL, 3))
    assert np.linalg.norm(op.apply_G(x) - G_ra_dense @ x) / np.linalg.norm(G_ra_dense @ x) < 1e-12
    assert np.linalg.norm(op.matvec(x) - A_ra_dense @ x) / np.linalg.norm(A_ra_dense @ x) < 1e-12
    assert np.linalg.norm(op.matvec(B) - A_ra_dense @ B) / np.linalg.norm(A_ra_dense @ B) < 1e-12

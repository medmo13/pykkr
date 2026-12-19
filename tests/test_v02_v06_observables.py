"""Verification tests for pykkr observables (PED, PhD, thermal, metrics) and four-verb API."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pykkr.observables import (
    amplitudes_to_intensity,
    angle_grid_hemisphere,
    cdad_asymmetry,
    compute_chi,
    correlated_msd_pair,
    damp_t_matrix,
    debye_waller_factor,
    debye_waller_msd,
    dipole_polarization_vectors,
    energy_scan,
    final_channels,
    height_fit_sweep,
    pearson_r,
    r_factor_chi,
    r_factor_pendry,
    r_factor_ra,
    refract_angles,
    source_weights,
)
from pykkr.api import Cluster, dipole_sources, observe, prepare, solve


def _euler_rotation(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Proper 3D ZYZ Euler rotation matrix in SO(3)."""
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    cg, sg = math.cos(gamma), math.sin(gamma)
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rz2 = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]])
    return rz1 @ ry @ rz2


def _has_operator_and_solver() -> bool:
    try:
        from pykkr.operator import dense, rtr  # noqa: F401
        from pykkr.solver import solvers  # noqa: F401
        return True
    except ImportError:
        return False


def _solve_reference_X(pos_bohr: np.ndarray, tl: np.ndarray, k: complex, lmax: int, iem: int, li: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Solve (I - T G) X = E_emit using pykkr.operator.dense."""
    from pykkr.operator.dense import build_A

    n_atoms = len(pos_bohr)
    nL = (lmax + 1) ** 2
    channels = final_channels(li, lmax)
    B = np.zeros((n_atoms * nL, len(channels)), dtype=np.complex128)
    for col, (lf, mf) in enumerate(channels):
        B[iem * nL + lf * (lf + 1) + mf, col] = 1.0
    A = build_A(pos_bohr, tl, k, lmax, damping="complex")
    X = np.linalg.solve(A, B)
    return X, channels


# ---------------------------------------------------------------------------
# 1. Channels, Polarization, Source Weights, and CDAD
# ---------------------------------------------------------------------------


def test_final_channels_counts():
    assert len(final_channels(0, 6)) == 3   # 1s -> p
    assert len(final_channels(1, 6)) == 6   # 2p -> s + d
    assert len(final_channels(2, 6)) == 10  # 3d -> p + f
    assert len(final_channels(3, 6)) == 14  # 4f -> d + g
    # Truncation by lmax
    assert final_channels(1, 1) == [(0, 0)]
    assert final_channels(0, 0) == []


def test_dipole_polarization_vectors_geometry():
    kdir = np.array([[0.3, 0.4, 0.8660254], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    light_dir = np.array([0.2, -0.5, 0.84261498])
    light_hat = light_dir / np.linalg.norm(light_dir)

    e_lin = dipole_polarization_vectors("linear", kdir, light_dir)
    assert e_lin.shape == (3, 1, 3)
    assert np.allclose(np.linalg.norm(e_lin[:, 0, :], axis=1), 1.0, atol=1e-13)
    assert np.allclose(e_lin[:, 0, :] @ light_hat, 0.0, atol=1e-13)

    e_unp = dipole_polarization_vectors("unpolarized", kdir, light_dir)
    assert e_unp.shape == (3, 2, 3)
    assert np.allclose(np.linalg.norm(e_unp[:, 0, :], axis=1), 1.0, atol=1e-13)
    assert np.allclose(np.linalg.norm(e_unp[:, 1, :], axis=1), 1.0, atol=1e-13)
    assert np.allclose(np.sum(e_unp[:, 0, :] * np.conj(e_unp[:, 1, :]), axis=1), 0.0, atol=1e-13)
    assert np.allclose(e_unp @ light_hat, 0.0, atol=1e-13)

    ep = dipole_polarization_vectors("circular_plus", kdir, light_dir)
    em = dipole_polarization_vectors("circular_minus", kdir, light_dir)
    assert ep.shape == (3, 1, 3) and em.shape == (3, 1, 3)
    assert np.allclose(np.linalg.norm(ep[:, 0, :], axis=1), 1.0, atol=1e-13)
    assert np.allclose(np.linalg.norm(em[:, 0, :], axis=1), 1.0, atol=1e-13)
    assert np.allclose(ep[:, 0, :] @ light_hat, 0.0, atol=1e-13)
    assert np.allclose(np.sum(ep[:, 0, :] * np.conj(em[:, 0, :]), axis=1), 0.0, atol=1e-13)


def test_source_weights_circular_helicity_selection():
    # For 1s -> p with light along +z: eps_+ excites ONLY m_f = +1; eps_- excites ONLY m_f = -1.
    ch = [(1, -1), (1, 0), (1, 1)]
    eps_plus = np.array([[1.0, 1j, 0.0]]) / math.sqrt(2.0)
    eps_minus = np.array([[1.0, -1j, 0.0]]) / math.sqrt(2.0)
    radial = {1: 1.0}

    S_plus = source_weights(0, ch, eps_plus, radial)
    S_minus = source_weights(0, ch, eps_minus, radial)

    assert abs(S_plus[0, 0, 2]) > 0.1
    assert abs(S_plus[0, 0, 0]) < 1e-14
    assert abs(S_plus[0, 0, 1]) < 1e-14

    assert abs(S_minus[0, 0, 0]) > 0.1
    assert abs(S_minus[0, 0, 1]) < 1e-14
    assert abs(S_minus[0, 0, 2]) < 1e-14


def test_cdad_asymmetry_formula():
    i_p = np.array([1.5, 1.0, 0.5])
    i_m = np.array([0.5, 1.0, 1.5])
    a = cdad_asymmetry(i_p, i_m)
    assert np.allclose(a, [0.5, 0.0, -0.5], atol=1e-14)
    assert np.all((a >= -1.0) & (a <= 1.0))


# ---------------------------------------------------------------------------
# 2. Snell Refraction & Hemisphere Grid
# ---------------------------------------------------------------------------


def test_refract_angles_snell_law():
    thetas = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 80.0])
    # V_0 = 0 -> exact identity
    assert np.allclose(refract_angles(thetas, energy_ev=100.0, v0_ev=0.0), thetas, atol=1e-13)
    # Attractive inner potential V_0 > 0 bends toward normal (theta_int < theta_ext for theta_ext > 0)
    th_int = refract_angles(thetas, energy_ev=50.0, v0_ev=10.0)
    assert th_int[0] == pytest.approx(0.0, abs=1e-14)
    assert np.all(th_int[1:] < thetas[1:])
    # Exact Snell law ratio
    ratio = np.sin(np.radians(th_int[1:])) / np.sin(np.radians(thetas[1:]))
    assert np.allclose(ratio, math.sqrt(50.0 / 60.0), atol=1e-13)
    # Scalar input preserves scalar float output
    s_val = refract_angles(45.0, energy_ev=100.0, v0_ev=12.0)
    assert isinstance(s_val, float) and s_val < 45.0


def test_angle_grid_hemisphere_shapes_and_bounds():
    th, ph = angle_grid_hemisphere(9, 12, theta_max_deg=80.0)
    assert th.shape == (9, 12)
    assert ph.shape == (9, 12)
    assert th.min() == pytest.approx(0.0)
    assert th.max() == pytest.approx(80.0)
    assert ph.min() == pytest.approx(0.0)
    assert ph.max() == pytest.approx(330.0)


# ---------------------------------------------------------------------------
# 3. Rotational Invariance (< 1e-12)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_operator_and_solver(), reason="operator/solver modules not yet installed")
@pytest.mark.parametrize("li,mode", [(0, "unpolarized"), (1, "linear"), (1, "circular_plus")])
def test_rotational_invariance_3d_cluster(li: int, mode: str):
    rng = np.random.default_rng(42 + li)
    # Asymmetric 4-atom 3D cluster (bohr)
    pos = np.array([
        [0.0, 0.0, 0.0],
        [3.1, 0.4, 2.2],
        [-2.3, 2.7, 1.5],
        [0.6, -2.1, 3.8],
    ], dtype=float)
    lmax = 3
    deltas = np.array([0.55, -0.25, 0.18, -0.07])
    tl_atom = np.sin(deltas) * np.exp(1j * deltas)
    tl = np.tile(tl_atom[None, :], (len(pos), 1))
    k = 2.4 + 0.05j
    radial = {lf: 1.0 + 0.15 * lf for lf in (li - 1, li + 1) if lf >= 0}

    # Random detector directions and fixed light direction
    kdir = rng.normal(size=(12, 3))
    kdir /= np.linalg.norm(kdir, axis=1, keepdims=True)
    light_dir = np.array([0.4, -0.3, 0.86602540378])
    eps_sets = dipole_polarization_vectors(mode, kdir, light_dir)
    depth = np.zeros(len(pos))

    X, ch = _solve_reference_X(pos, tl, k, lmax, iem=0, li=li)
    I_orig, Id_orig = amplitudes_to_intensity(
        X, pos, 0, tl[0], k, lmax, li, kdir, eps_sets, radial, depth, gamma=0.0, channels=ch
    )

    # Apply arbitrary 3D Euler rotation to geometry, detector, AND polarization
    Q = _euler_rotation(0.73, 1.19, -2.04)
    pos_r = pos @ Q.T
    kdir_r = kdir @ Q.T
    eps_r = np.einsum("ij,dej->dei", Q, eps_sets)

    X_r, _ = _solve_reference_X(pos_r, tl, k, lmax, iem=0, li=li)
    I_rot, Id_rot = amplitudes_to_intensity(
        X_r, pos_r, 0, tl[0], k, lmax, li, kdir_r, eps_r, radial, depth, gamma=0.0, channels=ch
    )

    rel_err = np.max(np.abs(I_rot - I_orig)) / np.max(I_orig)
    rel_err_d = np.max(np.abs(Id_rot - Id_orig)) / np.max(Id_orig)
    assert rel_err < 1e-12, f"PED rotational invariance error {rel_err:.3e} >= 1e-12"
    assert rel_err_d < 1e-12, f"Direct rotational invariance error {rel_err_d:.3e} >= 1e-12"


# ---------------------------------------------------------------------------
# 4. Debye-Waller Thermal Damping
# ---------------------------------------------------------------------------


def test_debye_waller_msd_and_t_damping():
    theta_d = 343.0  # Cu Debye temperature (K)
    mass = 63.546    # Cu atomic mass (amu)

    msd_0 = debye_waller_msd(0.0, theta_d, mass)
    msd_300 = debye_waller_msd(300.0, theta_d, mass)
    msd_600 = debye_waller_msd(600.0, theta_d, mass)

    # Zero-point motion must be strictly positive, and MSD must grow monotonically with T.
    assert msd_0 > 0.0
    assert msd_0 < msd_300 < msd_600

    # Array input matches scalar calls
    msd_arr = debye_waller_msd(np.array([0.0, 300.0, 600.0]), theta_d, mass)
    assert np.allclose(msd_arr, [msd_0, msd_300, msd_600], atol=1e-15)

    # High-T classical limit: <u^2>(T) ~ 4 * T/Theta_D * <u^2>(0)
    t_high = 2000.0
    msd_high = debye_waller_msd(t_high, theta_d, mass)
    msd_classical = 4.0 * (t_high / theta_d) * msd_0
    assert abs(msd_high - msd_classical) / msd_classical < 0.01

    # Correlated pair MSD: 0 at r=0, approaches 2*msd as r -> inf
    assert correlated_msd_pair(0.0, 300.0, theta_d, mass) == 0.0
    s_near = correlated_msd_pair(4.5, 300.0, theta_d, mass)
    s_far = correlated_msd_pair(100.0, 300.0, theta_d, mass)
    assert 0.0 < s_near < s_far < 2.0 * msd_300 * (1.0 + 1e-12)
    assert s_far == pytest.approx(2.0 * msd_300, rel=1e-6)

    # Thermally averaged t-matrix: exact identity at msd=0, |t_l(T)| decreases with T
    deltas = np.array([0.6, 0.35, -0.2, 0.15, 0.08])
    tl = np.sin(deltas) * np.exp(1j * deltas)
    k = 3.5 + 0.1j

    assert np.allclose(damp_t_matrix(tl, k, 0.0), tl, atol=1e-15)
    tl_0 = damp_t_matrix(tl, k, msd_0)
    tl_300 = damp_t_matrix(tl, k, msd_300)
    tl_600 = damp_t_matrix(tl, k, msd_600)
    assert np.linalg.norm(tl_600) < np.linalg.norm(tl_300) < np.linalg.norm(tl_0) < np.linalg.norm(tl)

    # Debye-Waller factor
    dk = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 3.0, 4.0]])
    dw = debye_waller_factor(dk, msd_300)
    assert dw[0] == pytest.approx(1.0)
    assert 1.0 > dw[1] > dw[2] > 0.0


# ---------------------------------------------------------------------------
# 5. Reliability Factors & Correlation Metrics
# ---------------------------------------------------------------------------


def test_metrics_identities():
    energy = np.linspace(50.0, 250.0, 101)
    x = 1.0 + 0.3 * np.sin(0.12 * energy) + 0.1 * np.cos(0.05 * energy)
    chi = 0.25 * np.sin(0.1 * energy)

    assert r_factor_ra(x, x) == pytest.approx(0.0, abs=1e-14)
    assert r_factor_ra(x, 2.75 * x) == pytest.approx(0.0, abs=1e-14)
    assert r_factor_chi(chi, chi) == pytest.approx(0.0, abs=1e-14)
    assert r_factor_pendry(energy, x, x, vi_ev=4.0) == pytest.approx(0.0, abs=1e-14)
    assert pearson_r(x, x) == pytest.approx(1.0, abs=1e-14)
    assert pearson_r(x, -x) == pytest.approx(-1.0, abs=1e-14)

    # Shifted spectrum gives strictly positive R-factors
    y = 1.0 + 0.3 * np.sin(0.12 * energy + 0.7) + 0.1 * np.cos(0.05 * energy)
    assert r_factor_ra(x, y) > 0.01
    assert r_factor_pendry(energy, x, y, vi_ev=4.0) > 0.1


# ---------------------------------------------------------------------------
# 6. PhD chi(E), Energy Scan, Height-Fit Sweep, and 4-Verb API Smoke Test
# ---------------------------------------------------------------------------


def test_compute_chi_gaussian_and_poly():
    energy = np.linspace(60.0, 300.0, 121)
    bg = 100.0 - 0.15 * energy + 2e-4 * energy ** 2
    true_chi = 0.18 * np.sin(0.18 * energy)
    intensity = bg * (1.0 + true_chi)

    chi_g = compute_chi(energy, intensity, smooth_sigma=25.0, method="gaussian")
    chi_p = compute_chi(energy, intensity, method="poly", poly_deg=2)
    assert pearson_r(chi_g[10:-10], true_chi[10:-10]) > 0.95
    assert pearson_r(chi_p, true_chi) > 0.98


@pytest.mark.skipif(not _has_operator_and_solver(), reason="operator/solver modules not yet installed")
def test_four_verb_api_end_to_end():
    cluster = Cluster(
        positions_ang=np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [1.8, 0.0, 2.0],
        ]),
        species=["Cu", "Cu", "Cu"],
        emitter_idx=0,
    )
    lmax = 3
    deltas = np.array([0.45, -0.20, 0.12, -0.05])
    tl = np.sin(deltas) * np.exp(1j * deltas)

    system = prepare(
        cluster,
        energy_ev=120.0,
        lmax=lmax,
        v_con_ev=-10.0,
        imfp_bohr=12.0,
        temp_k=300.0,
        tl=tl,
        propagator="rtr",
        backend="cpu",
    )
    sources = dipole_sources(system, core="2p", polarization="unpolarized")
    waves = solve(system, sources, method="gmres", tol=1e-9)
    assert waves.info.converged

    # Cross-check against dense LU
    waves_lu = solve(system, sources, method="dense_lu")
    rel = np.linalg.norm(waves.X - waves_lu.X) / np.linalg.norm(waves_lu.X)
    assert rel < 1e-8

    # Observe on hemisphere grid
    th, ph = angle_grid_hemisphere(6, 8, theta_max_deg=70.0)
    obs = observe(waves, (th, ph), refract=True)
    assert obs.intensity.shape == (6, 8)
    assert obs.direct.shape == (6, 8)
    assert obs.chi.shape == (6, 8)
    assert np.all(np.isfinite(obs.intensity))
    assert np.all(obs.intensity >= 0.0)
    assert np.all(obs.direct >= 0.0)

    # Check forward-focusing peak exists and differs from direct emission
    assert np.max(np.abs(obs.chi)) > 0.05

    # Check height_fit_sweep + energy_scan recovers exact height on synthetic dimer
    def make_dimer(h_ang: float) -> Cluster:
        return Cluster(
            positions_ang=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, h_ang]]),
            species=["Cu", "Cu"],
            emitter_idx=0,
        )

    energies = np.linspace(80.0, 200.0, 13)
    target = energy_scan(
        make_dimer(2.0),
        energies,
        angles_deg=(0.0, 0.0),
        core="1s",
        polarization="unpolarized",
        method="dense_lu",
        backend="cpu",
        lmax=lmax,
        tl=tl,
        imfp_bohr=12.0,
        v_con_ev=0.0,
    )
    assert np.max(np.abs(target["chi"])) > 0.02
    sweep = height_fit_sweep(
        make_dimer,
        heights_ang=np.array([1.8, 2.0, 2.2]),
        energies_ev=energies,
        exp_chi=target["chi"],
        angles_deg=(0.0, 0.0),
        r_metric="chi",
        core="1s",
        polarization="unpolarized",
        method="dense_lu",
        backend="cpu",
        lmax=lmax,
        tl=tl,
        imfp_bohr=12.0,
        v_con_ev=0.0,
    )
    assert sweep["best_height_ang"] == pytest.approx(2.0)
    assert sweep["best_r"] == pytest.approx(0.0, abs=1e-12)
    assert sweep["r_factors"][0] > 0.05
    assert sweep["r_factors"][2] > 0.05

    # Verify automatic muffin-tin scattering path (tl=None) through the 4-verb API
    dimer = make_dimer(2.0)
    sys_mt = prepare(dimer, energy_ev=120.0, lmax=4, backend="cpu", propagator="rtr")
    src_mt = dipole_sources(sys_mt, core="1s", polarization="unpolarized")
    wav_mt = solve(sys_mt, src_mt, method="gmres", tol=1e-8)
    obs_mt = observe(wav_mt, (np.array([0.0, 30.0]), np.array([0.0, 0.0])))
    assert wav_mt.info.converged
    assert np.all(np.isfinite(obs_mt.intensity)) and np.all(obs_mt.intensity > 0.0)


@pytest.mark.skipif(not _has_operator_and_solver(), reason="operator/solver modules not yet installed")
def test_api_muffin_tin_e_fermi_and_core_dipoles_regression():
    """Regression tests for physics-reviewer #24 BUG 1, BUG 2, and NOTE 3."""
    from pykkr.conventions import ry_to_ev
    from pykkr.potential.cluster import build_muffin_tin_cluster, compute_cluster_scattering

    cu5 = Cluster(
        positions_ang=np.array([
            [0.0, 0.0, 0.0],
            [1.8, 1.8, 0.0],
            [-1.8, 1.8, 0.0],
            [1.8, -1.8, 0.0],
            [-1.8, -1.8, 0.0],
        ]),
        species=["Cu"] * 5,
        emitter_idx=0,
    )
    energy_ev = 100.0
    lmax = 4

    mt = build_muffin_tin_cluster(cu5.positions_bohr, cu5.atomic_numbers)
    scat_2p = compute_cluster_scattering(mt, energy_ev, lmax, emitter_idx=0, core_shell="2p")

    # BUG 1: api.prepare() must match compute_cluster_scattering's k and effective V_con (incl. E_F)
    sys_default = prepare(cu5, energy_ev, lmax=lmax, backend="cpu", propagator="rtr")
    expected_v_con_ev = float(ry_to_ev(scat_2p["v_con_ry"] - mt.e_fermi))
    assert sys_default.v_con_ev == pytest.approx(expected_v_con_ev, rel=1e-12, abs=1e-12)
    assert sys_default.k == pytest.approx(scat_2p["k_ry"], rel=1e-12, abs=1e-12)

    # BUG 2a: Lazy core dipole calculation when prepare() used default core=None
    src_lazy_2p = dipole_sources(sys_default, core="2p", polarization="unpolarized")
    assert set(src_lazy_2p.radial.keys()) == {0, 2}
    assert src_lazy_2p.radial[0] != pytest.approx(1.0)
    assert src_lazy_2p.radial[2] != pytest.approx(1.0)
    assert src_lazy_2p.radial[0] == pytest.approx(scat_2p["radial_dipoles"][0], rel=1e-4)
    assert src_lazy_2p.radial[2] == pytest.approx(scat_2p["radial_dipoles"][2], rel=1e-4)

    # BUG 2b: Explicit prepare(..., core="2p") reuses exact precomputed dipoles
    sys_2p = prepare(cu5, energy_ev, lmax=lmax, core="2p", backend="cpu", propagator="rtr")
    src_2p = dipole_sources(sys_2p, core="2p", polarization="unpolarized")
    assert src_2p.radial[0] == pytest.approx(scat_2p["radial_dipoles"][0], rel=1e-12)
    assert src_2p.radial[2] == pytest.approx(scat_2p["radial_dipoles"][2], rel=1e-12)

    # BUG 2c: Requesting a non-existent core shell raises ValueError instead of silent {1.0, 1.0}
    with pytest.raises(ValueError, match="not found in emitter atom"):
        dipole_sources(sys_default, core="9f", polarization="unpolarized")

    # NOTE 3: Below-horizon/grazing directions with gamma > 0 never overflow
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
    tl = np.array([0.2 + 0.1j, 0.1 + 0.05j, 0.05 + 0.01j])
    X = np.zeros((2 * 9, 3), dtype=np.complex128)
    X[1, 0] = X[2, 1] = X[3, 2] = 1.0
    kdir_horizon = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -0.5]])
    kdir_horizon /= np.linalg.norm(kdir_horizon, axis=1, keepdims=True)
    eps = dipole_polarization_vectors("unpolarized", kdir_horizon, np.array([0.0, 0.0, 1.0]))
    i_tot, i_dir = amplitudes_to_intensity(
        X, pos, 0, tl, 2.5 + 0.2j, 2, 0, kdir_horizon, eps, {1: 1.0}, np.array([5.0, 1.0]), gamma=0.2
    )
    assert np.all(np.isfinite(i_tot)) and np.all(np.isfinite(i_dir))
    # Buried emitter (depth=5.0) at/below horizon attenuates strictly to 0
    assert np.allclose(i_tot, 0.0, atol=1e-30)
    assert np.allclose(i_dir, 0.0, atol=1e-30)


def test_edge_cases_floor_and_zero_kdir() -> None:
    """Regression tests for -floor division safety, scalar richardson, and zero kdir guard."""
    from pykkr.atoms.lda import richardson
    from pykkr.observables.metrics import _pendry_y

    # _pendry_y must never emit NaN when intensity == -floor
    energy = np.array([10.0, 12.0, 14.0])
    intensity = np.array([1.0, -1e-12, 1.0])
    y_val = _pendry_y(energy, intensity, 4.0)
    assert np.all(np.isfinite(y_val))

    # compute_chi must stay finite when smoothed background crosses -floor
    chi_val = compute_chi(energy, np.array([1.0, -1.0, 1.0]), smooth_sigma=0.2, method="gaussian")
    assert np.all(np.isfinite(chi_val))

    # Zero-norm direction vector in observe() must raise ValueError instead of returning NaN
    cl = Cluster(positions_ang=np.array([[0.0, 0.0, 0.0]]), species=["Cu"], emitter_idx=0)
    tl_dummy = np.array([[0.2 + 0.1j, 0.1 + 0.05j, 0.05 + 0.01j]])
    sys = prepare(cl, 100.0, lmax=2, tl=tl_dummy, backend="cpu", propagator="rtr")
    src = dipole_sources(sys, core="1s", polarization="linear")
    waves = solve(sys, src, method="dense_lu")
    with pytest.raises(ValueError, match="strictly positive norm"):
        observe(waves, np.array([[0.0, 0.0, 0.0]]))

    # richardson() handles empty input and >3 levels cleanly
    with pytest.raises(ValueError, match="at least one"):
        richardson([])
    # f(h) = 1 + 0.5*h^2 - 0.1*h^4 + 0.02*h^6 extrapolated to h -> 0
    hs = [1.0, 0.5, 0.25, 0.125]
    vals = [1.0 + 0.5 * h**2 - 0.1 * h**4 + 0.02 * h**6 for h in hs]
    assert richardson(vals) == pytest.approx(1.0, abs=1e-12)

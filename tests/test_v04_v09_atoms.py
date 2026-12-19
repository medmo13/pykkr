"""Tests for v0.4 (LDA atoms, Hedin-Lundqvist XC, muffin-tin cluster) and v0.9 (Dirac).

Checks covered:
  1. Free-atom Kohn-Sham LDA (VWN5) energies against NIST SRD 141 (Hartree)
     for H, C, N, O, Al, S, Ni, Cu, Mo, Ag, Au (11 elements spanning Z = 1..79).
  2. Real/complex LDA functional support (vwn5 & pz81) and orbital normalization.
  3. Hedin-Lundqvist complex optical potential sign (Re < 0, Im <= 0) and energy trend.
  4. Seah-Dench universal and HL IMFP curves (minimum near ~40-60 eV, high-E growth).
  5. Mattheiss muffin-tin Cu cluster: touching radii, interstitial potential,
     t-matrix unitarity |1 + 2i t_l| = 1, and s, p, d, f radial dipole integrals.
  6. Dirac solver: exact non-relativistic limit (c = 1e4 * C_RY_DEFAULT) matching
     non-relativistic phase_shift for both square well and screened Coulomb.
  7. Dirac spin-orbit splitting: negligible on light C, clearly visible on Ag, W, Au,
     plus exact spin-averaged t_l formula and t_kappa unitarity.
"""

from __future__ import annotations

import numpy as np
import pytest

from pykkr.atoms.dirac import (
    C_RY_DEFAULT,
    dirac_phase_shift,
    dirac_phase_shifts,
    kappa_to_lj,
    lj_to_kappa,
    solve_dirac_radial,
    spin_averaged_tl,
)
from pykkr.atoms.lda import (
    DEFAULT_CONFIGS,
    default_config,
    lda_xc,
    parse_config,
    solve_atom,
    solve_atom_extrapolated,
)
from pykkr.conventions import ANG_TO_BOHR, BOHR_TO_ANG, EV_TO_RY, assert_t_unitarity
from pykkr.potential.cluster import (
    atomic_functions,
    build_muffin_tin_cluster,
    compute_cluster_scattering,
)
from pykkr.potential.models import screened_coulomb_potential, square_well_potential
from pykkr.potential.phases import phase_shift, phase_shifts
from pykkr.potential.xc import (
    fermi_level,
    hedin_lundqvist_potential,
    imfp_bohr,
    sigma_hl,
    vxalpha,
)

# NIST SRD 141 non-relativistic LDA (VWN5, spherical, non-spin-polarized), HARTREE units.
NIST_LDA_ETOT_HA = {
    "H":  (1,  -0.445671),
    "C":  (6,  -37.425749),
    "N":  (7,  -54.025016),
    "O":  (8,  -74.473077),
    "Al": (13, -241.315573),
    "S":  (16, -396.716081),
    "Ni": (28, -1505.580197),
    "Cu": (29, -1637.785861),
    "Mo": (42, -3973.013235),
    "Ag": (47, -5195.031215),
    "Au": (79, -17860.790943),
}


def test_element_table_and_config_parser():
    assert len(DEFAULT_CONFIGS) == 86
    assert default_config(29) == "[Ar] 3d10 4s1"
    orbs = parse_config("[Ar] 3d10 4s1")
    assert sum(f for _, _, f in orbs) == pytest.approx(29.0)
    assert orbs[-2:] == [(3, 2, 10.0), (4, 0, 1.0)]


@pytest.mark.parametrize("symbol", list(NIST_LDA_ETOT_HA))
def test_lda_total_energies_vs_nist(symbol: str):
    z, ref_ha = NIST_LDA_ETOT_HA[symbol]
    # 2-level Richardson at n_int=1000 is fast and accurate to < 5e-4 Ha even for Au (Z=79)
    tol = 5e-4 if z >= 70 else 1e-4 if z >= 40 else 2e-5
    _, en, runs = solve_atom_extrapolated(z, n_int=1000, levels=2, tol=1e-10)
    assert abs(en["Etot"] - ref_ha) < tol, f"{symbol}: got {en['Etot']:.6f} vs NIST {ref_ha:.6f}"
    # Verify orbital normalization int P(r)^2 r dx = 1
    res = runs[0]
    for label, p_orb in res.orbitals.items():
        norm = float(np.sum(p_orb**2 * res.r) * res.h)
        assert abs(norm - 1.0) < 1e-12, f"{symbol} {label} norm = {norm}"


def test_lda_au_sub_microhartree_and_pz81():
    _, en, _ = solve_atom_extrapolated(79, n_int=1200, levels=3, tol=1e-11)
    assert abs(en["Etot"] - NIST_LDA_ETOT_HA["Au"][1]) < 2e-6

    res_pz = solve_atom(10, functional="pz81", n_int=1000, tol=1e-10)
    res_vwn = solve_atom(10, functional="vwn5", n_int=1000, tol=1e-10)
    # PZ81 and VWN5 agree closely for Ne total energy (within ~0.01 Ha)
    assert abs(res_pz.energies["Etot"] - res_vwn.energies["Etot"]) < 0.02
    ex, vx = lda_xc(np.array([0.01, 0.1, 1.0]), functional="pz81")
    assert np.all(ex < 0.0) and np.all(vx < 0.0)


def test_hedin_lundqvist_optical_potential_and_signs():
    rs = 2.07  # Al valence electron gas density parameter
    energies_ev = np.array([20.0, 50.0, 100.0, 300.0, 1000.0])
    sig = hedin_lundqvist_potential(energies_ev * EV_TO_RY, rs)
    assert sig.shape == energies_ev.shape
    assert np.all(sig.real < 0.0)
    assert np.all(sig.imag <= 0.0)
    # At high energy Re Sigma becomes less negative (approaches 0 from below)
    assert sig.real[-1] > sig.real[0]
    # Dirac-Hara exchange alone is strictly negative
    assert sigma_hl(rs, 100.0 * EV_TO_RY, part="dh") < 0.0
    # Below Fermi level imaginary part vanishes
    assert hedin_lundqvist_potential(-0.1, rs).imag == 0.0
    # Helper checks
    assert vxalpha(0.05) < 0.0
    assert isinstance(fermi_level(-0.5, 2.07), float)


def test_imfp_universal_and_hl_curves():
    energies = np.array([15.0, 30.0, 50.0, 100.0, 300.0, 1000.0])
    lam_univ_ang = imfp_bohr(energies, model="universal") * BOHR_TO_ANG
    lam_hl_ang = imfp_bohr(energies, rs=2.07, model="hl") * BOHR_TO_ANG

    assert np.all(lam_univ_ang > 0.0)
    assert np.all(lam_hl_ang > 0.0)
    # Universal curve minimum lies near ~30-80 eV (around 4-5 A)
    imin = int(np.argmin(lam_univ_ang))
    assert 20.0 <= energies[imin] <= 100.0
    assert 3.0 <= lam_univ_ang[imin] <= 6.0
    # High-energy IMFP increases monotonically
    assert lam_univ_ang[-1] > lam_univ_ang[imin]
    assert lam_hl_ang[-1] > lam_hl_ang[2]


def test_muffin_tin_cu_cluster_unitarity_and_spdf_dipoles():
    a = 3.615
    pos_ang = np.array([
        [0.0, 0.0, 0.0],
        [ a / 2,  a / 2, 0.0],
        [-a / 2,  a / 2, 0.0],
        [ a / 2, -a / 2, 0.0],
        [-a / 2, -a / 2, 0.0],
        [ a / 2, 0.0, -a / 2],
        [-a / 2, 0.0, -a / 2],
        [0.0,  a / 2, -a / 2],
        [0.0, -a / 2, -a / 2],
    ])
    pos_bohr = pos_ang * ANG_TO_BOHR
    mt = build_muffin_tin_cluster(pos_bohr, [29] * len(pos_ang), n_mc=40_000, n_int=1200)

    d_nn = (a / np.sqrt(2.0)) * ANG_TO_BOHR
    assert np.all(mt.r_mt > 0.0)
    # Surface atoms have larger Norman radii than the more-coordinated center atom,
    # and the central atom + its nearest neighbor touch exactly at d_nn.
    assert mt.r_mt[0] < 0.5 * d_nn < mt.r_mt[1]
    assert mt.r_mt[0] + mt.r_mt[1] == pytest.approx(d_nn, rel=1e-12)
    assert mt.rs_int > 1.0

    sc_1s = compute_cluster_scattering(mt, energy_ev=200.0, lmax=6, core_shell="1s", n_grid=1000)
    assert sc_1s["tl"].shape == (len(pos_ang), 7)
    assert sc_1s["deltas"].shape == (len(pos_ang), 7)
    assert np.isfinite(sc_1s["v_con_ry"])
    assert sc_1s["k_ry"].real > 0.0 and sc_1s["k_ry"].imag >= 0.0
    assert_t_unitarity(sc_1s["tl"], tol=1e-12)
    assert list(sc_1s["radial_dipoles"].keys()) == [1]
    assert abs(sc_1s["radial_dipoles"][1]) > 1e-5

    sc_2p = compute_cluster_scattering(mt, energy_ev=200.0, lmax=6, core_shell="2p", n_grid=1000)
    assert set(sc_2p["radial_dipoles"].keys()) == {0, 2}
    assert all(abs(v) > 1e-5 for v in sc_2p["radial_dipoles"].values())

    sc_3d = compute_cluster_scattering(mt, energy_ev=200.0, lmax=6, core_shell="3d", n_grid=1000)
    assert set(sc_3d["radial_dipoles"].keys()) == {1, 3}
    assert all(abs(v) > 1e-4 for v in sc_3d["radial_dipoles"].values())

    # f core shell check on a small Au dimer (4f -> d, g)
    au_pos = np.array([[0.0, 0.0, 0.0], [2.88, 0.0, 0.0]]) * ANG_TO_BOHR
    au_fn = atomic_functions(79, n_int=1200)
    mt_au = build_muffin_tin_cluster(au_pos, [79, 79], funcs=[au_fn, au_fn], n_mc=15_000)
    sc_4f = compute_cluster_scattering(mt_au, energy_ev=200.0, lmax=6, core_shell="4f", n_grid=1000)
    assert set(sc_4f["radial_dipoles"].keys()) == {2, 4}
    assert all(abs(v) > 1e-4 for v in sc_4f["radial_dipoles"].values())


def test_dirac_quantum_numbers_and_nonrelativistic_limit():
    for l in range(4):
        kp = lj_to_kappa(l, l + 0.5)
        assert kp == -(l + 1)
        assert kappa_to_lj(kp) == (l, l + 0.5)
        if l >= 1:
            km = lj_to_kappa(l, l - 0.5)
            assert km == l
            assert kappa_to_lj(km) == (l, l - 0.5)

    c_nr = 1e4 * C_RY_DEFAULT
    cases = [
        ("sqwell", square_well_potential(2.0, 2.5), 0.0),
        ("yukawa_Z29", screened_coulomb_potential(29.0, 2.0, 2.5), 29.0),
    ]
    for name, rv, z in cases:
        nr = phase_shifts(rv, 2.5, 4.0, 4, z_nuc=z, method="dop853")
        dr = dirac_phase_shifts(rv, 2.5, 4.0, 4, z_nuc=z, c_au=c_nr)
        assert np.max(np.abs(dr["delta_plus"] - nr)) < 1e-8, f"{name} delta+"
        assert np.max(np.abs(dr["delta_minus"] - nr)) < 1e-8, f"{name} delta-"
        assert np.max(np.abs(dr["splitting"])) < 1e-8
        assert_t_unitarity(dr["t_plus"], tol=1e-12)
        assert_t_unitarity(dr["t_minus"], tol=1e-12)

    # Single-channel helper checks
    single = solve_dirac_radial(square_well_potential(2.0, 2.5), 2.5, 4.0, -2, c_au=c_nr)
    assert single.l == 1 and single.j == 1.5
    assert abs(single.delta - phase_shift(square_well_potential(2.0, 2.5), 2.5, 4.0, 1, method="dop853")) < 1e-8
    assert abs(dirac_phase_shift(square_well_potential(2.0, 2.5), 2.5, 4.0, -2, c_au=c_nr) - single.delta) < 1e-14


def test_dirac_spin_orbit_splitting_heavy_atoms():
    splits = {}
    for sym, z in [("C", 6), ("Ag", 47), ("W", 74), ("Au", 79)]:
        rv = screened_coulomb_potential(float(z), 2.5, 2.5)
        dr = dirac_phase_shifts(rv, 2.5, 6.0, 3, z_nuc=float(z))
        # s-wave (l=0) has no spin-orbit partner
        assert dr["splitting"][0] == 0.0
        # Unitarity holds for both j = l +/- 1/2
        assert_t_unitarity(dr["t_plus"], tol=1e-12)
        assert_t_unitarity(dr["t_minus"], tol=1e-12)
        # Spin average formula check
        np.testing.assert_allclose(dr["t_avg"], spin_averaged_tl(dr["t_plus"], dr["t_minus"]), atol=1e-14)
        splits[sym] = float(np.max(np.abs(dr["splitting"][1:])))

    # Splitting grows strongly with atomic number Z
    assert splits["C"] < 0.005
    assert splits["Ag"] > 0.05
    assert splits["W"] > 0.15
    assert splits["Au"] > splits["W"] > splits["Ag"] > splits["C"]

"""Automated physics and numerical tests for pykkr single-atom scattering (Chapter 1)."""

from __future__ import annotations

import importlib.metadata
import math

import numpy as np
import pytest

import pykkr
from pykkr.backends import available_backends, backend_info, get_backend
from pykkr.conventions import (
    BOHR_TO_ANG,
    RY_TO_EV,
    assert_t_unitarity,
    channel_count,
    channel_index,
    ev_to_k,
    ev_to_ry,
    ry_to_ev,
)
from pykkr.potential import (
    hydrogenic_1s_radial,
    hydrogenic_1s_to_kp_exact,
    phase_shift,
    phase_shifts,
    radial_dipole_integral,
    scattering_amplitude,
    screened_coulomb_potential,
    solve_continuum_wave,
    square_well_exact_phase_shift,
    square_well_potential,
    tl_from_delta,
    total_cross_section,
    zero_potential,
)


def test_zero_potential_gives_zero_phase_shift() -> None:
    """Zero potential must produce zero phase shifts and zero t-matrix elements."""
    r_mt = 2.5
    energy_ry = 4.0
    for method in ("numerov", "dop853"):
        deltas = phase_shifts(zero_potential, r_mt, energy_ry, lmax=8, method=method)
        tl = tl_from_delta(deltas)
        assert np.max(np.abs(deltas)) < 1e-10
        assert np.max(np.abs(tl)) < 1e-10


def test_square_well_matches_analytical() -> None:
    """Numerov and DOP853 must match the exact square-well phase shifts."""
    v0_ry = 3.0
    r_mt = 2.4
    rv = square_well_potential(v0_ry, r_mt)

    for energy_ry in (1.0, 5.0, 15.0):
        for l in range(7):
            exact = square_well_exact_phase_shift(v0_ry, r_mt, energy_ry, l)
            num_val = phase_shift(rv, r_mt, energy_ry, l, method="numerov", n_grid=2000)
            ivp_val = phase_shift(rv, r_mt, energy_ry, l, method="dop853")
            # Compare sin(delta)*exp(i*delta) to stay branch-cut immune near +/-pi/2.
            t_exact = tl_from_delta(exact)
            assert abs(tl_from_delta(num_val) - t_exact) < 1e-6
            assert abs(tl_from_delta(ivp_val) - t_exact) < 1e-10

    # Verify 4th-order convergence of Numerov: halving h reduces error by ~16x (> 12x).
    exact_s = square_well_exact_phase_shift(v0_ry, r_mt, 5.0, 0)
    err_200 = abs(phase_shift(rv, r_mt, 5.0, 0, method="numerov", n_grid=200) - exact_s)
    err_400 = abs(phase_shift(rv, r_mt, 5.0, 0, method="numerov", n_grid=400) - exact_s)
    assert err_400 > 0.0
    assert (err_200 / err_400) > 12.0


def test_t_matrix_unitarity_and_optical_theorem() -> None:
    """Real potentials must satisfy t-matrix unitarity and the optical theorem."""
    r_mt = 2.5
    energy_ry = 6.0
    k = math.sqrt(energy_ry)

    potentials = [
        ("square_well", square_well_potential(4.0, r_mt), 0.0),
        ("yukawa", screened_coulomb_potential(z_eff=29.0, alpha=1.8, r_mt=r_mt), 29.0),
    ]
    for name, rv, z_nuc in potentials:
        deltas = phase_shifts(rv, r_mt, energy_ry, lmax=10, z_nuc=z_nuc, method="dop853")
        tl = tl_from_delta(deltas)
        max_unitarity_err = assert_t_unitarity(tl, tol=1e-12)
        assert max_unitarity_err < 1e-12, f"{name} unitarity err {max_unitarity_err}"

        f_zero = scattering_amplitude(tl, k, np.array([0.0]))[0]
        sigma_tot = total_cross_section(deltas, k)
        optical_lhs = float(np.imag(f_zero))
        optical_rhs = (k / (4.0 * math.pi)) * sigma_tot
        assert abs(optical_lhs - optical_rhs) < 1e-12, f"{name} optical theorem mismatch"


def test_radial_dipole_integral_matches_hydrogenic_exact() -> None:
    """Continuum 1s -> kp dipole integral must match the analytical formula."""
    z_eff = 6.0
    r_mt = 2.0
    r_max = 10.0

    for k in (0.5, 1.5, 3.0, 5.0, 8.0):
        energy_ry = k * k
        r_grid, r_kp, delta = solve_continuum_wave(
            zero_potential, r_mt, energy_ry, l=1, r_max=r_max, method="numerov", n_grid=2000
        )
        assert abs(delta) < 1e-9
        r_1s = hydrogenic_1s_radial(r_grid, z_eff)
        m_num = radial_dipole_integral(r_grid, r_1s, r_kp)
        m_exact = hydrogenic_1s_to_kp_exact(k, z_eff)
        assert abs(m_num - m_exact) < 1e-7


def test_conventions_and_backends() -> None:
    """Check frozen units, L indexing, and CPU/GPU backend selection."""
    assert pykkr.__version__ == importlib.metadata.version("pykkr")
    assert abs(ry_to_ev(ev_to_ry(100.0)) - 100.0) < 1e-12
    assert abs(ev_to_k(RY_TO_EV).real - 1.0) < 1e-12
    assert BOHR_TO_ANG > 0.52 and BOHR_TO_ANG < 0.53

    assert channel_index(0, 0) == 0
    assert channel_index(1, -1) == 1
    assert channel_index(1, 0) == 2
    assert channel_index(1, 1) == 3
    assert channel_count(3) == 16
    with pytest.raises(ValueError):
        channel_index(1, 2)

    cpu = get_backend("cpu")
    assert cpu.name == "cpu"
    auto = get_backend("auto")
    assert auto.name in ("cpu", "gpu")

    info = backend_info()
    assert "cpu" in available_backends()
    if info["cuda_available"]:
        gpu = get_backend("gpu")
        assert gpu.name == "gpu"
        arr = np.array([1.0, 2.0, 3.0])
        roundtrip = gpu.to_numpy(gpu.to_device(arr))
        assert np.allclose(roundtrip, arr)


def test_phase_helpers_edge_cases() -> None:
    """Scalar delta and non-positive k must be handled cleanly."""
    k = 2.0
    delta0 = 0.35
    sigma_scalar = total_cross_section(delta0, k)
    sigma_array = total_cross_section(np.array([delta0]), k)
    assert math.isclose(sigma_scalar, sigma_array, rel_tol=1e-14)
    assert math.isclose(sigma_scalar, (4.0 * math.pi / (k * k)) * (math.sin(delta0) ** 2), rel_tol=1e-14)

    with pytest.raises(ValueError, match="positive"):
        total_cross_section(delta0, 0.0)
    with pytest.raises(ValueError, match="positive"):
        total_cross_section(delta0, -1.0)
    with pytest.raises(ValueError, match="positive"):
        scattering_amplitude(np.array([0.1 + 0.1j]), 0.0, np.array([0.0]))

"""Photoelectron diffraction observables: PED, PhD, thermal damping, and metrics."""

from .metrics import pearson_r, r_factor_chi, r_factor_pendry, r_factor_ra
from .ped import (
    amplitudes_to_intensity,
    angle_grid_hemisphere,
    cdad_asymmetry,
    dipole_polarization_vectors,
    final_channels,
    refract_angles,
    source_weights,
    theta_scan_geometry,
)
from .phd import compute_chi, energy_scan, height_fit_sweep
from .thermal import (
    correlated_msd_pair,
    damp_t_matrix,
    debye_waller_factor,
    debye_waller_msd,
)

__all__ = [
    "amplitudes_to_intensity",
    "angle_grid_hemisphere",
    "cdad_asymmetry",
    "compute_chi",
    "correlated_msd_pair",
    "damp_t_matrix",
    "debye_waller_factor",
    "debye_waller_msd",
    "dipole_polarization_vectors",
    "energy_scan",
    "final_channels",
    "height_fit_sweep",
    "pearson_r",
    "r_factor_chi",
    "r_factor_pendry",
    "r_factor_ra",
    "refract_angles",
    "source_weights",
    "theta_scan_geometry",
]

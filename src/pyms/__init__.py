"""pyms: Multiple scattering photoelectron diffraction from scratch."""

from .conventions import (
    ANG_TO_BOHR,
    BOHR_TO_ANG,
    EV_TO_RY,
    RY_TO_EV,
    assert_t_unitarity,
    channel_count,
    channel_index,
    ev_to_k,
    ev_to_ry,
    ry_to_ev,
)
from .backends import available_backends, backend_info, get_backend
from .atoms.radial import solve_radial_ivp, solve_radial_numerov
from .potential.models import (
    hydrogenic_1s_radial,
    screened_coulomb_potential,
    square_well_potential,
    zero_potential,
)
from .potential.phases import (
    hydrogenic_1s_to_kp_exact,
    phase_shift,
    phase_shifts,
    radial_dipole_integral,
    scattering_amplitude,
    solve_continuum_wave,
    square_well_exact_phase_shift,
    tl_from_delta,
    total_cross_section,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ANG_TO_BOHR",
    "BOHR_TO_ANG",
    "EV_TO_RY",
    "RY_TO_EV",
    "assert_t_unitarity",
    "available_backends",
    "backend_info",
    "channel_count",
    "channel_index",
    "ev_to_k",
    "ev_to_ry",
    "get_backend",
    "hydrogenic_1s_radial",
    "hydrogenic_1s_to_kp_exact",
    "phase_shift",
    "phase_shifts",
    "radial_dipole_integral",
    "ry_to_ev",
    "scattering_amplitude",
    "screened_coulomb_potential",
    "solve_continuum_wave",
    "solve_radial_ivp",
    "solve_radial_numerov",
    "square_well_exact_phase_shift",
    "square_well_potential",
    "tl_from_delta",
    "total_cross_section",
    "zero_potential",
]

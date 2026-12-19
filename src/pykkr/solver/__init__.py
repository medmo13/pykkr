"""Linear solvers for the multiple-scattering master equation (I - T G) X = B."""

from .solvers import (
    SolveInfo,
    estimate_spectral_radius,
    relative_residual,
    solve_dense_lu,
    solve_gmres,
    solve_series,
)

__all__ = [
    "SolveInfo",
    "estimate_spectral_radius",
    "relative_residual",
    "solve_dense_lu",
    "solve_gmres",
    "solve_series",
]

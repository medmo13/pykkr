"""Four-verb high-level workflow for pykkr: prepare -> dipole_sources -> solve -> observe."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .backends import Backend, get_backend
from .conventions import ANG_TO_BOHR, EV_TO_RY, channel_count, ev_to_ry, ry_to_ev
from .observables.ped import (
    amplitudes_to_intensity,
    dipole_polarization_vectors,
    final_channels,
    refract_angles,
    theta_scan_geometry,
)
from .observables.thermal import damp_t_matrix, debye_waller_msd

_SYMBOL_TO_Z: dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26,
    "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34,
    "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42,
    "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58,
    "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66,
    "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71, "Hf": 72, "Ta": 73, "W": 74,
    "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82,
    "Bi": 83, "Po": 84, "At": 85, "Rn": 86,
}

_L_MAP: dict[str, int] = {"s": 0, "p": 1, "d": 2, "f": 3}


def _species_to_z(species: str | int) -> int:
    if isinstance(species, (int, np.integer)):
        return int(species)
    sym = str(species).strip()
    if sym.isdigit():
        return int(sym)
    cap = sym[0].upper() + sym[1:].lower() if sym else ""
    if cap in _SYMBOL_TO_Z:
        return _SYMBOL_TO_Z[cap]
    raise ValueError(f"Unknown atomic species {species!r}.")


def _parse_core_l(core: str) -> int:
    match = re.search(r"([spdfSPDF])", core.strip())
    if not match:
        raise ValueError(f"Cannot parse angular momentum from core level {core!r}.")
    return _L_MAP[match.group(1).lower()]


@dataclass
class Cluster:
    """Atomic cluster geometry in Angstroms with species symbols or atomic numbers."""

    positions_ang: np.ndarray
    species: list[str | int]
    emitter_idx: int = 0
    z_surf_ang: float | None = None

    def __post_init__(self) -> None:
        self.positions_ang = np.asarray(self.positions_ang, dtype=float)
        if self.positions_ang.ndim != 2 or self.positions_ang.shape[1] != 3:
            raise ValueError(f"positions_ang must have shape [N, 3], got {self.positions_ang.shape}.")
        if len(self.species) != len(self.positions_ang):
            raise ValueError(
                f"species length ({len(self.species)}) must match atom count ({len(self.positions_ang)})."
            )
        if not (0 <= self.emitter_idx < len(self.positions_ang)):
            raise ValueError(f"emitter_idx {self.emitter_idx} out of range for {len(self.positions_ang)} atoms.")

    @property
    def positions_bohr(self) -> np.ndarray:
        """Atomic positions converted from Angstrom to Bohr radii."""
        return self.positions_ang * ANG_TO_BOHR

    @property
    def atomic_numbers(self) -> np.ndarray:
        """Integer atomic numbers ``Z`` corresponding to ``species``."""
        return np.array([_species_to_z(s) for s in self.species], dtype=int)

    @property
    def depth_bohr(self) -> np.ndarray:
        """Non-negative depth below the surface plane in Bohr radii."""
        z_surf_ang = float(np.max(self.positions_ang[:, 2])) if self.z_surf_ang is None else float(self.z_surf_ang)
        z_surf_bohr = z_surf_ang * ANG_TO_BOHR
        return np.maximum(z_surf_bohr - self.positions_bohr[:, 2], 0.0)


@dataclass
class PreparedSystem:
    """Precomputed multiple-scattering system at fixed (cluster, energy, potential)."""

    cluster: Cluster
    energy_ev: float
    energy_ry: float
    v_con_ev: float
    imfp_bohr: float | None
    k: complex
    lmax: int
    nL: int
    tl: np.ndarray
    propagator: str
    damping: str
    ra_order: int
    backend: Backend
    dtype: str
    temp_k: float
    operator: Any
    dense_A: np.ndarray | None
    radial_dipoles: dict[int, float]
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class SourceBatch:
    """Dipole-allowed emitter source columns E_emit for (I - T G) X = E_emit."""

    system: PreparedSystem
    core: str
    li: int
    channels: list[tuple[int, int]]
    E_emit: np.ndarray
    polarization: str
    light_dir: np.ndarray | None
    radial: dict[int, float]


@dataclass
class WaveSolution:
    """Solved cluster scattering wavefield X and solver diagnostics."""

    system: PreparedSystem
    sources: SourceBatch
    X: np.ndarray
    info: Any


@dataclass
class Observation:
    """Projected photoelectron diffraction intensity across detector angles."""

    theta_deg: np.ndarray
    phi_deg: np.ndarray
    kdir_int: np.ndarray
    intensity: np.ndarray
    direct: np.ndarray
    chi: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


def _compute_core_radial_dipoles(
    mt_cluster: Any,
    emitter_idx: int,
    core: str,
    energy_ev: float,
    lmax: int,
    *,
    e_fermi_ry: float,
    k_real: float,
    xc_part: str = "hl",
    xalpha: float = 0.0,
    n_grid: int = 1500,
) -> dict[int, float]:
    """Compute radial dipole integrals {lf: R_lf} for core shell from a cached MTCluster."""
    from scipy.interpolate import CubicSpline

    from .potential.phases import radial_dipole_integral, solve_continuum_wave
    from .potential.xc import SigmaTable

    shell_key = core.strip().lower()
    # Strip spin-orbit suffix if given (e.g. '2p3/2' -> '2p', '3d5/2' -> '3d')
    m = re.match(r"^(\d+[spdf])", shell_key)
    if m:
        shell_key = m.group(1)

    em_func = mt_cluster.funcs[emitter_idx]
    if shell_key not in em_func.orbitals:
        available = ", ".join(sorted(em_func.orbitals.keys()))
        raise ValueError(
            f"Core shell {core!r} (normalized {shell_key!r}) not found in emitter atom "
            f"Z={int(mt_cluster.Z[emitter_idx])} orbitals ({available}). "
            "Pass explicit radial={lf: value} to dipole_sources() to override."
        )

    lc = _parse_core_l(shell_key)
    e_tot_ry = float(e_fermi_ry) + float(energy_ev) * EV_TO_RY
    e_scat_ry = float(k_real) ** 2
    sig_table = SigmaTable(e_tot_ry, float(e_fermi_ry), n=300, part=xc_part)

    p_core = em_func.orbitals[shell_key]
    r_core_grid = em_func.r
    r_core_wf = p_core / r_core_grid
    core_spl = CubicSpline(np.log(r_core_grid), r_core_wf)
    rv_em = mt_cluster.rv_func(emitter_idx, e_tot_ry, sigma=sig_table, shift_interstitial=True, xalpha=xalpha)
    r_mt_i = float(mt_cluster.r_mt[emitter_idx])
    r_int_max = max(r_mt_i, min(float(r_core_grid[-1]), 15.0))
    z_i = float(mt_cluster.Z[emitter_idx])

    dipoles: dict[int, float] = {}
    for lf in (lc - 1, lc + 1):
        if 0 <= lf <= lmax:
            r_cont_grid, r_cont_wf, _ = solve_continuum_wave(
                rv_em,
                r_mt_i,
                e_scat_ry,
                lf,
                r_max=r_int_max,
                k=float(k_real),
                z_nuc=z_i,
                method="numerov",
                n_grid=n_grid,
            )
            valid = r_cont_grid > float(r_core_grid[0])
            rg = r_cont_grid[valid]
            rc_vals = np.where(
                rg <= float(r_core_grid[-1]),
                core_spl(np.log(np.clip(rg, r_core_grid[0], r_core_grid[-1]))),
                0.0,
            )
            dipoles[lf] = radial_dipole_integral(rg, rc_vals, r_cont_wf[valid])
    return dipoles


def _normalize_shell_key(core: str) -> str:
    s = core.strip().lower()
    m = re.match(r"^(\d+[spdf])", s)
    return m.group(1) if m else s


def prepare(
    cluster: Cluster,
    energy_ev: float,
    *,
    lmax: int = 8,
    v_con_ev: float = 0.0,
    imfp_bohr: float | None = None,
    temp_k: float = 0.0,
    theta_debye_k: float = 343.0,
    mass_amu: float = 63.546,
    tl: np.ndarray | None = None,
    core: str | None = None,
    propagator: str = "rtr",
    damping: str = "complex",
    ra_order: int = 3,
    relativistic: bool = False,
    backend: str = "auto",
    dtype: str = "complex128",
) -> PreparedSystem:
    """Prepare a multiple-scattering system once at fixed (cluster, energy, potential).

    When ``tl`` is None, builds a Mattheiss muffin-tin cluster and calls
    ``compute_cluster_scattering``. The effective inner-potential step relative to the
    external kinetic energy is ``V_0 = E_F - V_con`` (so ``v_con_ev = V_con - E_F`` and
    ``k^2 = E_kin - v_con_ev = E_kin + E_F - V_con`` matches ``compute_cluster_scattering``
    exactly).
    """
    if propagator not in {"rtr", "dense", "rehr_albers"}:
        raise ValueError(f"Unknown propagator {propagator!r}. Expected 'rtr', 'dense', or 'rehr_albers'.")
    if dtype not in {"complex128", "complex64"}:
        raise ValueError(f"Unknown dtype {dtype!r}. Expected 'complex128' or 'complex64'.")

    n_atoms = len(cluster.positions_ang)
    nL = channel_count(int(lmax))
    energy_f = float(energy_ev)
    energy_ry = float(ev_to_ry(energy_f))
    v_con_f = float(v_con_ev)
    radial_dipoles: dict[int, float] = {}
    provenance: dict[str, Any] = {"tl_source": "user" if tl is not None else "muffin_tin"}

    pos_bohr = cluster.positions_bohr
    scat_k_ry: complex | None = None

    if tl is None:
        from .potential.cluster import build_muffin_tin_cluster, compute_cluster_scattering

        core_init = _normalize_shell_key(core) if core is not None else "1s"
        mt = build_muffin_tin_cluster(pos_bohr, cluster.atomic_numbers)
        scat = compute_cluster_scattering(
            mt,
            energy_f,
            int(lmax),
            emitter_idx=cluster.emitter_idx,
            core_shell=core_init,
            relativistic=relativistic,
        )
        tl_arr = np.asarray(scat["tl"], dtype=np.complex128)
        radial_dipoles = {int(k_l): float(v_r) for k_l, v_r in scat.get("radial_dipoles", {}).items()}
        v_con_ry = float(scat["v_con_ry"])
        e_fermi_ry = float(mt.e_fermi)
        scat_k_ry = complex(scat["k_ry"])
        if v_con_f == 0.0:
            # Effective V_con relative to vacuum kinetic energy: E_kin - v_con_eff = E_kin + E_F - V_con.
            v_con_f = float(ry_to_ev(v_con_ry - e_fermi_ry))
        provenance.update(
            {
                "mt_cluster": mt,
                "dipole_core": core_init if radial_dipoles else None,
                "v_con_ry": v_con_ry,
                "e_fermi_ry": e_fermi_ry,
                "relativistic": bool(relativistic),
            }
        )
    else:
        tl_in = np.asarray(tl, dtype=np.complex128)
        if tl_in.ndim == 1:
            tl_arr = np.broadcast_to(tl_in[None, :], (n_atoms, int(lmax) + 1)).copy()
        elif tl_in.ndim == 2 and tl_in.shape == (n_atoms, int(lmax) + 1):
            tl_arr = tl_in.copy()
        else:
            raise ValueError(
                f"tl must have shape ({int(lmax) + 1},) or ({n_atoms}, {int(lmax) + 1}), got {tl_in.shape}."
            )

    if scat_k_ry is not None and v_con_ev == 0.0 and imfp_bohr is None:
        # Match compute_cluster_scattering's complex wavenumber exactly (includes E_F and HL Im Sigma).
        k_val = scat_k_ry
        imfp_val = float("inf") if k_val.imag <= 0.0 else float(0.5 / k_val.imag)
    else:
        if imfp_bohr is None:
            from .potential.xc import imfp_bohr as _imfp_curve

            imfp_val = float(_imfp_curve(energy_f))
        else:
            imfp_val = float(imfp_bohr)

        if scat_k_ry is not None and v_con_ev == 0.0:
            k_real: complex = complex(scat_k_ry.real, 0.0)
        else:
            e_kin_ry = (energy_f - v_con_f) * EV_TO_RY
            k_real = complex(np.sqrt(e_kin_ry + 0j))
        gamma = 0.0 if (imfp_val <= 0.0 or np.isinf(imfp_val)) else 0.5 / imfp_val
        k_val = k_real + 1j * gamma

    if temp_k > 0.0:
        msd = float(debye_waller_msd(float(temp_k), float(theta_debye_k), float(mass_amu)))
        tl_arr = damp_t_matrix(tl_arr, k_val, msd)
        provenance["debye_waller_msd_bohr2"] = msd

    be = get_backend(backend)
    operator: Any = None
    dense_A: np.ndarray | None = None

    if propagator == "rtr":
        from .operator.rtr import RTROperator

        operator = RTROperator(pos_bohr, tl_arr, k_val, int(lmax), damping=damping)
    elif propagator == "rehr_albers":
        from .operator.rehr_albers import RehrAlbersOperator

        operator = RehrAlbersOperator(pos_bohr, tl_arr, k_val, int(lmax), order=int(ra_order), damping=damping)
    elif propagator == "dense":
        from .operator.dense import build_A

        dense_A = build_A(pos_bohr, tl_arr, k_val, int(lmax), damping=damping)

    return PreparedSystem(
        cluster=cluster,
        energy_ev=energy_f,
        energy_ry=energy_ry,
        v_con_ev=v_con_f,
        imfp_bohr=imfp_val,
        k=k_val,
        lmax=int(lmax),
        nL=nL,
        tl=tl_arr,
        propagator=propagator,
        damping=damping,
        ra_order=int(ra_order),
        backend=be,
        dtype=dtype,
        temp_k=float(temp_k),
        operator=operator,
        dense_A=dense_A,
        radial_dipoles=radial_dipoles,
        provenance=provenance,
    )


def dipole_sources(
    system: PreparedSystem,
    core: str = "1s",
    polarization: str = "unpolarized",
    *,
    light_dir: np.ndarray | None = None,
    radial: dict[int, float] | None = None,
) -> SourceBatch:
    """Build dipole-allowed emitter source columns E_emit for (I - T G) X = E_emit."""
    li = _parse_core_l(core)
    channels = final_channels(li, system.lmax)
    if not channels:
        raise ValueError(f"No dipole-allowed final channels for core={core!r} with lmax={system.lmax}.")

    n_atoms = len(system.cluster.positions_ang)
    nL = system.nL
    iem = system.cluster.emitter_idx
    E_emit = np.zeros((n_atoms * nL, len(channels)), dtype=np.complex128)
    for col, (lf, mf) in enumerate(channels):
        L_f = lf * (lf + 1) + mf
        E_emit[iem * nL + L_f, col] = 1.0

    allowed_lf = sorted({lf for lf, _ in channels})
    shell_key = _normalize_shell_key(core)
    mt_cluster = system.provenance.get("mt_cluster")
    cached_core = system.provenance.get("dipole_core")

    if radial is not None:
        rad_dict = {int(k_l): float(v_r) for k_l, v_r in radial.items()}
    elif cached_core == shell_key and all(lf in system.radial_dipoles for lf in allowed_lf):
        rad_dict = {lf: system.radial_dipoles[lf] for lf in allowed_lf}
    elif mt_cluster is not None:
        # Lazily compute real atomic radial dipoles for the requested core shell from the cached MTCluster.
        computed = _compute_core_radial_dipoles(
            mt_cluster,
            iem,
            shell_key,
            system.energy_ev,
            system.lmax,
            e_fermi_ry=float(system.provenance.get("e_fermi_ry", mt_cluster.e_fermi)),
            k_real=float(np.real(system.k)),
        )
        rad_dict = {lf: computed[lf] for lf in allowed_lf}
    elif all(lf in system.radial_dipoles for lf in allowed_lf) and cached_core is None:
        rad_dict = {lf: system.radial_dipoles[lf] for lf in allowed_lf}
    else:
        rad_dict = {lf: 1.0 for lf in allowed_lf}

    ld_arr = None if light_dir is None else np.asarray(light_dir, dtype=float)
    return SourceBatch(
        system=system,
        core=core,
        li=li,
        channels=channels,
        E_emit=E_emit,
        polarization=polarization,
        light_dir=ld_arr,
        radial=rad_dict,
    )


def solve(
    system: PreparedSystem,
    sources: SourceBatch,
    method: str = "gmres",
    *,
    tol: float = 1e-8,
    restart: int = 50,
    maxiter: int = 200,
    max_order: int = 1,
) -> WaveSolution:
    """Solve (I - T G) X = E_emit using 'series', 'dense_lu', or 'gmres'."""
    from .solver.solvers import (
        SolveInfo,
        relative_residual,
        solve_dense_lu,
        solve_gmres,
        solve_series,
    )

    B = sources.E_emit
    be_name = system.backend.name
    dtype = system.dtype

    if method == "dense_lu":
        if system.dense_A is not None:
            A = system.dense_A
        else:
            from .operator.dense import build_A

            A = build_A(
                system.cluster.positions_bohr,
                system.tl,
                system.k,
                system.lmax,
                damping=system.damping,
            )
        X = solve_dense_lu(A, B, backend=be_name, dtype=dtype)
        res = relative_residual(lambda v: A @ v, X, B)
        info = SolveInfo(
            method="dense_lu",
            backend=be_name,
            dtype=dtype,
            converged=True,
            iterations=1,
            residuals=res,
        )
    elif method == "gmres":
        if system.operator is not None:
            matvec = system.operator.matvec
        else:
            A = system.dense_A
            matvec = lambda v: A @ v
        X, raw_info = solve_gmres(
            matvec,
            B,
            tol=tol,
            restart=restart,
            maxiter=maxiter,
            backend=be_name,
            dtype=dtype,
            return_info=True,
        )
        info = SolveInfo(
            method="gmres",
            backend=str(raw_info.get("backend", be_name)),
            dtype=str(raw_info.get("dtype", dtype)),
            converged=bool(raw_info.get("converged", True)),
            iterations=int(raw_info.get("iterations", 0)),
            residuals=np.asarray(raw_info.get("residuals", []), dtype=float),
            history=list(raw_info.get("history", [])),
        )
    elif method == "series":
        if system.operator is not None:
            apply_TG = system.operator.apply_TG
            matvec = system.operator.matvec
        else:
            A = system.dense_A
            apply_TG = lambda v: v - A @ v
            matvec = lambda v: A @ v
        X, s_info = solve_series(apply_TG, B, max_order=max_order, return_orders=True)
        res = relative_residual(matvec, X, B)
        info = SolveInfo(
            method="series",
            backend="cpu",
            dtype=dtype,
            converged=bool(np.max(res) < tol) if res.size else True,
            iterations=int(max_order),
            residuals=res,
            history=[float(n) for n in s_info.get("norms", [])],
        )
    else:
        raise ValueError(f"Unknown solver method {method!r}. Expected 'series', 'dense_lu', or 'gmres'.")

    return WaveSolution(system=system, sources=sources, X=X, info=info)


def observe(
    waves: WaveSolution,
    angles: tuple[np.ndarray, np.ndarray] | np.ndarray,
    *,
    refract: bool = True,
    polarization_weights: np.ndarray | None = None,
    th_light_deg: float = -55.0,
) -> Observation:
    """Project solved wavefield X onto detector angles (theta_deg, phi_deg) or kdir [nd, 3]."""
    system = waves.system
    sources = waves.sources
    cluster = system.cluster

    if isinstance(angles, tuple) and len(angles) == 2:
        th_in = np.asarray(angles[0], dtype=float)
        ph_in = np.asarray(angles[1], dtype=float)
        th_b, ph_b = np.broadcast_arrays(th_in, ph_in)
        out_shape = th_b.shape
        th_flat = th_b.ravel()
        ph_flat = ph_b.ravel()

        if refract and system.v_con_ev != 0.0:
            # In pykkr k^2 = E - V_con, so attractive inner potential has V_con < 0 and V_0 = -V_con > 0.
            th_eff = np.asarray(refract_angles(th_flat, system.energy_ev, -system.v_con_ev), dtype=float)
        else:
            th_eff = th_flat

        th_rad = np.radians(th_eff)
        ph_rad = np.radians(ph_flat)
        kdir_int = np.stack(
            [np.sin(th_rad) * np.cos(ph_rad), np.sin(th_rad) * np.sin(ph_rad), np.cos(th_rad)],
            axis=-1,
        )
        theta_out = th_b.copy()
        phi_out = ph_b.copy()
    else:
        kd = np.atleast_2d(np.asarray(angles, dtype=float))
        if kd.shape[-1] != 3:
            raise ValueError(f"angles must be (theta_deg, phi_deg) or array [nd, 3], got shape {kd.shape}.")
        norms = np.linalg.norm(kd, axis=-1, keepdims=True)
        if np.any(norms <= 0.0):
            raise ValueError("Direction vectors in angles must have strictly positive norm.")
        kdir_int = kd / norms
        th_eff = np.degrees(np.arccos(np.clip(kdir_int[:, 2], -1.0, 1.0)))
        ph_flat = np.degrees(np.arctan2(kdir_int[:, 1], kdir_int[:, 0])) % 360.0
        out_shape = (len(kdir_int),)
        theta_out = th_eff.copy()
        phi_out = ph_flat.copy()

    nd = len(kdir_int)
    if polarization_weights is not None:
        pw = np.asarray(polarization_weights, dtype=np.complex128)
        if pw.ndim == 1:
            eps_sets = np.broadcast_to(pw[None, None, :], (nd, 1, 3)).copy()
        elif pw.ndim == 2:
            eps_sets = np.broadcast_to(pw[None, :, :], (nd, pw.shape[0], 3)).copy()
        elif pw.ndim == 3 and pw.shape[0] == nd:
            eps_sets = pw
        else:
            raise ValueError(f"Incompatible polarization_weights shape {pw.shape} for nd={nd}.")
    elif sources.light_dir is not None or sources.polarization in {"circular_plus", "circular_minus"}:
        eps_sets = dipole_polarization_vectors(sources.polarization, kdir_int, sources.light_dir)
    elif sources.polarization == "unpolarized":
        _, eps_sets = theta_scan_geometry(th_eff, ph_flat, th_light_deg=th_light_deg)
    else:
        eps_sets = dipole_polarization_vectors(sources.polarization, kdir_int, None)

    gamma = float(np.imag(system.k))
    i_tot, i_dir = amplitudes_to_intensity(
        waves.X,
        cluster.positions_bohr,
        cluster.emitter_idx,
        system.tl,
        system.k,
        system.lmax,
        sources.li,
        kdir_int,
        eps_sets,
        sources.radial,
        cluster.depth_bohr,
        gamma,
        channels=sources.channels,
        backend=system.backend.name,
    )

    chi = np.where(i_dir > 1e-30, (i_tot - i_dir) / np.maximum(i_dir, 1e-30), 0.0)
    return Observation(
        theta_deg=theta_out,
        phi_deg=phi_out,
        kdir_int=kdir_int,
        intensity=i_tot.reshape(out_shape),
        direct=i_dir.reshape(out_shape),
        chi=chi.reshape(out_shape),
        metadata={
            "refract": refract,
            "polarization": sources.polarization,
            "v_con_ev": system.v_con_ev,
            "energy_ev": system.energy_ev,
        },
    )

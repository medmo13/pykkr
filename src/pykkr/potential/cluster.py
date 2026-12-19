"""Mattheiss superposition muffin-tin cluster potential builder (Rydberg, bohr).

For each atom ``i``, the electron density and Coulomb potential inside its
muffin-tin sphere equal its own free-atom values plus the spherical averages of
all neighboring atoms (Mattheiss 1964):

    <f(|r - d|)>_sphere(r) = [F(d + r) - F(|d - r|)] / (2 r d),
    F(s) = int_0^s f(t) t dt.

Radii:
    1. Norman radius ``R_N(i)`` encloses ``Z_i`` electrons of the superposed density.
    2. Touching muffin-tin radius ``r_MT(i) = (1 + overlap) * d_nn * R_N(i) / (R_N(i) + R_N(nn))``.

Unit boundary:
    ``pykkr.atoms.lda.solve_atom`` operates in Hartree atomic units. This module
    converts the atomic Coulomb potential to Rydberg (``vc = 2 * (-Z/r + V_H)``)
    so every potential, energy, and phase shift returned here is strictly Rydberg.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from ..atoms.dirac import dirac_phase_shifts
from ..atoms.lda import HA_TO_RY, solve_atom
from ..conventions import EV_TO_RY
from .phases import (
    phase_shifts,
    radial_dipole_integral,
    solve_continuum_wave,
    tl_from_delta,
)
from .xc import SigmaTable, fermi_level, im_sigma_hl, sigma_hl, vxalpha

_CORE_L = {"s": 0, "p": 1, "d": 2, "f": 3}


@dataclass
class AtomicFunctions:
    """Cached free-atom ``rho(r)`` [e/bohr^3] and Coulomb ``V_C(r)`` [Ry]."""

    Z: float
    r: np.ndarray
    rho: np.ndarray
    vc: np.ndarray
    orbitals: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        lr = np.log(self.r)

        def _cum_ft(f: np.ndarray) -> np.ndarray:
            g = f * self.r**2
            c = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(lr))])
            return c + 0.5 * g[0]

        self._F_rho = CubicSpline(lr, _cum_ft(self.rho))
        self._F_vc = CubicSpline(lr, _cum_ft(self.vc))
        self._s_rho = CubicSpline(lr, np.log(np.maximum(self.rho, 1e-300)))
        self._s_rvc = CubicSpline(lr, self.r * self.vc)
        self.rmax = float(self.r[-1])
        self._Fr_end = float(self._F_rho(lr[-1]))
        self._Fv_end = float(self._F_vc(lr[-1]))

    def F(self, which: str, s: float | np.ndarray) -> np.ndarray:
        """Cumulative integral ``F(s) = int_0^s f(t) t dt``."""
        s_arr = np.asarray(s, dtype=float)
        out = np.zeros_like(s_arr)
        inside = (s_arr > self.r[0]) & (s_arr < self.rmax)
        spl = self._F_rho if which == "rho" else self._F_vc
        out[inside] = spl(np.log(s_arr[inside]))
        out[s_arr >= self.rmax] = self._Fr_end if which == "rho" else self._Fv_end
        return out

    def own(self, which: str, r: float | np.ndarray) -> np.ndarray:
        """Evaluate own-atom ``rho(r)`` or ``V_C(r)`` (zero outside ``rmax``)."""
        r_arr = np.asarray(r, dtype=float)
        scalar = np.ndim(r) == 0
        r_1d = np.atleast_1d(r_arr)
        lr = np.log(np.clip(r_1d, self.r[0], self.rmax))
        if which == "rho":
            val = np.exp(self._s_rho(lr))
            val[r_1d > self.rmax] = 0.0
        else:
            val = self._s_rvc(lr) / np.maximum(r_1d, 1e-300)
            val[r_1d > self.rmax] = 0.0
        return float(val[0]) if scalar else val.reshape(r_arr.shape)

    def avg(self, which: str, r: float | np.ndarray, d: float) -> np.ndarray:
        """Spherical average around origin of ``f(|x - d|)`` at radius ``|x| = r``."""
        r_arr = np.asarray(r, dtype=float)
        scalar = np.ndim(r) == 0
        r_safe = np.maximum(np.atleast_1d(r_arr), 1e-12)
        val = (self.F(which, d + r_safe) - self.F(which, np.abs(d - r_safe))) / (2.0 * r_safe * d)
        return float(val[0]) if scalar else val.reshape(r_arr.shape)


def atomic_functions(
    Z: int | str,
    config: str | None = None,
    *,
    n_int: int = 2000,
    r_max: float = 60.0,
) -> AtomicFunctions:
    """Solve free atom via ``lda.solve_atom`` and return ``AtomicFunctions`` with ``V_C`` in Ry."""
    res = solve_atom(Z, config, n_int=n_int, r_max=r_max)
    r = res.r
    rho = res.n_x / (4.0 * np.pi * r**3)
    h = res.h
    q = h * (np.cumsum(res.n_x) - 0.5 * res.n_x)
    outer = h * (np.cumsum((res.n_x / r)[::-1])[::-1] - 0.5 * res.n_x / r)
    vh = q / r + outer
    vc_ry = HA_TO_RY * (-res.Z / r + vh)
    return AtomicFunctions(res.Z, r, rho, vc_ry, orbitals=dict(res.orbitals))


@dataclass
class MTCluster:
    """Mattheiss-superposed muffin-tin cluster (bohr, Rydberg)."""

    pos: np.ndarray
    Z: np.ndarray
    funcs: list[AtomicFunctions]
    r_norman: np.ndarray
    r_mt: np.ndarray
    vc_int: float
    rs_int: float
    outer_center: np.ndarray
    outer_radius: float
    e_fermi: float = 0.0
    x13_int: float = 0.0

    def density(self, i: int, r: float | np.ndarray) -> np.ndarray:
        """Superposed spherical electron density ``rho_i(r)`` [e/bohr^3] inside sphere ``i``."""
        out = self.funcs[i].own("rho", r)
        for j in range(len(self.pos)):
            if j != i:
                d = float(np.linalg.norm(self.pos[j] - self.pos[i]))
                out = out + self.funcs[j].avg("rho", r, d)
        return out

    def coulomb(self, i: int, r: float | np.ndarray) -> np.ndarray:
        """Superposed spherical Coulomb potential ``V_{C,i}(r)`` [Ry] inside sphere ``i``."""
        out = self.funcs[i].own("vc", r)
        for j in range(len(self.pos)):
            if j != i:
                d = float(np.linalg.norm(self.pos[j] - self.pos[i]))
                out = out + self.funcs[j].avg("vc", r, d)
        return out

    def potential(
        self,
        i: int,
        r: float | np.ndarray,
        energy_ry: float,
        sigma: SigmaTable,
        xalpha: float = 0.0,
    ) -> np.ndarray:
        """Return ``V_i(r; E) = V_C(r) + V_Xalpha(r) + Re Sigma_HL(r; E)`` in Ry."""
        rho = self.density(i, r)
        rho_safe = np.maximum(rho, 1e-60)
        rs = (3.0 / (4.0 * np.pi * rho_safe)) ** (1.0 / 3.0)
        return self.coulomb(i, r) + vxalpha(rho_safe, xalpha) + sigma(rs)

    def rv_func(
        self,
        i: int,
        energy_ry: float,
        sigma: SigmaTable | None = None,
        *,
        shift_interstitial: bool = True,
        xalpha: float = 0.0,
    ) -> Callable[[float | np.ndarray], float | np.ndarray]:
        """Return ``r * (V_i(r) - V_con)`` callable suitable for ``pykkr.potential.phases``."""
        sig = sigma if sigma is not None else SigmaTable(energy_ry, self.e_fermi)
        v_con = 0.0
        if shift_interstitial:
            v0 = self.vc_int - 6.0 * xalpha * self.x13_int
            v_con = v0 + sigma_hl(self.rs_int, energy_ry - self.e_fermi, part="hl")

        def _rv(r: float | np.ndarray) -> float | np.ndarray:
            r_arr = np.asarray(r, dtype=float)
            val = r_arr * (self.potential(i, r_arr, energy_ry, sig, xalpha=xalpha) - v_con)
            return float(val) if np.ndim(r) == 0 else val

        return _rv


def build_muffin_tin_cluster(
    pos_bohr: np.ndarray,
    Z: np.ndarray | Sequence[int],
    funcs: Sequence[AtomicFunctions] | None = None,
    *,
    n_mc: int = 100_000,
    seed: int = 0,
    overlap: float = 0.0,
    n_int: int = 1500,
) -> MTCluster:
    """Build Mattheiss-superposed muffin-tin cluster.

    If ``funcs`` is ``None``, solves each unique atomic species once using
    ``atomic_functions(z, n_int=n_int)``.
    """
    pos = np.asarray(pos_bohr, dtype=float)
    z_arr = np.asarray(Z, dtype=int)
    n_atoms = len(pos)
    if n_atoms < 2:
        raise ValueError("Cluster must contain at least 2 atoms to define touching muffin-tin radii.")

    if funcs is None:
        cache: dict[int, AtomicFunctions] = {}
        func_list: list[AtomicFunctions] = []
        for zi in z_arr:
            zk = int(zi)
            if zk not in cache:
                cache[zk] = atomic_functions(zk, n_int=n_int)
            func_list.append(cache[zk])
    else:
        func_list = list(funcs)

    dist_mat = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(dist_mat, np.inf)

    # Norman radii enclosing Z_i electrons of the superposed density
    tmp_cl = MTCluster(pos, z_arr, func_list, np.zeros(n_atoms), np.zeros(n_atoms), 0.0, 1.0, pos.mean(0), 1.0)
    r_norman = np.zeros(n_atoms, dtype=float)
    rq = np.geomspace(1e-6, 8.0, 3000)
    for i in range(n_atoms):
        rho_i = tmp_cl.density(i, rq)
        g = 4.0 * np.pi * rq**2 * rho_i
        q = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(rq))])
        r_norman[i] = float(np.interp(float(z_arr[i]), q, rq))

    nn = np.argmin(dist_mat, axis=1)
    dnn = dist_mat[np.arange(n_atoms), nn]
    r_mt = (1.0 + float(overlap)) * dnn * r_norman / (r_norman + r_norman[nn])

    # Outer bounding sphere and Monte Carlo interstitial averages
    center = pos.mean(axis=0)
    r_out = float(np.max(np.linalg.norm(pos - center, axis=1) + r_mt))
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n_mc, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    pts = center + u * (r_out * rng.random(n_mc) ** (1.0 / 3.0))[:, None]
    d_pts = np.linalg.norm(pts[:, None, :] - pos[None, :, :], axis=2)
    keep = np.all(d_pts > r_mt[None, :], axis=1)
    if not np.any(keep):
        # Fallback if high overlap covers the entire sample
        d_pts_use = d_pts
    else:
        d_pts_use = d_pts[keep]

    rho_tot = sum(func_list[j].own("rho", d_pts_use[:, j]) for j in range(n_atoms))
    vc_tot = sum(func_list[j].own("vc", d_pts_use[:, j]) for j in range(n_atoms))
    rho_int = float(np.mean(rho_tot))
    vc_int = float(np.mean(vc_tot))
    rs_int = float((3.0 / (4.0 * np.pi * max(rho_int, 1e-30))) ** (1.0 / 3.0))
    x13_int = float(np.mean((3.0 * np.maximum(rho_tot, 0.0) / (8.0 * np.pi)) ** (1.0 / 3.0)))
    e_fermi = fermi_level(vc_int, rs_int)

    return MTCluster(
        pos=pos,
        Z=z_arr,
        funcs=func_list,
        r_norman=r_norman,
        r_mt=r_mt,
        vc_int=vc_int,
        rs_int=rs_int,
        outer_center=center,
        outer_radius=r_out,
        e_fermi=e_fermi,
        x13_int=x13_int,
    )


build_cluster = build_muffin_tin_cluster


def _core_l(core_shell: str) -> int:
    s = core_shell.strip().lower()
    if len(s) < 2 or s[-1] not in _CORE_L:
        raise ValueError(f"Invalid core shell label {core_shell!r} (expected e.g. '1s', '2p', '3d', '4f').")
    return _CORE_L[s[-1]]


def compute_cluster_scattering(
    mt_cluster: MTCluster,
    energy_ev: float,
    lmax: int,
    *,
    emitter_idx: int = 0,
    core_shell: str = "1s",
    xc_part: str = "hl",
    xalpha: float = 0.0,
    relativistic: bool = False,
    n_grid: int = 1500,
) -> dict[str, Any]:
    """Compute energy-dependent phase shifts, ``t_l``, ``V_con``, and radial dipole integrals."""
    n_atoms = len(mt_cluster.pos)
    e_kin_ry = float(energy_ev) * EV_TO_RY
    v0_int = mt_cluster.vc_int - 6.0 * xalpha * mt_cluster.x13_int
    e_fermi = fermi_level(v0_int, mt_cluster.rs_int)
    # Absolute internal energy E = E_F + E_kin (or relative to vacuum if caller passes large E_kin)
    e_tot_ry = e_fermi + e_kin_ry
    sigma_int_re = sigma_hl(mt_cluster.rs_int, e_kin_ry, part=xc_part)
    sigma_int_im = im_sigma_hl(mt_cluster.rs_int, e_kin_ry)
    v_con_ry = float(v0_int + sigma_int_re)
    k_ry = complex(np.sqrt(complex(max(e_tot_ry - v_con_ry, 1e-6), -sigma_int_im)))
    k_real = float(max(k_ry.real, 1e-6))
    e_scat_ry = k_real * k_real

    sig_table = SigmaTable(e_tot_ry, e_fermi, n=300, part=xc_part)
    deltas = np.zeros((n_atoms, lmax + 1), dtype=float)
    tl = np.zeros((n_atoms, lmax + 1), dtype=np.complex128)
    t_plus = np.zeros((n_atoms, lmax + 1), dtype=np.complex128) if relativistic else None
    t_minus = np.zeros((n_atoms, lmax + 1), dtype=np.complex128) if relativistic else None

    rv_em_fast = None
    for i in range(n_atoms):
        # Pre-tabulate r*(V_i(r) - V_con) on a log grid so ODE solvers evaluate in O(1)
        r_min_i = float(mt_cluster.funcs[i].r[0])
        r_mt_i = float(mt_cluster.r_mt[i])
        r_tab = np.geomspace(max(r_min_i, 1e-12), r_mt_i, 2000)
        rv_raw = mt_cluster.rv_func(i, e_tot_ry, sigma=sig_table, shift_interstitial=True, xalpha=xalpha)
        rv_tab = np.asarray(rv_raw(r_tab), dtype=float)
        lr_tab = np.log(r_tab)
        rv_spl = CubicSpline(lr_tab, rv_tab)
        z_i = float(mt_cluster.Z[i])
        rv_0 = -2.0 * z_i

        def rv_i(r: float | np.ndarray, _spl=rv_spl, _r0=r_tab[0], _rm=r_mt_i, _rv0=rv_0) -> float | np.ndarray:
            if np.ndim(r) == 0:
                rf = float(r)
                if rf <= _r0:
                    return _rv0
                return float(_spl(np.log(min(rf, _rm))))
            ra = np.asarray(r, dtype=float)
            out = _spl(np.log(np.clip(ra, _r0, _rm)))
            return np.where(ra <= _r0, _rv0, out)

        if i == emitter_idx:
            rv_em_fast = rv_i

        if relativistic:
            dres = dirac_phase_shifts(
                rv_i, r_mt_i, e_scat_ry, lmax, z_nuc=z_i, n_grid=n_grid
            )
            deltas[i] = dres["delta_avg"]
            tl[i] = dres["t_avg"]
            t_plus[i] = dres["t_plus"]    # type: ignore[index]
            t_minus[i] = dres["t_minus"]  # type: ignore[index]
        else:
            d_i = phase_shifts(
                rv_i,
                r_mt_i,
                e_scat_ry,
                lmax,
                k=k_real,
                z_nuc=z_i,
                method="numerov",
                n_grid=n_grid,
            )
            deltas[i] = d_i
            tl[i] = tl_from_delta(d_i)

    # Radial dipole matrix elements for core_shell (s, p, d, f supported)
    lc = _core_l(core_shell)
    em_func = mt_cluster.funcs[emitter_idx]
    shell_key = core_shell.strip().lower()
    radial_dipoles: dict[int, float] = {}
    if shell_key in em_func.orbitals:
        p_core = em_func.orbitals[shell_key]
        r_core_grid = em_func.r
        r_core_wf = p_core / r_core_grid
        core_spl = CubicSpline(np.log(r_core_grid), r_core_wf)
        rv_em = rv_em_fast if rv_em_fast is not None else mt_cluster.rv_func(
            emitter_idx, e_tot_ry, sigma=sig_table, shift_interstitial=True, xalpha=xalpha
        )
        r_int_max = max(float(mt_cluster.r_mt[emitter_idx]), min(float(r_core_grid[-1]), 15.0))
        for lf in (lc - 1, lc + 1):
            if 0 <= lf <= lmax:
                r_cont_grid, r_cont_wf, _ = solve_continuum_wave(
                    rv_em,
                    float(mt_cluster.r_mt[emitter_idx]),
                    e_scat_ry,
                    lf,
                    r_max=r_int_max,
                    k=k_real,
                    z_nuc=float(mt_cluster.Z[emitter_idx]),
                    method="numerov",
                    n_grid=n_grid,
                )
                valid = r_cont_grid > float(r_core_grid[0])
                rg = r_cont_grid[valid]
                rc_vals = np.where(rg <= float(r_core_grid[-1]), core_spl(np.log(np.clip(rg, r_core_grid[0], r_core_grid[-1]))), 0.0)
                radial_dipoles[lf] = radial_dipole_integral(rg, rc_vals, r_cont_wf[valid])

    return {
        "v_con_ry": v_con_ry,
        "k_ry": k_ry,
        "deltas": deltas,
        "tl": tl,
        "radial_dipoles": radial_dipoles,
        "t_plus": t_plus,
        "t_minus": t_minus,
    }

"""Free-atom Kohn-Sham LDA solver (spherical, non-spin-polarized, VWN5 / PZ81).

This module solves the radial Kohn-Sham equation on a logarithmic grid x = ln(r)
in **Hartree atomic units** (hbar = m = e = 1, energies in Hartree, distances in
bohr) so that total energies and orbital eigenvalues compare directly against the
NIST SRD 141 atomic reference database (Kotochigova et al., 1997).

Unit boundary
-------------
All scattering modules in ``pykkr`` (``pykkr.potential``, ``pykkr.atoms.dirac``)
use **Rydberg atomic units** (hbar = 1, 2m = 1, ``1 Ha = 2 Ry``). Use
``result.potential_ry`` or multiply energies/potentials by ``2.0`` whenever
passing LDA outputs to the scattering layer.

Mathematical formulation
------------------------
For each orbital P_{nl}(r) = r R_{nl}(r), the radial Kohn-Sham equation is:

    -1/2 P''(r) + [l(l+1)/(2 r^2) + V_KS(r)] P(r) = eps P(r)

Changing variables to x = ln(r) and y(x) = P(r) / sqrt(r) removes the first
derivative and yields a symmetric Sturm-Liouville equation:

    -y''(x) + [(l + 1/2)^2 + 2 r^2 V_KS(r)] y(x) = 2 eps r^2 y(x)

Second-order central differences produce a symmetric tridiagonal generalized
eigenproblem solved via ``scipy.linalg.eigh_tridiagonal``. Because all grid and
quadrature errors are even powers of the step size h, Richardson extrapolation
over h, h/2, h/4 cancels both O(h^2) and O(h^4) errors.

Orbital normalization:
    ``orbitals[label]`` stores ``P(r) = r * R(r)`` normalized so that
    ``int_0^inf R(r)^2 r^2 dr = int_0^inf P(r)^2 dr = int P(r)^2 r dx = 1``,
    i.e. ``np.sum(P**2 * r) * h == 1.0``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh_tridiagonal

HA_TO_RY = 2.0
L_LETTERS: str = "spdf"

CORES: dict[str, str] = {
    "He": "1s2",
    "Ne": "1s2 2s2 2p6",
    "Ar": "1s2 2s2 2p6 3s2 3p6",
    "Kr": "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6",
    "Xe": "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s2 5p6",
}

# Neutral ground-state configurations for Z = 1..86 (NIST SRD 141 ordering).
ELEMENTS: dict[int, tuple[str, str]] = {
    1: ("H", "1s1"),
    2: ("He", "1s2"),
    3: ("Li", "[He] 2s1"),
    4: ("Be", "[He] 2s2"),
    5: ("B", "[He] 2s2 2p1"),
    6: ("C", "[He] 2s2 2p2"),
    7: ("N", "[He] 2s2 2p3"),
    8: ("O", "[He] 2s2 2p4"),
    9: ("F", "[He] 2s2 2p5"),
    10: ("Ne", "[He] 2s2 2p6"),
    11: ("Na", "[Ne] 3s1"),
    12: ("Mg", "[Ne] 3s2"),
    13: ("Al", "[Ne] 3s2 3p1"),
    14: ("Si", "[Ne] 3s2 3p2"),
    15: ("P", "[Ne] 3s2 3p3"),
    16: ("S", "[Ne] 3s2 3p4"),
    17: ("Cl", "[Ne] 3s2 3p5"),
    18: ("Ar", "[Ne] 3s2 3p6"),
    19: ("K", "[Ar] 4s1"),
    20: ("Ca", "[Ar] 4s2"),
    21: ("Sc", "[Ar] 3d1 4s2"),
    22: ("Ti", "[Ar] 3d2 4s2"),
    23: ("V", "[Ar] 3d3 4s2"),
    24: ("Cr", "[Ar] 3d5 4s1"),
    25: ("Mn", "[Ar] 3d5 4s2"),
    26: ("Fe", "[Ar] 3d6 4s2"),
    27: ("Co", "[Ar] 3d7 4s2"),
    28: ("Ni", "[Ar] 3d8 4s2"),
    29: ("Cu", "[Ar] 3d10 4s1"),
    30: ("Zn", "[Ar] 3d10 4s2"),
    31: ("Ga", "[Ar] 3d10 4s2 4p1"),
    32: ("Ge", "[Ar] 3d10 4s2 4p2"),
    33: ("As", "[Ar] 3d10 4s2 4p3"),
    34: ("Se", "[Ar] 3d10 4s2 4p4"),
    35: ("Br", "[Ar] 3d10 4s2 4p5"),
    36: ("Kr", "[Ar] 3d10 4s2 4p6"),
    37: ("Rb", "[Kr] 5s1"),
    38: ("Sr", "[Kr] 5s2"),
    39: ("Y", "[Kr] 4d1 5s2"),
    40: ("Zr", "[Kr] 4d2 5s2"),
    41: ("Nb", "[Kr] 4d4 5s1"),
    42: ("Mo", "[Kr] 4d5 5s1"),
    43: ("Tc", "[Kr] 4d5 5s2"),
    44: ("Ru", "[Kr] 4d7 5s1"),
    45: ("Rh", "[Kr] 4d8 5s1"),
    46: ("Pd", "[Kr] 4d10"),
    47: ("Ag", "[Kr] 4d10 5s1"),
    48: ("Cd", "[Kr] 4d10 5s2"),
    49: ("In", "[Kr] 4d10 5s2 5p1"),
    50: ("Sn", "[Kr] 4d10 5s2 5p2"),
    51: ("Sb", "[Kr] 4d10 5s2 5p3"),
    52: ("Te", "[Kr] 4d10 5s2 5p4"),
    53: ("I", "[Kr] 4d10 5s2 5p5"),
    54: ("Xe", "[Kr] 4d10 5s2 5p6"),
    55: ("Cs", "[Xe] 6s1"),
    56: ("Ba", "[Xe] 6s2"),
    57: ("La", "[Xe] 5d1 6s2"),
    58: ("Ce", "[Xe] 4f1 5d1 6s2"),
    59: ("Pr", "[Xe] 4f3 6s2"),
    60: ("Nd", "[Xe] 4f4 6s2"),
    61: ("Pm", "[Xe] 4f5 6s2"),
    62: ("Sm", "[Xe] 4f6 6s2"),
    63: ("Eu", "[Xe] 4f7 6s2"),
    64: ("Gd", "[Xe] 4f7 5d1 6s2"),
    65: ("Tb", "[Xe] 4f9 6s2"),
    66: ("Dy", "[Xe] 4f10 6s2"),
    67: ("Ho", "[Xe] 4f11 6s2"),
    68: ("Er", "[Xe] 4f12 6s2"),
    69: ("Tm", "[Xe] 4f13 6s2"),
    70: ("Yb", "[Xe] 4f14 6s2"),
    71: ("Lu", "[Xe] 4f14 5d1 6s2"),
    72: ("Hf", "[Xe] 4f14 5d2 6s2"),
    73: ("Ta", "[Xe] 4f14 5d3 6s2"),
    74: ("W", "[Xe] 4f14 5d4 6s2"),
    75: ("Re", "[Xe] 4f14 5d5 6s2"),
    76: ("Os", "[Xe] 4f14 5d6 6s2"),
    77: ("Ir", "[Xe] 4f14 5d7 6s2"),
    78: ("Pt", "[Xe] 4f14 5d9 6s1"),
    79: ("Au", "[Xe] 4f14 5d10 6s1"),
    80: ("Hg", "[Xe] 4f14 5d10 6s2"),
    81: ("Tl", "[Xe] 4f14 5d10 6s2 6p1"),
    82: ("Pb", "[Xe] 4f14 5d10 6s2 6p2"),
    83: ("Bi", "[Xe] 4f14 5d10 6s2 6p3"),
    84: ("Po", "[Xe] 4f14 5d10 6s2 6p4"),
    85: ("At", "[Xe] 4f14 5d10 6s2 6p5"),
    86: ("Rn", "[Xe] 4f14 5d10 6s2 6p6"),
}

SYMBOL_TO_Z: dict[str, int] = {sym: z for z, (sym, _) in ELEMENTS.items()}
Z_TO_SYMBOL: dict[int, str] = {z: sym for z, (sym, _) in ELEMENTS.items()}
DEFAULT_CONFIGS: dict[int, str] = {z: cfg for z, (_, cfg) in ELEMENTS.items()}


def default_config(z: int) -> str:
    """Return neutral ground-state configuration string for atomic number ``Z`` (1..86)."""
    zi = int(z)
    if zi not in DEFAULT_CONFIGS:
        raise ValueError(f"Atomic number Z={z} outside supported range 1..86.")
    return DEFAULT_CONFIGS[zi]


def element_info(element: int | str) -> tuple[int, str, str]:
    """Resolve an atomic number or element symbol to ``(Z, symbol, config)``."""
    if isinstance(element, str):
        sym = element.strip().capitalize()
        if sym not in SYMBOL_TO_Z:
            raise ValueError(f"Unknown element symbol {element!r}.")
        z = SYMBOL_TO_Z[sym]
    else:
        z = int(element)
        if z not in ELEMENTS:
            raise ValueError(f"Element Z={z} outside supported range 1..86.")
        sym = ELEMENTS[z][0]
    return z, sym, ELEMENTS[z][1]


def parse_config(config: str) -> list[tuple[int, int, float]]:
    """Expand ``'[Ar] 3d10 4s1'`` -> ``[(n, l, occ), ...]`` sorted by ``(n, l)``."""
    s = config.strip()
    m = re.match(r"\[(\w+)\]\s*(.*)", s)
    if m:
        core_key = m.group(1)
        if core_key not in CORES:
            raise ValueError(f"Unknown noble-gas core [{core_key}].")
        s = CORES[core_key] + " " + m.group(2)
    occ: dict[tuple[int, int], float] = {}
    for tok in s.split():
        mm = re.fullmatch(r"(\d+)([spdf])([\d.]+)", tok)
        if not mm:
            raise ValueError(f"Bad orbital token {tok!r} in configuration {config!r}.")
        n = int(mm.group(1))
        l = L_LETTERS.index(mm.group(2))
        f = float(mm.group(3))
        if l >= n:
            raise ValueError(f"Invalid quantum numbers l >= n in {tok!r}.")
        occ[(n, l)] = occ.get((n, l), 0.0) + f
    return [(n, l, f) for (n, l), f in sorted(occ.items())]


# ----------------------------------------------------------------- LDA XC functionals
# Vosko-Wilk-Nusair (1980) paramagnetic VWN5 parameters
_VWN_A, _VWN_X0, _VWN_B, _VWN_C = 0.0310907, -0.10498, 3.72744, 12.9352
_VWN_Q = np.sqrt(4.0 * _VWN_C - _VWN_B**2)
_VWN_XX0 = _VWN_X0**2 + _VWN_B * _VWN_X0 + _VWN_C

# Perdew-Zunger (1981) unpolarized correlation parameters
_PZ_GAMMA = -0.1423
_PZ_BETA1 = 1.0529
_PZ_BETA2 = 0.3334
_PZ_A = 0.0311
_PZ_B = -0.048
_PZ_C = 0.0020
_PZ_D = -0.0116


def lda_xc(rho: np.ndarray, functional: str = "vwn5") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(eps_xc, v_xc)`` in Hartree per electron.

    Parameters
    ----------
    rho : np.ndarray
        Electron density in electrons / bohr^3.
    functional : {"vwn5", "pz81"}, default "vwn5"
        Correlation functional paired with Dirac-Slater exchange.
    """
    rho_safe = np.maximum(np.asarray(rho, dtype=float), 1e-60)
    ex = -0.75 * (3.0 * rho_safe / np.pi) ** (1.0 / 3.0)
    vx = (4.0 / 3.0) * ex

    rs = (3.0 / (4.0 * np.pi * rho_safe)) ** (1.0 / 3.0)
    key = functional.lower()
    if key in ("vwn", "vwn5"):
        x = np.sqrt(rs)
        x_poly = x * x + _VWN_B * x + _VWN_C
        at = np.arctan(_VWN_Q / (2.0 * x + _VWN_B))
        ec = _VWN_A * (
            np.log(x * x / x_poly)
            + 2.0 * _VWN_B / _VWN_Q * at
            - _VWN_B * _VWN_X0 / _VWN_XX0
            * (np.log((x - _VWN_X0) ** 2 / x_poly) + 2.0 * (_VWN_B + 2.0 * _VWN_X0) / _VWN_Q * at)
        )
        dat = -2.0 * _VWN_Q / (_VWN_Q**2 + (2.0 * x + _VWN_B) ** 2)
        dec = _VWN_A * (
            2.0 / x
            - (2.0 * x + _VWN_B) / x_poly
            + 2.0 * _VWN_B / _VWN_Q * dat
            - _VWN_B * _VWN_X0 / _VWN_XX0
            * (
                2.0 / (x - _VWN_X0)
                - (2.0 * x + _VWN_B) / x_poly
                + 2.0 * (_VWN_B + 2.0 * _VWN_X0) / _VWN_Q * dat
            )
        )
        vc = ec - (x / 6.0) * dec
    elif key == "pz81":
        ec = np.empty_like(rs)
        vc = np.empty_like(rs)
        high = rs < 1.0
        low = ~high
        if np.any(high):
            rsh = rs[high]
            lrs = np.log(rsh)
            ec[high] = _PZ_A * lrs + _PZ_B + _PZ_C * rsh * lrs + _PZ_D * rsh
            vc[high] = ec[high] - (_PZ_A + _PZ_C * rsh * (lrs + 1.0) + _PZ_D * rsh) / 3.0
        if np.any(low):
            rsl = rs[low]
            sr = np.sqrt(rsl)
            denom = 1.0 + _PZ_BETA1 * sr + _PZ_BETA2 * rsl
            ec[low] = _PZ_GAMMA / denom
            vc[low] = ec[low] * (1.0 + (7.0 / 6.0) * _PZ_BETA1 * sr + (4.0 / 3.0) * _PZ_BETA2 * rsl) / denom
    else:
        raise ValueError(f"Unknown LDA functional {functional!r}. Expected 'vwn5' or 'pz81'.")

    return ex + ec, vx + vc


# ----------------------------------------------------------------- logarithmic grid
@dataclass
class LogGrid:
    """Uniform grid in ``x = ln(r)`` with zero Dirichlet endpoints at ``r_min``, ``r_max``."""

    Z: float
    n_int: int
    r_max: float = 60.0
    r_min_scaled: float = 1e-12
    x: np.ndarray = field(init=False)
    r: np.ndarray = field(init=False)
    h: float = field(init=False)

    def __post_init__(self) -> None:
        x0 = np.log(self.r_min_scaled / float(self.Z))
        x1 = np.log(self.r_max)
        self.h = (x1 - x0) / self.n_int
        self.x = x0 + self.h * np.arange(1, self.n_int)
        self.r = np.exp(self.x)

    def integrate(self, f: np.ndarray) -> float:
        """Trapezoid integral over interior points (endpoints are zero)."""
        return float(self.h * np.sum(f))

    def cumulative(self, f: np.ndarray) -> np.ndarray:
        """Forward cumulative integral ``int_{x0}^{x_i} f dx``."""
        return self.h * (np.cumsum(f) - 0.5 * f)

    def cumulative_from_end(self, f: np.ndarray) -> np.ndarray:
        """Backward cumulative integral ``int_{x_i}^{x1} f dx``."""
        return self.h * (np.cumsum(f[::-1])[::-1] - 0.5 * f)


def thomas_fermi_potential(Z: float, r: np.ndarray) -> np.ndarray:
    """Initial screening potential ``V(r)`` in Hartree (tail clamped to ``<= -1/r``)."""
    b = 0.8853 * float(Z) ** (-1.0 / 3.0)
    t = r / b
    phi = 1.0 / (
        1.0
        + 0.02747 * t**0.5
        + 1.243 * t
        - 0.1486 * t**1.5
        + 0.2302 * t**2
        + 0.007298 * t**2.5
        + 0.006944 * t**3
    )
    return np.minimum(-float(Z) * phi / r, -1.0 / r)


@dataclass
class AtomResult:
    """Self-consistent free-atom Kohn-Sham LDA solution (Hartree atomic units)."""

    Z: float
    config: str
    n_int: int
    h: float
    iterations: int
    residual: float
    eig: dict[str, float]              # orbital label -> eigenvalue (Hartree)
    energies: dict[str, float]         # Etot, Ekin, Ecoul, Eenuc, Exc (Hartree)
    r: np.ndarray                      # radial grid [n_int-1] (bohr)
    V: np.ndarray                      # converged KS potential [n_int-1] (Hartree)
    n_x: np.ndarray                    # 4 * pi * r^3 * rho(r) [n_int-1]
    orbitals: dict[str, np.ndarray]    # P_{nl}(r) = r R_{nl}(r), int P^2 r dx = 1

    @property
    def rho(self) -> np.ndarray:
        """Spherical electron density ``rho(r)`` in electrons / bohr^3."""
        return self.n_x / (4.0 * np.pi * self.r**3)

    @property
    def potential_ry(self) -> np.ndarray:
        """Converged Kohn-Sham potential ``V_KS(r)`` converted to Rydberg."""
        return HA_TO_RY * self.V

    @property
    def etot_ha(self) -> float:
        """Total electronic energy in Hartree."""
        return float(self.energies["Etot"])

    @property
    def etot_ry(self) -> float:
        """Total electronic energy in Rydberg."""
        return HA_TO_RY * float(self.energies["Etot"])

    def radial_wavefunction(self, orbital: str) -> np.ndarray:
        """Return ``R_{nl}(r) = P_{nl}(r) / r`` for a bound shell."""
        if orbital not in self.orbitals:
            raise KeyError(f"Orbital {orbital!r} not available; choose from {sorted(self.orbitals)}.")
        return self.orbitals[orbital] / self.r


def _orbital_label(n: int, l: int) -> str:
    return f"{n}{L_LETTERS[l]}"


def _solve_orbitals(
    grid: LogGrid, V: np.ndarray, orbs: list[tuple[int, int, float]]
) -> dict[tuple[int, int], tuple[float, np.ndarray]]:
    r, h = grid.r, grid.h
    out: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
    by_l: dict[int, list[int]] = {}
    for n, l, _ in orbs:
        by_l.setdefault(l, []).append(n)
    for l, ns in by_l.items():
        kmax = max(ns) - l
        d = (2.0 / h**2 + (l + 0.5) ** 2 + 2.0 * r**2 * V) / (2.0 * r**2)
        e = -1.0 / (2.0 * h**2 * r[:-1] * r[1:])
        w, z = eigh_tridiagonal(d, e, select="i", select_range=(0, kmax - 1), tol=1e-14)
        for n in ns:
            k = n - l - 1
            zk = z[:, k]
            i0 = int(np.argmax(np.abs(zk) > 1e-8 * np.abs(zk).max()))
            sign = 1.0 if zk[i0] >= 0.0 else -1.0
            out[(n, l)] = (float(w[k]), zk * sign)
    return out


def _density_and_potential(
    grid: LogGrid,
    orbs: list[tuple[int, int, float]],
    sol: dict[tuple[int, int], tuple[float, np.ndarray]],
    functional: str = "vwn5",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r, h = grid.r, grid.h
    n_x = np.zeros_like(r)
    for n, l, f in orbs:
        n_x += f * sol[(n, l)][1] ** 2 / h
    rho = n_x / (4.0 * np.pi * r**3)
    q = grid.cumulative(n_x)
    outer = grid.cumulative_from_end(n_x / r)
    vh = q / r + outer
    exc, vxc = lda_xc(rho, functional=functional)
    return n_x, rho, vh, exc, vxc


def solve_atom(
    Z: int | str,
    config: str | None = None,
    *,
    n_int: int = 2000,
    r_max: float = 60.0,
    functional: str = "vwn5",
    max_iter: int = 500,
    tol: float = 1e-10,
    mix: float = 0.25,
    anderson: int = 6,
    V0: np.ndarray | None = None,
    verbose: bool = False,
) -> AtomResult:
    """Solve self-consistent spherical Kohn-Sham LDA atom (Hartree a.u.)."""
    if isinstance(Z, str) or config is None:
        z_num, _, cfg_def = element_info(Z)
        z_val = float(z_num)
        cfg = cfg_def if config is None else config
    else:
        z_val = float(Z)
        cfg = config

    orbs = parse_config(cfg)
    nelec = sum(f for _, _, f in orbs)
    if abs(nelec - z_val) > 1e-12:
        raise ValueError(f"Configuration {cfg!r} has {nelec} electrons, expected Z = {z_val}.")

    grid = LogGrid(z_val, n_int, r_max)
    r = grid.r
    vin = thomas_fermi_potential(z_val, r) if V0 is None else V0.copy()

    hist_v: list[np.ndarray] = []
    hist_r: list[np.ndarray] = []
    res = float("inf")
    sol: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
    n_x = vh = exc = vxc = np.zeros_like(r)
    it = 0

    for it in range(1, max_iter + 1):
        sol = _solve_orbitals(grid, vin, orbs)
        n_x, _, vh, exc, vxc = _density_and_potential(grid, orbs, sol, functional=functional)
        vout = -z_val / r + vh + vxc
        r_res = r * (vout - vin)
        res = float(np.max(np.abs(r_res)))
        if verbose and (it % 20 == 0 or res < tol):
            print(f"  it {it:4d}  max|r dV| = {res:.3e}")
        if res < tol:
            break
        hist_v.append(r * vin)
        hist_r.append(r_res)
        if len(hist_v) > anderson:
            hist_v.pop(0)
            hist_r.pop(0)
        u_in, u_res = hist_v[-1], hist_r[-1]
        if len(hist_v) > 1:
            dr_mat = np.array([hist_r[-1] - hr for hr in hist_r[:-1]])
            du_mat = np.array([hist_v[-1] - hv for hv in hist_v[:-1]])
            gram = dr_mat @ dr_mat.T
            gram += 1e-12 * np.trace(gram) * np.eye(len(gram))
            coeff = np.linalg.solve(gram, dr_mat @ u_res)
            u_in = u_in - coeff @ du_mat
            u_res = u_res - coeff @ dr_mat
        vin = (u_in + mix * u_res) / r
    else:
        raise RuntimeError(f"Z={z_val} SCF did not converge in {max_iter} iterations (res={res:.3e}).")

    sum_eps = sum(f * sol[(n, l)][0] for n, l, f in orbs)
    e_enuc = -z_val * grid.integrate(n_x / r)
    e_coul = 0.5 * grid.integrate(n_x * vh)
    e_xc = grid.integrate(n_x * exc)
    e_kin = sum_eps - grid.integrate(n_x * vin)
    e_tot = e_kin + e_coul + e_enuc + e_xc

    eig = {_orbital_label(n, l): sol[(n, l)][0] for n, l, _ in orbs}
    p_orbs = {
        _orbital_label(n, l): sol[(n, l)][1] / np.sqrt(grid.h * r)
        for n, l, _ in orbs
    }
    return AtomResult(
        Z=z_val,
        config=cfg,
        n_int=n_int,
        h=grid.h,
        iterations=it,
        residual=res,
        eig=eig,
        energies={
            "Etot": e_tot,
            "Ekin": e_kin,
            "Ecoul": e_coul,
            "Eenuc": e_enuc,
            "Exc": e_xc,
        },
        r=r,
        V=vin,
        n_x=n_x,
        orbitals=p_orbs,
    )


def richardson(values: list[float]) -> float:
    """Richardson extrapolation for errors in even powers of h (h, h/2, ...)."""
    n = len(values)
    if n == 0:
        raise ValueError("richardson() requires at least one value.")
    if n == 1:
        return float(values[0])
    if n == 2:
        return float((4.0 * values[1] - values[0]) / 3.0)
    if n == 3:
        a, b, c = values
        r1 = (4.0 * b - a) / 3.0
        r2 = (4.0 * c - b) / 3.0
        return float((16.0 * r2 - r1) / 15.0)
    # General Neville-style Richardson tableau for even powers of h (step ratio 2).
    row = [float(v) for v in values]
    for p in range(1, n):
        factor = float(4 ** p)
        row = [(factor * row[i + 1] - row[i]) / (factor - 1.0) for i in range(n - p)]
    return float(row[0])


def solve_atom_extrapolated(
    Z: int | str,
    config: str | None = None,
    n_int: int = 1500,
    levels: int = 3,
    **kw,
) -> tuple[dict[str, float], dict[str, float], list[AtomResult]]:
    """Solve at ``n_int * 2**k`` intervals (``k = 0..levels-1``) and extrapolate."""
    runs: list[AtomResult] = []
    for k in range(levels):
        runs.append(solve_atom(Z, config, n_int=n_int * 2**k, **kw))
    eig = {key: richardson([rr.eig[key] for rr in runs]) for key in runs[0].eig}
    en = {key: richardson([rr.energies[key] for rr in runs]) for key in runs[0].energies}
    return eig, en, runs

# `pykkr` Architecture Contract (v0.1.0 → v1.0.0)

**Status:** Frozen  
**Applies to:** All modules under `src/pykkr/`, tests under `tests/`, and executable notebooks under `book/`.  
**Design principle:** Separate the problem along the three physical reasons to recompute — **prepare** a cluster scattering system once at fixed `(geometry, energy, potential)`, **solve** the linear system for dipole-allowed emitter source columns, and **observe** the resulting wavefield across arbitrary detector grids and polarization weights.

Every module must be student-readable, strictly adhere to the frozen conventions below, and produce identical results (within dtype precision) across CPU (`numpy`/`scipy`) and GPU (`torch` CUDA).

---

## 1. Frozen Physical Units, Indexing, and Sign Conventions

Source of truth: [`src/pykkr/conventions.py`](../src/pykkr/conventions.py).

| Quantity | Convention | Notes |
|---|---|---|
| Length | **bohr** ($a_0$) | `ANG_TO_BOHR = 1 / 0.529177210903`, `BOHR_TO_ANG = 0.529177210903` |
| Energy & potential | **Rydberg** (Ry) | $\hbar = 1$, $2m = 1$; `RY_TO_EV = 13.605693122994`, `EV_TO_RY = 1 / RY_TO_EV` |
| Speed of light (Ry) | $c_{\text{Ry}} = 2 / \alpha \approx 274.071998168$ | Note: Hartree atomic units use $c_{\text{Ha}} = 1/\alpha \approx 137.036$; in Rydberg units ($2m=1$), $c_{\text{Ry}} = 2 c_{\text{Ha}}$ |
| Complex wavenumber | $k = \sqrt{(E - V_{\text{con}}) + i\gamma}$ | In $\text{bohr}^{-1}$; for real $V_{\text{con}}$ and inelastic mean free path $\lambda$ (bohr), $k = \sqrt{E_{\text{Ry}} - V_{\text{con,Ry}}} + \frac{i}{2\lambda}$ |
| Angular index | $L = \ell(\ell + 1) + m$ | 0-based, $0 \le L < n_L = (\ell_{\max} + 1)^2$, $-\ell \le m \le \ell$ |
| Spherical harmonics | Condon–Shortley complex $Y_{\ell m}(\hat{\mathbf{r}})$ | $Y_{00} = 1/\sqrt{4\pi}$, $Y_{\ell,-m} = (-1)^m Y_{\ell m}^*$ |
| Spherical Hankel | Outgoing $h_\ell^{(1)}(z) = j_\ell(z) + i y_\ell(z)$ | Valid for complex $z$; $h_0^{(1)}(z) = -i e^{iz}/z$ |
| Single-site $t$-matrix | $t_\ell = \sin\delta_\ell\, e^{i\delta_\ell}$ (dimensionless) | For real potentials, **unitarity** is $\|1 + 2i t_\ell\| = 1$ (`assert_t_unitarity`). *(Note: `ROADMAP.md` wrote $2ik t_\ell$ in prose; the frozen code uses dimensionless $t_\ell = k f_\ell$, so $\|1 + 2i t_\ell\| = 1$.)* |
| Scattering amplitude | $f(\theta) = \frac{1}{k}\sum_{\ell=0}^{\ell_{\max}} (2\ell+1) t_\ell P_\ell(\cos\theta)$ | Units of bohr |
| Free propagator block | $G_{iL, jL'}(\mathbf{R}) = 4\pi i \sum_{L''} i^{\ell''} h_{\ell''}^{(1)}(kr) Y_{L''}(\hat{\mathbf{R}}) \int Y_{L'} Y_L^* Y_{L''}^* \,d\Omega$ | Bond vector $\mathbf{R} = \mathbf{R}_i - \mathbf{R}_j$, $m'' = m' - m$, $G_{ii} = 0$. Check: for $\ell=\ell'=0$, $G_{ij} = e^{ikr}/(kr)$. |
| Damping modes | `damping="complex"` or `"msspec"` | `"complex"`: $h_{\ell''}^{(1)}(kr)$ with complex $k$. `"msspec"`: $h_{\ell''}^{(1)}(\operatorname{Re} k \cdot r)\, e^{-\operatorname{Im} k \cdot r}$. |
| Master equation | $(I - T G) X = E_{\text{emit}}$ | $A = I - T G$ has shape `[N*nL, N*nL]`. $T$ is diagonal with entries $t_{\ell}^{(i)}$ on atom $i$. $E_{\text{emit}}$ has shape `[N*nL, q]` containing unit columns on emitter channels $L_F = (\ell_f, m_f)$ with $\ell_f = \ell_c \pm 1$, $0 \le \ell_f \le \ell_{\max}$ (at most $q = 4\ell_c + 2$ columns). |
| Flat vector layout | `v` of shape `[N * nL]` or `[N * nL, nrhs]` | Atom-major, then 0-based `L = l*(l+1) + m`. Index for atom `i`, channel `L` is `i * nL + L`. |
| Padded RTR layout | `x` of shape `[N, lmax + 1, 2 * lmax + 1]` | `x[i, l, m + lmax]`, zero for $\|m\| > \ell$. Used internally by `RTROperator` and `rtr_matvec`. |

> **Unit warning (LDA vs. scattering):** `src/pykkr/atoms/lda.py` solves the bound-atom Kohn–Sham equation internally in **Hartree** atomic units (matching NIST SRD 141 total energies directly, where $1\text{ Ha} = 2\text{ Ry} = 27.211386245988\text{ eV}$). Every potential returned to `pykkr.potential` or `pykkr.atoms.dirac` must be converted to **Rydberg** ($V_{\text{Ry}} = 2 V_{\text{Ha}}$) and explicitly documented in docstrings.

---

## 2. Module Layout & Ownership Map

```text
src/pykkr/
├── __init__.py          # Top-level re-exports (v0.1.0 preserved)
├── conventions.py       # Frozen units, channel indexing, assert_t_unitarity  [v0.1.0]
├── atoms/
│   ├── __init__.py      # [v0.1.0]
│   ├── radial.py        # Numerov & DOP853 radial Schrödinger solvers           [v0.1.0]
│   ├── lda.py           # Free-atom Kohn–Sham LDA solver (Z = 1..86)
│   └── dirac.py         # Relativistic Dirac radial solver & spin-orbit t_kappa
├── potential/
│   ├── __init__.py      # [v0.1.0]
│   ├── models.py        # Analytic potentials & hydrogenic 1s radial wf       [v0.1.0]
│   ├── phases.py        # Phase shifts, t_l, f(theta), dipole integrals       [v0.1.0]
│   ├── xc.py            # Hedin–Lundqvist self-energy & IMFP curves
│   └── cluster.py       # Mattheiss muffin-tin cluster potential builder
├── operator/
│   ├── __init__.py
│   ├── gfun.py          # lm_index, ylm, hankel1, w3j, gaunt, gaunt table
│   ├── dense.py         # Dense G(R) blocks & A = I - T G assembly
│   ├── rtr.py           # Exact O(lmax^3) Axial Rotation-Translation operator
│   └── rehr_albers.py   # Separable Rehr–Albers propagator (orders 1..6)
├── solver/
│   ├── __init__.py
│   └── solvers.py       # Spectral radius, Born/series, Dense LU, GMRES
├── backends/
│   ├── __init__.py      # Backend registry & auto-selection
│   ├── cpu.py           # NumPy/SciPy reference backend
│   └── gpu.py           # PyTorch CUDA backend (complex128 & complex64)
├── observables/
│   ├── __init__.py
│   ├── ped.py           # Dipole weights, polarization, refraction, CDAD
│   ├── phd.py           # Energy scans, chi(k), height-fit sweeps
│   ├── thermal.py       # Debye–Waller MSD & Pendry thermal t_l
│   └── metrics.py       # R_a, R_chi, Pendry R_P, Pearson r
├── api.py               # Four-verb API: Cluster, prepare, dipole_sources, solve, observe
├── data.py              # Curated real experimental datasets & benchmarks
└── plotting.py          # Colorblind-safe textbook style, schematics & plots
```

**Dependency direction (no circular imports):**
```text
conventions
   └── atoms/{radial,lda,dirac}
          └── potential/{models,phases,xc,cluster}
                 └── operator/{gfun,dense,rtr,rehr_albers}
                        └── backends/{cpu,gpu}
                               └── solver/solvers
                                      └── observables/{ped,phd,thermal,metrics}
                                             └── api
data, plotting  (standalone leaf modules; may import conventions only)
```

---

## 3. Existing v0.1.0 Contract (Do Not Break)

- `pykkr.conventions`: `RY_TO_EV`, `EV_TO_RY`, `BOHR_TO_ANG`, `ANG_TO_BOHR`, `ev_to_ry`, `ry_to_ev`, `ev_to_k`, `channel_index`, `channel_count`, `assert_t_unitarity`.
- `pykkr.atoms.radial`: `solve_radial_numerov`, `solve_radial_ivp`.
- `pykkr.potential.models`: `zero_potential`, `square_well_potential`, `screened_coulomb_potential`, `hydrogenic_1s_radial`.
- `pykkr.potential.phases`: `phase_shift`, `phase_shifts`, `solve_continuum_wave`, `tl_from_delta`, `scattering_amplitude`, `total_cross_section`, `square_well_exact_phase_shift`, `radial_dipole_integral`, `hydrogenic_1s_to_kp_exact`.
- `pykkr.backends`: `Backend`, `NumPyBackend`, `TorchGPUBackend`, `available_backends`, `get_backend`, `backend_info`.

---

## 4. Detailed Module Contracts

### 4.1 `src/pykkr/atoms/lda.py`

Non-spin-polarized spherical Kohn–Sham LDA solver on a logarithmic radial grid $x = \ln r$, supporting `Z = 1..86` with VWN5 (or PZ81) correlation. Internally **Hartree atomic units**; outputs explicitly labelled.

```python
L_LETTERS: str = "spdf"
CORES: dict[str, str]                 # Noble-gas shortcuts: He, Ne, Ar, Kr, Xe
DEFAULT_CONFIGS: dict[int, str]       # Ground-state configs for Z = 1..86

def parse_config(config: str) -> list[tuple[int, int, float]]:
    """Expand '[Ar] 3d10 4s1' -> [(n, l, occ), ...] sorted by (n, l)."""

def default_config(z: int) -> str:
    """Return neutral ground-state configuration string for atomic number Z (1..86)."""

def lda_xc(rho: np.ndarray, functional: str = "vwn5") -> tuple[np.ndarray, np.ndarray]:
    """Return (eps_xc, v_xc) in Hartree per electron. functional in {'vwn5', 'pz81'}."""

@dataclass
class LogGrid:
    Z: float
    n_int: int
    r_max: float = 60.0
    r_min_scaled: float = 1e-12
    # Computed attributes: x [n_int-1], r [n_int-1], h (float)
    def integrate(self, f: np.ndarray) -> float: ...
    def cumulative(self, f: np.ndarray) -> np.ndarray: ...
    def cumulative_from_end(self, f: np.ndarray) -> np.ndarray: ...

@dataclass
class AtomResult:
    Z: float
    config: str
    n_int: int
    h: float
    iterations: int
    residual: float
    eig: dict[str, float]             # e.g. {'1s': -19.86..., ...} in Hartree
    energies: dict[str, float]        # {'Etot', 'Ekin', 'Ecoul', 'Eenuc', 'Exc'} in Hartree
    r: np.ndarray                     # [n_int-1] bohr
    V: np.ndarray                     # [n_int-1] converged KS potential (Hartree)
    n_x: np.ndarray                   # [n_int-1] 4*pi*r^3*rho(r)
    orbitals: dict[str, np.ndarray]   # e.g. {'1s': P_1s(r), ...} where P = r * R(r), int P^2 dr/r = 1 (in x: int (P^2/r) dx = 1)

def thomas_fermi_potential(Z: float, r: np.ndarray) -> np.ndarray:
    """Initial screening potential V(r) in Hartree."""

def solve_atom(
    Z: int,
    config: str | None = None,
    *,
    n_int: int = 2000,
    r_max: float = 60.0,
    functional: str = "vwn5",
    max_iter: int = 200,
    tol: float = 1e-10,
    mix: float = 0.25,
) -> AtomResult:
    """Solve self-consistent spherical Kohn–Sham LDA atom (Hartree a.u.)."""
```

**Note on orbital normalization:** For `P(r) = r * R(r)` on the log grid $x = \ln r$ ($dr = r\,dx$), normalization is $\int_0^\infty R(r)^2 r^2 \, dr = \int_0^\infty P(r)^2 \, dr = \int P(r)^2 r \, dx = 1$. Document clearly that `orbitals[label]` is `P(r) = r * R(r)` normalized so `np.sum(P**2 * r) * h == 1.0`.

---

### 4.2 `src/pykkr/atoms/dirac.py`

Relativistic Dirac radial equation solver in **Rydberg atomic units** (`hbar = 1`, `2m = 1`).
For relativistic quantum number $\kappa$:
- $\kappa = -(\ell + 1)$ gives $j = \ell + 1/2$
- $\kappa = +\ell$ (for $\ell \ge 1$) gives $j = \ell - 1/2$

```python
C_RY_DEFAULT: float = 2.0 * 137.035999084   # ~274.072 in Rydberg atomic units

@dataclass(frozen=True)
class DiracResult:
    l: int
    kappa: int                        # -(l+1) or +l
    j: float                          # l + 0.5 or l - 0.5
    delta: float                      # phase shift in (-pi/2, pi/2] (or continuous unwrapped)
    t_kappa: complex                  # sin(delta) * exp(1j * delta)
    r: np.ndarray                     # [n_grid] radial grid (bohr)
    g: np.ndarray                     # [n_grid] large component g(r) = r * G(r)
    f: np.ndarray                     # [n_grid] small component f(r) = r * F(r)

def kappa_to_lj(kappa: int) -> tuple[int, float]:
    """Return (l, j) from nonzero integer Dirac quantum number kappa."""

def lj_to_kappa(l: int, j: float) -> int:
    """Return Dirac kappa for valid (l, j = l +/- 0.5)."""

def solve_dirac_radial(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    kappa: int,
    *,
    c_au: float = C_RY_DEFAULT,
    z_nuc: float = 0.0,
    n_grid: int = 2000,
) -> DiracResult:
    """Integrate the coupled radial Dirac equations from 0 to r_mt and match to spherical Bessel functions."""

def dirac_phase_shift(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    kappa: int,
    *,
    c_au: float = C_RY_DEFAULT,
    z_nuc: float = 0.0,
    n_grid: int = 2000,
) -> float:
    """Return relativistic scattering phase shift delta_kappa (rad)."""

def dirac_phase_shifts(
    rv_func: Callable,
    r_mt: float,
    energy_ry: float,
    lmax: int,
    *,
    c_au: float = C_RY_DEFAULT,
    z_nuc: float = 0.0,
    n_grid: int = 2000,
) -> dict[str, np.ndarray]:
    """Compute relativistic phase shifts and t-matrices up to lmax.

    Returns dict with keys:
      'delta_plus':  float64 [lmax+1]  for j = l + 1/2 (kappa = -(l+1))
      'delta_minus': float64 [lmax+1]  for j = l - 1/2 (kappa = +l); index 0 equals delta_plus[0]
      't_plus':      complex128 [lmax+1]
      't_minus':     complex128 [lmax+1]
      't_avg':       complex128 [lmax+1]  ((l+1)*t_plus + l*t_minus) / (2*l + 1)
      'delta_avg':   float64 [lmax+1]  spin-averaged phase shift
      'splitting':   float64 [lmax+1]  delta_plus - delta_minus
    """

def spin_averaged_tl(t_plus: np.ndarray, t_minus: np.ndarray) -> np.ndarray:
    """Compute ((l+1)*t_plus[l] + l*t_minus[l]) / (2*l + 1) for l = 0..lmax."""
```

**Guaranteed invariant:** As `c_au -> infinity` (e.g. `c_au = 1e4 * C_RY_DEFAULT`), `delta_plus[l]`, `delta_minus[l]`, and `t_avg[l]` converge to non-relativistic `pykkr.potential.phases.phase_shift` and `tl_from_delta`.

---

### 4.3 `src/pykkr/potential/xc.py`

Energy-dependent optical potential (Hedin–Lundqvist self-energy) and electron inelastic mean free path (IMFP) in Rydberg atomic units.

```python
def sigma_hl(rs: float, ekin_ry: float, part: str = "hl") -> float:
    """Real part of Hedin–Lundqvist self-energy Re Sigma(rs, ekin) in Ry.
    part in {'hl', 'dh'} ('dh' = Dirac–Hara exchange only).
    """

def hedin_lundqvist_potential(
    energy_ry: float | np.ndarray,
    rs: float,
    *,
    e_fermi_ry: float = 0.0,
    include_imag: bool = True,
) -> complex | np.ndarray:
    """Complex Hedin–Lundqvist optical potential Sigma = Re Sigma + i Im Sigma (Ry).
    Sign convention: Re Sigma < 0 (attractive inner potential),
    Im Sigma <= 0 (damping for outgoing photoelectron e^{ikr} with Im k > 0).
    """

def fermi_level(vc_int_ry: float, rs_int: float) -> float:
    """Interstitial Fermi energy E_F = V_c,int + k_F (k_F - 2.16 / pi) in Ry."""

def imfp_bohr(energy_ev: float | np.ndarray, rs: float | None = None, model: str = "universal") -> float | np.ndarray:
    """Inelastic mean free path lambda in bohr.
    model in {'universal', 'seah_dench', 'hl'}.
    'universal' / 'seah_dench': Seah–Dench universal curve (converted from nm to bohr).
    'hl': derived from Hedin–Lundqvist Im Sigma via lambda = Re(k) / |Im Sigma|.
    """

def vxalpha(rho: float | np.ndarray, alpha: float = 0.707) -> float | np.ndarray:
    """Slater X-alpha exchange potential -6 alpha (3 rho / 8 pi)^(1/3) in Ry."""

class SigmaTable:
    """Cubic spline of Re Sigma_HL(rs) in ln(rs) at fixed energy (Ry) for fast radial grids."""
    def __init__(
        self,
        energy_ry: float,
        e_fermi_ry: float,
        rs_min: float = 1e-3,
        rs_max: float = 20.0,
        n: int = 600,
        part: str = "hl",
    ) -> None: ...
    def __call__(self, rs: float | np.ndarray) -> np.ndarray: ...
```

---

### 4.4 `src/pykkr/potential/cluster.py`

Mattheiss superposition muffin-tin potential builder (converting LDA Hartree Coulomb potentials to Rydberg internally).

```python
@dataclass
class AtomicFunctions:
    """Cached free-atom rho(r) [e/bohr^3] and Coulomb V_C(r) [Ry] with spherical-average integrals."""
    Z: float
    r: np.ndarray                     # bohr
    rho: np.ndarray                   # e / bohr^3
    vc: np.ndarray                    # Ry
    orbitals: dict[str, np.ndarray] = field(default_factory=dict)  # normalized P(r) = r*R(r)
    def F(self, which: str, s: float | np.ndarray) -> np.ndarray: ...
    def own(self, which: str, r: float | np.ndarray) -> np.ndarray: ...
    def avg(self, which: str, r: float | np.ndarray, d: float) -> np.ndarray: ...

def atomic_functions(Z: int, config: str | None = None, *, n_int: int = 2000, r_max: float = 60.0) -> AtomicFunctions:
    """Solve free atom via lda.solve_atom and return AtomicFunctions with V_C in Ry."""

@dataclass
class MTCluster:
    pos: np.ndarray                   # float64 [N, 3] bohr
    Z: np.ndarray                     # int [N]
    funcs: list[AtomicFunctions]      # length N
    r_norman: np.ndarray              # float64 [N] Norman radii (bohr)
    r_mt: np.ndarray                  # float64 [N] touching muffin-tin radii (bohr)
    vc_int: float                     # interstitial Coulomb average (Ry)
    rs_int: float                     # interstitial Wigner–Seitz radius (bohr)
    outer_center: np.ndarray          # float64 [3] (bohr)
    outer_radius: float               # bohr
    e_fermi: float = 0.0              # interstitial Fermi level (Ry)
    x13_int: float = 0.0              # interstitial average of (3 rho / 8 pi)^(1/3)

    def density(self, i: int, r: float | np.ndarray) -> np.ndarray: ...
    def coulomb(self, i: int, r: float | np.ndarray) -> np.ndarray: ...
    def potential(
        self,
        i: int,
        r: float | np.ndarray,
        energy_ry: float,
        sigma: SigmaTable,
        xalpha: float = 0.0,
    ) -> np.ndarray:
        """Return V_i(r; E) = V_C(r) + V_Xalpha(r) + Re Sigma_HL(r; E) in Ry."""
    def rv_func(
        self,
        i: int,
        energy_ry: float,
        sigma: SigmaTable | None = None,
        *,
        shift_interstitial: bool = True,
        xalpha: float = 0.0,
    ) -> Callable[[float | np.ndarray], float | np.ndarray]:
        """Return r * (V_i(r) - V_con) callable suitable for pykkr.potential.phases."""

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
    If funcs is None, solves unique atomic species automatically via atomic_functions().
    """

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
    """Compute energy-dependent phase shifts, t_l, V_con, and radial dipole integrals.

    Returns dict:
      'v_con_ry': float
      'k_ry': complex
      'deltas': float64 [N, lmax+1]
      'tl': complex128 [N, lmax+1]
      'radial_dipoles': dict[int, float]   # {lf: R_{lf}} for lf = l_core +/- 1 (in [0, lmax])
      't_plus': complex128 [N, lmax+1] | None
      't_minus': complex128 [N, lmax+1] | None
    """
```

*(Note: `build_cluster = build_muffin_tin_cluster` may be kept as a convenience alias if desired.)*

---

### 4.5 `src/pykkr/operator/gfun.py`

Special functions and exact Gaunt coefficients (pure NumPy/stdlib; no JAX or PyTorch dependency).

```python
def lm_index(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Return integer arrays (l, m) each of shape [(lmax+1)^2] for L = l*(l+1) + m."""

def ylm(lmax: int, vecs: np.ndarray) -> np.ndarray:
    """Complex Condon–Shortley Y_L(vecs^) for vectors vecs[..., 3].
    Returns complex128 array of shape [..., (lmax+1)^2]. Y_00 = 1 / sqrt(4*pi).
    """

def hankel1(lmax: int, z: complex | np.ndarray) -> np.ndarray:
    """Outgoing spherical Hankel h_l^(1)(z) = j_l(z) + i y_l(z) for l = 0..lmax.
    Returns complex128 array of shape z.shape + (lmax+1,). Supports complex z.
    """

def w3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """Exact Wigner 3j symbol (cached rational arithmetic internally)."""

def gaunt(l1: int, m1: int, l2: int, m2: int, l3: int, m3: int) -> float:
    """Real Gaunt integral int Y_{l1,m1} Y_{l2,m2} Y_{l3,m3} dOmega."""

@lru_cache(maxsize=None)
def propagator_gaunt_table(lmax: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sparse table for G(R): returns (rows L, cols L', lpp_idx L'', coef)
    where coef = 4*pi*i * i^{l''} * int Y_{L'} Y*_L Y*_{L''} dOmega (m'' = m' - m).
    """
```

---

### 4.6 `src/pykkr/operator/dense.py`

Dense reference propagator and matrix builder.

```python
def g_blocks(
    R: np.ndarray,
    k: complex,
    lmax: int,
    damping: str = "complex",
) -> np.ndarray:
    """Propagator blocks G(R) of shape [p, nL, nL] for bond vectors R = R_i - R_j.
    Accepts R of shape [3] or [p, 3] (always returns [p, nL, nL], complex128).
    damping in {'complex', 'msspec'}.
    """

def build_A(
    pos: np.ndarray,
    tl: np.ndarray,
    k: complex,
    lmax: int,
    damping: str = "complex",
) -> np.ndarray:
    """Assemble dense master matrix A = I - T G of shape [N*nL, N*nL], complex128.
    pos: float64 [N, 3] (bohr). tl: complex128 [N, lmax+1] (or [lmax+1] broadcast to all atoms).
    """
```

---

### 4.7 `src/pykkr/operator/rtr.py`

Exact Axial Rotation–Translation (`R-T-R`) matrix-free operator in $O(\ell_{\max}^3)$ per pair (pure NumPy CPU reference; exposes cached arrays so `pykkr.backends.gpu` can mirror the exact same factorization on CUDA with zero recomputation of Wigner/Gaunt tables!).

```python
FRAME_Q: np.ndarray   # Fixed generic 3x3 orthogonal matrix avoiding ±z pole singularities

def rot_x(theta: float) -> np.ndarray: ...
def rot_z(theta: float) -> np.ndarray: ...
def wigner_quad(lmax: int, Q: np.ndarray) -> np.ndarray:
    """W(Q)_{mm'} per l, padded shape [lmax+1, 2*lmax+1, 2*lmax+1], complex128."""
def w0_matrix(lmax: int) -> np.ndarray: ...
def frame_matrix(lmax: int) -> np.ndarray: ...
def axial_table(lmax: int) -> np.ndarray:
    """C[m+lmax, l, l', l''] shape [2*lmax+1, lmax+1, lmax+1, 2*lmax+1], complex128."""
def pair_list(n_atoms: int) -> tuple[np.ndarray, np.ndarray]:
    """Return off-diagonal directed pair indices (i, j) each of shape [N*(N-1)]."""

class RTROperator:
    """Exact matrix-free Axial R-T-R operator for A = I - T G.

    Can be initialized with geometry (pos, tl, k, lmax) for direct matvec(x) calls,
    OR with just lmax for reusable table-only mode (used by GPU backends).
    """
    def __init__(
        self,
        pos: np.ndarray | None = None,
        tl: np.ndarray | None = None,
        k: complex | None = None,
        lmax: int = 0,
        *,
        damping: str = "complex",
        rc: float | None = None,
        width: float = 1.0,
    ) -> None: ...

    # Attributes exposed for GPU backend reuse (all NumPy arrays):
    # lmax, nL, damping, rc, width, W0, W0h, Q, WQ, WQh, C, mvec, ls, ms, pairs, n_atoms, tl, geo

    def build_geometry(self, pos: np.ndarray, k: complex, pairs: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        """Return {'A': complex128 [p, lmax+1, lmax+1, lmax+1], 'ea': complex128 [p, 2*lmax+1], 'eb': complex128 [p, 2*lmax+1]}."""

    def to_pad(self, v: np.ndarray, n_atoms: int | None = None) -> np.ndarray:
        """Convert [N*nL] -> [N, lmax+1, 2*lmax+1] or [N*nL, nrhs] -> [nrhs, N, lmax+1, 2*lmax+1]."""

    def from_pad(self, x: np.ndarray) -> np.ndarray:
        """Inverse of to_pad."""

    def apply_G(self, x: np.ndarray) -> np.ndarray:
        """Apply G to flat vector x [N*nL] or batch [N*nL, nrhs]; returns same shape, complex128."""

    def apply_TG(self, x: np.ndarray) -> np.ndarray:
        """Apply T G to flat vector x [N*nL] or batch [N*nL, nrhs]; returns same shape, complex128."""

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply A = I - T G to flat vector x [N*nL] or batch [N*nL, nrhs]; returns same shape, complex128."""
```

> **Note on constructor convenience:** Support both `RTROperator(pos, tl, k, lmax, damping=...)` AND `RTROperator(lmax=lmax, damping=...)` cleanly so students can write `op = RTROperator(pos, tl, k, lmax)` directly while `gpu.py` can also pull `(W0, W0h, WQ, WQh, C, ls, ms)` directly from `op`. Make sure `apply_G`, `apply_TG`, and `matvec` accept **both** 1D `[N*nL]` and 2D `[N*nL, nrhs]` arrays!

---

### 4.8 `src/pykkr/operator/rehr_albers.py`

Separable Rehr–Albers propagator factorization for high kinetic energies and comparison against exact `R-T-R` across truncation orders `order = 1..6`.

```python
def rehr_albers_block(
    R: np.ndarray,
    k: complex,
    lmax: int,
    order: int = 3,
    damping: str = "complex",
) -> np.ndarray:
    """Separable Rehr–Albers approximation to G(R) for bond vector R [3] or [p, 3].
    Returns complex128 [nL, nL] if R.ndim == 1, or [p, nL, nL] if R.ndim == 2.
    order in {1, 2, 3, 4, 5, 6}: truncation order of the separable expansion.
    """

class RehrAlbersOperator:
    """Matrix-free Rehr–Albers operator for A = I - T G (same interface as RTROperator)."""
    def __init__(
        self,
        pos: np.ndarray,
        tl: np.ndarray,
        k: complex,
        lmax: int,
        *,
        order: int = 3,
        damping: str = "complex",
        rc: float | None = None,
    ) -> None: ...

    def apply_G(self, x: np.ndarray) -> np.ndarray:
        """Apply G_RA to [N*nL] or [N*nL, nrhs]."""

    def apply_TG(self, x: np.ndarray) -> np.ndarray:
        """Apply T G_RA to [N*nL] or [N*nL, nrhs]."""

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply (I - T G_RA) to [N*nL] or [N*nL, nrhs]."""
```

*(Note: For `order -> lmax + 1`, the Rehr–Albers separable representation approaches exact `G(R)`; for `order = 1..6`, error decreases systematically with both `order` and `|k * r|`.)*

---

### 4.9 `src/pykkr/backends/` (`__init__.py`, `cpu.py`, `gpu.py`)

Backward-compatible plugin layer preserving all v0.1.0 symbols (`Backend`, `NumPyBackend`, `TorchGPUBackend`, `available_backends`, `get_backend`, `backend_info`).

**Common interface on both `NumPyBackend` (`name="cpu"`) and `TorchGPUBackend` (`name="gpu"`):**

```python
class Backend:
    name: str
    device: str

    def to_device(self, array: Any) -> Any: ...
    def to_numpy(self, array: Any) -> np.ndarray: ...

    def dense_solve(
        self,
        A: np.ndarray,
        B: np.ndarray,
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Solve A X = B exactly. Always returns host NumPy ndarray matching B's shape (1D or 2D)."""

    def gmres(
        self,
        matvec: Callable,
        B: np.ndarray,
        tol: float = 1e-8,
        restart: int = 50,
        maxiter: int = 200,
        dtype: str = "complex128",
        return_info: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """Restarted Arnoldi GMRES supporting 1D [n] or 2D [n, nrhs] RHS.
        If return_info=True, returns (X, info) with keys:
          'residuals': float64 [nrhs]
          'history': list[float]       # max relative residual per outer/inner step
          'iterations': int
          'converged': bool
          'backend': str
          'dtype': str
        """

    def rtr_matvec(
        self,
        x: np.ndarray,
        geo: dict[str, Any],
        pairs: tuple[np.ndarray, np.ndarray],
        n_atoms: int,
        tl: np.ndarray,
        tables: dict[str, Any],
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Evaluate (I - T G) x using the Axial R-T-R factorization.
        Supports 1D [N*nL] or 2D [N*nL, nrhs].
        """

    def far_field_project(
        self,
        X_atoms: np.ndarray,
        Yk: np.ndarray,
        phases: np.ndarray,
        att: np.ndarray,
        t0_lf: np.ndarray,
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Compute D[nd, nch] = sum_j att[d, j] * phases[d, j] * sum_L Yk[d, L] * X_atoms[j, L, c] * t0_lf[c].
        Shapes:
          X_atoms: [N, nL, nch]
          Yk:      [nd, nL]
          phases:  [nd, N]
          att:     [nd, N]
          t0_lf:   [nch]
        Returns complex ndarray [nd, nch].
        """
```

**Additional standalone helper in `src/pykkr/backends/gpu.py`:**
- `rtr_matvec_gpu(x, geo, pairs, n_atoms, tl, tables, dtype="complex128")`: callable PyTorch CUDA implementation supporting `complex128` and `complex64`.
- `class TorchRTROperator`: optional stateful CUDA wrapper holding device tensors (`W0`, `W0h`, `WQ`, `WQh`, `A`, `ea`, `eb`, `tl`, `i_idx`, `j_idx`) so GMRES iterations incur zero host-to-device copies!

**dtype policy:** `dtype` accepts `"complex128"` (default) or `"complex64"`. Inputs and outputs are always cleanly validated; parity requirements against CPU `complex128` are `< 1e-10` for `complex128` and `< 1e-4` for `complex64`.

---

### 4.10 `src/pykkr/solver/solvers.py`

Pure numerical linear solvers for $(I - T G) X = B$. Zero dependency on orbitals, polarization, files, or plotting.

```python
@dataclass
class SolveInfo:
    method: str                       # 'series' | 'dense_lu' | 'gmres'
    backend: str                      # 'cpu' | 'gpu'
    dtype: str                        # 'complex128' | 'complex64'
    converged: bool
    iterations: int
    residuals: np.ndarray             # float64 [nrhs] relative residual ||AX - B|| / ||B||
    history: list[float] = field(default_factory=list)
    spectral_radius: float | None = None

def relative_residual(matvec: Callable, X: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute ||matvec(X[:, c]) - B[:, c]|| / ||B[:, c]|| for each column c."""

def estimate_spectral_radius(
    apply_TG: Callable,
    n: int,
    n_iter: int = 30,
    seed: int = 0,
) -> float:
    """Estimate spectral radius rho(T G) via deterministic power iteration."""

def solve_series(
    apply_TG: Callable,
    B: np.ndarray,
    max_order: int = 1,
    return_orders: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Neumann / Born path sum X = sum_{m=0}^{max_order} (T G)^m B.
    max_order=0: direct emission only.
    max_order=1: single scattering (Born).
    max_order=2: double scattering, etc.
    If return_orders=True, returns (X, info) where info has:
      'orders': list[np.ndarray]  (individual terms (T G)^m B)
      'norms':  list[float]       (Frobenius norm of each term)
      'partial_sums': list[np.ndarray]
    """

def solve_dense_lu(
    A: np.ndarray,
    B: np.ndarray,
    backend: str = "auto",
    dtype: str = "complex128",
) -> np.ndarray:
    """Solve A X = B via SciPy LU (CPU) or torch.linalg.solve (CUDA GPU).
    Supports 1D [n] or 2D [n, nrhs] B; returns matching shape.
    """

def solve_gmres(
    matvec: Callable,
    B: np.ndarray,
    tol: float = 1e-8,
    restart: int = 50,
    maxiter: int = 200,
    backend: str = "auto",
    dtype: str = "complex128",
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Solve matvec(X) = B via restarted Arnoldi GMRES on CPU or GPU.
    Supports 1D [n] or 2D [n, nrhs] B; returns matching shape.
    If return_info=True, returns (X, info_dict) with keys
    'residuals', 'history', 'iterations', 'converged', 'backend', 'dtype'.
    """
```

---

### 4.11 `src/pykkr/observables/` (`ped.py`, `phd.py`, `thermal.py`, `metrics.py`)

#### `ped.py`
```python
def final_channels(li: int, lmax: int) -> list[tuple[int, int]]:
    """Return dipole-allowed (lf, mf) pairs with lf = li +/- 1 and 0 <= lf <= lmax."""

def dipole_polarization_vectors(
    mode: str,
    kdir: np.ndarray,
    light_dir: np.ndarray | None = None,
) -> np.ndarray:
    """Construct complex polarization vectors eps of shape [nd, neps, 3].
    mode in {'linear', 'unpolarized', 'circular_plus', 'circular_minus'}.
    - 'unpolarized': neps = 2 orthogonal real unit vectors perpendicular to light_dir.
    - 'linear':      neps = 1 real unit vector in the scattering plane (or perp to light_dir).
    - 'circular_plus' / 'circular_minus': neps = 1 complex helical unit vector (e1 +/- i e2)/sqrt(2).
    """

def source_weights(
    li: int,
    channels: list[tuple[int, int]],
    eps: np.ndarray,
    radial: dict[int, float],
) -> np.ndarray:
    """Compute dipole source weights S[n, 2*li+1, nch] for complex or real polarization eps[n, 3].
    S = i^{lf} R_{lf} int Y*_{lf,mf} Y_{1,M} Y_{li,mi} dOmega * conj(Y_{1,M}(eps)).
    """

def refract_angles(
    theta_ext_deg: float | np.ndarray,
    energy_ev: float,
    v0_ev: float,
) -> float | np.ndarray:
    """Snell's law refraction across an inner-potential step V_0 (eV):
    sin(theta_int) = sin(theta_ext) * sqrt(E / (E + V_0)) for attractive V_0 > 0.
    Returns theta_int_deg (same scalar/array shape as theta_ext_deg).
    """

def angle_grid_hemisphere(
    n_theta: int,
    n_phi: int,
    theta_max_deg: float = 80.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D meshgrids (theta_deg, phi_deg) each of shape [n_theta, n_phi]."""

def theta_scan_geometry(
    theta_deg: np.ndarray,
    phi_deg: float = 0.0,
    th_light_deg: float = -55.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (kdir [nd, 3], eps_sets [nd, 2, 3]) for fixed light-analyser geometry."""

def amplitudes_to_intensity(
    X: np.ndarray,
    pos: np.ndarray,
    iem: int,
    t0: np.ndarray,
    k: complex,
    lmax: int,
    li: int,
    kdir: np.ndarray,
    eps_sets: np.ndarray,
    radial: dict[int, float],
    depth: np.ndarray,
    gamma: float,
    channels: list[tuple[int, int]] | None = None,
    backend: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (I_total[nd], I_direct[nd]).
    Uses backend.far_field_project so CPU and GPU share one formula.
    """

def cdad_asymmetry(i_plus: np.ndarray, i_minus: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    """Circular dichroism in angular distribution: (I+ - I-) / (I+ + I- + eps)."""
```

#### `phd.py`
```python
def compute_chi(
    energies_ev: np.ndarray,
    intensity: np.ndarray,
    *,
    smooth_sigma: float = 15.0,
    method: str = "gaussian",
    poly_deg: int = 3,
) -> np.ndarray:
    """Compute PhD modulation curve chi(E) = (I(E) - I0(E)) / I0(E).
    method in {'gaussian', 'poly'}.
    """

def energy_scan(
    cluster: Any,
    energies_ev: np.ndarray,
    angles_deg: tuple[float, float] = (0.0, 0.0),
    *,
    core: str = "1s",
    polarization: str = "linear",
    method: str = "gmres",
    backend: str = "auto",
    **prepare_kwargs: Any,
) -> dict[str, np.ndarray]:
    """Run an energy-scanned PhD calculation over energies_ev.
    Returns dict with 'energies_ev', 'k_bohr_inv', 'intensity', 'direct', 'chi'.
    """

def height_fit_sweep(
    builder_fn: Callable[[float], Any],
    heights_ang: np.ndarray,
    energies_ev: np.ndarray,
    exp_chi: np.ndarray,
    *,
    angles_deg: tuple[float, float] = (0.0, 0.0),
    r_metric: str = "pendry",
    **scan_kwargs: Any,
) -> dict[str, Any]:
    """Sweep adsorbate height d_perp to minimize R-factor against exp_chi.
    Returns {'heights_ang', 'r_factors', 'best_height_ang', 'best_r', 'best_chi'}.
    """
```

#### `thermal.py`
```python
def debye_waller_msd(
    temp_k: float | np.ndarray,
    theta_debye_k: float,
    mass_amu: float,
) -> float | np.ndarray:
    """1D isotropic mean-square displacement <u^2> in bohr^2 using the full Debye integral
    (including the T = 0 K zero-point motion term 1/4).
    """

def correlated_msd_pair(
    r_ij_bohr: float,
    temp_k: float,
    theta_debye_k: float,
    mass_amu: float,
    correlation_length_bohr: float | None = None,
) -> float:
    """Correlated pair mean-square relative displacement sigma_ij^2(T) in bohr^2."""

def damp_t_matrix(
    tl: np.ndarray,
    k: float | complex,
    msd_bohr2: float,
    nq: int = 96,
) -> np.ndarray:
    """Pendry thermally averaged t-matrix t_l(T) via Gauss–Legendre projection of
    f(mu) * exp(-msd_bohr2 * Re(k)^2 * (1 - mu)). Preserves tl.shape [..., lmax+1].
    """

def debye_waller_factor(delta_k_vec: np.ndarray, msd_bohr2: float) -> np.ndarray:
    """Scalar/array Debye–Waller attenuation exp(-0.5 * |delta_k|^2 * msd_bohr2)."""
```

#### `metrics.py`
```python
def r_factor_ra(sim: np.ndarray, exp: np.ndarray) -> float:
    """Normalized absolute reliability factor R_a = sum|I_s - I_e| / sum|I_e| (after optimal scale match).
    Guarantees r_factor_ra(x, x) == 0.0.
    """

def r_factor_chi(sim_chi: np.ndarray, exp_chi: np.ndarray) -> float:
    """Woodruff / Van Hove chi reliability factor: sum(sim - exp)^2 / sum(sim^2 + exp^2).
    Guarantees r_factor_chi(x, x) == 0.0.
    """

def r_factor_pendry(
    energy: np.ndarray,
    sim: np.ndarray,
    exp: np.ndarray,
    vi_ev: float = 4.0,
) -> float:
    """Pendry R_P factor using logarithmic derivative Y = L / (1 + Vi^2 L^2), L = I'/I.
    Guarantees r_factor_pendry(E, x, x) == 0.0.
    """

def pearson_r(sim: np.ndarray, exp: np.ndarray) -> float:
    """Pearson correlation coefficient in [-1, 1]. Guarantees pearson_r(x, x) == 1.0."""
```

---

### 4.12 `src/pykkr/api.py` (Four-Verb Public Workflow)

Matches `book/intro.md`:
```python
system  = prepare(cluster, energy_ev, backend="auto")
sources = dipole_sources(system, core="2p", polarization="unpolarized")
waves   = solve(system, sources, method="gmres")
result  = observe(waves, angles)
```

```python
@dataclass
class Cluster:
    positions_ang: np.ndarray         # float64 [N, 3] in Angstrom
    species: list[str | int]          # atomic symbols or Z values, length N
    emitter_idx: int = 0
    z_surf_ang: float | None = None   # surface plane z (Angstrom); default max(z)
    # Convenience property:
    # positions_bohr -> positions_ang * ANG_TO_BOHR
    # atomic_numbers -> np.ndarray [N] int
    # depth_bohr -> z_surf_bohr - positions_bohr[:, 2]

@dataclass
class PreparedSystem:
    cluster: Cluster
    energy_ev: float
    energy_ry: float
    v_con_ev: float
    imfp_bohr: float | None
    k: complex                        # bohr^-1
    lmax: int
    nL: int
    tl: np.ndarray                    # complex128 [N, lmax+1]
    propagator: str                   # 'rtr' | 'dense' | 'rehr_albers'
    damping: str                      # 'complex' | 'msspec'
    ra_order: int
    backend: Backend
    dtype: str                        # 'complex128' | 'complex64'
    temp_k: float
    operator: Any                     # RTROperator | RehrAlbersOperator | None
    dense_A: np.ndarray | None        # populated when propagator == 'dense'
    radial_dipoles: dict[int, float]  # optional precomputed dipole integrals
    provenance: dict[str, Any] = field(default_factory=dict)

@dataclass
class SourceBatch:
    system: PreparedSystem
    core: str                         # '1s', '2p', '3d', '4f', ...
    li: int                           # 0, 1, 2, 3
    channels: list[tuple[int, int]]   # [(lf, mf), ...] length q
    E_emit: np.ndarray                # complex128 [N*nL, q]
    polarization: str                 # 'linear' | 'unpolarized' | 'circular_plus' | 'circular_minus'
    light_dir: np.ndarray | None      # [3] or None
    radial: dict[int, float]          # {lf: R_{lf}}

@dataclass
class WaveSolution:
    system: PreparedSystem
    sources: SourceBatch
    X: np.ndarray                     # complex [N*nL, q]
    info: SolveInfo

@dataclass
class Observation:
    theta_deg: np.ndarray             # [nd] or [n_theta, n_phi]
    phi_deg: np.ndarray               # [nd] or [n_theta, n_phi]
    kdir_int: np.ndarray              # [nd, 3] refracted interior unit vectors
    intensity: np.ndarray             # same shape as theta_deg
    direct: np.ndarray                # same shape as theta_deg
    chi: np.ndarray                   # (intensity - direct) / direct (safe)
    metadata: dict[str, Any] = field(default_factory=dict)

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
    propagator: str = "rtr",
    damping: str = "complex",
    ra_order: int = 3,
    relativistic: bool = False,
    backend: str = "auto",
    dtype: str = "complex128",
) -> PreparedSystem:
    """Prepare a multiple-scattering system once at fixed (cluster, energy, potential).
    If tl is None, computes muffin-tin scattering phase shifts and t_l automatically.
    If imfp_bohr is None, estimates IMFP from pykkr.potential.xc.imfp_bohr(energy_ev).
    """

def dipole_sources(
    system: PreparedSystem,
    core: str = "1s",
    polarization: str = "unpolarized",
    *,
    light_dir: np.ndarray | None = None,
    radial: dict[int, float] | None = None,
) -> SourceBatch:
    """Build dipole-allowed emitter source columns E_emit for (I - T G) X = E_emit."""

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
    """Solve (I - T G) X = E_emit. method in {'series', 'dense_lu', 'gmres'}."""

def observe(
    waves: WaveSolution,
    angles: tuple[np.ndarray, np.ndarray] | np.ndarray,
    *,
    refract: bool = True,
    polarization_weights: np.ndarray | None = None,
    th_light_deg: float = -55.0,
) -> Observation:
    """Project solved wavefield X onto detector angles (theta_deg, phi_deg) or kdir [nd, 3]."""
```

---

### 4.13 `src/pykkr/data.py` (Curated Real Experimental Data)

Pure leaf module loading verified files under `data/experiments/`. Exact availability recorded in `data/experiments/MANIFEST.json`.

```python
def load_manifest() -> dict[str, Any]: ...
def list_datasets() -> list[str]: ...
def load_co_adachi2012() -> dict[str, Any]: ...
def load_sbag111() -> dict[str, Any]: ...
def load_phd_benchmark() -> dict[str, Any]: ...
def load_mos2_bana2018() -> dict[str, Any]: ...
def load_ag001_liang2018() -> dict[str, Any]: ...
def load_au2sn_hochhaus2025() -> dict[str, Any]: ...
def load_community_benchmarks() -> dict[str, Any]: ...
```

*(Any dataset lacking raw arrays on disk raises a clear `FileNotFoundError` noting its status in `MANIFEST.json` — never fabricate points.)*

---

### 4.14 `src/pykkr/plotting.py` (Textbook Visual Identity)

```python
PALETTE: dict[str, str]   # deep navy #1B365D, crimson #C0392B, teal #0E7C7B,
                          # amber #D97706, plum #7C3AED, slate #475569,
                          # gold #EAB308, soft_bg #F8FAFC

def apply_book_style() -> None: ...
def draw_photoemission_schematic(ax: Axes) -> None: ...
def draw_phase_shift_schematic(ax: Axes) -> None: ...
def draw_scattering_orders_schematic(ax: Axes) -> None: ...
def draw_refraction_schematic(ax: Axes) -> None: ...
def plot_stereogram(
    ax: Axes,
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    intensity: np.ndarray,
    title: str = "",
    cmap: str = "inferno",
    cbar_label: str = "Intensity (a.u.)",
    vmin: float | None = None,
    vmax: float | None = None,
    show_rings: bool = True,
) -> Any: ...
def plot_cluster_3d(
    ax: Axes,
    positions_ang: np.ndarray,
    species: Sequence[str | int] | None = None,
    emitter_idx: int = 0,
    title: str = "",
) -> None: ...
def plot_comparison_panel(
    x: np.ndarray,
    series_dict: dict[str, np.ndarray],
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    residual_pair: tuple[str, str] | None = None,
) -> tuple[Figure, Any]: ...
```

---

## 5. Automated Outside-Judge Verification Gates

| Gate | Requirement | Module Owner |
|---|---|---|
| Physics laws | Unitarity $\|1 + 2i t_\ell\| = 1$ (real $V$), zero $V \Rightarrow \delta_\ell = 0$, 3D rotational invariance $< 10^{-12}$ | `atom-physicist`, `spectroscopy-eng` |
| Special functions | $Y_{00} = 1/\sqrt{4\pi}$, orthonormality, Gaunt symmetries, $G(Q\mathbf{R}) = W(Q) G(\mathbf{R}) W(Q)^H$ | `propagator-eng` |
| Operator parity | $\|G_{\text{RTR}} x - G_{\text{dense}} x\| / \|G_{\text{dense}} x\| < 10^{-10}$ (incl. $\pm\hat{z}$ vertical bonds) | `propagator-eng` |
| Rehr–Albers | Error drops systematically with `order` (`1..6`) and increasing `\|k r\|` | `propagator-eng` |
| Solver agreement | Weak scattering ($\rho < 1$): series vs LU $< 10^{-8}$; strong ($\rho \ge 1$): GMRES vs LU $< 10^{-8}$ | `solver-gpu-eng` |
| CPU/GPU parity | `complex128` $< 10^{-10}$, `complex64` $< 10^{-4}$ for `dense_solve`, `gmres`, `rtr_matvec` | `solver-gpu-eng` |
| Relativistic limit | Dirac $\delta_\kappa(c \to \infty)$ matches non-relativistic `phase_shift`; visible SO splitting for heavy $Z$ | `atom-physicist` |
| Thermal & metrics | MSD monotonic $0 \to 300 \to 600$ K; $R_a(x,x)=0$, $R_P(E,x,x)=0$, $r(x,x)=1$ | `spectroscopy-eng` |
| Real experiments | Published arrays curated with DOI & provenance in `MANIFEST.json`; zero fabricated data | `exp-curator` |
| Plots & style | All `plotting.py` helpers execute headless under `Agg` and pass `pytest` | `visual-designer` |

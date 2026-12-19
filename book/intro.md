---
numbering: false
---

# Welcome to Multiple Scattering from Scratch

This interactive textbook teaches you how to build a complete photoelectron diffraction (PED) code in Python from scratch. One unified codebase, **`pyms`** (`v1.2.0`; scheduled for a distinct package rename before future PyPI publication to avoid collision with `py-ms`), grows cleanly across a **Setup Guide (Chapter 0)** and **3 deeply illustrated chapters** (pedagogical milestones `v0.1` to `v1.0.0`, current release `v1.2.0`), backed by **3 self-contained Mathematical Appendices**, **43 verified BibTeX references**, and **VESTA-grade 3D crystal and real-life Figure 1 visuals**. You derive every equation step by step, run color-coded physics experiments, and verify every result against analytical laws, CPU-to-GPU parity checks, and published experimental spectra.

:::{note} How This Book Is Organized
Start with [**Chapter 0: Setup & Installation**](ch00_setup.md) to configure Python, optional CUDA GPU acceleration, and your notebook kernel in five minutes. Every subsequent chapter follows the same eight-part textbook anatomy: level badge and learning objectives, physical picture with color schematics, slow step-by-step derivations with symbol tables, line-by-line code walkthroughs, live color experiments, automated Outside-Judge checks, worked exercises with collapsible dropdown solutions, and a recap bridging to the next version. Complete line-by-line algebraic proofs live in the **Mathematical Appendices**, while every inline citation links automatically to **43 Crossref/DataCite-verified references** in `references.bib`.
:::

## The Book Roadmap (Chapter 0 + Three-Chapter Journey, `v0.1` to `v1.2.0`)

<span class="badge-beginner">Chapter 0 · Setup · v1.2.0</span> **Zero-to-Running Environment Setup** ([`ch00_setup.md`](ch00_setup.md))

Install Python and `pyms` on Linux, macOS, or Windows (PowerShell) with `venv` or `uv`, enable optional NVIDIA CUDA GPU acceleration, pick VS Code, JupyterLab, or Google Colab, verify your setup with a five-line smoke test, and solve the top five beginner setup errors.

<span class="badge-beginner">Chapter 1 · Beginner · v0.1</span> **From One Atom to Your First Diffraction Pattern**

Start from zero scattering knowledge. You solve the 1D radial Schrödinger equation with Numerov integration, extract scattering phase shifts $\delta_\ell$ and the single-site $t$-matrix, compute hydrogenic $1s \to kp$ radial dipole integrals, build your first 3D cluster with spherical-wave propagators $G$, add Snell refraction and inelastic damping, plot your first stereogram, compare low-order scattering chains, and benchmark against gas-phase **CO C 1s** photoemission data (*Adachi et al., 2012*).

<span class="badge-intermediate">Chapter 2 · Intermediate · v0.2</span> **Real Atoms, Full Multiple Scattering, and Realistic Spectra**

Replace toy potentials with real solid-state physics. You build a self-consistent Kohn-Sham LDA atomic solver verified against NIST SRD 141 energies, construct Mattheiss muffin-tin cluster potentials, add the complex Hedin-Lundqvist self-energy and inelastic mean free path (IMFP), support `s`, `p`, `d`, and `f` core shells, solve the Dyson master equation $(I - T G) X = E_{\text{emit}}$ with LU and restarted GMRES, diagnose spectral radius divergence, add correlated Debye-Waller thermal damping, and benchmark against **Sb/Ag(111) LEPD** (*Cruguel et al., 1997*) plus energy-scan PhD for **CO/Ni(100)** (*Hoeft et al., 2003*) and **h-BN/Ni(111)** (*Auwärter et al., 1999; Muntwiler et al., 2017*).

<span class="badge-advanced">Chapter 3 · Advanced · v1.0.0</span> **Fast Propagators, CPU/GPU Plugins, Relativistic Physics, and Experimental Proof**

Scale to high energies, heavy elements, and real surface-science benchmarks. You implement exact axial rotation-translation propagators (`R-T-R`) in $O(\ell_{\max}^3)$ time and separable Rehr-Albers approximations, run the same physics API across CPU (`numpy`/`scipy`) and CUDA GPU (`torch`) plugins with strict parity gates, solve the relativistic Dirac radial equation for spin-orbit splitting and circular dichroism (CDAD), benchmark against **2H-MoS$_2$/Au(111)** (*Bana et al., 2018*), **Ag(001)** (*Liang et al., 2018*), and **Au$_2$Sn/Au(111)** (*Hochhaus et al., 2025*), and compare `pyms` side by side with MsSpec, EDAC, MSCD, FEFF10, and `korringa`.

| Chapter | Release | Audience | Core Physics & Code Additions | Experimental Benchmarks |
|---------|---------|----------|-------------------------------|-------------------------|
| **Ch. 0** | `v1.2.0` | <span class="badge-beginner">Setup</span> | Linux/macOS/Windows setup (`venv`/`uv`), optional CUDA, VS Code/JupyterLab/Colab, 5-line smoke test | Environment verification |
| **Ch. 1** | `v0.1` | <span class="badge-beginner">Beginner</span> | Numerov radial solver, phase shifts, $t_\ell$, $Y_{\ell m}$, $h_\ell^{(1)}$, refraction, single & low-order scattering | CO C 1s MFPAD (50–150 eV) |
| **Ch. 2** | `v0.2` | <span class="badge-intermediate">Intermediate</span> | Kohn-Sham LDA, muffin-tin clusters, Hedin-Lundqvist $\Sigma$, LU & GMRES, Debye-Waller, PhD $\chi(k)$ | Sb/Ag(111) LEPD; CO/Ni(100) & h-BN/Ni(111) PhD |
| **Ch. 3** | `v1.0.0` | <span class="badge-advanced">Advanced</span> | Axial `R-T-R`, Rehr-Albers, CPU/GPU plugin layer, Dirac spin-orbit & CDAD, community Rosetta Stone | 2H-MoS$_2$/Au(111), Ag(001), Au$_2$Sn/Au(111) XPD |

## Mathematical Appendices & Verified Bibliography

For readers who want every intermediate algebraic step without crowding the main chapters, three dedicated appendices accompany the textbook alongside a fully verified bibliography:

- **Appendix A** ([`appendices/app_a_radial_numerov.md`](appendices/app_a_radial_numerov.md)): Separation of the 3D Schrödinger equation, Rydberg atomic units, Taylor proof of Numerov's $O(h^4)$ formula, Frobenius series & 5-point derivative stencil, muffin-tin matching, unitarity, optical theorem, and the exact hydrogenic $1s \to kp$ dipole integral.
- **Appendix B** ([`appendices/app_b_propagator_rtr.md`](appendices/app_b_propagator_rtr.md)): Free-space Helmholtz Green's function, Gaunt/Wigner $3j$ two-center expansion, Dyson/KKR equation and emitter-column locality, spectral radius $\rho(TG)$ and restarted GMRES, exact axial `R-T-R` factorization ($O(\ell_{\max}^5) \to O(\ell_{\max}^3)$), separable Rehr-Albers propagators, far-field limit, and Snell refraction.
- **Appendix C** ([`appendices/app_c_lda_dirac_thermal.md`](appendices/app_c_lda_dirac_thermal.md)): Logarithmic-grid radial Kohn-Sham LDA (VWN5/PZ81, Anderson mixing, Richardson extrapolation), Mattheiss muffin-tin superposition and Hedin-Lundqvist self-energy/IMFP, coupled radial Dirac equation and non-relativistic limit, correlated Debye-Waller thermal damping, and reliability factors ($R_a$, $R_\chi$, Pendry's $R_P$).
- **References** ([`bibliography.md`](bibliography.md)): Master bibliography of **43 verified BibTeX entries** (`references.bib`), rendered automatically with inline citations and per-page reference lists.

## VESTA-Grade 3D Visuals & Unified Color Key

All three chapters feature publication-grade, ray-shaded VESTA-style 3D crystal/cluster figures (glossy metallic spheres, two-tone bonds, glowing golden emitter halos, crystal layer planes, and corner axis triads) — led by Chapter 1's real-life **fcc Cu(001) + hemispherical glass dome + zoomed scattering geometry** Figure 1 — together with seamless polar stereograms.

## Frozen Mathematical Contract

Every equation, test, and notebook in this book obeys one invariant contract:

1. **Units**: Rydberg atomic units ($\hbar = 1$, $2m = 1$, lengths in bohr, energies in Ry). The complex wavenumber satisfies $k^2 = E - V_{\text{con}}$.
2. **Channel index**: Every angular momentum pair $(\ell, m)$ maps to one 0-based index $L = \ell(\ell + 1) + m$.
3. **Single-site $t$-matrix**: Every partial wave uses $t_\ell = \sin\delta_\ell\, e^{i\delta_\ell}$ with Condon-Shortley complex spherical harmonics $Y_L$. Real potentials satisfy the unitarity law $|1 + 2i t_\ell| = 1$.
4. **Master equation**: Every cluster calculation solves $(I - T G) X = E_{\text{emit}}$ for only the $q = 4\ell_c + 2$ dipole-allowed emitter columns.

## Four-Verb Python Workflow

All three chapters grow into one cohesive four-verb interface in `pyms`:

```python
from pyms import Cluster, prepare, dipole_sources, solve, observe

system = prepare(cluster, energy_ev=200.0, core="2p", backend="auto")
sources = dipole_sources(system, core="2p", polarization="unpolarized")
waves = solve(system, sources, method="gmres")
result = observe(waves, theta_deg=theta, phi_deg=phi)
```

## Running on CPU vs GPU

`pyms` separates physics code from compute hardware through a clean plugin layer:

- **Auto mode** (`backend="auto"`, default): selects CUDA GPU via PyTorch when available and falls back smoothly to NumPy/SciPy on CPU.
- **CPU only** (`backend="cpu"`): uses NumPy and SciPy with zero GPU requirement; install with `pip install -e ".[dev,book]"`.
- **CUDA GPU** (`backend="gpu"`): runs dense LU, matrix-free `R-T-R` GMRES, and far-field projection on GPU; install with `pip install -e ".[gpu,dev,book]"`.

:::{tip} Unified Color Key Across All Figures
Every diagram and plot in this book uses the same colorblind-safe palette from `pyms.plotting.PALETTE`: **navy** for exact theory, **crimson** for experiment and numerical errors, **teal** for single scattering, **amber** for multiple scattering and forward focusing, **plum** for relativistic physics and GPU acceleration, **slate** for guides, and **gold** for the emitter core atom.
:::

# Multiple Scattering from Scratch: Book Roadmap

## Outcome

This project builds an executable Jupyter Book and one unified Python package. The package grows from `v0.1` to `v1.0.0` across ten chapters. Each chapter adds one physics capability or one speed upgrade to the same codebase. Heavy calculations run through a selectable plugin layer for CPU (`numpy` and `scipy`) and GPU (`torch` CUDA). Every release proves correctness against physics laws, CPU-to-GPU parity checks, and real experimental photoelectron diffraction spectra.

## Chapter Progression (`v0.1` to `v1.0.0`)

### Part I: Beginner (Foundations and First Pattern)

- **Chapter 1 (`v0.1`) — Single Atom Solver**: The code solves the 1D radial Schrödinger equation with the Numerov method. It computes phase shifts, the t-matrix, and the s-to-p radial dipole integral.
- **Chapter 2 (`v0.2`) — Small 3D Cluster (Single Scattering)**: The code computes the spherical-wave propagator ($h_\ell^{(1)}(kr)$ and $Y_{\ell m}$), inelastic mean free path, and inner-potential refraction. It plots the first 2D stereographic diffraction map.
- **Chapter 3 (`v0.3`) — Low-Order Multiple Scattering**: The code adds double and triple scattering path sums. It shows forward focusing along an atomic chain and demonstrates why single scattering fails.

### Part II: Intermediate (Real Atoms and Full Multiple Scattering)

- **Chapter 4 (`v0.4`) — Real Muffin-Tin Atoms and Core Shells**: The code builds muffin-tin potentials from atomic charge densities and complex optical potentials. It supports s, p, d, and f core shells, Gaunt coefficients, and light polarization.
- **Chapter 5 (`v0.5`) — Full Multiple Scattering**: The code solves $(I - G t)\tau = t$ with direct matrix inversion and iterative Krylov solvers (GMRES and BiCGSTAB). It compares convergence against path sums.
- **Chapter 6 (`v0.6`) — Realistic Spectra**: The code adds correlated Debye-Waller thermal damping. It computes angle-scan maps $I(\theta, \phi)$ and energy-scan modulation curves $\chi(k)$.

### Part III: Advanced (Speed, CPU/GPU Plugins, and Experimental Proof)

- **Chapter 7 (`v0.7`) — Separable Propagators (Rehr-Albers)**: The code implements Rehr-Albers propagator factorization for high kinetic energies (`l_max` from 15 to 25) and clusters above 100 atoms.
- **Chapter 8 (`v0.8`) — Pluggable CPU and GPU Backends**: The code separates the Python physics API from compute plugins (`cpu`, `gpu`, and `auto`). It benchmarks speed and memory on local CPU and GPU hardware.
- **Chapter 9 (`v0.9`) — Relativistic and Spin-Orbit Physics**: The code upgrades the radial solver to Dirac phase shifts for heavier elements and spin-orbit split shells.
- **Chapter 10 (`v1.0.0`) — Experimental Benchmarks and Final Release**: The code compares `v1.0.0` against published experimental angle-scan and energy-scan data. It displays single scattering, full multiple scattering, and experiment side by side with the `R_a` reliability factor.

## Automated Outside-Judge Checks

Every release must pass five automated checks:

1. **Physics laws**: The t-matrix must satisfy unitarity ($|1 + 2 i k t_\ell| = 1$) for real potentials. Zero potentials must produce zero phase shifts, and rotated clusters must keep intensities invariant below `1e-12`.
2. **Solver agreement**: Path expansion must match exact matrix inversion $(I - G t)^{-1}$ in weak scattering below `1e-8`. Rehr-Albers factorization must match the exact propagator below `1e-10`.
3. **CPU and GPU parity**: The GPU backend must match the NumPy CPU reference within `1e-10` (float64) or `1e-5` (float32). The GPU backend must also show measurable speedup on large clusters.
4. **Experimental benchmark**: Simulated spectra in `v1.0.0` must match published experimental data with an `R_a` factor lower than single scattering. Energy-scan fits must recover the experimental bond length within `0.05 Å`.
5. **Reproducible book build**: Every notebook must execute from start to finish with zero errors. The Jupyter Book build must finish with zero warnings on equations or figures.

## Open Decisions

Resolve these three choices before starting `v0.1`:

1. **Book title, package name, and folder name**: Choose the preferred book title and Python package name (for example, `pymsd` or `msbook`). You can rename the folder `multiple-scattering-from-scratch` to match your chosen title.
2. **Experimental datasets**: Specify existing experimental PED or XPD data files, or confirm use of open published benchmarks such as Cu(001) XPD and S/Ni(001) PhD.
3. **Chapter map**: Confirm this ten-chapter progression from `v0.1` to `v1.0.0`, or specify edits to any chapter.

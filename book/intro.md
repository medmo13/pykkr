# Welcome to Multiple Scattering from Scratch

This book teaches you how to build a photoelectron diffraction code in Python from scratch. One unified codebase (`pyms`) grows across ten chapters from `v0.1.0` to `v1.0.0`. Each chapter adds one clear physical step or one speed upgrade. You will read the equations, run the code, and check every result against physics laws and real experimental data.

## The Ten-Chapter Journey (`v0.1` to `v1.0.0`)

- **Part I — Beginner**:
  - **Chapter 1 (`v0.1`)**: Solve the radial Schrödinger equation, compute phase shifts, build the single-site $t$-matrix, and calculate the radial dipole integral.
  - **Chapter 2 (`v0.2`)**: Build a small 3D cluster, add the spherical-wave propagator $G$, and plot your first single-scattering diffraction map.
  - **Chapter 3 (`v0.3`)**: Sum double and triple scattering paths and see forward focusing along an atomic chain.
- **Part II — Intermediate**:
  - **Chapter 4 (`v0.4`)**: Construct muffin-tin potentials from atomic densities and support `s`, `p`, `d`, and `f` core shells.
  - **Chapter 5 (`v0.5`)**: Solve full multiple scattering $(I - T G) X = E_{\text{emit}}$ with direct LU and iterative GMRES.
  - **Chapter 6 (`v0.6`)**: Add correlated Debye-Waller thermal damping and compute energy-scan modulation curves.
- **Part III — Advanced**:
  - **Chapter 7 (`v0.7`)**: Implement exact axial rotation-translation propagators (`R-T-R`) for high kinetic energies and large clusters.
  - **Chapter 8 (`v0.8`)**: Run heavy kernels on CPU (`numpy` and `scipy`) or GPU (`torch` CUDA) through one plugin layer.
  - **Chapter 9 (`v0.9`)**: Upgrade the radial solver to Dirac phase shifts for heavy atoms and spin-orbit split shells.
  - **Chapter 10 (`v1.0.0`)**: Benchmark `v1.0.0` against published experimental XPD and PhD spectra with the `R_a` factor.

## Frozen Mathematical Contract

Every chapter uses the same mathematical conventions:

1. **Units**: The code uses Rydberg atomic units ($\hbar = 1$, $2m = 1$, lengths in bohr, energies in Ry). The wavenumber satisfies $k^2 = E - V_{\text{con}}$.
2. **Channel index**: Every angular momentum pair $(\ell, m)$ maps to one 0-based index $L = \ell(\ell + 1) + m$.
3. **Single-site $t$-matrix**: Every partial wave uses $t_\ell = \sin\delta_\ell\, e^{i\delta_\ell}$. Real potentials satisfy the unitarity law $|1 + 2i t_\ell| = 1$.
4. **Master equation**: Every cluster calculation solves $(I - T G) X = E_{\text{emit}}$ for the dipole-allowed emitter columns.

## Four-Verb Python Workflow

From Part I onward, you use one consistent four-step Python workflow:

```python
system = prepare(cluster, energy, backend="auto")
sources = dipole_sources(system, core="2p", polarization="unpolarized")
waves = solve(system, sources, method="gmres")
result = observe(waves, angles)
```

Pass `backend="cpu"` to run on CPU only, or pass `backend="auto"` to use CUDA GPUs when available.

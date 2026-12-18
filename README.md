# Multiple Scattering from Scratch

**Photoelectron Diffraction (PED / XPD / PhD) in Python — from `v0.1` to `v1.0.0`.**

An executable three-chapter Jupyter Book and unified Python package (`pyms`) that builds a full multiple-scattering photoelectron diffraction solver from first principles. Every chapter pairs step-by-step derivations and color-coded physics diagrams with automated physics-law checks, CPU/GPU parity tests, and published experimental benchmarks.

## Three-Chapter Book Map

| Chapter | Release | Level | Topics | Real Experimental Benchmarks |
|---------|---------|-------|--------|------------------------------|
| [`book/ch01_beginner.ipynb`](book/ch01_beginner.ipynb) | `v0.1` | Beginner | Numerov radial solver, phase shifts, $t_\ell$, $1s \to kp$ dipole integral, spherical harmonics, propagator $G$, refraction, low-order scattering | CO C 1s MFPAD (Adachi et al., 2012) |
| [`book/ch02_intermediate.ipynb`](book/ch02_intermediate.ipynb) | `v0.2` | Intermediate | Kohn-Sham LDA atoms, Mattheiss muffin-tin clusters, Hedin-Lundqvist self-energy & IMFP, `s/p/d/f` core shells, LU & GMRES, Debye-Waller damping, PhD $\chi(k)$ | Sb/Ag(111) LEPD (Cruguel et al., 1997); CO/Ni(100) (Hoeft et al., 2003) & h-BN/Ni(111) PhD (Auwärter et al., 1999; Muntwiler et al., 2017) |
| [`book/ch03_advanced.ipynb`](book/ch03_advanced.ipynb) | `v1.0.0` | Advanced | Exact axial `R-T-R` ($O(\ell_{\max}^3)$), Rehr-Albers factorization, CPU/GPU plugin parity, Dirac spin-orbit & CDAD, community-code comparison | 2H-MoS$_2$/Au(111) (Bana et al., 2018), Ag(001) (Liang et al., 2018), Au$_2$Sn/Au(111) (Hochhaus et al., 2025) |

## Installation

Requires Python `>= 3.11`.

```bash
# Core CPU package + tests + Jupyter Book
python -m venv .venv
.venv/bin/pip install -e ".[dev,book]"

# Optional CUDA GPU acceleration (PyTorch)
.venv/bin/pip install -e ".[gpu]"
```

## Quick Start (CPU or GPU)

`pyms` exposes one consistent four-verb workflow across CPU (`numpy`/`scipy`) and GPU (`torch` CUDA):

```python
from pyms import Cluster, prepare, dipole_sources, solve, observe, backend_info

print(backend_info())  # {'available': ['cpu', 'gpu'], 'default': 'gpu', ...}

system = prepare(cluster, energy_ev=200.0, core="2p", backend="auto")
sources = dipole_sources(system, core="2p", polarization="unpolarized")
waves = solve(system, sources, method="gmres")
result = observe(waves, theta_deg=theta, phi_deg=phi)
```

Use `backend="cpu"` to force CPU execution, `backend="gpu"` for CUDA GPU execution, or `backend="auto"` (default) to pick GPU automatically when available.

## Frozen Mathematical Contract

- **Units**: Rydberg atomic units ($\hbar = 1$, $2m = 1$, lengths in bohr, energies in Ry), with $k^2 = E - V_{\text{con}}$.
- **Channel indexing**: 0-based $L = \ell(\ell + 1) + m$ with Condon-Shortley complex spherical harmonics $Y_L$.
- **Single-site $t$-matrix**: $t_\ell = \sin\delta_\ell\, e^{i\delta_\ell}$, satisfying unitarity $|1 + 2i t_\ell| = 1$ for real potentials.
- **Master equation**: $(I - T G) X = E_{\text{emit}}$ for the $q = 4\ell_c + 2$ dipole-allowed emitter columns.

## Build the Book and Run Tests

```bash
# Run the full test suite (CPU + GPU parity, physics laws, data, plotting)
.venv/bin/python -m pytest -v

# Re-execute any chapter notebook in place
PYTHONPATH=src .venv/bin/python -m nbconvert --to notebook --execute --inplace book/ch01_beginner.ipynb

# Build the static HTML Jupyter Book site (output in book/_build/html/)
cd book && npx --yes mystmd build --html
```

## Repository Layout

- `src/pyms/` — unified package (`atoms`, `potential`, `operator`, `solver`, `backends`, `observables`, `api`, `data`, `plotting`, `conventions`).
- `book/` — MyST Book v2 configuration (`myst.yml`, `custom.css`), preface (`intro.md`), and the three executable chapters.
- `data/experiments/` — curated experimental benchmark arrays with full DOI provenance in `MANIFEST.json` (~2.7 MB total).
- `docs/` — frozen architecture contract, verified literature reference, and pedagogy/style guide.
- `tests/` — automated unit, physics-law, operator, solver, GPU parity, data, and plotting tests.

## License

See repository metadata for licensing details. Release tag: **`v1.0.0`**.

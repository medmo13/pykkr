# Multiple Scattering from Scratch

**Photoelectron Diffraction (PED / XPD / PhD) in Python — Textbook Edition `v1.1.0` (`v0.1` → `v0.2` → `v1.0.0` → `v1.1.0`).**

An executable three-chapter Jupyter Book (`mystmd v1.15.0`) and unified Python package (`pyms`) that builds a full multiple-scattering photoelectron diffraction solver from first principles. The textbook pairs **3 numbered chapters**, **3 self-contained Mathematical Appendices**, **43 verified BibTeX references** (Crossref/DataCite checked), and **VESTA-grade 3D crystal & real-life Figure 1 visuals** with automated physics-law checks, CPU/GPU parity tests, and published experimental benchmarks.

## Textbook Structure (Chapters, Appendices & Bibliography)

| Page | Role / Release | Level | Topics | Real Experimental Benchmarks |
|------|----------------|-------|--------|------------------------------|
| [`book/intro.md`](book/intro.md) | Preface | All | Overview, frozen contract, four-verb workflow, CPU/GPU guide, unified color key | — |
| [`book/ch01_beginner.ipynb`](book/ch01_beginner.ipynb) | Ch. 1 (`v0.1`) | Beginner | Real-life fcc Cu(001) Figure 1, Numerov radial solver, phase shifts, $t_\ell$, $1s \to kp$ dipole integral, propagator $G$, refraction, low-order scattering | CO C 1s MFPAD (Adachi et al., 2012) |
| [`book/ch02_intermediate.ipynb`](book/ch02_intermediate.ipynb) | Ch. 2 (`v0.2`) | Intermediate | Kohn-Sham LDA atoms, Mattheiss muffin-tin clusters, Hedin-Lundqvist self-energy & IMFP, `s/p/d/f` core shells, LU & GMRES, Debye-Waller damping, PhD $\chi(k)$, VESTA `Cu(111)`/`Au13`/`CO/Ni(100)` clusters | Sb/Ag(111) LEPD (Cruguel et al., 1997); CO/Ni(100) (Hoeft et al., 2003) & h-BN/Ni(111) PhD (Auwärter et al., 1999; Muntwiler et al., 2017) |
| [`book/ch03_advanced.ipynb`](book/ch03_advanced.ipynb) | Ch. 3 (`v1.0.0`) | Advanced | Exact axial `R-T-R` ($O(\ell_{\max}^3)$), Rehr-Albers factorization, CPU/GPU plugin parity, Dirac spin-orbit & CDAD, community-code comparison | 2H-MoS$_2$/Au(111) (Bana et al., 2018), Ag(001) (Liang et al., 2018), Au$_2$Sn/Au(111) (Hochhaus et al., 2025) |
| [`book/appendices/app_a_radial_numerov.md`](book/appendices/app_a_radial_numerov.md) | Appendix A | Reference | Full derivations: 3D radial separation, Rydberg units, Numerov $O(h^4)$ proof, Frobenius start, muffin-tin matching, optical theorem, $1s \to kp$ integral | — |
| [`book/appendices/app_b_propagator_rtr.md`](book/appendices/app_b_propagator_rtr.md) | Appendix B | Reference | Full derivations: Helmholtz Green's function, Gaunt/$3j$ two-center expansion, Dyson/KKR equation, GMRES, exact axial `R-T-R`, Rehr-Albers, Snell refraction | — |
| [`book/appendices/app_c_lda_dirac_thermal.md`](book/appendices/app_c_lda_dirac_thermal.md) | Appendix C | Reference | Full derivations: logarithmic-grid Kohn-Sham LDA (VWN5/PZ81), Mattheiss & Hedin-Lundqvist, radial Dirac equation, correlated Debye-Waller, $R_a$/$R_\chi$/$R_P$ | — |
| [`book/bibliography.md`](book/bibliography.md) | References | Reference | Master bibliography backed by **43 verified BibTeX entries** in [`book/references.bib`](book/references.bib) with inline auto-citations | Crossref & DataCite verified |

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
- `book/` — MyST Book v2 configuration (`myst.yml` with auto-numbering & BibTeX, `custom.css`), preface (`intro.md`), 3 executable chapters, 3 Mathematical Appendices (`appendices/`), and verified master bibliography (`bibliography.md`, `references.bib`).
- `data/experiments/` — curated experimental benchmark arrays with full DOI provenance in `MANIFEST.json` (~2.7 MB total).
- `docs/` — frozen architecture contract, verified literature reference, and pedagogy/style guide.
- `tests/` — automated unit, physics-law, operator, solver, GPU parity, data, and plotting tests.

## License

See repository metadata for licensing details. Release tag: **`v1.1.0`**.

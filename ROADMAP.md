# Multiple Scattering from Scratch: Book Roadmap

## Outcome

This project delivers an executable Jupyter Book and one unified Python package (`pykkr`) that builds a complete photoelectron diffraction solver from scratch across three cohesive, level-targeted chapters progressing from `v0.1` to `v1.0.0`. Heavy calculations run through a selectable plugin layer for CPU (`numpy` and `scipy`) and GPU (`torch` CUDA). Every release proves correctness against physics laws, CPU-to-GPU parity checks, and published experimental photoelectron diffraction spectra.

## Release Progression (`v0.1` -> `v0.2` -> `v1.0.0` -> `v1.1.0` -> `v1.2.0` -> `v1.3.0`)

- [x] **Chapter 1 (`v0.1`) — Beginner: From One Atom to Your First Diffraction Pattern** (`book/ch01_beginner.ipynb`)
  - Numerov 1D radial Schrödinger solver, scattering phase shifts, single-site $t$-matrix, and $1s \to kp$ radial dipole integral.
  - Free-electron spherical-wave propagator ($h_\ell^{(1)}(kr)$ and $Y_{\ell m}$), inelastic mean free path, inner-potential Snell refraction, and first 2D stereographic diffraction map.
  - Low-order multiple scattering chains (double/triple scattering and forward focusing) plus CO C 1s gas-phase benchmark (*Adachi et al., 2012*).

- [x] **Chapter 2 (`v0.2`) — Intermediate: Real Atoms, Full Multiple Scattering, and Realistic Spectra** (`book/ch02_intermediate.ipynb`)
  - Self-consistent Kohn-Sham LDA atomic solver verified against NIST SRD 141 total energies, Mattheiss muffin-tin cluster potentials, and complex Hedin-Lundqvist optical potential + IMFP curve.
  - Support for `s`, `p`, `d`, and `f` core shells, Gaunt coefficients, polarization vectors, and the four-verb `pykkr.api` workflow.
  - Full multiple scattering $(I - T G) X = E_{\text{emit}}$ via direct LU and restarted GMRES with spectral radius $\rho(T G)$ diagnostics, correlated Debye-Waller thermal damping, and energy-scan PhD $\chi(k)$ + `R_a`/`R_P` metrics.
  - Experimental benchmarks: Sb/Ag(111) LEPD (*Cruguel et al., 1997*), CO/Ni(100) PhD (*Hoeft et al., 2003*), and h-BN/Ni(111) PhD (*Auwärter et al., 1999; Muntwiler et al., 2017*).

- [x] **Chapter 3 (`v1.0.0`) — Advanced: Fast Propagators, CPU/GPU Plugins, Relativistic Physics, and Experimental Proof** (`book/ch03_advanced.ipynb`)
  - Exact axial rotation-translation propagator (`R-T-R`) in $O(\ell_{\max}^3)$ time and separable Rehr-Albers approximations (`N_RA = 1..6`).
  - Pluggable CPU (`numpy`/`scipy`) and GPU (`torch` CUDA) backends with parity gates and local RTX A500 performance benchmarks.
  - Relativistic Dirac radial equation solver for spin-orbit split shells and circular dichroism (CDAD).
  - Experimental benchmarks: 2H-MoS$_2$/Au(111) (*Bana et al., 2018*), Ag(001) (*Liang et al., 2018*), and Au$_2$Sn/Au(111) (*Hochhaus et al., 2025*), plus community-code Rosetta Stone (`MsSpec`, `EDAC`, `MSCD`, `FEFF10`, `korringa`, `pykkr`).

- [x] **Textbook Edition (`v1.1.0`) — Mathematical Appendices, Verified Bibliography, Auto-Numbering & VESTA Visuals**
  - Three self-contained Mathematical Appendices (`book/appendices/app_a_radial_numerov.md`, `app_b_propagator_rtr.md`, `app_c_lda_dirac_thermal.md`) containing every complete line-by-line derivation behind Chapters 1–3.
  - Verified BibTeX bibliography (`book/references.bib`, **43 Crossref/DataCite-checked entries**) and `book/bibliography.md` integrated into `mystmd v1.15.0` with inline citations and automatic References blocks.
  - Textbook auto-numbering enabled across headings, figures, equations, and tables (`book/myst.yml`) with zero manual numeric heading prefixes and zero build warnings.
  - Upgraded VESTA-grade 3D ray-shaded crystal/cluster visuals, metallic schematics, real-life fcc Cu(001) + glass dome + zoom Figure 1 in Chapter 1, and seamless polar stereograms across all chapters.

- [x] **Publication-Ready Edition (`v1.2.0`) — Chapter 0 Setup, Wheel Data Bundling, Legal/Citation Hygiene & Print-Quality PDF**
  - Added [`book/ch00_setup.md`](book/ch00_setup.md) zero-to-running setup guide (Linux, macOS, Windows PowerShell, `venv`/`uv`, CUDA, VS Code/JupyterLab/Colab, 5-line smoke test, top 5 errors table).
  - Relocated curated experimental datasets to `src/pykkr/_data/experiments/` and bundled them in wheels via `importlib.resources` + `package-data` in `pyproject.toml`, bumped `numpy>=2.0` with `trapezoid`/`trapz` compatibility, and fixed `P1` numerical edge cases.
  - Added [`LICENSE`](LICENSE) (MIT code / CC-BY-4.0 book), [`CITATION.cff`](CITATION.cff), and [`docs/FREE_SCIENTIFIC_PUBLISHING_GUIDE.md`](docs/FREE_SCIENTIFIC_PUBLISHING_GUIDE.md).
  - Enabled chapter-scoped numbering (`1.1`, `2.1`, `3.1`, `A.1`, `B.1`, `C.1`), added descriptive figure captions across Chapters 1–3, fixed polar `90°/90°` rim label collisions, and fixed all `P0`/`P1` LaTeX PDF layout/header/TOC/bookmark warnings via `.venv/bin/python book/build_pdf.py`.

- [x] **Official `pykkr` Package Release (`v1.3.0`)**
  - Official `pykkr` package rename (verified free on PyPI for both `pykkr` and `py-kkr`), Chapter 0 Python `3.11+` and heading-level polish (`0.1`–`0.5` numbering), full notebook re-execution, standalone wheel verification, and clean HTML/PDF rebuilds.

## Automated Outside-Judge Checks (`v1.3.0` Status)

1. **Physics laws** — [x] Verified: $t$-matrix unitarity $|1 + 2i t_\ell| = 1$ (~$10^{-16}$), zero-potential phase shifts (~$10^{-11}$ rad), optical theorem, hydrogenic $1s \to kp$ dipole integral, 3D Euler rotational invariance (`4.658e-15`), and Dirac non-relativistic limit.
2. **Solver agreement** — [x] Verified: exact axial `R-T-R` matches dense Gaunt below $10^{-14}$; Rehr-Albers error drops monotonically with order and $kr$; weak-scattering series and GMRES match dense LU.
3. **CPU and GPU parity** — [x] Verified: PyTorch CUDA matches NumPy CPU within `< 1e-10` (`complex128`) and `< 1e-5` (`complex64`) with strong RTX A500 speedups on dense solves and `R-T-R` GMRES.
4. **Experimental benchmarks** — [x] Verified across 7 published experimental systems (6 `.npz` arrays + `community_benchmarks.json`) curated in `src/pykkr/_data/experiments/MANIFEST.json`: CO, Sb/Ag(111), CO/Ni(100), h-BN/Ni(111), 2H-MoS$_2$/Au(111), Ag(001), and Au$_2$Sn/Au(111).
5. **Reproducible book builds** — [x] Completed for `v1.3.0`: all 9 HTML pages (Preface, Chapter 0 Setup, Chapters 1–3, Appendices A–C, Master Bibliography) build cleanly via `mystmd build --html`, and the print-quality PDF builds cleanly via `.venv/bin/python book/build_pdf.py`.

## Release Status

- `v0.1.0` — Tagged (single-atom foundation).
- `v1.0.0` — Tagged (unified 3-chapter textbook, full `pykkr` CPU/GPU package, curated experimental benchmarks, and verified test suite).
- `v1.1.0` — Tagged (Textbook Edition: 3 numbered Chapters, 3 Mathematical Appendices, 43 verified BibTeX references, auto-numbering, VESTA-grade 3D crystal & real-life Figure 1 visuals).
- `v1.2.0` — Tagged (Publication-Ready Edition: Chapter 0 Setup, wheel-bundled `src/pykkr/_data/experiments/`, `LICENSE` + `CITATION.cff` + publishing guide, chapter-scoped numbering, uniform figure captions, and clean 4-pass PDF build).
- `v1.3.0` — **Complete** (Official `pykkr` package rename, Chapter 0 setup/heading polish, full re-execution and verification).

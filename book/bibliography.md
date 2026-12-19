---
numbering: false
---

(master-bibliography)=
# Master Bibliography

This page lists every verified reference used across *Multiple Scattering from Scratch* and its appendices.
All journal, book, proceedings, and dataset Digital Object Identifiers (DOIs) in `book/references.bib` were cross-checked directly against Crossref and DataCite; fields that could not be verified directly from an authoritative record were intentionally omitted rather than guessed.

:::{note} Citation conventions
Every entry below uses its exact BibTeX key from `book/references.bib` via MyST bracketed citation syntax (`@` followed by the key inside square brackets).
The complete formatted reference list is rendered automatically at the bottom of this page.
:::

## Multiple-Scattering and Photoelectron Diffraction Foundations

- [@Korringa1947] — Introduces the Green's-function multiple-scattering secular equation that underpins the Korringa–Kohn–Rostoker (KKR) formalism.
- [@KohnRostoker1954] — Variational formulation of the KKR method connecting single-site phase shifts to structural Green's-function propagation.
- [@Pendry1974] — Classic textbook on low-energy electron diffraction covering muffin-tin scattering, complex inner potentials, and thermal damping of $t$-matrices.
- [@Pendry1980] — Defines Pendry's logarithmic-derivative reliability factor $R_P$ for peak-position comparison of diffraction curves.
- [@Fadley1984] — Foundational review of angle-resolved X-ray photoelectron spectroscopy, forward focusing, and photoelectron diffraction geometry.
- [@NatoliBenfatto1986] — Unifies single-scattering (EXAFS) and full multiple-scattering (XANES) regimes through the spectral radius of $\mathbf{T}\mathbf{G}$.
- [@Natoli1990] — Extends multiple-scattering theory beyond muffin-tin spheres to multichannel and general non-spherical potentials.
- [@RehrAlbers1990] — Derives the separable scattering-matrix factorization of the curved-wave propagator used throughout fast PED and XAS codes.
- [@RehrAlbers2000] — Comprehensive review of modern curved-wave multiple-scattering theory, self-energies, and path-expansion methods.
- [@Westphal2003] — Broad tutorial review of X-ray photoelectron diffraction for determining local surface atomic structure.
- [@Woodruff2007] — Authoritative review of scanned-energy photoelectron diffraction (PhD) for adsorbate geometry determination.
- [@Fadley2010] — Perspective review spanning soft and hard X-ray photoelectron spectroscopy, XPD, and surface-structure advances.
- [@Sebilleau2018] — Edited guide to real-space multiple-scattering theory and modern community spectroscopy packages (Springer Proceedings in Physics, Vol. 204).

## Atomic Physics, DFT-LDA, Optical Potential, Thermal Damping, Relativistic Theory, and Solvers

- [@Numerov1924] — Original fourth-order linear multistep integrator for $u''(r) = f(r) u(r)$ without a first-derivative term.
- [@Gaunt1929] — Introduces the angular integral of three spherical harmonics (Gaunt coefficients) coupling angular-momentum channels.
- [@Edmonds1957] — Standard reference for spherical harmonics, Wigner $3j$ symbols, rotation $D$-matrices, and Condon–Shortley phase conventions.
- [@Rose1961] — Classic monograph on the Dirac equation in central potentials, $\kappa$ spin-angular spinors, and relativistic electron scattering.
- [@Mattheiss1964] — Superposition prescription for constructing solid-state muffin-tin potentials and charge densities from free-atom profiles.
- [@KohnSham1965] — Establishes the self-consistent single-particle equations of density functional theory with local exchange and correlation.
- [@HedinLundqvist1971] — Parametrizes the complex, energy-dependent plasmon-pole optical potential governing elastic refraction and inelastic damping.
- [@BeniPlatzman1976] — Derives the correlated Debye–Waller pair mean-square relative displacement for vibrating scatterers.
- [@SeahDench1979] — Empirical universal curve for electron inelastic mean free paths (IMFPs) across solid elements and compounds.
- [@Vosko1980] — Presents the VWN5 local-spin-density correlation energy parametrization derived from homogeneous electron-gas quantum Monte Carlo data.
- [@PerdewZunger1981] — Provides the widely used PZ81 LDA correlation parametrization and self-interaction correction framework.
- [@SaadSchultz1986] — Introduces the Generalized Minimal Residual (GMRES) Krylov method for large nonsymmetric linear systems such as $(\mathbf{I} - \mathbf{T}\mathbf{G})$.
- [@Brouder1988] — Develops the exact curved-wave disorder and thermal-vibration expansion for multiple-scattering $t$-matrices.
- [@Tanuma1994] — Extends predictive inelastic mean free path calculations (TPP-2M formalism) across the 50–2000 eV electron-energy range.
- [@Kotochigova1997] — NIST atomic LDA reference total energies across the periodic table used to validate `pykkr.atoms.lda`.
- [@Strange1998] — Modern textbook connecting the radial Dirac equation and relativistic scattering theory directly to condensed-matter physics.

## Community Multiple-Scattering Codes

- [@Chen1998] — Establishes convergence and reliability criteria for the Rehr–Albers formalism implemented in the MSCD photoelectron diffraction code.
- [@GarciaDeAbajo2001] — Core formulation paper for the EDAC cluster package featuring exact axial rotation–translation propagators and CDAD.
- [@Sebilleau2011] — Reference paper for the MsSpec-1.0 multiple-scattering package covering PED, AED, LEED, XAS/EXAFS, and APECS.
- [@Kas2021] — Reference paper for FEFF10 and Corvus covering relativistic SCF potentials, many-pole self-energies, and Krylov full multiple scattering.

## Experimental Benchmark Datasets

- [@Osterwalder1995] — General angle-scanned photoelectron diffraction method paper (paired in the repository cache with the PEARL h-BN/Ni(111) PhD dataset).
- [@Cruguel1997] — Low-energy Sb $4d$ azimuthal PED scans for Sb/Ag(111) at $h\nu = 80$ and $90\text{ eV}$ (`src/pykkr/_data/experiments/sbag111_cruguel1997.npz`).
- [@Auwaerter1999] — Classic XPD and STM structural study of monolayer hexagonal boron nitride on Ni(111).
- [@Hoeft2003] — Normal-emission energy-scan C $1s$ PhD benchmark for $c(2\times 2)$-CO/Ni(100) (`src/pykkr/_data/experiments/phd_hoeft2003_osterwalder1995.npz`).
- [@Adachi2012] — Fixed-in-space gas-phase CO C $1s$ photoelectron angular distributions from $50$ to $150\text{ eV}$ (`src/pykkr/_data/experiments/co_adachi2012.npz`).
- [@Muntwiler2017] — PEARL beamline instrumentation and h-BN/Ni(111) N $1s$ energy-scan PhD reference (`src/pykkr/_data/experiments/phd_hoeft2003_osterwalder1995.npz`).
- [@Bana2018] — Epitaxial monolayer 2H-MoS$_2$/Au(111) Mo $3d_{5/2}$ stereographic XPD map at $130\text{ eV}$ (`src/pykkr/_data/experiments/mos2_bana2018.npz`).
- [@Liang2018] — IGOR Pro XPD processing tool and Ag $3d_{5/2}$ stereographic benchmark on Ag(001) at $1118.7\text{ eV}$ (`src/pykkr/_data/experiments/ag001_liang2018.npz`).
- [@Hochhaus2025] — Sn $4d$ full-azimuth stereographic XPD study of the $\text{Au}_2\text{Sn}$/Au(111) surface alloy at $211.7\text{ eV}$ (`src/pykkr/_data/experiments/au2sn_hochhaus2025.npz`).
- [@Hochhaus2025_data] — Companion CC-BY-4.0 open TUDOdata repository record containing the published experimental XPD dataset for [@Hochhaus2025].

:::{warning} Dataset attribution notes
- **`Cruguel1997`** includes all seven authors verified in Crossref (`H. Cruguel, B. Lépine, S. Ababou, F. Solal, G. Jézéquel, C. R. Natoli, and R. Belkhou`), matching `src/pykkr/_data/experiments/MANIFEST.json`.
- **`Osterwalder1995`** is the general angle-scanned PED method paper, while **`Auwaerter1999`** and **`Muntwiler2017`** are the dedicated h-BN/Ni(111) XPD/PhD papers.
- **`Hochhaus2025`** cites the *Scientific Reports* journal article, whereas **`Hochhaus2025_data`** cites the separate CC-BY-4.0 TUDOdata archive DOI.
- **`Tanuma1994`** is part V of the Tanuma–Powell–Penn IMFP series, which presents the TPP-2M predictive formula.
:::

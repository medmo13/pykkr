# Literature and Codes Reference

This document gives verified citations, a code comparison table, and Jupyter Book design rules for *Multiple Scattering from Scratch*.
Each unverified field has an explicit label so authors do not guess bibliographic data.

---

## 1. Verified Citations

We checked each citation below with web search on 2026-12-18.
Keep every paper title and Digital Object Identifier (DOI) unchanged when you add it to a bibliography file.

### 1.1 Foundational Theory and Simulation Codes

| Key | Code or Method | Authors | Title | Journal, Volume, Pages (Year) | DOI | Status |
|---|---|---|---|---|---|---|
| `RehrAlbers1990` | Rehr–Albers formalism | J. J. Rehr and R. C. Albers | *Scattering-matrix formulation of curved-wave multiple-scattering theory: Application to x-ray-absorption fine structure* | *Phys. Rev. B* **41**(12), 8139–8149 (1990) | [`10.1103/PhysRevB.41.8139`](https://doi.org/10.1103/PhysRevB.41.8139) | Verified |
| `Chen1998` | MSCD theory and reliability | Y. Chen, F. J. García de Abajo, A. Chassé, R. X. Ynzunza, A. P. Kaduwela, M. A. Van Hove, and C. S. Fadley | *Convergence and reliability of the Rehr-Albers formalism in multiple-scattering calculations of photoelectron diffraction* | *Phys. Rev. B* **58**(19), 13121–13131 (1998) | [`10.1103/PhysRevB.58.13121`](https://doi.org/10.1103/PhysRevB.58.13121) | Verified (note 1) |
| `GarciaDeAbajo2001` | EDAC | F. J. García de Abajo, M. A. Van Hove, and C. S. Fadley | *Multiple scattering of electrons in solids and molecules: A cluster-model approach* | *Phys. Rev. B* **63**(7), 075404 (2001) | [`10.1103/PhysRevB.63.075404`](https://doi.org/10.1103/PhysRevB.63.075404) | Verified |
| `Sebilleau2011` | MsSpec-1.0 | D. Sébilleau, C. R. Natoli, G. M. Gavaza, H. Zhao, F. Da Pieve, and K. Hatada | *MsSpec-1.0: A multiple scattering package for electron spectroscopies in material science* | *Comput. Phys. Commun.* **182**(12), 2567–2579 (2011) | [`10.1016/j.cpc.2011.07.012`](https://doi.org/10.1016/j.cpc.2011.07.012) | Verified |
| `Kas2021` | FEFF10 | J. J. Kas, F. D. Vila, C. D. Pemmaraju, T. S. Tan, and J. J. Rehr | *Advanced calculations of X-ray spectroscopies with FEFF10 and Corvus* | *J. Synchrotron Radiat.* **28**(6), 1801–1810 (2021) | [`10.1107/S1600577521008614`](https://doi.org/10.1107/S1600577521008614) | Verified |

**Note 1 (MSCD software release):** Y. Chen and M. A. Van Hove distributed the MSCD package from Lawrence Berkeley National Laboratory in 1997–1998.
No separate journal software-paper DOI for MSCD was verified.
Cite `Chen1998` for the MSCD Rehr–Albers formalism.

### 1.2 Experimental Datasets and Benchmark Papers

| Key | System | Authors | Title | Journal, Volume, Pages (Year) | DOI | Status |
|---|---|---|---|---|---|---|
| `Adachi2012` | Gas-phase CO (`C 1s`) | J. Adachi, M. Kazama, T. Teramoto, N. Miyauchi, T. Mizuno, M. Yamazaki, T. Fujikawa, and A. Yagishita | *C 1s photoelectron angular distributions from fixed-in-space CO molecules in the high-energy continuum ≥50 eV* | *J. Phys. B: At. Mol. Opt. Phys.* **45**(19), 194007 (2012) | [`10.1088/0953-4075/45/19/194007`](https://doi.org/10.1088/0953-4075/45/19/194007) | Verified |
| `Cruguel1997` | Sb/Ag(111) | H. Cruguel, B. Lépine, S. Ababou, F. Solal, and G. Jézéquel | *Photoelectron diffraction evidence for a surface substitutional site of Sb in the Sb-induced smooth growth of Ag on Ag(111)* | *Phys. Rev. B* **55**(24), R16061(R) (1997) | [`10.1103/PhysRevB.55.R16061`](https://doi.org/10.1103/PhysRevB.55.R16061) | Verified |
| `Hoeft2003` | CO/Ni(100) and H/CO/Ni(100) | J. T. Hoeft, M. Polcik, D. I. Sayago, M. Kittel, R. Terborg, R. L. Toomes, J. Robinson, D. P. Woodruff, M. Pascal, G. Nisbet, and C. L. A. Lamont | *Local adsorption sites and bondlength changes in Ni(100)/H/CO and Ni(100)/CO* | *Surf. Sci.* **540**(2–3), 441–456 (2003) | [`10.1016/S0039-6028(03)00885-9`](https://doi.org/10.1016/S0039-6028(03)00885-9) | Verified (note 2) |
| `Osterwalder1995` | Angle-scanned PED method | J. Osterwalder, P. Aebi, R. Fasel, D. Naumovic, P. Schwaller, T. J. Kreutz, L. Schlapbach, T. Abukawa, and S. Kono | *Angle-scanned photoelectron diffraction* | *Surf. Sci.* **331–333**, 1002–1014 (1995) | [`10.1016/0039-6028(95)00076-3`](https://doi.org/10.1016/0039-6028(95)00076-3) | Verified (note 3) |
| `Auwaerter1999` | h-BN/Ni(111) XPD + STM | W. Auwärter, T. J. Kreutz, T. Greber, and J. Osterwalder | *XPD and STM investigation of hexagonal boron nitride on Ni(111)* | *Surf. Sci.* **429**(1–3), 229–236 (1999) | [`10.1016/S0039-6028(99)00381-7`](https://doi.org/10.1016/S0039-6028(99)00381-7) | Verified (note 3) |
| `Muntwiler2017` | PEARL beamline / h-BN/Ni(111) | M. Muntwiler, J. Zhang, R. Stania, F. Matsui, P. Oberta, U. Flechsig, L. Patthey, C. Quitmann, T. Glatzel, R. Widmer, E. Meyer, T. A. Jung, P. Aebi, R. Fasel, and T. Greber | *Surface science at the PEARL beamline of the Swiss Light Source* | *J. Synchrotron Radiat.* **24**(1), 354–366 (2017) | [`10.1107/S1600577516018646`](https://doi.org/10.1107/S1600577516018646) | Verified (note 3) |
| `Bana2018` | 2H-MoS₂/Au(111) | H. Bana, E. Travaglia, L. Bignardi, P. Lacovig, C. E. Sanders, M. Dendzik, M. Michiardi, M. Bianchi, D. Lizzit, F. Presel, D. De Angelis, N. Apostol, P. K. Das, J. Fujii, I. Vobornik, R. Larciprete, A. Baraldi, P. Hofmann, and S. Lizzit | *Epitaxial growth of single-orientation high-quality MoS₂ monolayers* | *2D Mater.* **5**(3), 035012 (2018) | [`10.1088/2053-1583/aabb74`](https://doi.org/10.1088/2053-1583/aabb74) | Verified |
| `Liang2018` | XPD analysis tool (`Ag 3d` / `Ag(001)`) | X. Liang, C. Lubin, C. Mathieu, and N. T. Barrett | *Processing and analysis of X-ray photoelectron diffraction data using IGOR Pro* | *J. Appl. Crystallogr.* **51**(3), 935–942 (2018) | [`10.1107/S1600576718004314`](https://doi.org/10.1107/S1600576718004314) | Verified (note 4) |
| `Hochhaus2025` | Au₂Sn/Au(111) (`Sn 4d` XPD) | J. A. Hochhaus, S. Hilgers, M. Schmitz, L. Kesper, U. Berges, and C. Westphal | *Structural analysis of Sn on Au(111) at low coverages: Towards the Au₂Sn surface alloy with alternating fcc and hcp domains* | *Sci. Rep.* **15**, 7953 (2025) | [`10.1038/s41598-025-91733-2`](https://doi.org/10.1038/s41598-025-91733-2) | Verified (note 5) |
| `Hochhaus2025_data` | Au₂Sn/Au(111) dataset | J. A. Hochhaus, S. Hilgers, M. Schmitz, L. Kesper, U. Berges, and C. Westphal | *Structural analysis of Sn on Au(111) at low coverages: Towards the Au₂Sn surface alloy with alternating fcc and hcp domains* (dataset) | TUDOdata repository (2026, CC-BY-4.0) | [`10.17877/TUDODATA-2026-3D1ERC`](https://doi.org/10.17877/TUDODATA-2026-3D1ERC) | Verified (note 5) |

**Note 2 (CO/Ni(100) companion paper):** See also D. I. Sayago, J. T. Hoeft, et al., *Phys. Rev. Lett.* **90**, 116104 (2003), DOI [`10.1103/PhysRevLett.90.116104`](https://doi.org/10.1103/PhysRevLett.90.116104).

**Note 3 (Osterwalder 1995 vs. h-BN/Ni(111)):** We found no 1995 Osterwalder XPD paper specifically on h-BN/Ni(111).
`Osterwalder1995` is the general angle-scanned PED method paper.
The repository dataset `data/experiments/phd_hoeft2003_osterwalder1995.npz` pairs `Osterwalder1995` and `Muntwiler2017` (PEARL beamline, h-BN/Ni(111) `N 1s`).
The classic h-BN/Ni(111) XPD+STM paper from Osterwalder's group is `Auwaerter1999` (1999).
For a 1995 h-BN/Ni(111) electronic-dispersion paper (not XPD), see A. Nagashima et al., *Phys. Rev. B* **51**, 4606 (1995), DOI [`10.1103/PhysRevB.51.4606`](https://doi.org/10.1103/PhysRevB.51.4606).

**Note 4 (Liang 2018 Ag(001)):** Web records confirm that `Liang2018` describes IGOR Pro software for XPD data and shows an `Ag 3d` pattern.
The repository dataset `data/experiments/ag001_liang2018.npz` stores the `Ag(001)` `Ag 3d₅/₂` data at `1118.7 eV` (2,050 spectra).
Abstract text alone did not name `Ag(001)`, so confirm the sample label in the paper before publication.

**Note 5 (Hochhaus 2025 Au₂Sn/Au(111)):** The repository dataset `data/experiments/au2sn_hochhaus2025.npz` matches `Hochhaus2025` (*Sci. Rep.* **15**, 7953) and the open TUDOdata record `Hochhaus2025_data` (CC-BY-4.0), which explicitly include XPD spectra.
Do not confuse `Hochhaus2025` with the separate later paper by J. A. Hochhaus et al., *Appl. Surf. Sci.* **714**, 164470 (2025), DOI [`10.1016/j.apsusc.2025.164470`](https://doi.org/10.1016/j.apsusc.2025.164470) (STM, LEED, and XPS on a square-like Sn lattice).

---

## 2. Comparison of Multiple-Scattering Codes

All photoelectron diffraction (PED) codes solve variations of one physical problem.
A core electron leaves an emitter atom, scatters elastically off neighbor atoms, loses coherence to inelastic damping and thermal motion, and interferes at the detector.

The table compares the four classic community packages with `korringa` (benchmarked in `PED_BENCH_SUMMARY.md`) and `pykkr` (the educational package in this repository).

| Feature | MsSpec (`MsSpec-1.0`) | EDAC | MSCD (v1.37) | FEFF10 | `korringa` (PED-Bench v1.0) | `pykkr` (this book) |
|---|---|---|---|---|---|---|
| **Primary scope** | PED, AED, LEED, XAS/EXAFS, APECS | PED, XPD, LEED, CDAD | PED, XPD, built-in structure fitting | XAS, XANES, EELS, RIXS (no PED angular output) | PED, XPD, PhD, CDAD, HAXPES | Educational PED from `v0.1.0` to `v1.0.0` |
| **Core equation** | KKR Dyson $(\mathbf{I}-\mathbf{T}\mathbf{G}_0)\mathbf{X}=\mathbf{B}$ (MI) or path sum (SE) | Atom-centered $\mathbf{n}_a = \mathbf{T}_a\sum_{b\neq a}\mathbf{G}_0^{ab}\mathbf{n}_b + \mathbf{o}_a$ | Backward pair-state sum in Rehr–Albers basis | KKR FMS $(\mathbf{I}-\mathbf{G}\mathbf{T})^{-1}$ or path sum | KKR Dyson $(\mathbf{I}-\mathbf{T}\mathbf{G}_0)\mathbf{X}=\mathbf{B}$ | KKR Dyson $(\mathbf{I}-\mathbf{T}\mathbf{G}_0)\mathbf{X}=\mathbf{B}$ (planned Ch. 5; `v0.1.0` is single-atom) |
| **Propagator $\mathbf{G}_0$** | Direct Gaunt $O(\ell_{\max}^5)$ (MI); Rehr–Albers $O(N_\lambda^2)$ (SE) | Exact axial RTR $O(\ell_{\max}^3)$ | Rehr–Albers $O(N_\lambda^2)$ | Gaunt (FMS); Rehr–Albers (`PATH`/`GENFMT`) | PairRTR, damped-Helmholtz FMM, and `EdgeDP` | Direct $h_\ell^{(1)}, Y_{\ell m}$ (Ch. 2); RTR/RA planned (Ch. 7, see note below) |
| **Main solver** | Dense FP64 LU (`ZGETRF`); explicit path sum (`phd_se`); cluster expansion (`phd_ce`) | Jacobi, Gauss–Seidel, SR, Haydock recursion, exact (`gaussj`) | Single-precision backward pair-state recursion (`fcomplex.h`) | LU, BiCGStab, Haydock, Lanczos, TFQMR (no preconditioner) | GPU `DenseLU FP16 IR`, `FGMRES-P3 PairRTR`, `FGMRES-P3 FMM`, `EdgeDP` | Numerov/`DOP853` (`v0.1.0`); path sums (Ch. 3); LU/GMRES planned (Ch. 5) |
| **Relativistic / spin-orbit** | `PHAGEN` module (scalar/Dirac options; **Unverified** exact switch in `MsSpec-1.0` tutorial excerpt) | Salvat Dirac/Schrödinger radial solver | Non-relativistic muffin-tin database and `PSRM` | Relativistic Dirac treatment (inherited from FEFF7+) | **Unverified** in `PED_BENCH_SUMMARY.md` | Non-relativistic Schrödinger (`v0.1.0`); Dirac/spin-orbit planned (Ch. 9) |
| **CPU / GPU support** | CPU (Fortran 77 + Python/ASE) | CPU (single C++ file `edac.cpp`) | CPU (C++ + Fortran `psrm.for`) | CPU (Fortran; no native GPU FMS in tutorial notes) | CPU + GPU (`NVIDIA RTX A500`, 4 GiB VRAM) | Selectable plugin: CPU (`numpy`/`scipy`) + GPU (`torch` CUDA) |
| **Key strengths** | Exact small-cluster reference (MI); rich diagnostic tools (Weniger, renormalization) | Lightweight, self-contained, fast exact RTR; built-in `Mufpot` and CDAD | Fast FP32 RA recursion; built-in LM, simplex, and net-search fitting | Rich classic Krylov menu; SCF MT potential + many-pole $\Sigma(E)$ | Machine-precision FP16 IR; scales to $N=10{,}564$ in laptop VRAM; modern thermal models | Clean Python, Rydberg units, unitarity checks, chapter-by-chapter growth |
| **Known limits** | Compile-time array limits; `SE` diverges if $\rho \ge 1$; no CDAD in Python API; 4 finite-$T$ `phd_se` NaN runs | Hand-written `gaussj` took 99.43% of exact runtime; `wf_far` takes 81% of recursion runtime; slow at $N \ge 113$ exact | Lacks Ag/Mg built-in phases; real $\delta_\ell$ only (no $\operatorname{Im}\delta_\ell$); hard cap $N=300$ | No preconditioner; restarts from $\mathbf{x}=0$ at each energy; no PED output | Still a benchmark codebase, not a student textbook package | Currently `v0.1.0` (single atom only); Ch. 2–10 are planned |
| **PED-Bench v1.0 highlights** | `MI` and `SE averaged_tl` clean; `SE` hits `>180 s` at $N \ge 113$; 4 `phd_se` finite-$T$ NaN runs | MT import into `korringa`: $R_P = 1.89\times 10^{-10}$ to $7.97\times 10^{-9}$; `exact` hits `>180 s` at $N \ge 113$; `rec.` hits `>180 s` at $N=1{,}182$ | `shared_korringa` fixes missing Ag/Mg phases; hard cap $N=300$ | Not in `PED_BENCH_SUMMARY.md` | `Cu113`: PairRTR `0.117 s` (621.4× vs CPU LU, 28 MiB VRAM); FP16 IR `2.52 s` ($R_P=2.08\times 10^{-28}$); $N=10{,}564$ FMM `82.77 s` (626 MiB VRAM, $R_P=2.18\times 10^{-12}$) | Not in `PED_BENCH_SUMMARY.md` |

> **Roadmap sync note for `pykkr`:** `ROADMAP.md` lists Rehr–Albers factorization for Chapter 7 (`v0.7`), while `book/intro.md` lists exact axial `R-T-R` propagators for Chapter 7. Align those two descriptions before Chapter 7 starts. In `docs/ARCHITECTURE_CONTRACT.md`, both `rtr.py` and `rehr_albers.py` are now included.

### 2.1 Verified Benchmark Conditions (`PED_BENCH_SUMMARY.md`)

All measured numbers in the table above come from one hardware setup and suite:

- **Suite:** `ped-bench/1.0` — smoke gate: 13 cases, 147/149 runs `ok`; full suite: 34 cases, 354/373 runs `ok` in 41.8 min, 0 crashes or out-of-memory errors.
- **CPU:** Intel Core i7-13700H (14 cores / 20 threads, AVX2+FMA, 30 GiB RAM).
- **GPU:** NVIDIA RTX A500 Laptop GPU (4,096 MiB GDDR6 VRAM, driver `595.112.07`).
- **Portability (`T1–T2`):** Exporting `korringa` phase shifts $\delta_\ell$ into `EDAC` gave $R_P = 2.13\times 10^{-12}$ on `MgO O 1s` and $5.47\times 10^{-11}$ on `Ag 3d`. Importing `PHAGEN` on `Cu 3p` reduced $R_P$ from `0.855` to `6.72e-03`.
- **Energy crossover (`T3`):** From `35 eV` to `1500 eV`, `EdgeDP` reached $R_P = 7.64\times 10^{-5}$ and `EDAC` recursion reached $R_P = 5.50\times 10^{-3}$.
- **Thermal models (`T4`):** `SurfaceDebyeBrouder` moved `300 K Cu(111)` slab spectra from $R_P = 0.0639$ to `7.67e-03` (8.3× closer to Monte Carlo frozen phonons), and 11.1× closer at `600 K`.
- **Geometries and CDAD (`T5`):** Stereo $R_P = 0.0135$; CDAD Pearson $r = 0.880$ (`korringa` vs `EDAC`); 6-emitter slab reciprocity 3.84× better ($R_P = 8.22\times 10^{-10}$).
- **Solver tournament (`T6`, `Cu113`, `300 eV`, $\ell_{\max}=10$, $N_{\mathrm{dim}}=13{,}673$):** GPU `PairRTR` finished in `0.117 s` (621.4× faster than CPU `DenseLU`, `28 MiB` VRAM, $R_P = 1.17\times 10^{-8}$); GPU `DenseLU FP16 IR` finished in `2.52 s` (`828 MiB` VRAM, $R_P = 2.08\times 10^{-28}$).
- **Cluster scaling (`T7`):** GPU `FMM` scaled from $N=13$ to $N=10{,}564$ in `82.77 s` using `626 MiB` VRAM ($R_P = 2.18\times 10^{-12}$).

### 2.2 Practical Lesson from Classic Codes

`ped_codes_tutorial.tex` highlights one pattern that repeats in every code.
When you speed up the linear solver, secondary steps immediately become the bottleneck:

1. In `EDAC`, profiling found that `gaussj` took 99.43% of `exact` runtime, and `wf_far` projection took 81% of `recursion` runtime.
2. In `MsSpec`, fast GPU solvers shifted wall time onto `PHAGEN` and far-field `Y_lm` projection.
3. In `pykkr`, keep the four-verb workflow (`prepare`, `dipole_sources`, `solve`, `observe`) separated so students can profile each stage clearly.

---

## 3. Jupyter Book / MyST v2 Pedagogy and Visual Design

Use these rules for every chapter notebook in `book/` so students understand the physics before they read heavy algebra.

### 3.1 Visual Intuition Before Equations

1. **Start each section with a picture or physical analogy.** For example, compare multiple scattering to light inside a foggy hall of mirrors (elastic bounce, inelastic fog $\lambda$, and vibrating mirrors for Debye–Waller damping).
2. **State the physical question first.** Tell the reader what observable the equation predicts before you show symbols.
3. **Give concrete numbers right after each formula.** Show matrix dimension $N$, memory in MiB/GiB, and runtime in seconds for a real cluster such as `Cu(111)` at `150 eV`.
4. **End each chapter with an outside-judge check.** Verify unitarity ($|1 + 2 i t_\ell| = 1$), zero-potential limits, rotation invariance, or CPU/GPU parity.

### 3.2 Colored Admonitions with Consistent Intent

MyST v2 (`mystmd`) supports colon fences (`:::`). Give each admonition type one fixed meaning across all ten chapters:

- `:::{note}` — Context, frozen unit conventions, or links to earlier chapters.
- `:::{tip}` — Numerical shortcuts, performance advice, or reading hints.
- `:::{important}` — Required definitions, conservation laws, or frozen contracts.
- `:::{warning}` — Common pitfalls (for example, diverging Neumann series when $\rho(\mathbf{G}_0\mathbf{T}) \ge 1$ or real-only phase shifts in `MSCD`).
- `:::{admonition}` with custom title — Short intuition panels (for example, `Intuition: Why forward focusing peaks at high energy`).

Do not hide critical warnings or core definitions inside dropdown blocks.

### 3.3 Dropdown Worked Solutions and Progressive Disclosure

Add `:class: dropdown` to compile content to native HTML `<details>` tags.
Screen readers support `<details>`, and static PDF/Typst exports still keep the text visible.

Use a three-step scaffold for exercises:

```markdown
**Exercise.** Show why a core $2p$ level ($\ell_c = 1$) needs at most $q = 6$ right-hand-side columns.

:::{tip} Stuck? Click for a hint.
:class: dropdown
Apply the electric-dipole selection rule $\ell_f = \ell_c \pm 1$ and count $2\ell_f + 1$ states for each $\ell_f$.
:::

:::{admonition} Worked Solution
:class: dropdown, note
For $\ell_c = 1$, the allowed final waves are $\ell_f = 0$ ($s$, 1 state) and $\ell_f = 2$ ($d$, 5 states).
The total column count is $q = 1 + 5 = 6 = 4\ell_c + 2$.
:::
```

Also place long derivations, historical notes, and alternative code paths inside dropdowns.
This keeps the main narrative clean and lowers cognitive load.

### 3.4 Accessible Color Palettes

Do not use `jet` or `rainbow` colormaps. They distort perceived intensity jumps and fail for color-vision deficiency (CVD) and grayscale print.

- **Sequential maps (diffraction patterns, heatmaps, densities):** Use `viridis` (general default) or `cividis` (optimized for blue-yellow CVD and grayscale).
- **Diverging maps (difference maps, $\Delta I$, CDAD asymmetry):** Use `RdBu_r` or `coolwarm`, centered symmetrically at zero (`vmin = -vmax`).
- **Categorical curves (solver comparisons, multi-curve plots):** Use the **Okabe–Ito** palette together with distinct line styles or markers:

```python
OKABE_ITO = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow (avoid on white background for thin lines)
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#000000",  # black
]
```

Set a single global Matplotlib style cell at the top of each notebook (`dpi >= 150` for screen, `>= 300` for print).
Always label axes with physical quantities and units (for example, `Kinetic energy (eV)`, `Polar angle θ (°)`, `Intensity (a.u.)`).

### 3.5 Stereogram Reading Tips for Students

Include a short reading guide beside the first 2D stereographic diffraction map in Chapter 2 and again in Chapter 10:

1. **Map geometry:** The center of the circle is normal emission ($\theta = 0^\circ$). The outer ring is grazing emission (typically $\theta = 70^\circ$–$85^\circ$). The angle around the circle is the azimuth $\phi$ ($0^\circ$ to $360^\circ$).
2. **Forward-focusing spots:** At high kinetic energy ($E_k \gtrsim 500\text{ eV}$), bright circular peaks point straight along close-packed atomic rows between the emitter and its neighbors.
3. **Interference rings:** Concentric rings around a forward-focusing peak come from path-length differences between direct and scattered waves. Their spacing shrinks as $k$ increases.
4. **Kikuchi bands:** Broad, straight-edged bright or dark bands align with crystal lattice planes. They grow stronger for deep bulk emitters in hard X-ray XPD (HAXPES) due to dynamical multiple scattering.
5. **Symmetry check:** Compare the rotational symmetry of the stereogram (for example, 3-fold for fcc(111), 4-fold for fcc(001)) with the atomic cluster model before you run any fit.
6. **Colorbar scale:** Always show whether the plot shows raw intensity $I(\theta,\phi)$ or the anisotropy modulation $\chi(\theta,\phi) = [I(\theta,\phi) - I_0(\theta)] / I_0(\theta)$, because $\chi$ removes the smooth polar falloff.

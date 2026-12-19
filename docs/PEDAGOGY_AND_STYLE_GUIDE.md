# Pedagogy and Visual Style Guide

This document defines the required chapter structure, pacing rules, visual palette, and writing standards for **Multiple Scattering from Scratch**. Every chapter author must follow this guide so the three chapters read as one clear, modern textbook from `v0.1` to `v1.0.0`:

- **Chapter 1 (`v0.1`) — Beginner**: `book/ch01_beginner.ipynb` (replaces the brief `ch01_single_atom.ipynb`)
- **Chapter 2 (`v0.2`) — Intermediate**: `book/ch02_intermediate.ipynb`
- **Chapter 3 (`v1.0.0`) — Advanced**: `book/ch03_advanced.ipynb`

---

## 1. Mandatory Eight-Part Chapter Anatomy

Every chapter notebook (`.ipynb`) must contain these eight sections in exact order:

1. **Level Badge and Learning Objectives**
   - Display one HTML level badge at the top (`.badge-beginner`, `.badge-intermediate`, or `.badge-advanced`).
   - Add a `:::{note} Learning Objectives` box with 3–5 concrete, testable outcomes.
   - List the exact `pykkr` version tag, prerequisites, and estimated study time.

2. **Physical Picture and Color Schematic**
   - Explain the physical idea in plain words before you show any equation.
   - Include at least one color schematic or diagram from `pykkr.plotting` (`draw_photoemission_schematic`, `draw_phase_shift_schematic`, `draw_scattering_orders_schematic`, or `draw_refraction_schematic`, or a custom figure using `PALETTE`).
   - Give every figure a self-contained caption that explains what each color means.

3. **Slow Step-by-Step Math Derivation Defining Every Symbol**
   - Derive equations one algebraic step at a time. Do not skip "obvious" algebra.
   - Put a short symbol table right after each major equation (symbol, meaning, units in Rydberg atomic units).
   - Keep the frozen contract consistent: $\hbar = 1$, $2m = 1$, bohr, Ry, $k^2 = E - V_{\text{con}}$, $L = \ell(\ell+1)+m$, and $t_\ell = \sin\delta_\ell e^{i\delta_\ell}$.

4. **Line-by-Line Code Walkthrough**
   - Connect every line of `pykkr` Python code back to the exact equation it computes.
   - Add short inline comments only for units, array shapes, or non-obvious sign conventions.
   - Keep each code cell focused on one task (10–35 lines).

5. **Live Color Experiments**
   - Run executable code that changes one physical knob at a time (energy, potential depth, bond distance, `lmax`, temperature, backend).
   - Plot results with `apply_book_style()`, `PALETTE`, `plot_stereogram()`, `plot_cluster_3d()`, or `plot_comparison_panel()`.
   - Ask a short "Predict before you run" prompt before the key experiment cell.

6. **Outside-Judge Verification Box**
   - Place a `:::{important} Outside-Judge Check` block that runs an independent verification (analytical limit, unitarity law, rotational invariance, solver agreement, CPU/GPU parity, or published experimental data).
   - Print both the measured error and the pass/fail threshold.
   - Never rely on visual inspection alone.

7. **Worked Student Exercises with `:::{dropdown}` Solutions**
   - Write 2–4 exercises ordered from warm-up to stretch.
   - Hide each full worked solution (math and code) inside a `:::{dropdown} Solution — Exercise N` block.
   - Include at least one "debug a broken intuition" or "change one parameter" question.

8. **Recap and Bridge to the Next Version**
   - Summarize 3–5 bulleted takeaways in plain language.
   - Name the exact limitation that the current chapter still has.
   - Preview the single set of physics or speed upgrades that the next chapter adds (`v0.1` -> `v0.2` -> `v1.0.0`). For Chapter 3 (`v1.0.0`), close with validated open-source release checks and ideas for reader projects.

---

## 2. Level-Targeted Pacing Rules

| Chapter | Notebook & Version | Badge Class | Math Depth & Tone | Code & Verification Focus |
|---------|--------------------|-------------|-------------------|---------------------------|
| **Chapter 1: Beginner** | `book/ch01_beginner.ipynb` (`v0.1`) | `.badge-beginner` | Slow, warm, and encouraging. Define every new math symbol, unit, and Python shape on first use. Use concrete numbers before general symbols. Include frequent analogy boxes (`:::{tip}`). | Single-atom radial solver, phase shifts, dipole integral, first 3D cluster, and first single-scattering stereogram. Verify against square wells, zero potentials, and unitarity. |
| **Chapter 2: Intermediate** | `book/ch02_intermediate.ipynb` (`v0.2`) | `.badge-intermediate` | Clear, steady textbook pace. Connect atomic physics (LDA, muffin-tin, Gaunt coefficients) to linear algebra ($(I - TG)X = E_{\text{emit}}$). Highlight common sign and unit traps (`:::{warning}`). | Modular `pykkr` API (`prepare`, `dipole_sources`, `solve`, `observe`), Krylov convergence plots, Debye-Waller thermal damping, and energy-scan $\chi(k)$ curves. |
| **Chapter 3: Advanced** | `book/ch03_advanced.ipynb` (`v1.0.0`) | `.badge-advanced` | Crisp research-grade rigor while staying completely self-contained. Show complexity scaling ($O(N^2 \ell_{\max}^3)$), memory budgets, relativistic limits, and experimental error metrics. | Axial `R-T-R`, Rehr-Albers factorization, CPU vs CUDA GPU parity tables, Dirac spin-orbit splitting, and real experimental `R_a` and Pendry `R_p` benchmarks. |

---

## 3. Unified Color Palette (`pykkr.plotting.PALETTE`)

Use the same color for the same physical concept in every chapter:

| Key | Hex | Physical Meaning |
|-----|-----|------------------|
| `navy` (`exact` / `theory`) | `#1B365D` | Exact analytical solution, theory reference, detector, headings |
| `crimson` (`experiment` / `numerical`) | `#C0392B` | Experimental data, numerical benchmark, residuals |
| `teal` (`single`) | `#0E7C7B` | Single scattering ($n = 1$), internal crystal ray, beginner badge |
| `amber` (`multiple`) | `#D97706` | Multiple scattering ($n \ge 2$), forward focusing, intermediate badge |
| `plum` (`relativistic` / `gpu`) | `#7C3AED` | Incident photon, relativistic Dirac physics, GPU backend, advanced badge |
| `slate` (`annotation`) | `#475569` | Surface normal, guides, free-wave dashed baselines, captions |
| `gold` (`highlight`) | `#EAB308` | Emitter core atom, focal highlights, key equation accent |
| `soft_bg` | `#F8FAFC` | Schematic canvas, legend card, table stripe, math block background |

Always pair color with line style (`-`, `--`, `-.`, `:`) or marker shape in multi-curve plots so every figure stays readable in grayscale print and for colorblind readers.

---

## 4. `pykkr.plotting` Quick Reference for Authors

Call `apply_book_style()` once in the setup cell of every notebook.

- `apply_book_style(font_size=10.5, dpi=140)` — sets crisp typography (`DejaVu Sans` + `stix` mathtext), despined axes, subtle dashed grid, and unified legend cards.
- `draw_photoemission_schematic(ax=None, theta_deg=38.0, show_title=True)` — photon to core emitter to spherical wave, neighbor scatterer, path-length difference $\Delta$, polar arc $\theta$, and detector.
- `draw_phase_shift_schematic(ax=None, k=2.0, r_mt=2.0, delta_rad=0.85, l=0, show_title=True)` — free wave $\sin(kr)$ vs attractive C¹-matched pulled-in wave $\sin(kr + \delta_\ell)$ with muffin-tin boundary $R_{\mathrm{MT}}$.
- `draw_scattering_orders_schematic(ax=None, show_title=True)` — three-card diagram for $n = 0$ (direct), $n = 1$ (single), and $n = 2$ (double/forward-focusing) plus Neumann series bar.
- `draw_refraction_schematic(ax=None, theta_ext_deg=55.0, energy_ev=100.0, v0_ev=14.0, show_title=True)` — Snell's law across the surface inner-potential step $V_0$ with live computed $\theta'$.
- `plot_stereogram(ax, theta_deg, phi_deg, intensity, title="", cmap="inferno", cbar_label="Intensity (a.u.)", vmin=None, vmax=None, show_rings=True, colorbar=True)` — polar `pcolormesh` (`shading="gouraud"`) with seam closure and white-halo `30° / 60° / 90°` rings. Pass `ax=None` or a `projection="polar"` axes. Returns `(mesh, cbar)`.
- `plot_cluster_3d(ax, positions_ang, species=None, emitter_idx=0, title="", bond_cutoff_ang=None, show_labels=False)` — equal-aspect 3D atomic cluster with automatic bonds and gold-highlighted emitter. Pass `ax=None` or a `projection="3d"` axes.
- `plot_comparison_panel(x, series_dict, xlabel="", ylabel="", title="", residual_pair=None, figsize=(7.8, 5.2), residual_ylabel="Residual")` — publication overlay figure with optional shaded difference panel. Returns `(fig, (ax_main, ax_res))` when `residual_pair` is set, else `(fig, ax_main)`.

---

## 5. MyST Book v2 Markup Templates

### Level badge (HTML cell or raw Markdown)

```html
<span class="badge-beginner">Chapter 1 · Beginner · v0.1</span>
```

Use `badge-intermediate` for Chapter 2 (`v0.2`) and `badge-advanced` for Chapter 3 (`v1.0.0`).

### Dropdown worked solution

````markdown
:::{dropdown} Solution — Exercise 1
Write the derivation step by step, then include the verification snippet.
:::
````

### Admonition mapping

- `:::{note}` — Learning Objectives, chapter metadata, prerequisites.
- `:::{tip}` — Physical intuition, analogies, stereogram reading tips.
- `:::{important}` — Outside-Judge verification checks and frozen contract rules.
- `:::{warning}` — Common sign errors, unit mismatches (eV vs Ry, Å vs bohr), divergence traps.
- `:::{caution}` — Numerical stability limits, memory bounds, GPU precision caveats.

---

## 6. Clarity Guidelines (ASD-STE100 Inspired)

Apply these rules to all explanatory prose. Keep code, identifiers, paths, and physics symbols unchanged.

1. **Short sentences**: Keep instructional sentences under 20 words and explanatory sentences under 25 words.
2. **One idea per sentence**: Split long compound sentences into two clear sentences.
3. **Active voice**: Write "The code computes `delta_l`" instead of "`delta_l` is computed by the code."
4. **Simple, consistent words**: Pick one name per concept (for example, always say "phase shift", not a mix of "phase offset" and "angle shift"). Use "use", "start", "stop", "show", and "need".
5. **No filler words**: Remove "basically", "simply", "just", "obviously", and "clearly". If a step is clear, show the step and let the reader see it.
6. **Exact numbers and units**: Write "0.05 Å" or "1e-8", not "small" or "very accurate".
7. **State the result first**: Open each section with the key physical fact or check result before the derivation details.
8. **Zero broken links or warnings**: Every notebook must run cleanly top-to-bottom with zero Python, Matplotlib, or MyST build warnings.

---

## 7. Pre-Submission Author Checklist

- [ ] Level badge and `:::{note} Learning Objectives` appear at the top.
- [ ] All 8 mandatory sections appear in exact order.
- [ ] Every symbol in every equation is defined with Rydberg/bohr or stated units.
- [ ] Figures call `apply_book_style()`, use `PALETTE`, and avoid overlapping labels.
- [ ] Outside-Judge verification prints exact error values and passes its tolerance.
- [ ] Every exercise includes a `:::{dropdown}` worked solution.
- [ ] Prose passes the short-sentence, active-voice, no-filler check.
- [ ] Notebook executes end-to-end with zero warnings.

"""Publication-ready textbook schematics, stereograms, and plots for pyms.

All helpers follow a single colorblind-safe palette so readers recognize
each physical concept by color throughout the entire book:

- Deep navy  (#1B365D): exact theory / analytical reference
- Crimson    (#C0392B): experiment / numerical benchmark
- Teal       (#0E7C7B): single scattering (n = 1)
- Amber      (#D97706): multiple scattering (n >= 2)
- Plum       (#7C3AED): relativistic / GPU backend
- Slate      (#475569): annotations, axes, guides
- Gold       (#EAB308): focal highlight / emitter atom
- Soft BG    (#F8FAFC): subtle card and legend background
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from scipy.optimize import brentq

PALETTE: dict[str, str] = {
    "navy": "#1B365D",     # exact / analytical theory
    "crimson": "#C0392B",  # experiment / numerical
    "teal": "#0E7C7B",     # single scattering
    "amber": "#D97706",    # multiple scattering
    "plum": "#7C3AED",     # relativistic / GPU
    "slate": "#475569",    # annotations / guides
    "gold": "#EAB308",     # highlight / emitter atom
    "soft_bg": "#F8FAFC",  # soft background
}

# Semantic aliases pointing to the exact same canonical hex colors.
SEMANTIC_COLORS: dict[str, str] = {
    "exact": PALETTE["navy"],
    "theory": PALETTE["navy"],
    "experiment": PALETTE["crimson"],
    "numerical": PALETTE["crimson"],
    "single": PALETTE["teal"],
    "multiple": PALETTE["amber"],
    "relativistic": PALETTE["plum"],
    "gpu": PALETTE["plum"],
    "annotation": PALETTE["slate"],
    "highlight": PALETTE["gold"],
    "soft_bg": PALETTE["soft_bg"],
}

COLOR_CYCLE: list[str] = [
    PALETTE["navy"],
    PALETTE["crimson"],
    PALETTE["teal"],
    PALETTE["amber"],
    PALETTE["plum"],
    PALETTE["slate"],
]

LINE_STYLES: list[str] = ["-", "--", "-.", ":", (0, (5, 1.5, 1, 1.5)), (0, (3, 1.5))]

# Colorblind-friendly colors for common elements in 3D cluster views.
ELEMENT_COLORS: dict[str, str] = {
    "H": "#E2E8F0",
    "C": "#334155",
    "N": "#2563EB",
    "O": "#DC2626",
    "Al": "#64748B",
    "S": "#EAB308",
    "Ni": "#0E7C7B",
    "Cu": "#D97706",
    "Mo": "#7C3AED",
    "Ag": "#94A3B8",
    "Sn": "#475569",
    "Sb": "#9333EA",
    "W": "#1B365D",
    "Au": "#F59E0B",
}

__all__ = [
    "COLOR_CYCLE",
    "ELEMENT_COLORS",
    "LINE_STYLES",
    "PALETTE",
    "SEMANTIC_COLORS",
    "apply_book_style",
    "draw_phase_shift_schematic",
    "draw_photoemission_schematic",
    "draw_refraction_schematic",
    "draw_scattering_orders_schematic",
    "plot_cluster_3d",
    "plot_comparison_panel",
    "plot_stereogram",
]


def apply_book_style(font_size: float = 10.5, dpi: int = 140) -> None:
    """Apply the unified textbook matplotlib style across all figures."""
    mpl.rcParams.update(
        {
            # Figure and export
            "figure.dpi": dpi,
            "figure.facecolor": "white",
            "figure.titlesize": font_size + 2.5,
            "figure.titleweight": "bold",
            "savefig.dpi": max(dpi, 180),
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            # Typography
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
            "font.size": font_size,
            "mathtext.fontset": "stix",
            "text.color": "#1E293B",
            # Axes and spines
            "axes.facecolor": "white",
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": font_size + 1.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": PALETTE["navy"],
            "axes.titlepad": 8.0,
            "axes.labelsize": font_size,
            "axes.labelcolor": PALETTE["navy"],
            "axes.labelpad": 6.0,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=COLOR_CYCLE),
            # Grid
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.color": "#CBD5E1",
            "grid.alpha": 0.45,
            # Ticks
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "xtick.labelsize": font_size - 1.0,
            "ytick.labelsize": font_size - 1.0,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            # Lines
            "lines.linewidth": 2.0,
            "lines.markersize": 5.5,
            # Legend
            "legend.frameon": True,
            "legend.facecolor": PALETTE["soft_bg"],
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.95,
            "legend.fontsize": font_size - 1.0,
            "legend.borderpad": 0.5,
            "legend.handlelength": 2.2,
        }
    )


def _setup_schematic_axes(ax: Axes | None, figsize: tuple[float, float], xlim: tuple[float, float], ylim: tuple[float, float]) -> Axes:
    """Create or format a clean, borderless schematic canvas."""
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor(PALETTE["soft_bg"])
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def _draw_wavy_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    amplitude: float = 0.14,
    wavelengths: float = 5.0,
    color: str = PALETTE["plum"],
    lw: float = 2.2,
) -> None:
    """Draw a sinusoidal photon arrow from start to end."""
    p0 = np.asarray(start, dtype=float)
    p1 = np.asarray(end, dtype=float)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length == 0.0:
        return
    u = vec / length
    n = np.array([-u[1], u[0]])
    # Keep tail straight near the arrowhead.
    wave_frac = 0.86
    t = np.linspace(0.0, wave_frac, 300)
    envelope = np.sin(np.pi * t / wave_frac) ** 0.15
    pts = p0[None, :] + (t[:, None] * length) * u[None, :] + (amplitude * envelope * np.sin(2 * np.pi * wavelengths * t / wave_frac))[:, None] * n[None, :]
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=5)
    head_start = p0 + wave_frac * vec
    ax.annotate(
        "",
        xy=p1,
        xytext=head_start,
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "mutation_scale": 15},
        zorder=6,
    )


def _draw_atom(
    ax: Axes,
    xy: tuple[float, float],
    radius: float,
    facecolor: str,
    edgecolor: str,
    label: str = "",
    text_color: str = "white",
    fontsize: float = 10.5,
    glow: bool = False,
    zorder: int = 8,
) -> None:
    """Draw a stylized atom marker with optional emitter halo."""
    if glow:
        halo = Circle(xy, radius * 1.48, facecolor=facecolor, edgecolor="none", alpha=0.25, zorder=zorder - 2)
        ax.add_patch(halo)
    circ = Circle(xy, radius, facecolor=facecolor, edgecolor=edgecolor, lw=2.0, zorder=zorder)
    ax.add_patch(circ)
    if label:
        ax.text(
            xy[0],
            xy[1],
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=text_color,
            zorder=zorder + 1,
        )


def draw_photoemission_schematic(
    ax: Axes | None = None,
    *,
    theta_deg: float = 38.0,
    show_title: bool = True,
) -> Axes:
    """Draw a labeled textbook diagram of core-level photoelectron diffraction.

    Shows an incoming photon ejecting a spherical photoelectron wave from an
    emitter atom, scattering off a neighboring atom, and interfering with the
    direct wave at a detector at polar angle ``theta_deg``.
    """
    ax = _setup_schematic_axes(ax, figsize=(8.2, 5.2), xlim=(-0.4, 9.8), ylim=(-0.6, 6.2))

    # Crystal surface slab shading
    slab = Rectangle((-0.2, -0.4), 9.8, 1.9, facecolor="#E2E8F0", edgecolor="none", alpha=0.75, zorder=0)
    ax.add_patch(slab)
    ax.plot([-0.2, 9.6], [1.5, 1.5], color=PALETTE["slate"], lw=1.4, linestyle="-", alpha=0.7, zorder=1)
    ax.text(0.1, 1.66, "Surface plane", fontsize=8.5, color=PALETTE["slate"], style="italic")

    # Background lattice atoms for context
    for bx in (0.7, 6.9, 8.6):
        _draw_atom(ax, (bx, 0.72), 0.28, "#CBD5E1", "#94A3B8", zorder=2)

    emitter = np.array([2.5, 0.95])
    scatterer = np.array([5.1, 2.05])
    theta = np.deg2rad(theta_deg)
    khat = np.array([np.sin(theta), np.cos(theta)])

    # Surface normal through emitter
    ax.plot([emitter[0], emitter[0]], [0.95, 5.2], color=PALETTE["slate"], lw=1.2, ls="--", zorder=2)
    ax.text(emitter[0] - 0.14, 5.05, r"$\hat{z}$ (normal)", ha="right", va="center", fontsize=9.5, color=PALETTE["slate"])

    # Polar angle arc theta
    arc_r = 1.65
    theta_arc = Arc(
        emitter,
        2 * arc_r,
        2 * arc_r,
        angle=0.0,
        theta1=90.0 - theta_deg,
        theta2=90.0,
        color=PALETTE["navy"],
        lw=1.8,
        zorder=4,
    )
    ax.add_patch(theta_arc)
    mid_ang = np.deg2rad(90.0 - theta_deg / 2.0)
    ax.text(
        emitter[0] + (arc_r + 0.30) * np.cos(mid_ang),
        emitter[1] + (arc_r + 0.30) * np.sin(mid_ang),
        r"$\theta$",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["navy"],
        ha="center",
        va="center",
    )

    # Incoming X-ray photon
    _draw_wavy_arrow(ax, (0.10, 4.35), (2.10, 1.38), amplitude=0.13, wavelengths=5.0, color=PALETTE["plum"], lw=2.2)
    ax.text(0.72, 3.65, r"Photon $h\nu$", color=PALETTE["plum"], fontsize=10.5, fontweight="bold", rotation=-56, ha="center")

    # Outgoing spherical wavefronts from emitter (teal dashed arcs)
    for r_wave in (0.95, 1.65, 2.35):
        wave_arc = Arc(emitter, 2 * r_wave, 2 * r_wave, angle=0.0, theta1=-8.0, theta2=112.0, color=PALETTE["teal"], lw=1.2, ls=(0, (4, 3)), alpha=0.65, zorder=2)
        ax.add_patch(wave_arc)
    ax.text(
        1.78,
        2.12,
        "Outgoing\nspherical wave",
        fontsize=8.0,
        color=PALETTE["teal"],
        ha="right",
        va="center",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": PALETTE["soft_bg"], "edgecolor": "none", "alpha": 0.85},
        zorder=7,
    )

    # Scattered spherical wavefronts from scatterer (amber dashed arcs)
    for r_wave in (0.72, 1.32, 1.92):
        s_arc = Arc(scatterer, 2 * r_wave, 2 * r_wave, angle=0.0, theta1=10.0, theta2=115.0, color=PALETTE["amber"], lw=1.2, ls=(0, (3, 2.5)), alpha=0.72, zorder=2)
        ax.add_patch(s_arc)

    # Direct wave arrow to detector
    direct_end = emitter + 4.95 * khat
    ax.annotate(
        "",
        xy=direct_end,
        xytext=emitter + 0.44 * khat,
        arrowprops={"arrowstyle": "-|>", "color": PALETTE["navy"], "lw": 2.4, "mutation_scale": 15},
        zorder=6,
    )
    mid_direct = emitter + 3.15 * khat
    ax.text(mid_direct[0] - 0.58, mid_direct[1] + 0.28, r"Direct wave $\psi_0$", color=PALETTE["navy"], fontsize=9.8, fontweight="bold", ha="right")

    # Emitter -> scatterer bond / incident wave ray
    r_vec = scatterer - emitter
    r_hat = r_vec / np.linalg.norm(r_vec)
    ax.annotate(
        "",
        xy=scatterer - 0.39 * r_hat,
        xytext=emitter + 0.43 * r_hat,
        arrowprops={"arrowstyle": "-|>", "color": PALETTE["teal"], "lw": 2.0, "mutation_scale": 13},
        zorder=6,
    )
    mid_r = 0.5 * (emitter + scatterer)
    ax.text(mid_r[0] + 0.12, mid_r[1] - 0.46, r"Distance $R$", color=PALETTE["teal"], fontsize=9.0, fontweight="bold", ha="center")

    # Scattered wave arrow parallel to k_hat
    scat_end = scatterer + 3.35 * khat
    ax.annotate(
        "",
        xy=scat_end,
        xytext=scatterer + 0.40 * khat,
        arrowprops={"arrowstyle": "-|>", "color": PALETTE["amber"], "lw": 2.4, "mutation_scale": 15},
        zorder=6,
    )
    mid_scat = scatterer + 2.05 * khat
    ax.text(mid_scat[0] + 0.22, mid_scat[1] - 0.12, r"Scattered wave $\psi_s$", color=PALETTE["amber"], fontsize=9.8, fontweight="bold", ha="left")

    # Equal-phase projection line showing path-length difference
    proj_len = float(np.dot(scatterer - emitter, khat))
    proj_pt = emitter + proj_len * khat
    ax.plot([scatterer[0], proj_pt[0]], [scatterer[1], proj_pt[1]], color=PALETTE["slate"], lw=1.3, ls=":", zorder=4)
    ax.annotate(
        r"$\Delta = R(1 - \cos\alpha)$",
        xy=(0.5 * (scatterer[0] + proj_pt[0]), 0.5 * (scatterer[1] + proj_pt[1])),
        xytext=(5.15, 4.18),
        fontsize=8.3,
        color=PALETTE["slate"],
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
        zorder=10,
    )

    # Atoms drawn on top
    _draw_atom(ax, tuple(emitter), 0.40, PALETTE["gold"], PALETTE["navy"], label="E", text_color=PALETTE["navy"], fontsize=11.5, glow=True)
    ax.text(emitter[0], emitter[1] - 0.72, "Core emitter", fontsize=9.0, fontweight="bold", color=PALETTE["navy"], ha="center")
    _draw_atom(ax, tuple(scatterer), 0.36, PALETTE["crimson"], PALETTE["navy"], label="S", text_color="white", fontsize=11.0)
    ax.text(scatterer[0] + 0.56, scatterer[1] - 0.12, "Neighbor\nscatterer", fontsize=8.8, fontweight="bold", color=PALETTE["crimson"], ha="left", va="center")

    # Detector box positioned to collect both parallel rays
    det_center = 0.5 * (direct_end + scat_end) + 0.55 * khat
    det_box = FancyBboxPatch(
        (det_center[0] - 1.05, det_center[1] - 0.42),
        2.10,
        0.84,
        boxstyle="round,pad=0.08,rounding_size=0.14",
        facecolor=PALETTE["navy"],
        edgecolor=PALETTE["gold"],
        lw=1.8,
        zorder=9,
    )
    ax.add_patch(det_box)
    ax.text(
        det_center[0],
        det_center[1],
        "Detector\n" + r"$I(\theta) \propto |\psi_0 + \psi_s|^2$",
        ha="center",
        va="center",
        color="white",
        fontsize=8.6,
        fontweight="bold",
        zorder=10,
    )

    if show_title:
        ax.set_title("Photoelectron Diffraction: Direct + Scattered Wave Interference", pad=10)
    return ax


def _matched_well_wave(r: np.ndarray, k: float, r_mt: float, delta_rad: float) -> tuple[np.ndarray, float]:
    """Build a C1-smooth s-wave radial function matching sin(k*r + delta) for r >= r_mt."""
    rhs = np.tan(k * r_mt + delta_rad) / k

    # Find the smallest k_in > k such that tan(k_in * r_mt) / k_in == rhs
    # (attractive potential well pulls the wave inward, so k_in > k).
    k_in = k * 1.35
    eps = 1e-4
    # Search across pole-free intervals of tan(x*r_mt).
    period = np.pi / r_mt
    n_start = int(np.floor((k * r_mt) / np.pi + 0.5))
    found = False
    for n in range(max(0, n_start), n_start + 6):
        lo = max(k + 0.05, (n - 0.5) * period + eps)
        hi = (n + 0.5) * period - eps
        if lo >= hi:
            continue
        f = lambda x: np.tan(x * r_mt) / x - rhs
        flo, fhi = f(lo), f(hi)
        if np.isfinite(flo) and np.isfinite(fhi) and flo * fhi < 0:
            k_in = float(brentq(f, lo, hi))
            found = True
            break

    u = np.empty_like(r)
    inside = r < r_mt
    if found:
        amp = np.sin(k * r_mt + delta_rad) / np.sin(k_in * r_mt)
        u[inside] = amp * np.sin(k_in * r[inside])
    else:
        # Smooth phase ramp fallback for extreme arbitrary parameters.
        u[inside] = np.sin(k * r[inside] + delta_rad * (r[inside] / r_mt) ** 2)
    u[~inside] = np.sin(k * r[~inside] + delta_rad)
    return u, k_in


def draw_phase_shift_schematic(
    ax: Axes | None = None,
    *,
    k: float = 2.0,
    r_mt: float = 2.0,
    delta_rad: float = 0.85,
    l: int = 0,
    show_title: bool = True,
) -> Axes:
    """Compare a free wave sin(kr) and an attractive-potential wave sin(kr + delta).

    Illustrates how an attractive potential inside the muffin-tin radius
    ``r_mt`` increases the local kinetic energy, pulls the wave inward, and
    leaves a positive phase shift ``delta_l > 0`` outside ``r_mt``.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8.0, 4.4))

    r_max = r_mt + 2.6 * np.pi / k
    r = np.linspace(0.0, r_max, 900)
    u_free = np.sin(k * r)
    u_att, _ = _matched_well_wave(r, k, r_mt, delta_rad)

    # Shade the muffin-tin interior region
    ax.axvspan(0.0, r_mt, color=PALETTE["teal"], alpha=0.10, zorder=0, label=r"Attractive potential ($r < R_{\mathrm{MT}}$)")
    ax.axvline(r_mt, color=PALETTE["navy"], lw=1.7, ls=":", zorder=2)
    ax.axhline(0.0, color=PALETTE["slate"], lw=0.8, alpha=0.5, zorder=1)

    ax.plot(r, u_free, color=PALETTE["slate"], lw=2.0, ls="--", label=r"Free wave: $\sin(kr)$", zorder=3)
    ax.plot(
        r,
        u_att,
        color=PALETTE["crimson"],
        lw=2.5,
        label=rf"Pulled-in wave: $\sin(kr + \delta_{l})$, $\delta_{l} = +{delta_rad:.2f}$ rad",
        zorder=4,
    )

    # Highlight a shifted zero crossing outside R_MT
    n_node = int(np.ceil((k * r_mt + delta_rad) / np.pi))
    r_node_att = (n_node * np.pi - delta_rad) / k
    r_node_free = (n_node * np.pi) / k
    if r_node_att < r_mt:
        n_node += 1
        r_node_att = (n_node * np.pi - delta_rad) / k
        r_node_free = (n_node * np.pi) / k

    if r_node_free <= r_max - 0.15:
        ax.scatter([r_node_att, r_node_free], [0.0, 0.0], s=48, zorder=6, color=[PALETTE["crimson"], PALETTE["slate"]], edgecolor="white", lw=1.0)
        y_arr = -0.58
        ax.annotate(
            "",
            xy=(r_node_att, y_arr),
            xytext=(r_node_free, y_arr),
            arrowprops={"arrowstyle": "<->", "color": PALETTE["amber"], "lw": 2.2, "mutation_scale": 13},
            zorder=6,
        )
        ax.plot([r_node_att, r_node_att], [0.0, y_arr - 0.08], color=PALETTE["crimson"], lw=0.9, ls=":")
        ax.plot([r_node_free, r_node_free], [0.0, y_arr - 0.08], color=PALETTE["slate"], lw=0.9, ls=":")
        ax.text(
            0.5 * (r_node_att + r_node_free),
            y_arr - 0.16,
            rf"$\Delta r = \delta_{l}/k$" + "\n(pulled inward)",
            ha="center",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["amber"],
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": PALETTE["amber"], "alpha": 0.96},
            zorder=7,
        )

    # Boundary annotation
    ax.text(
        r_mt + 0.08,
        -1.26,
        r"$R_{\mathrm{MT}}$ (muffin-tin boundary)",
        fontsize=9.0,
        color=PALETTE["navy"],
        fontweight="bold",
        va="bottom",
        ha="left",
    )

    ax.set_xlim(0.0, r_max)
    ax.set_ylim(-1.42, 1.48)
    ax.set_xlabel(r"Radial distance $r$ (bohr)")
    ax.set_ylabel(r"Reduced radial wave $u_\ell(r)$")
    ax.legend(loc="upper right", frameon=True, facecolor=PALETTE["soft_bg"], edgecolor="#CBD5E1")
    if show_title:
        ax.set_title(rf"Physical Meaning of the Scattering Phase Shift ($\delta_{l} > 0$)")
    return ax


def draw_scattering_orders_schematic(
    ax: Axes | None = None,
    *,
    show_title: bool = True,
) -> Axes:
    """Draw a three-panel diagram comparing scattering orders n = 0, 1, and 2.

    Highlights direct emission (n = 0), single scattering (n = 1), and double
    scattering along a forward-focusing atomic chain (n = 2).
    """
    ax = _setup_schematic_axes(ax, figsize=(10.2, 4.1), xlim=(-0.2, 12.2), ylim=(-0.85, 3.65))
    ax.set_facecolor("white")

    panels = [
        {
            "x0": 0.0,
            "color": PALETTE["navy"],
            "header": r"$n = 0$ : Direct Wave",
            "formula": r"$\psi_0$",
            "caption": "Atomic background\n(no neighbor deflection)",
            "atoms": [(0.95, 0.95, PALETTE["gold"], PALETTE["navy"], "E", PALETTE["navy"])],
            "arrows": [((0.95, 0.95), (2.95, 2.35), PALETTE["navy"])],
            "detector": (3.12, 2.48),
        },
        {
            "x0": 4.15,
            "color": PALETTE["teal"],
            "header": r"$n = 1$ : Single Scattering",
            "formula": r"$\psi_1 = G\,t_1\,\psi_0$",
            "caption": "Two-path interference\n(first diffraction fringes)",
            "atoms": [
                (0.75, 0.95, PALETTE["gold"], PALETTE["navy"], "E", PALETTE["navy"]),
                (2.15, 1.35, PALETTE["teal"], PALETTE["navy"], r"$S_1$", "white"),
            ],
            "arrows": [
                ((0.75, 0.95), (2.15, 1.35), PALETTE["teal"]),
                ((2.15, 1.35), (2.95, 2.35), PALETTE["teal"]),
            ],
            "detector": (3.12, 2.48),
        },
        {
            "x0": 8.30,
            "color": PALETTE["amber"],
            "header": r"$n = 2$ : Double Scattering",
            "formula": r"$\psi_2 = G\,t_2\,G\,t_1\,\psi_0$",
            "caption": "Forward-focusing chain\n(defocusing & strong peaks)",
            "atoms": [
                (0.60, 0.95, PALETTE["gold"], PALETTE["navy"], "E", PALETTE["navy"]),
                (1.42, 1.46, PALETTE["teal"], PALETTE["navy"], r"$S_1$", "white"),
                (2.22, 1.96, PALETTE["amber"], PALETTE["navy"], r"$S_2$", "white"),
            ],
            "arrows": [
                ((0.60, 0.95), (1.42, 1.46), PALETTE["amber"]),
                ((1.42, 1.46), (2.22, 1.96), PALETTE["amber"]),
                ((2.22, 1.96), (3.16, 2.52), PALETTE["amber"]),
            ],
            "detector": (3.16, 2.52),
        },
    ]

    card_w = 3.70
    card_h = 3.15
    for p in panels:
        x0 = p["x0"]
        card = FancyBboxPatch(
            (x0, 0.05),
            card_w,
            card_h,
            boxstyle="round,pad=0.04,rounding_size=0.16",
            facecolor=PALETTE["soft_bg"],
            edgecolor=p["color"],
            lw=2.0,
            zorder=1,
        )
        ax.add_patch(card)

        # Header band
        ax.text(
            x0 + card_w / 2.0,
            2.88,
            p["header"],
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=p["color"],
            zorder=3,
        )

        # Arrows between nodes (offset by atom radii for crispness)
        for start, end, col in p["arrows"]:
            s = np.array([x0 + start[0], start[1]])
            e = np.array([x0 + end[0], end[1]])
            d = e - s
            dist = float(np.linalg.norm(d))
            u = d / dist
            ax.annotate(
                "",
                xy=e - 0.27 * u,
                xytext=s + 0.28 * u,
                arrowprops={"arrowstyle": "-|>", "color": col, "lw": 2.3, "mutation_scale": 13},
                zorder=4,
            )

        # Atoms
        for ax_x, ax_y, fc, ec, lbl, tc in p["atoms"]:
            _draw_atom(ax, (x0 + ax_x, ax_y), 0.25, fc, ec, label=lbl, text_color=tc, fontsize=8.8, glow=(lbl == "E"), zorder=6)

        # Small detector diamond/badge
        dx, dy = x0 + p["detector"][0], p["detector"][1]
        det = Polygon([(dx - 0.16, dy), (dx, dy + 0.18), (dx + 0.16, dy), (dx, dy - 0.18)], closed=True, facecolor=PALETTE["navy"], edgecolor=PALETTE["gold"], lw=1.2, zorder=7)
        ax.add_patch(det)
        ax.text(dx - 0.02, dy - 0.31, "det.", fontsize=7.6, color=PALETTE["slate"], ha="center", va="top")

        # Formula and caption
        ax.text(x0 + card_w / 2.0, 0.60, p["formula"], ha="center", va="center", fontsize=10.0, color=p["color"], fontweight="bold")
        ax.text(x0 + card_w / 2.0, 0.27, p["caption"], ha="center", va="center", fontsize=7.8, color=PALETTE["slate"])

    # Bottom Neumann series summary bar
    bar = FancyBboxPatch(
        (0.0, -0.72),
        12.0,
        0.52,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="#EFF6FF",
        edgecolor=PALETTE["navy"],
        lw=1.3,
        zorder=1,
    )
    ax.add_patch(bar)
    ax.text(
        6.0,
        -0.46,
        r"Full multiple scattering (Neumann series):   $\psi = \psi_0 + \psi_1 + \psi_2 + \cdots = (I - T G)^{-1} E_{\mathrm{emit}}$",
        ha="center",
        va="center",
        fontsize=10.2,
        color=PALETTE["navy"],
        fontweight="bold",
    )

    if show_title:
        ax.set_title("Multiple-Scattering Expansion: From Direct Wave to Forward-Focusing Chains", pad=10)
    return ax


def draw_refraction_schematic(
    ax: Axes | None = None,
    *,
    theta_ext_deg: float = 55.0,
    energy_ev: float = 100.0,
    v0_ev: float = 14.0,
    show_title: bool = True,
) -> Axes:
    """Draw Snell's law refraction across the surface inner-potential step V_0.

    Uses ``sqrt(E) sin(theta) = sqrt(E + V_0) sin(theta')`` with ``V_0 > 0``
    for an attractive crystal inner potential so ``theta' < theta``.
    """
    if energy_ev <= 0.0:
        raise ValueError(f"energy_ev must be positive, got {energy_ev}.")
    if energy_ev + v0_ev <= 0.0:
        raise ValueError(f"Internal energy (energy_ev + v0_ev) must be positive, got {energy_ev + v0_ev}.")

    theta_ext = np.deg2rad(theta_ext_deg)
    sin_int = np.clip(np.sqrt(energy_ev / (energy_ev + v0_ev)) * np.sin(theta_ext), -1.0, 1.0)
    theta_int = float(np.arcsin(sin_int))
    theta_int_deg = float(np.rad2deg(theta_int))

    ax = _setup_schematic_axes(ax, figsize=(8.2, 5.0), xlim=(-3.2, 6.2), ylim=(-2.9, 3.1))

    # Vacuum (top) and crystal (bottom) regions
    ax.add_patch(Rectangle((-3.2, 0.0), 9.4, 3.1, facecolor="#F8FAFC", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((-3.2, -2.9), 9.4, 2.9, facecolor="#DBEAFE", edgecolor="none", alpha=0.55, zorder=0))

    # Subtle periodic crystal lattice dots (skip bottom-left text label area)
    for row_y in (-0.75, -1.55, -2.35):
        for col_x in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5):
            if row_y <= -2.2 and col_x <= -0.4:
                continue
            ax.scatter([col_x], [row_y], s=42, color="#93C5FD", edgecolor="#60A5FA", lw=0.7, alpha=0.65, zorder=1)

    # Surface interface line and normal
    ax.plot([-3.2, 6.2], [0.0, 0.0], color=PALETTE["navy"], lw=2.3, zorder=3)
    ax.plot([0.0, 0.0], [-2.55, 2.65], color=PALETTE["slate"], lw=1.3, ls="--", zorder=2)
    ax.text(-0.14, 2.50, r"Normal $\hat{z}$", ha="right", va="center", fontsize=9.2, color=PALETTE["slate"])

    # Internal ray approaching origin from below-left
    r_len = 2.65
    p_start = np.array([-r_len * np.sin(theta_int), -r_len * np.cos(theta_int)])
    ax.annotate(
        "",
        xy=(0.0, 0.0),
        xytext=tuple(p_start),
        arrowprops={"arrowstyle": "-|>", "color": PALETTE["teal"], "lw": 2.6, "mutation_scale": 15},
        zorder=5,
    )

    # Faint unrefracted continuation (shows bending away from normal)
    p_straight = np.array([2.25 * np.sin(theta_int), 2.25 * np.cos(theta_int)])
    ax.plot([0.0, p_straight[0]], [0.0, p_straight[1]], color=PALETTE["slate"], lw=1.2, ls=":", alpha=0.75, zorder=3)

    # External refracted ray leaving origin to upper-right
    p_end = np.array([2.75 * np.sin(theta_ext), 2.75 * np.cos(theta_ext)])
    ax.annotate(
        "",
        xy=tuple(p_end),
        xytext=(0.0, 0.0),
        arrowprops={"arrowstyle": "-|>", "color": PALETTE["crimson"], "lw": 2.6, "mutation_scale": 15},
        zorder=5,
    )

    # Angle arcs for theta' (internal) and theta (external)
    arc_r_int = 1.25
    ax.add_patch(Arc((0.0, 0.0), 2 * arc_r_int, 2 * arc_r_int, theta1=270.0 - theta_int_deg, theta2=270.0, color=PALETTE["teal"], lw=2.0, zorder=4))
    mid_int = np.deg2rad(270.0 - theta_int_deg / 2.0)
    ax.text(
        (arc_r_int + 0.34) * np.cos(mid_int) - 0.10,
        (arc_r_int + 0.34) * np.sin(mid_int) - 0.32,
        rf"$\theta' = {theta_int_deg:.1f}^\circ$",
        color=PALETTE["teal"],
        fontsize=9.6,
        fontweight="bold",
        ha="right",
        va="center",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#EBF4FF", "edgecolor": "none", "alpha": 0.90},
        zorder=5,
    )

    arc_r_ext = 1.15
    ax.add_patch(Arc((0.0, 0.0), 2 * arc_r_ext, 2 * arc_r_ext, theta1=90.0 - theta_ext_deg, theta2=90.0, color=PALETTE["crimson"], lw=2.0, zorder=4))
    mid_ext = np.deg2rad(90.0 - theta_ext_deg / 2.0)
    ax.text(
        (arc_r_ext + 0.34) * np.cos(mid_ext),
        (arc_r_ext + 0.34) * np.sin(mid_ext),
        rf"$\theta = {theta_ext_deg:.1f}^\circ$",
        color=PALETTE["crimson"],
        fontsize=9.6,
        fontweight="bold",
        ha="left",
        va="center",
    )

    # Region labels
    ax.text(-2.95, 2.35, "Vacuum\n" + rf"$V = 0,\ \ E = {energy_ev:.0f}\ \mathrm{{eV}}$", fontsize=9.8, fontweight="bold", color=PALETTE["crimson"], va="top", ha="left")
    ax.text(-2.95, -2.55, "Crystal solid\n" + rf"$V = -V_0 = -{v0_ev:.0f}\ \mathrm{{eV}},\ \ E' = {energy_ev + v0_ev:.0f}\ \mathrm{{eV}}$", fontsize=9.4, fontweight="bold", color=PALETTE["teal"], va="bottom", ha="left")

    # Right-side potential step diagram inset
    step_x = [3.65, 4.70, 4.70, 5.85]
    step_y = [1.55, 1.55, 0.45, 0.45]
    ax.plot(step_x, step_y, color=PALETTE["navy"], lw=2.2, zorder=4)
    ax.annotate("", xy=(5.28, 1.55), xytext=(5.28, 0.45), arrowprops={"arrowstyle": "<->", "color": PALETTE["amber"], "lw": 1.8})
    ax.text(5.40, 1.00, r"$V_0$", color=PALETTE["amber"], fontsize=10.5, fontweight="bold", va="center")
    ax.text(4.15, 1.72, "Vacuum", fontsize=8.0, color=PALETTE["slate"], ha="center")
    ax.text(5.28, 0.25, "Solid", fontsize=8.0, color=PALETTE["slate"], ha="center")
    ax.text(
        4.75,
        -1.15,
        "Snell's Law\n" + r"$\sqrt{E}\,\sin\theta = \sqrt{E+V_0}\,\sin\theta'$",
        ha="center",
        va="center",
        fontsize=9.2,
        color=PALETTE["navy"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": PALETTE["navy"], "lw": 1.3},
        zorder=6,
    )

    if show_title:
        ax.set_title(r"Inner-Potential Refraction at the Surface Step ($V_0$)", pad=10)
    return ax


def plot_stereogram(
    ax: Axes | None,
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    intensity: np.ndarray,
    title: str = "",
    cmap: str = "inferno",
    cbar_label: str = "Intensity (a.u.)",
    vmin: float | None = None,
    vmax: float | None = None,
    show_rings: bool = True,
    colorbar: bool = True,
) -> tuple[Any, Colorbar | None]:
    """Plot a 2D photoelectron diffraction pattern as a polar stereogram.

    Accepts either 1D coordinate vectors (``theta_deg``, ``phi_deg``) with
    2D ``intensity`` of shape ``(n_theta, n_phi)`` (or transposed), or three
    matching 2D meshgrids. Closes the azimuthal seam at 360 degrees for
    smooth ``gouraud`` shading.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.8, 5.2), subplot_kw={"projection": "polar"})
    elif ax.name != "polar":
        raise ValueError(f"plot_stereogram requires a polar Axes (projection='polar'), got {ax.name!r}.")

    th = np.asarray(theta_deg, dtype=float)
    ph = np.asarray(phi_deg, dtype=float)
    data = np.asarray(intensity, dtype=float)

    if data.ndim != 2:
        raise ValueError(f"intensity must be a 2D array, got shape {data.shape}.")

    if th.ndim == 1 and ph.ndim == 1:
        if data.shape == (th.size, ph.size):
            pass
        elif data.shape == (ph.size, th.size):
            data = data.T
        else:
            raise ValueError(
                f"intensity shape {data.shape} does not match (len(theta), len(phi)) = ({th.size}, {ph.size})."
            )
        # Close azimuthal seam if phi does not already cover 360 degrees.
        ph_mod = np.mod(ph, 360.0)
        order = np.argsort(ph_mod)
        ph_sorted = ph[order]
        data_sorted = data[:, order]
        span = float(ph_sorted[-1] - ph_sorted[0])
        if 0.0 < span < 359.5:
            ph_sorted = np.concatenate([ph_sorted, [ph_sorted[0] + 360.0]])
            data_sorted = np.concatenate([data_sorted, data_sorted[:, :1]], axis=1)
        phi_grid, theta_grid = np.meshgrid(np.deg2rad(ph_sorted), th)
        z_plot = data_sorted
    elif th.ndim == 2 and ph.ndim == 2:
        if not (th.shape == ph.shape == data.shape):
            raise ValueError(
                f"2D grids must share the same shape; got theta={th.shape}, phi={ph.shape}, intensity={data.shape}."
            )
        phi_grid = np.deg2rad(ph)
        theta_grid = th
        z_plot = data
    else:
        raise ValueError("theta_deg and phi_deg must both be 1D vectors or both be 2D meshgrids.")

    mesh = ax.pcolormesh(phi_grid, theta_grid, z_plot, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)

    theta_max = float(np.nanmax(theta_grid))
    r_lim = 90.0 if theta_max >= 65.0 else max(30.0, float(np.ceil(theta_max / 10.0) * 10.0))
    ax.set_ylim(0.0, r_lim)

    if show_rings:
        ring_vals = [r for r in (30.0, 60.0, 90.0) if r <= r_lim + 1e-6]
        if not ring_vals:
            ring_vals = [r_lim]
        ax.set_axisbelow(False)
        ax.set_yticks(ring_vals)
        ax.set_yticklabels([f"{int(round(r))}°" for r in ring_vals], color="white", fontsize=8.5, fontweight="bold")
        for lbl in ax.get_yticklabels():
            lbl.set_path_effects([pe.withStroke(linewidth=2.2, foreground="#0F172A")])
        # Place radial labels between 45 deg and 90 deg azimuth ticks to avoid collision.
        ax.set_rlabel_position(67.5)
        ax.grid(True, color="white", alpha=0.45, linestyle="--", linewidth=0.8)
    else:
        ax.set_yticks([])
        ax.grid(False)

    ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(["0°", "45°", "90°", "135°", "180°", "225°", "270°", "315°"], fontsize=8.5, color=PALETTE["slate"])
    ax.spines["polar"].set_color(PALETTE["navy"])
    ax.spines["polar"].set_linewidth(1.1)

    if title:
        ax.set_title(title, pad=14, color=PALETTE["navy"], fontweight="bold")

    cbar: Colorbar | None = None
    if colorbar:
        cbar = ax.figure.colorbar(mesh, ax=ax, pad=0.10, fraction=0.046, shrink=0.88)
        cbar.set_label(cbar_label, color=PALETTE["navy"], fontsize=9.5)
        cbar.ax.tick_params(colors=PALETTE["slate"], labelsize=8.5)
        cbar.outline.set_edgecolor("#CBD5E1")

    return mesh, cbar


def plot_cluster_3d(
    ax: Axes | None,
    positions_ang: np.ndarray,
    species: Sequence[str] | None = None,
    emitter_idx: int = 0,
    title: str = "",
    bond_cutoff_ang: float | None = None,
    show_labels: bool = False,
    elevate: float = 22.0,
    azimuth: float = -55.0,
) -> Axes:
    """Plot a colorful 3D atomic cluster with bond lines and highlighted emitter.

    Parameters
    ----------
    ax:
        A 3D Matplotlib axes (``projection="3d"``) or ``None`` to create one.
    positions_ang:
        Atomic coordinates of shape ``(N, 3)`` in Ångström.
    species:
        Optional sequence of ``N`` element symbols used for color grouping.
    emitter_idx:
        Index of the photoemitting atom highlighted in gold with a navy border.
    title:
        Optional plot title.
    bond_cutoff_ang:
        Optional maximum bond distance in Ångström. Defaults to ``1.22`` times
        the minimum interatomic spacing when ``N >= 2``.
    """
    pos = np.asarray(positions_ang, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] == 0:
        raise ValueError(f"positions_ang must have shape (N, 3) with N >= 1, got {pos.shape}.")
    n_atoms = pos.shape[0]
    if not (0 <= emitter_idx < n_atoms):
        raise ValueError(f"emitter_idx={emitter_idx} is out of range for cluster of {n_atoms} atoms.")

    if species is None:
        spec_list = ["Scatterer"] * n_atoms
    else:
        spec_list = list(species)
        if len(spec_list) != n_atoms:
            raise ValueError(f"species length ({len(spec_list)}) must match number of atoms ({n_atoms}).")

    if ax is None:
        _, ax = plt.subplots(figsize=(6.2, 5.4), subplot_kw={"projection": "3d"})
    elif ax.name != "3d":
        raise ValueError(f"plot_cluster_3d requires a 3D Axes (projection='3d'), got {ax.name!r}.")

    # Bond lines
    if n_atoms >= 2:
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        if bond_cutoff_ang is None:
            triu = dist[np.triu_indices(n_atoms, k=1)]
            positive = triu[triu > 1e-6]
            bond_cutoff_ang = float(1.22 * np.min(positive)) if positive.size else 0.0
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                if 1e-6 < dist[i, j] <= bond_cutoff_ang:
                    ax.plot(
                        [pos[i, 0], pos[j, 0]],
                        [pos[i, 1], pos[j, 1]],
                        [pos[i, 2], pos[j, 2]],
                        color=PALETTE["slate"],
                        alpha=0.45,
                        lw=1.35,
                        zorder=1,
                    )

    # Scatter non-emitter atoms grouped by species for clean legend
    unique_species = list(dict.fromkeys(spec_list))
    fallback_idx = 0
    for sp in unique_species:
        idxs = [i for i in range(n_atoms) if i != emitter_idx and spec_list[i] == sp]
        if not idxs:
            continue
        if sp in ELEMENT_COLORS:
            color = ELEMENT_COLORS[sp]
        else:
            color = COLOR_CYCLE[fallback_idx % len(COLOR_CYCLE)]
            fallback_idx += 1
        ax.scatter(
            pos[idxs, 0],
            pos[idxs, 1],
            pos[idxs, 2],
            s=190,
            color=color,
            edgecolor=PALETTE["navy"],
            linewidth=0.9,
            alpha=0.95,
            depthshade=True,
            label=sp,
            zorder=3,
        )

    # Highlight emitter atom
    em_pos = pos[emitter_idx]
    ax.scatter(
        [em_pos[0]],
        [em_pos[1]],
        [em_pos[2]],
        s=320,
        color=PALETTE["gold"],
        edgecolor=PALETTE["navy"],
        linewidth=2.0,
        alpha=1.0,
        depthshade=False,
        label=f"Emitter ({spec_list[emitter_idx]})" if species is not None else "Emitter",
        zorder=5,
    )

    if show_labels:
        for i in range(n_atoms):
            ax.text(pos[i, 0], pos[i, 1], pos[i, 2], f" {i}", fontsize=7.5, color=PALETTE["navy"])

    # Equal aspect cubic bounding box centered on cluster
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    span = float(np.max(pos.max(axis=0) - pos.min(axis=0)))
    half = max(0.8, 0.58 * span)
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1.0, 1.0, 1.0))

    # Muted textbook 3D panes
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor(PALETTE["soft_bg"])
        axis.pane.set_edgecolor("#CBD5E1")
        axis._axinfo["grid"]["color"] = "#CBD5E1"
        axis._axinfo["grid"]["linestyle"] = "--"
        axis._axinfo["grid"]["linewidth"] = 0.6

    ax.set_xlabel("x (Å)", color=PALETTE["navy"], labelpad=6)
    ax.set_ylabel("y (Å)", color=PALETTE["navy"], labelpad=6)
    ax.set_zlabel("z (Å)", color=PALETTE["navy"], labelpad=6)
    ax.view_init(elev=elevate, azim=azimuth)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    if title:
        ax.set_title(title, pad=10, color=PALETTE["navy"], fontweight="bold")
    return ax


def plot_comparison_panel(
    x: np.ndarray,
    series_dict: Mapping[str, np.ndarray | Mapping[str, Any]],
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    residual_pair: tuple[str, str] | None = None,
    figsize: tuple[float, float] = (7.8, 5.2),
    residual_ylabel: str = "Residual",
) -> tuple[Figure, Axes | tuple[Axes, Axes]]:
    """Create a publication-style overlay plot with an optional difference panel.

    Parameters
    ----------
    x:
        1D horizontal coordinate array.
    series_dict:
        Mapping from legend label to either a 1D array of y-values or a dict
        with key ``"y"`` and optional matplotlib style overrides (``color``,
        ``ls``, ``lw``, ``marker``, ``alpha``).
    residual_pair:
        Optional tuple ``(label_a, label_b)`` present in ``series_dict`` to
        plot ``y_a - y_b`` in a compact lower difference panel.
    """
    if not series_dict:
        raise ValueError("series_dict must contain at least one series.")
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 1:
        raise ValueError(f"x must be 1D, got shape {x_arr.shape}.")

    parsed: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
    for idx, (label, spec) in enumerate(series_dict.items()):
        if isinstance(spec, Mapping):
            y_arr = np.asarray(spec["y"], dtype=float)
            style = {k: v for k, v in spec.items() if k != "y"}
        else:
            y_arr = np.asarray(spec, dtype=float)
            style = {}
        if y_arr.shape != x_arr.shape:
            raise ValueError(f"Series {label!r} has shape {y_arr.shape}, expected {x_arr.shape}.")
        style.setdefault("color", COLOR_CYCLE[idx % len(COLOR_CYCLE)])
        style.setdefault("ls", LINE_STYLES[idx % len(LINE_STYLES)])
        style.setdefault("lw", 2.1)
        parsed[label] = (y_arr, style)

    if residual_pair is not None:
        if len(residual_pair) != 2:
            raise ValueError("residual_pair must be a 2-tuple of series labels.")
        lbl_a, lbl_b = residual_pair
        if lbl_a not in parsed or lbl_b not in parsed:
            raise KeyError(f"residual_pair {residual_pair!r} keys must exist in series_dict {list(parsed)!r}.")
        fig = plt.figure(figsize=figsize)
        gs = GridSpec(2, 1, height_ratios=[3.0, 1.15], hspace=0.10, figure=fig)
        ax_main = fig.add_subplot(gs[0])
        ax_res = fig.add_subplot(gs[1], sharex=ax_main)
        plt.setp(ax_main.get_xticklabels(), visible=False)
    else:
        fig, ax_main = plt.subplots(figsize=(figsize[0], figsize[1] * 0.80))
        ax_res = None

    for label, (y_arr, style) in parsed.items():
        ax_main.plot(x_arr, y_arr, label=label, **style)

    ax_main.set_ylabel(ylabel)
    if title:
        ax_main.set_title(title)
    ax_main.legend(loc="best", frameon=True, facecolor=PALETTE["soft_bg"], edgecolor="#CBD5E1")
    ax_main.grid(True, linestyle="--", color="#CBD5E1", alpha=0.45)

    if ax_res is not None and residual_pair is not None:
        lbl_a, lbl_b = residual_pair
        diff = parsed[lbl_a][0] - parsed[lbl_b][0]
        ax_res.axhline(0.0, color=PALETTE["slate"], lw=1.0, ls="--", zorder=1)
        ax_res.fill_between(x_arr, 0.0, diff, color=PALETTE["crimson"], alpha=0.16, zorder=2)
        ax_res.plot(x_arr, diff, color=PALETTE["crimson"], lw=1.7, label=f"{lbl_a} − {lbl_b}", zorder=3)
        ax_res.set_ylabel(residual_ylabel)
        ax_res.set_xlabel(xlabel)
        ax_res.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor=PALETTE["soft_bg"], edgecolor="#CBD5E1")
        ax_res.grid(True, linestyle="--", color="#CBD5E1", alpha=0.45)
        return fig, (ax_main, ax_res)

    ax_main.set_xlabel(xlabel)
    return fig, ax_main

"""Publication-ready textbook schematics, VESTA-grade 3D renders, and plots for pykkr.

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

This module also includes a fast pure-NumPy analytical ray-caster
(:func:`render_vesta_cluster`) that produces glossy Phong-shaded metallic
spheres, two-tone cylindrical bonds, analytical contact ambient occlusion,
translucent crystal layer planes, unit-cell wireframes, and crystallographic
axis triads inspired by VESTA.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.patches import (
    Arc,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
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
    "B": "#F09E84",
    "C": "#334155",
    "N": "#2563EB",
    "O": "#DC2626",
    "Al": "#64748B",
    "S": "#EAB308",
    "Fe": "#C76133",
    "Ni": "#0E7C7B",
    "Cu": "#D97706",
    "Mo": "#7C3AED",
    "Ag": "#94A3B8",
    "Sn": "#475569",
    "Sb": "#9333EA",
    "W": "#1B365D",
    "Au": "#F59E0B",
}

# Authentic VESTA/CPK metallic material library:
# (sRGB tuple, covalent radius in Ångström, metallic sheen [0..1], Phong shininess).
VESTAColorMap: dict[str, dict[str, Any]] = {
    "Cu": {"rgb": (0.81, 0.43, 0.21), "hex": "#CF6E36", "radius_ang": 1.32, "metallic": 0.78, "shininess": 72.0},
    "Ag": {"rgb": (0.76, 0.79, 0.85), "hex": "#C2C9D9", "radius_ang": 1.45, "metallic": 0.88, "shininess": 92.0},
    "Au": {"rgb": (0.95, 0.72, 0.16), "hex": "#F2B829", "radius_ang": 1.36, "metallic": 0.86, "shininess": 88.0},
    "Ni": {"rgb": (0.28, 0.73, 0.56), "hex": "#47BA8F", "radius_ang": 1.24, "metallic": 0.72, "shininess": 74.0},
    "C":  {"rgb": (0.25, 0.27, 0.31), "hex": "#40454F", "radius_ang": 0.76, "metallic": 0.18, "shininess": 56.0},
    "O":  {"rgb": (0.89, 0.15, 0.16), "hex": "#E32629", "radius_ang": 0.66, "metallic": 0.14, "shininess": 68.0},
    "N":  {"rgb": (0.19, 0.38, 0.90), "hex": "#3061E6", "radius_ang": 0.71, "metallic": 0.14, "shininess": 64.0},
    "S":  {"rgb": (0.93, 0.80, 0.15), "hex": "#EDCC26", "radius_ang": 1.05, "metallic": 0.20, "shininess": 52.0},
    "Mo": {"rgb": (0.34, 0.60, 0.74), "hex": "#5799BD", "radius_ang": 1.54, "metallic": 0.72, "shininess": 76.0},
    "Sb": {"rgb": (0.60, 0.38, 0.73), "hex": "#9961BA", "radius_ang": 1.39, "metallic": 0.58, "shininess": 64.0},
    "B":  {"rgb": (0.94, 0.62, 0.52), "hex": "#F09E85", "radius_ang": 0.84, "metallic": 0.22, "shininess": 52.0},
    "Sn": {"rgb": (0.45, 0.52, 0.57), "hex": "#738591", "radius_ang": 1.39, "metallic": 0.70, "shininess": 72.0},
    "W":  {"rgb": (0.18, 0.49, 0.72), "hex": "#2E7DB8", "radius_ang": 1.62, "metallic": 0.76, "shininess": 80.0},
    "Al": {"rgb": (0.69, 0.73, 0.78), "hex": "#B0BAC7", "radius_ang": 1.21, "metallic": 0.80, "shininess": 80.0},
    "Fe": {"rgb": (0.78, 0.38, 0.20), "hex": "#C76133", "radius_ang": 1.32, "metallic": 0.72, "shininess": 70.0},
    "H":  {"rgb": (0.93, 0.94, 0.97), "hex": "#EDF0F7", "radius_ang": 0.31, "metallic": 0.08, "shininess": 58.0},
}

VESTA_COLORS: dict[str, tuple[float, float, float]] = {k: v["rgb"] for k, v in VESTAColorMap.items()}
VESTA_RADII_ANG: dict[str, float] = {k: v["radius_ang"] for k, v in VESTAColorMap.items()}

__all__ = [
    "COLOR_CYCLE",
    "ELEMENT_COLORS",
    "LINE_STYLES",
    "PALETTE",
    "SEMANTIC_COLORS",
    "VESTAColorMap",
    "VESTA_COLORS",
    "VESTA_RADII_ANG",
    "apply_book_style",
    "draw_ped_experiment_hero",
    "draw_phase_shift_schematic",
    "draw_photoemission_schematic",
    "draw_refraction_schematic",
    "draw_scattering_orders_schematic",
    "plot_cluster_3d",
    "plot_comparison_panel",
    "plot_stereogram",
    "render_vesta_atom_sprite",
    "render_vesta_cluster",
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


# ---------------------------------------------------------------------------
# Color & VESTA Phong ray-casting engine (pure vectorized NumPy)
# ---------------------------------------------------------------------------


def _hex_or_rgb_to_tuple(color: str | Sequence[float]) -> tuple[float, float, float]:
    """Convert hex string, matplotlib color name, or RGB tuple into (r, g, b) floats in [0, 1]."""
    if isinstance(color, str):
        r, g, b = mpl.colors.to_rgb(color)
        return (float(r), float(g), float(b))
    arr = np.asarray(color, dtype=float)
    return (float(np.clip(arr[0], 0.0, 1.0)), float(np.clip(arr[1], 0.0, 1.0)), float(np.clip(arr[2], 0.0, 1.0)))


def _element_material(species: str, fallback_idx: int = 0) -> tuple[tuple[float, float, float], float, float, float]:
    """Return ``(rgb, radius_ang, metallic, shininess)`` for an element symbol."""
    if species in VESTAColorMap:
        m = VESTAColorMap[species]
        return m["rgb"], float(m["radius_ang"]), float(m["metallic"]), float(m["shininess"])
    if species in ELEMENT_COLORS:
        return _hex_or_rgb_to_tuple(ELEMENT_COLORS[species]), 1.25, 0.50, 64.0
    rgb = _hex_or_rgb_to_tuple(COLOR_CYCLE[fallback_idx % len(COLOR_CYCLE)])
    return rgb, 1.22, 0.52, 64.0


def _camera_basis(elevate_deg: float, azimuth_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal camera basis ``(right, up, forward)`` in world space.

    Matches Matplotlib's 3D ``elev``/``azim`` convention: ``forward`` points
    from the cluster center toward the viewer.
    """
    el = np.deg2rad(elevate_deg)
    az = np.deg2rad(azimuth_deg)
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    forward /= np.linalg.norm(forward)
    right = np.array([-np.sin(az), np.cos(az), 0.0], dtype=np.float64)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    up /= np.linalg.norm(up)
    return right, up, forward


def _shade_vesta_surface(
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    base_rgb: np.ndarray,
    metallic: np.ndarray | float,
    shininess: np.ndarray | float,
    ao: np.ndarray | float = 1.0,
    depth_t: np.ndarray | float = 0.0,
    haze_rgb_lin: np.ndarray | None = None,
    emission: float = 0.0,
) -> np.ndarray:
    """Apply studio VESTA Phong shading with warm key, cool fill, Fresnel rim, AO, and depth cue."""
    # Linearize base sRGB color
    base_lin = np.power(np.clip(base_rgb, 0.0, 1.0), 2.2)

    # Studio lights in camera space (+x right, +y up, +z toward viewer)
    l1 = np.array([-0.46, 0.58, 0.67], dtype=np.float64)
    l1 /= np.linalg.norm(l1)
    h1 = l1 + np.array([0.0, 0.0, 1.0])
    h1 /= np.linalg.norm(h1)

    l2 = np.array([0.68, -0.22, 0.70], dtype=np.float64)
    l2 /= np.linalg.norm(l2)
    h2 = l2 + np.array([0.0, 0.0, 1.0])
    h2 /= np.linalg.norm(h2)

    # Hemisphere ambient (subtle sky warmth above, slate ground below)
    hemi = 0.5 + 0.5 * np.clip(ny, -1.0, 1.0)
    amb_col = (0.24 + 0.10 * hemi)[..., None] * np.array([0.97, 0.98, 1.00])

    # Warm key diffuse + specular
    nd1 = np.clip(nx * l1[0] + ny * l1[1] + nz * l1[2], 0.0, 1.0)
    nh1 = np.clip(nx * h1[0] + ny * h1[1] + nz * h1[2], 0.0, 1.0)
    spec1 = np.power(nh1, shininess)

    # Cool fill diffuse + broad sheen
    nd2 = np.clip(nx * l2[0] + ny * l2[1] + nz * l2[2], 0.0, 1.0)
    nh2 = np.clip(nx * h2[0] + ny * h2[1] + nz * h2[2], 0.0, 1.0)
    spec2 = np.power(nh2, np.maximum(shininess * 0.40, 12.0))

    # Metallic tint for specular reflection
    met = np.asarray(metallic)[..., None] if np.ndim(metallic) > 0 else metallic
    spec_tint = (1.0 - 0.58 * met) * np.array([1.0, 1.0, 1.0]) + (0.58 * met) * np.clip(base_lin * 1.45 + 0.12, 0.0, 1.0)

    # Fresnel rim light (separates dark C/W spheres cleanly from backdrop)
    nv = np.clip(nz, 0.0, 1.0)
    rim = np.power(1.0 - nv, 2.55)
    rim_strength = (0.22 + 0.18 * met) * rim[..., None]

    # Combine lighting in linear space
    diffuse_weight = 1.0 - 0.18 * met
    ao_arr = np.asarray(ao)[..., None] if np.ndim(ao) > 0 else ao

    col_lin = (
        base_lin * (amb_col * ao_arr + diffuse_weight * (0.86 * nd1[..., None] * np.array([1.00, 0.96, 0.90]) * (0.35 + 0.65 * ao_arr) + 0.30 * nd2[..., None] * np.array([0.74, 0.85, 1.00]) * ao_arr))
        + spec_tint * (0.72 * spec1[..., None] * np.array([1.00, 0.98, 0.94]) + 0.18 * spec2[..., None] * np.array([0.82, 0.90, 1.00]))
        + np.array([0.84, 0.91, 1.00]) * rim_strength * (0.55 + 0.45 * ao_arr)
    )

    if emission > 0.0:
        col_lin = col_lin + emission * base_lin

    # Atmospheric depth cueing
    if haze_rgb_lin is not None:
        dt = np.asarray(depth_t)[..., None] if np.ndim(depth_t) > 0 else depth_t
        col_lin = col_lin * (1.0 - dt) + haze_rgb_lin * dt

    # Soft shoulder highlight rolloff so metallic glints stay glossy without harsh clipping
    col_lin = col_lin / (1.0 + 0.16 * np.maximum(col_lin, 0.0))
    return np.power(np.clip(col_lin, 0.0, 1.0), 1.0 / 2.2)


def _draw_segment_aa(
    rgb: np.ndarray,
    alpha: np.ndarray,
    zbuf: np.ndarray,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    color_rgb: tuple[float, float, float],
    seg_alpha: float = 0.85,
    thickness_px: float = 1.6,
    z_bias: float = 0.0,
) -> None:
    """Rasterize a smooth depth-tested anti-aliased line segment onto the ray-caster buffers."""
    h, w = zbuf.shape
    x0, y0, z0 = p0
    x1, y1, z1 = p1
    dx = x1 - x0
    dy = y1 - y0
    len2 = dx * dx + dy * dy
    if len2 < 1e-6:
        return
    pad = int(np.ceil(thickness_px + 2.0))
    ix0 = max(0, int(np.floor(min(x0, x1))) - pad)
    ix1 = min(w, int(np.ceil(max(x0, x1))) + pad + 1)
    iy0 = max(0, int(np.floor(min(y0, y1))) - pad)
    iy1 = min(h, int(np.ceil(max(y0, y1))) + pad + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    xs = np.arange(ix0, ix1, dtype=np.float64)[None, :] + 0.5
    ys = np.arange(iy0, iy1, dtype=np.float64)[:, None] + 0.5
    t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / len2, 0.0, 1.0)
    px = x0 + t * dx
    py = y0 + t * dy
    dist = np.hypot(xs - px, ys - py)
    cov = np.clip(0.5 * thickness_px + 0.65 - dist, 0.0, 1.0) * seg_alpha
    z_seg = z0 + t * (z1 - z0) + z_bias
    z_view = zbuf[iy0:iy1, ix0:ix1]
    mask = (cov > 1e-3) & (z_seg >= z_view)
    if not np.any(mask):
        return
    c = np.asarray(color_rgb, dtype=np.float64)
    a_m = cov[mask][..., None]
    rgb_view = rgb[iy0:iy1, ix0:ix1]
    rgb_view[mask] = rgb_view[mask] * (1.0 - a_m) + c * a_m
    alp_view = alpha[iy0:iy1, ix0:ix1]
    alp_view[mask] = np.clip(alp_view[mask] + cov[mask] * (1.0 - alp_view[mask]), 0.0, 1.0)


def _draw_quad_translucent(
    rgb: np.ndarray,
    alpha: np.ndarray,
    zbuf: np.ndarray,
    corners_px: np.ndarray,
    color_rgb: tuple[float, float, float],
    plane_alpha: float,
    border_rgb: tuple[float, float, float] | None = None,
    border_width: float = 1.4,
) -> None:
    """Composite a translucent projected crystal plane quad with optional border."""
    h, w = zbuf.shape
    pts = np.asarray(corners_px, dtype=np.float64)
    xs_c, ys_c, zs_c = pts[:, 0], pts[:, 1], pts[:, 2]
    ix0 = max(0, int(np.floor(xs_c.min())) - 2)
    ix1 = min(w, int(np.ceil(xs_c.max())) + 3)
    iy0 = max(0, int(np.floor(ys_c.min())) - 2)
    iy1 = min(h, int(np.ceil(ys_c.max())) + 3)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    xs = np.arange(ix0, ix1, dtype=np.float64)[None, :] + 0.5
    ys = np.arange(iy0, iy1, dtype=np.float64)[:, None] + 0.5
    # Inside-convex-polygon test via edge cross products (accept both CW and CCW)
    s_pos = np.ones((iy1 - iy0, ix1 - ix0), dtype=bool)
    s_neg = np.ones_like(s_pos)
    for k in range(4):
        x0, y0 = pts[k, 0], pts[k, 1]
        x1, y1 = pts[(k + 1) % 4, 0], pts[(k + 1) % 4, 1]
        cross = (x1 - x0) * (ys - y0) - (y1 - y0) * (xs - x0)
        s_pos &= cross >= -0.3
        s_neg &= cross <= 0.3
    inside = s_pos | s_neg
    if np.any(inside):
        z_plane = float(np.mean(zs_c))
        z_view = zbuf[iy0:iy1, ix0:ix1]
        mask = inside & (z_plane >= z_view - 1e-4)
        if np.any(mask):
            c = np.asarray(color_rgb, dtype=np.float64)
            rgb_view = rgb[iy0:iy1, ix0:ix1]
            rgb_view[mask] = rgb_view[mask] * (1.0 - plane_alpha) + c * plane_alpha
            alp_view = alpha[iy0:iy1, ix0:ix1]
            alp_view[mask] = np.clip(alp_view[mask] + plane_alpha * (1.0 - alp_view[mask]), 0.0, 1.0)
    if border_rgb is not None:
        for k in range(4):
            j = (k + 1) % 4
            _draw_segment_aa(
                rgb,
                alpha,
                zbuf,
                (float(pts[k, 0]), float(pts[k, 1]), float(pts[k, 2])),
                (float(pts[j, 0]), float(pts[j, 1]), float(pts[j, 2])),
                border_rgb,
                seg_alpha=min(0.85, plane_alpha * 3.0 + 0.25),
                thickness_px=border_width,
                z_bias=0.05,
            )


def _draw_axis_triad_overlay(
    ax: Axes,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    *,
    origin: tuple[float, float] = (0.10, 0.12),
    length: float = 0.075,
    labels: tuple[str, str, str] = ("a [100]", "b [010]", "c [001]"),
    dark_bg: bool = False,
) -> None:
    """Draw a clean VESTA-style crystallographic axis triad in axes-fraction coordinates."""
    axis_specs = [
        (np.array([1.0, 0.0, 0.0]), "#DC2626", labels[0]),
        (np.array([0.0, 1.0, 0.0]), "#0D9488", labels[1]),
        (np.array([0.0, 0.0, 1.0]), "#3B82F6" if dark_bg else "#1D4ED8", labels[2]),
    ]
    # Depth-sort axes back-to-front so crossing shafts look 3D
    axis_specs.sort(key=lambda item: float(np.dot(item[0], forward)))
    ox, oy = origin
    # Scale length slightly by figure aspect ratio so axes remain circular in display space
    pos = ax.get_position()
    fig = ax.figure
    fw, fh = fig.get_size_inches()
    aspect = (pos.width * fw) / max(pos.height * fh, 1e-6)
    lx = length / max(aspect, 0.4) if aspect >= 1.0 else length
    ly = length if aspect >= 1.0 else length * aspect

    halo_col = "#0F172A" if dark_bg else "white"
    for vec, col, lbl in axis_specs:
        vx = float(np.dot(vec, right))
        vy = float(np.dot(vec, up))
        ex = ox + vx * lx
        ey = oy + vy * ly
        arr = FancyArrowPatch(
            (ox, oy),
            (ex, ey),
            transform=ax.transAxes,
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            color=col,
            lw=2.1,
            zorder=25,
            clip_on=False,
        )
        arr.set_path_effects([pe.withStroke(linewidth=3.2, foreground=halo_col, alpha=0.75)])
        ax.add_patch(arr)
        tx = ox + vx * lx * 1.38
        ty = oy + vy * ly * 1.38
        txt = ax.text(
            tx,
            ty,
            lbl,
            transform=ax.transAxes,
            fontsize=6.8,
            fontweight="bold",
            color=col if not dark_bg else "#F1F5F9",
            ha="center",
            va="center",
            zorder=26,
            clip_on=False,
        )
        txt.set_path_effects([pe.withStroke(linewidth=2.4, foreground=halo_col, alpha=0.88)])
    # Small glossy pivot sphere at origin
    ax.plot(
        [ox],
        [oy],
        marker="o",
        markersize=4.5,
        color="#E2E8F0" if dark_bg else "#475569",
        markeredgecolor=halo_col,
        markeredgewidth=0.7,
        transform=ax.transAxes,
        zorder=27,
        clip_on=False,
    )


def render_vesta_cluster(
    positions_ang: np.ndarray,
    species: Sequence[str] | None = None,
    *,
    emitter_idx: int | None = 0,
    bond_cutoff_ang: float | None = None,
    elevate: float = 22.0,
    azimuth: float = -55.0,
    width_px: int = 800,
    height_px: int = 680,
    radius_scale: float = 0.36,
    bond_radius_ang: float = 0.135,
    bg_color: str | Sequence[float] | None = "#FFFFFF",
    planes_z_ang: Sequence[float] | None = None,
    plane_color: str | Sequence[float] = "#60A5FA",
    plane_alpha: float = 0.13,
    unit_cell_bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    unit_cell_vectors: tuple[np.ndarray, np.ndarray] | None = None,
    unit_cell_color: str | Sequence[float] = "#64748B",
    show_emitter_halo: bool = True,
    emitter_color: str | Sequence[float] = "#F59E0B",
    center_ang: np.ndarray | None = None,
    world_span_ang: float | None = None,
    padding_frac: float = 0.18,
    depth_cue: float = 0.14,
    ao_strength: float = 1.0,
    draw_bonds: bool = True,
) -> tuple[np.ndarray, Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Render an atomic cluster using a pure-NumPy VESTA-style Phong ray-caster.

    Features analytical ray-sphere and two-tone ray-cylinder intersections,
    exact Z-buffering with silky analytical silhouette anti-aliasing, warm key
    plus cool fill lighting, Fresnel rim highlights, analytical contact ambient
    occlusion, soft depth cueing, glowing emitter halo ring, optional
    translucent crystal layer planes, and optional unit-cell wireframes.

    Returns
    -------
    rgba : ndarray of shape ``(height_px, width_px, 4)``, float32 in ``[0, 1]``
        Rendered image ready for ``ax.imshow(rgba, origin="upper")``.
    proj_fn : callable
        Maps world coordinates ``(..., 3)`` in Ångström to pixel coordinates
        ``(x_px, y_px, z_cam)`` matching ``origin="upper"``.
    """
    pos = np.asarray(positions_ang, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] == 0:
        raise ValueError(f"positions_ang must have shape (N, 3) with N >= 1, got {pos.shape}.")
    n_atoms = pos.shape[0]
    if emitter_idx is not None and not (0 <= emitter_idx < n_atoms):
        raise ValueError(f"emitter_idx={emitter_idx} is out of range for cluster of {n_atoms} atoms.")

    if species is None:
        spec_list = ["Cu"] * n_atoms
    else:
        spec_list = list(species)
        if len(spec_list) != n_atoms:
            raise ValueError(f"species length ({len(spec_list)}) must match number of atoms ({n_atoms}).")

    # Resolve per-atom metallic material & covalent radius
    colors = np.zeros((n_atoms, 3), dtype=np.float64)
    radii = np.zeros(n_atoms, dtype=np.float64)
    metallics = np.zeros(n_atoms, dtype=np.float64)
    shininess = np.zeros(n_atoms, dtype=np.float64)
    fallback_map: dict[str, int] = {}
    for i, sp in enumerate(spec_list):
        if sp not in VESTAColorMap and sp not in ELEMENT_COLORS:
            fallback_map.setdefault(sp, len(fallback_map))
        rgb_i, rad_i, met_i, shi_i = _element_material(sp, fallback_map.get(sp, 0))
        colors[i] = rgb_i
        radii[i] = rad_i * radius_scale
        metallics[i] = met_i
        shininess[i] = shi_i

    # Emitter override: bright burnished gold ball slightly larger for unmistakable visibility
    if emitter_idx is not None:
        colors[emitter_idx] = _hex_or_rgb_to_tuple(emitter_color)
        radii[emitter_idx] = max(radii[emitter_idx] * 1.12, 0.44 * (radius_scale / 0.36))
        metallics[emitter_idx] = 0.85
        shininess[emitter_idx] = 90.0

    # Camera basis & projection scaling
    right, up, forward = _camera_basis(elevate, azimuth)
    if center_ang is None:
        center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    else:
        center = np.asarray(center_ang, dtype=np.float64)

    rel = pos - center[None, :]
    xc = rel @ right
    yc = rel @ up
    zc = rel @ forward

    if world_span_ang is not None:
        half_w = 0.5 * float(world_span_ang)
        half_h = half_w * (height_px / width_px)
        px_per_ang = width_px / (2.0 * half_w)
    else:
        x_min, x_max = float((xc - radii).min()), float((xc + radii).max())
        y_min, y_max = float((yc - radii).min()), float((yc + radii).max())
        if unit_cell_bounds is not None:
            bmin, bmax = np.asarray(unit_cell_bounds[0], float), np.asarray(unit_cell_bounds[1], float)
            corners = np.array(
                [[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])],
                dtype=np.float64,
            )
            cr = corners - center[None, :]
            x_min = min(x_min, float((cr @ right).min()))
            x_max = max(x_max, float((cr @ right).max()))
            y_min = min(y_min, float((cr @ up).min()))
            y_max = max(y_max, float((cr @ up).max()))
        if unit_cell_vectors is not None:
            orig, vecs = np.asarray(unit_cell_vectors[0], float), np.asarray(unit_cell_vectors[1], float)
            corners = np.array(
                [orig + i * vecs[0] + j * vecs[1] + k * vecs[2] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
                dtype=np.float64,
            )
            cr = corners - center[None, :]
            x_min = min(x_min, float((cr @ right).min()))
            x_max = max(x_max, float((cr @ right).max()))
            y_min = min(y_min, float((cr @ up).min()))
            y_max = max(y_max, float((cr @ up).max()))
        # Re-center in screen plane for balanced framing
        cx_shift = 0.5 * (x_min + x_max)
        cy_shift = 0.5 * (y_min + y_max)
        center = center + cx_shift * right + cy_shift * up
        rel = pos - center[None, :]
        xc = rel @ right
        yc = rel @ up
        zc = rel @ forward
        span_x = max(x_max - x_min, 1.4)
        span_y = max(y_max - y_min, 1.4)
        scale_x = width_px * (1.0 - padding_frac) / span_x
        scale_y = height_px * (1.0 - padding_frac) / span_y
        px_per_ang = float(min(scale_x, scale_y))

    def proj_fn(pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(pts_world, dtype=np.float64)
        r = arr - center
        xp = 0.5 * width_px + (r @ right) * px_per_ang
        yp = 0.5 * height_px - (r @ up) * px_per_ang
        zp = r @ forward
        return xp, yp, zp

    # Initialize buffers
    transparent = bg_color is None
    if transparent:
        bg_rgb = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        rgb_buf = np.zeros((height_px, width_px, 3), dtype=np.float64)
        alpha_buf = np.zeros((height_px, width_px), dtype=np.float64)
        haze_lin = np.array([0.86, 0.90, 0.96], dtype=np.float64) ** 2.2
    else:
        bg_rgb = np.asarray(_hex_or_rgb_to_tuple(bg_color), dtype=np.float64)
        rgb_buf = np.broadcast_to(bg_rgb, (height_px, width_px, 3)).copy()
        alpha_buf = np.ones((height_px, width_px), dtype=np.float64)
        haze_lin = np.power(np.clip(bg_rgb, 0.0, 1.0), 2.2)

    zbuf = np.full((height_px, width_px), -1e9, dtype=np.float64)
    z_min = float((zc - radii).min())
    z_max = float((zc + radii).max())
    z_span = max(z_max - z_min, 1.0)

    # Precompute bonds
    bonds: list[tuple[int, int, float]] = []
    if draw_bonds and n_atoms >= 2:
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        if bond_cutoff_ang is None:
            triu = dist[np.triu_indices(n_atoms, k=1)]
            positive = triu[triu > 1e-6]
            cutoff = float(1.22 * np.min(positive)) if positive.size else 0.0
        else:
            cutoff = float(bond_cutoff_ang)
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                if 1e-6 < dist[i, j] <= cutoff:
                    bonds.append((i, j, float(dist[i, j])))

    # Precompute close neighbor list for fast analytical sphere ambient occlusion
    ao_neighbors: list[list[tuple[np.ndarray, float]]] = [[] for _ in range(n_atoms)]
    if ao_strength > 0.0 and n_atoms >= 2:
        cam_pos = np.stack([xc, yc, zc], axis=1)
        for i in range(n_atoms):
            for j in range(n_atoms):
                if i == j:
                    continue
                v = cam_pos[j] - cam_pos[i]
                d = float(np.linalg.norm(v))
                if 1e-5 < d < 3.6 * (radii[i] + radii[j]) + 0.9:
                    ao_neighbors[i].append((v / d, float(radii[j] / d)))

    # 1. Optional translucent crystal layer planes (drawn behind atoms & bonds)
    if planes_z_ang is not None and len(planes_z_ang) > 0:
        x_pad = 0.75 * max(float(radii.max()), 0.5)
        px0, px1 = float(pos[:, 0].min()) - x_pad, float(pos[:, 0].max()) + x_pad
        py0, py1 = float(pos[:, 1].min()) - x_pad, float(pos[:, 1].max()) + x_pad
        pcol = _hex_or_rgb_to_tuple(plane_color)
        bcol = tuple(min(1.0, c * 0.85 + 0.1) for c in pcol)
        # Sort planes back-to-front by center depth
        plane_items = []
        for pz in planes_z_ang:
            quad_w = np.array([[px0, py0, pz], [px1, py0, pz], [px1, py1, pz], [px0, py1, pz]], dtype=np.float64)
            qx, qy, qz = proj_fn(quad_w)
            plane_items.append((float(np.mean(qz)), np.stack([qx, qy, qz], axis=1)))
        for _, qpx in sorted(plane_items, key=lambda x: x[0]):
            _draw_quad_translucent(rgb_buf, alpha_buf, zbuf, qpx, pcol, plane_alpha, border_rgb=bcol, border_width=1.2)

    # 2. Helper to rasterize one ray-shaded sphere
    def _rasterize_sphere(idx: int) -> None:
        sx, sy, sz = float(xc[idx]), float(yc[idx]), float(zc[idx])
        r = float(radii[idx])
        r_px = r * px_per_ang
        cx_px = 0.5 * width_px + sx * px_per_ang
        cy_px = 0.5 * height_px - sy * px_per_ang
        pad = 2
        ix0 = max(0, int(np.floor(cx_px - r_px)) - pad)
        ix1 = min(width_px, int(np.ceil(cx_px + r_px)) + pad + 1)
        iy0 = max(0, int(np.floor(cy_px - r_px)) - pad)
        iy1 = min(height_px, int(np.ceil(cy_px + r_px)) + pad + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            return
        xs_c = ((np.arange(ix0, ix1, dtype=np.float64) + 0.5) - 0.5 * width_px) / px_per_ang
        ys_c = (0.5 * height_px - (np.arange(iy0, iy1, dtype=np.float64) + 0.5)) / px_per_ang
        dx = xs_c[None, :] - sx
        dy = ys_c[:, None] - sy
        d2 = dx * dx + dy * dy
        dist_px = np.sqrt(d2) * px_per_ang
        cov = np.clip(r_px + 0.65 - dist_px, 0.0, 1.0)
        z_view = zbuf[iy0:iy1, ix0:ix1]
        dz = np.sqrt(np.maximum(r * r - d2, 0.0))
        z_hit = sz + dz
        # Exact Z test for opaque core; generous edge tolerance for smooth AA silhouettes
        hit_mask = (cov > 1e-3) & ((z_hit > z_view) | ((cov < 0.999) & (z_hit >= z_view - 0.25 * r)))
        if not np.any(hit_mask):
            return

        # Unit normals (broadcast 1D dx/dy axes to 2D patch shape before masking)
        inv_r = 1.0 / max(r, 1e-9)
        dx_2d = np.broadcast_to(dx, hit_mask.shape)
        dy_2d = np.broadcast_to(dy, hit_mask.shape)
        nx = dx_2d[hit_mask] * inv_r
        ny = dy_2d[hit_mask] * inv_r
        nz = dz[hit_mask] * inv_r
        nrm = np.sqrt(nx * nx + ny * ny + nz * nz)
        nrm = np.where(nrm > 1e-9, nrm, 1.0)
        nx, ny, nz = nx / nrm, ny / nrm, nz / nrm

        # Analytical contact ambient occlusion from neighboring spheres
        ao = np.ones_like(nx)
        if ao_neighbors[idx]:
            occ = np.zeros_like(nx)
            for u_vec, r_over_d in ao_neighbors[idx]:
                dot = np.clip(nx * u_vec[0] + ny * u_vec[1] + nz * u_vec[2], 0.0, 1.0)
                occ += (r_over_d * r_over_d) * dot * 1.45
            ao = np.clip(1.0 - ao_strength * 0.62 * np.tanh(occ * 1.15), 0.34, 1.0)

        depth_t = depth_cue * np.clip((z_max - z_hit[hit_mask]) / z_span, 0.0, 1.0)
        is_em = emitter_idx is not None and idx == emitter_idx
        shaded = _shade_vesta_surface(
            nx,
            ny,
            nz,
            colors[idx][None, :],
            float(metallics[idx]),
            float(shininess[idx]),
            ao=ao,
            depth_t=depth_t,
            haze_rgb_lin=haze_lin if not transparent else None,
            emission=0.14 if is_em else 0.0,
        )

        c_m = cov[hit_mask]
        rgb_view = rgb_buf[iy0:iy1, ix0:ix1]
        alp_view = alpha_buf[iy0:iy1, ix0:ix1]
        if transparent:
            old_a = alp_view[hit_mask]
            new_a = c_m + old_a * (1.0 - c_m)
            safe_a = np.where(new_a > 1e-6, new_a, 1.0)
            rgb_view[hit_mask] = (shaded * c_m[:, None] + rgb_view[hit_mask] * (old_a * (1.0 - c_m))[:, None]) / safe_a[:, None]
            alp_view[hit_mask] = new_a
        else:
            rgb_view[hit_mask] = rgb_view[hit_mask] * (1.0 - c_m[:, None]) + shaded * c_m[:, None]
            alp_view[hit_mask] = 1.0

        z_update = hit_mask & (cov >= 0.45) & (z_hit > z_view)
        z_view[z_update] = z_hit[z_update]

    # 3. Helper to rasterize one two-tone ray-shaded cylinder bond
    def _rasterize_bond(i: int, j: int, dist_ij: float) -> None:
        a = np.array([xc[i], yc[i], zc[i]], dtype=np.float64)
        b = np.array([xc[j], yc[j], zc[j]], dtype=np.float64)
        d_vec = b - a
        u = d_vec / dist_ij
        qa = 1.0 - u[2] * u[2]
        if qa < 1e-6:
            return
        r_b = float(bond_radius_ang * (radius_scale / 0.36))
        r_px = r_b * px_per_ang
        ax_px = 0.5 * width_px + a[0] * px_per_ang
        ay_px = 0.5 * height_px - a[1] * px_per_ang
        bx_px = 0.5 * width_px + b[0] * px_per_ang
        by_px = 0.5 * height_px - b[1] * px_per_ang
        pad = int(np.ceil(r_px)) + 2
        ix0 = max(0, int(np.floor(min(ax_px, bx_px))) - pad)
        ix1 = min(width_px, int(np.ceil(max(ax_px, bx_px))) + pad + 1)
        iy0 = max(0, int(np.floor(min(ay_px, by_px))) - pad)
        iy1 = min(height_px, int(np.ceil(max(ay_px, by_px))) + pad + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            return

        xs_c = ((np.arange(ix0, ix1, dtype=np.float64) + 0.5) - 0.5 * width_px) / px_per_ang
        ys_c = (0.5 * height_px - (np.arange(iy0, iy1, dtype=np.float64) + 0.5)) / px_per_ang
        px = xs_c[None, :] - a[0]
        py = ys_c[:, None] - a[1]
        pz = -a[2]

        p_dot_u = px * u[0] + py * u[1] + pz * u[2]
        w0x = px - p_dot_u * u[0]
        w0y = py - p_dot_u * u[1]
        w0z = pz - p_dot_u * u[2]

        qb = w0z
        qc = w0x * w0x + w0y * w0y + w0z * w0z
        d_perp2 = np.maximum(qc - (qb * qb) / qa, 0.0)
        d_perp = np.sqrt(d_perp2)
        cov = np.clip((r_b - d_perp) * px_per_ang + 0.65, 0.0, 1.0)
        disc = np.maximum(qb * qb - qa * (qc - r_b * r_b), 0.0)
        t_hit = (-qb + np.sqrt(disc)) / qa
        s_hit = p_dot_u + t_hit * u[2]

        z_view = zbuf[iy0:iy1, ix0:ix1]
        in_len = (s_hit >= 0.0) & (s_hit <= dist_ij)
        hit_mask = in_len & (cov > 1e-3) & ((t_hit > z_view) | ((cov < 0.999) & (t_hit >= z_view - 0.12)))
        if not np.any(hit_mask):
            return

        w1x, w1y, w1z = -u[2] * u[0], -u[2] * u[1], 1.0 - u[2] * u[2]
        t_m = t_hit[hit_mask]
        s_m = s_hit[hit_mask]
        nx = w0x[hit_mask] + t_m * w1x
        ny = w0y[hit_mask] + t_m * w1y
        nz = w0z[hit_mask] + t_m * w1z
        nrm = np.sqrt(nx * nx + ny * ny + nz * nz)
        nrm = np.where(nrm > 1e-9, nrm, 1.0)
        nx, ny, nz = nx / nrm, ny / nrm, nz / nrm

        # Two-tone split at midpoint between atom surfaces (with thin smooth blend)
        s_mid = radii[i] + 0.5 * max(0.0, dist_ij - radii[i] - radii[j])
        blend = np.clip((s_m - s_mid) / 0.04 + 0.5, 0.0, 1.0)[:, None]
        base_col = colors[i][None, :] * (1.0 - blend) + colors[j][None, :] * blend
        met_m = metallics[i] * (1.0 - blend[:, 0]) + metallics[j] * blend[:, 0]
        shi_m = shininess[i] * (1.0 - blend[:, 0]) + shininess[j] * blend[:, 0]

        # Contact AO crease shadow where cylindrical bond meets each atom sphere
        di = np.maximum(0.0, s_m - radii[i])
        dj = np.maximum(0.0, dist_ij - radii[j] - s_m)
        d_end = np.minimum(di, dj)
        ao_t = np.clip(d_end / max(0.45 * min(radii[i], radii[j]), 0.12), 0.0, 1.0)
        ao_t = ao_t * ao_t * (3.0 - 2.0 * ao_t)
        ao = 1.0 - ao_strength * 0.44 * (1.0 - ao_t)

        depth_t = depth_cue * np.clip((z_max - t_m) / z_span, 0.0, 1.0)
        shaded = _shade_vesta_surface(
            nx,
            ny,
            nz,
            base_col,
            met_m,
            shi_m,
            ao=ao,
            depth_t=depth_t,
            haze_rgb_lin=haze_lin if not transparent else None,
        )

        c_m = cov[hit_mask]
        rgb_view = rgb_buf[iy0:iy1, ix0:ix1]
        alp_view = alpha_buf[iy0:iy1, ix0:ix1]
        if transparent:
            old_a = alp_view[hit_mask]
            new_a = c_m + old_a * (1.0 - c_m)
            safe_a = np.where(new_a > 1e-6, new_a, 1.0)
            rgb_view[hit_mask] = (shaded * c_m[:, None] + rgb_view[hit_mask] * (old_a * (1.0 - c_m))[:, None]) / safe_a[:, None]
            alp_view[hit_mask] = new_a
        else:
            rgb_view[hit_mask] = rgb_view[hit_mask] * (1.0 - c_m[:, None]) + shaded * c_m[:, None]
            alp_view[hit_mask] = 1.0

        z_update = hit_mask & (cov >= 0.45) & (t_hit > z_view)
        z_view[z_update] = t_hit[z_update]

    # Sort bonds & atoms back-to-front so AA edge fringes always blend cleanly in depth order
    bond_order = sorted(bonds, key=lambda item: 0.5 * (zc[item[0]] + zc[item[1]]))
    atom_order = sorted(range(n_atoms), key=lambda idx: float(zc[idx]))
    # Interleave via exact Z-buffer; bonds back-to-front, then atoms back-to-front
    for i, j, d_ij in bond_order:
        _rasterize_bond(i, j, d_ij)
    for idx in atom_order:
        _rasterize_sphere(idx)

    # 4. Optional glowing golden halo + crisp 3D equatorial ring around emitter
    if emitter_idx is not None and show_emitter_halo:
        ex, ey, ez = float(xc[emitter_idx]), float(yc[emitter_idx]), float(zc[emitter_idx])
        er = float(radii[emitter_idx])
        ex_px = 0.5 * width_px + ex * px_per_ang
        ey_px = 0.5 * height_px - ey * px_per_ang
        halo_r_px = er * px_per_ang * 2.15
        ix0 = max(0, int(np.floor(ex_px - halo_r_px)))
        ix1 = min(width_px, int(np.ceil(ex_px + halo_r_px)) + 1)
        iy0 = max(0, int(np.floor(ey_px - halo_r_px)))
        iy1 = min(height_px, int(np.ceil(ey_px + halo_r_px)) + 1)
        if ix0 < ix1 and iy0 < iy1:
            xs = np.arange(ix0, ix1, dtype=np.float64)[None, :] + 0.5
            ys = np.arange(iy0, iy1, dtype=np.float64)[:, None] + 0.5
            rr = np.hypot(xs - ex_px, ys - ey_px) / max(er * px_per_ang, 1.0)
            glow = 0.42 * np.exp(-1.55 * np.maximum(rr - 0.85, 0.0) ** 2)
            glow *= (rr > 0.92).astype(np.float64)
            glow_col = np.array([1.0, 0.84, 0.24], dtype=np.float64)
            rgb_view = rgb_buf[iy0:iy1, ix0:ix1]
            alp_view = alpha_buf[iy0:iy1, ix0:ix1]
            z_view = zbuf[iy0:iy1, ix0:ix1]
            behind = z_view < ez + 0.15 * er
            g_m = glow * behind
            if transparent:
                new_a = np.clip(alp_view + g_m * (1.0 - alp_view), 0.0, 1.0)
                safe_a = np.where(new_a > 1e-6, new_a, 1.0)
                rgb_buf[iy0:iy1, ix0:ix1] = (rgb_view * alp_view[..., None] + glow_col * g_m[..., None]) / safe_a[..., None]
                alpha_buf[iy0:iy1, ix0:ix1] = new_a
            else:
                rgb_buf[iy0:iy1, ix0:ix1] = np.clip(rgb_view * (1.0 - g_m[..., None]) + glow_col * g_m[..., None], 0.0, 1.0)

        # Crisp 3D halo ring around emitter equator
        phi_ring = np.linspace(0.0, 2.0 * np.pi, 73)
        ring_r = er * 1.48
        ring_world = pos[emitter_idx][None, :] + ring_r * np.stack([np.cos(phi_ring), np.sin(phi_ring), np.zeros_like(phi_ring)], axis=1)
        rx, ry, rz = proj_fn(ring_world)
        for k in range(len(phi_ring) - 1):
            _draw_segment_aa(
                rgb_buf,
                alpha_buf,
                zbuf,
                (float(rx[k]), float(ry[k]), float(rz[k])),
                (float(rx[k + 1]), float(ry[k + 1]), float(rz[k + 1])),
                (1.0, 0.85, 0.25),
                seg_alpha=0.88,
                thickness_px=2.1,
                z_bias=0.02,
            )

    # 5. Optional unit-cell wireframe (axis-aligned bounds or arbitrary lattice vectors)
    cell_edges: list[tuple[np.ndarray, np.ndarray]] = []
    if unit_cell_bounds is not None:
        bmin = np.asarray(unit_cell_bounds[0], dtype=np.float64)
        bmax = np.asarray(unit_cell_bounds[1], dtype=np.float64)
        c_pts = np.array(
            [[x, y, z] for z in (bmin[2], bmax[2]) for y in (bmin[1], bmax[1]) for x in (bmin[0], bmax[0])],
            dtype=np.float64,
        )
        idx_pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        cell_edges.extend((c_pts[a], c_pts[b]) for a, b in idx_pairs)
    if unit_cell_vectors is not None:
        orig = np.asarray(unit_cell_vectors[0], dtype=np.float64)
        vecs = np.asarray(unit_cell_vectors[1], dtype=np.float64)
        c_pts = np.array(
            [orig + i * vecs[0] + j * vecs[1] + k * vecs[2] for k in (0, 1) for j in (0, 1) for i in (0, 1)],
            dtype=np.float64,
        )
        idx_pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        cell_edges.extend((c_pts[a], c_pts[b]) for a, b in idx_pairs)
    if cell_edges:
        uc_col = _hex_or_rgb_to_tuple(unit_cell_color)
        for p_a, p_b in cell_edges:
            axp, ayp, azp = proj_fn(p_a)
            bxp, byp, bzp = proj_fn(p_b)
            _draw_segment_aa(
                rgb_buf,
                alpha_buf,
                zbuf,
                (float(axp), float(ayp), float(azp)),
                (float(bxp), float(byp), float(bzp)),
                uc_col,
                seg_alpha=0.72,
                thickness_px=1.5,
                z_bias=0.04,
            )

    rgba = np.concatenate([np.clip(rgb_buf, 0.0, 1.0), np.clip(alpha_buf, 0.0, 1.0)[..., None]], axis=2).astype(np.float32)
    return rgba, proj_fn


@lru_cache(maxsize=64)
def render_vesta_atom_sprite(
    species_or_color: str = "Cu",
    size_px: int = 128,
    *,
    glow: bool = False,
    metallic: float | None = None,
    shininess: float | None = None,
    glow_color: str = "#F59E0B",
) -> np.ndarray:
    """Render a single glossy VESTA Phong-shaded metallic sphere RGBA sprite.

    Cached by arguments so repeated schematic atoms render in microseconds.
    """
    if species_or_color in VESTAColorMap:
        m = VESTAColorMap[species_or_color]
        rgb = np.asarray(m["rgb"], dtype=np.float64)
        met = float(m["metallic"]) if metallic is None else float(metallic)
        shi = float(m["shininess"]) if shininess is None else float(shininess)
    elif species_or_color in ELEMENT_COLORS:
        rgb = np.asarray(_hex_or_rgb_to_tuple(ELEMENT_COLORS[species_or_color]), dtype=np.float64)
        met = 0.65 if metallic is None else float(metallic)
        shi = 72.0 if shininess is None else float(shininess)
    else:
        rgb = np.asarray(_hex_or_rgb_to_tuple(species_or_color), dtype=np.float64)
        met = 0.60 if metallic is None else float(metallic)
        shi = 70.0 if shininess is None else float(shininess)

    half = 0.5 * size_px
    r_px = size_px * (0.31 if glow else 0.44)
    xs = (np.arange(size_px, dtype=np.float64) + 0.5 - half)[None, :]
    ys = (half - (np.arange(size_px, dtype=np.float64) + 0.5))[:, None]
    d = np.hypot(xs, ys)
    cov = np.clip(r_px + 0.75 - d, 0.0, 1.0)
    mask = cov > 0.0

    out = np.zeros((size_px, size_px, 4), dtype=np.float32)
    if glow:
        g_col = np.asarray(_hex_or_rgb_to_tuple(glow_color), dtype=np.float64)
        g_alpha = np.clip(0.55 * np.exp(-2.8 * np.maximum(d / r_px - 0.85, 0.0) ** 2), 0.0, 1.0)
        g_alpha = np.where(d / r_px <= 1.68, g_alpha, 0.0)
        out[..., :3] = g_col[None, None, :]
        out[..., 3] = g_alpha.astype(np.float32)

    xs_2d = np.broadcast_to(xs, mask.shape)
    ys_2d = np.broadcast_to(ys, mask.shape)
    nx = xs_2d[mask] / r_px
    ny = ys_2d[mask] / r_px
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
    shaded = _shade_vesta_surface(nx, ny, nz, rgb[None, :], met, shi, emission=0.10 if glow else 0.0)

    c_m = cov[mask]
    old_a = out[..., 3][mask].astype(np.float64)
    new_a = c_m + old_a * (1.0 - c_m)
    safe_a = np.where(new_a > 1e-6, new_a, 1.0)
    out[..., :3][mask] = ((shaded * c_m[:, None] + out[..., :3][mask] * (old_a * (1.0 - c_m))[:, None]) / safe_a[:, None]).astype(np.float32)
    out[..., 3][mask] = new_a.astype(np.float32)
    return out


def _place_atom_sprite(
    ax: Axes,
    xy: tuple[float, float],
    radius: float,
    species_or_color: str = "Cu",
    *,
    label: str = "",
    text_color: str = "white",
    fontsize: float = 10.0,
    glow: bool = False,
    metallic: float | None = None,
    shininess: float | None = None,
    glow_color: str = "#F59E0B",
    alpha: float = 1.0,
    zorder: int = 8,
    size_px: int = 128,
) -> None:
    """Draw a glossy VESTA ray-shaded metallic atom sphere centered at ``xy`` in data units."""
    sprite = render_vesta_atom_sprite(
        species_or_color,
        size_px=size_px,
        glow=glow,
        metallic=metallic,
        shininess=shininess,
        glow_color=glow_color,
    )
    half_ext = radius / (0.31 / 0.5) if glow else radius / (0.44 / 0.5)
    x0, x1 = xy[0] - half_ext, xy[0] + half_ext
    y0, y1 = xy[1] - half_ext, xy[1] + half_ext
    ax.imshow(
        sprite,
        extent=(x0, x1, y0, y1),
        origin="upper",
        interpolation="bilinear",
        alpha=alpha,
        zorder=zorder,
    )
    if label:
        txt = ax.text(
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
        stroke_col = "#FFFFFF" if mpl.colors.rgb_to_hsv(_hex_or_rgb_to_tuple(text_color))[2] < 0.45 else "#0F172A"
        txt.set_path_effects([pe.withStroke(linewidth=1.5, foreground=stroke_col, alpha=0.55)])


def _build_fcc_cu001_slab(
    a_ang: float = 3.615,
    n_layers: int = 4,
) -> tuple[np.ndarray, list[str], int]:
    """Build an ordered ``n_layers``-layer fcc Cu(001) crystal slab.

    Uses exact ABAB fcc(001) stacking with in-plane spacing ``d = a / sqrt(2)``
    and interlayer spacing ``a / 2`` (``16 + 9 + 16 + 9 = 50`` atoms for 4 layers).
    Returns ``(positions_ang, species, emitter_idx)`` with Layer 1 at ``z = 0``
    and the central Layer-2 atom selected as the emitter.
    """
    d_nn = a_ang / np.sqrt(2.0)
    clean_pts: list[tuple[float, float, float]] = []
    for layer in range(n_layers):
        z = -0.5 * a_ang * layer
        grid = np.linspace(-1.5, 1.5, 4) * d_nn if layer % 2 == 0 else np.linspace(-1.0, 1.0, 3) * d_nn
        for x in grid:
            for y in grid:
                clean_pts.append((float(x), float(y), float(z)))

    arr = np.asarray(clean_pts, dtype=np.float64)
    layer2_target = np.array([0.0, 0.0, -0.5 * a_ang])
    emitter_idx = int(np.argmin(np.linalg.norm(arr - layer2_target[None, :], axis=1)))
    return arr, ["Cu"] * len(arr), emitter_idx


# ---------------------------------------------------------------------------
# Schematic helpers
# ---------------------------------------------------------------------------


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
    glow: bool = False,
    zorder: int = 6,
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
    wave_frac = 0.86
    t = np.linspace(0.0, wave_frac, 300)
    envelope = np.sin(np.pi * t / wave_frac) ** 0.18
    pts = p0[None, :] + (t[:, None] * length) * u[None, :] + (amplitude * envelope * np.sin(2 * np.pi * wavelengths * t / wave_frac))[:, None] * n[None, :]
    if glow:
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw * 3.0, alpha=0.22, solid_capstyle="round", zorder=zorder - 1)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=zorder)
    head_start = p0 + wave_frac * vec
    ax.annotate(
        "",
        xy=p1,
        xytext=head_start,
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "mutation_scale": 15},
        zorder=zorder + 1,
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
    """Draw a glossy VESTA-style metallic atom sphere with optional emitter halo."""
    # Preserve edgecolor compatibility cleanly while upgrading flat circles to glossy spheres
    _ = edgecolor
    _place_atom_sprite(
        ax,
        xy,
        radius,
        facecolor,
        label=label,
        text_color=text_color,
        fontsize=fontsize,
        glow=glow,
        glow_color="#F59E0B" if glow else facecolor,
        zorder=zorder,
    )


# ---------------------------------------------------------------------------
# Hero Figure 1: 3D PED Experiment (fcc Cu(001)) + Atomic-Scale Surface Zoom
# ---------------------------------------------------------------------------


def _draw_brushed_sample_plate(
    ax: Axes,
    proj_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    half_xy: float,
    z_top: float,
    thickness: float,
) -> None:
    """Draw a sleek dark brushed-steel sample plate supporting the fcc Cu(001) slab."""
    top_w = np.array(
        [[-half_xy, -half_xy, z_top], [half_xy, -half_xy, z_top], [half_xy, half_xy, z_top], [-half_xy, half_xy, z_top]],
        dtype=np.float64,
    )
    bot_w = top_w.copy()
    bot_w[:, 2] = z_top - thickness
    tx, ty, _ = proj_fn(top_w)
    bx, by, _ = proj_fn(bot_w)
    top_2d = np.stack([tx, ty], axis=1)
    bot_2d = np.stack([bx, by], axis=1)

    # Visible side faces (front two edges for elev>0, azim around -55 deg)
    side_colors = ["#1E293B", "#334155", "#0F172A", "#273449"]
    face_depths = []
    for k in range(4):
        j = (k + 1) % 4
        quad = np.vstack([top_2d[k], top_2d[j], bot_2d[j], bot_2d[k]])
        mid_z = float(proj_fn(0.5 * (top_w[k] + top_w[j]))[2])
        face_depths.append((mid_z, k, quad))
    for _, k, quad in sorted(face_depths, key=lambda x: x[0]):
        ax.add_patch(Polygon(quad, closed=True, facecolor=side_colors[k], edgecolor="#475569", lw=0.75, zorder=2))

    # Top brushed steel bevel
    ax.add_patch(Polygon(top_2d, closed=True, facecolor="#2B394E", edgecolor="#64748B", lw=1.1, zorder=3))
    # Subtle brushed sheen streaks along [100]
    for frac in np.linspace(-0.82, 0.82, 9):
        p0_w = np.array([-half_xy * 0.94, frac * half_xy, z_top])
        p1_w = np.array([half_xy * 0.94, frac * half_xy, z_top])
        x0, y0, _ = proj_fn(p0_w)
        x1, y1, _ = proj_fn(p1_w)
        ax.plot([x0, x1], [y0, y1], color="#94A3B8", lw=0.55, alpha=0.18, zorder=3.1)


def _render_diffraction_dome_rgba(
    width_px: int,
    height_px: int,
    origin: np.ndarray,
    radius_ang: float,
    center_ang: np.ndarray,
    world_span_ang: float,
    elevate_deg: float,
    azimuth_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-trace a glass-smooth translucent 3D hemispherical photoelectron detection dome.

    Returns ``(back_rgba, front_rgba)`` so the crystal slab sits cleanly inside
    the hemisphere with glowing 4-fold fcc Cu(001) forward-focusing hotspots
    and a glossy Fresnel glass rim — zero blocky polygons!
    """
    right, up, forward = _camera_basis(elevate_deg, azimuth_deg)
    px_per_ang = width_px / float(world_span_ang)
    oc = origin - center_ang
    ox, oy, oz = float(oc @ right), float(oc @ up), float(oc @ forward)

    # Pixel coordinates in camera frame
    xs = ((np.arange(width_px, dtype=np.float64) + 0.5) - 0.5 * width_px) / px_per_ang - ox
    ys = (0.5 * height_px - (np.arange(height_px, dtype=np.float64) + 0.5)) / px_per_ang - oy
    X, Y = np.meshgrid(xs, ys)
    r2 = X * X + Y * Y
    R2 = radius_ang * radius_ang
    inside = r2 <= R2
    cmap_hot = mpl.colormaps["inferno"]

    def _eval_shell(sign: float) -> np.ndarray:
        out = np.zeros((height_px, width_px, 4), dtype=np.float32)
        Z = sign * np.sqrt(np.maximum(R2 - r2, 0.0))
        # Rotate hit point from camera space back to world space
        wx = X * right[0] + Y * up[0] + Z * forward[0]
        wy = X * right[1] + Y * up[1] + Z * forward[1]
        wz = X * right[2] + Y * up[2] + Z * forward[2]
        # Keep only the upper hemisphere (wz >= 0) with anti-aliased edge
        edge_r = np.clip((radius_ang - np.sqrt(r2)) * px_per_ang + 0.65, 0.0, 1.0)
        edge_z = np.clip(wz * px_per_ang * 0.45 + 0.5, 0.0, 1.0)
        mask = inside & (wz >= -0.25)
        if not np.any(mask):
            return out

        ux = wx[mask] / radius_ang
        uy = wy[mask] / radius_ang
        uz = np.clip(wz[mask] / radius_ang, 0.0, 1.0)
        th = np.arccos(uz)
        ph = np.arctan2(uy, ux)

        # Authentic 4-fold fcc Cu(001) forward-focusing diffraction intensity map
        spot_001 = np.exp(-((th / np.deg2rad(10.5)) ** 2))
        spot_110 = 0.96 * np.exp(-(((th - np.deg2rad(45.0)) / np.deg2rad(9.5)) ** 2)) * (np.cos(2.0 * ph) ** 8)
        spot_111 = 0.58 * np.exp(-(((th - np.deg2rad(54.7)) / np.deg2rad(9.0)) ** 2)) * (np.sin(2.0 * ph) ** 6)
        spot_mid = 0.34 * np.exp(-(((th - np.deg2rad(27.0)) / np.deg2rad(7.2)) ** 2)) * (np.cos(2.0 * (ph - np.pi / 4)) ** 4)
        ring_diff = 0.14 * np.exp(-(((th - np.deg2rad(45.0)) / np.deg2rad(18.0)) ** 2))
        inten = np.clip(spot_001 + spot_110 + spot_111 + spot_mid + ring_diff, 0.0, 1.0)

        # Smooth glass-blue shell + glowing inferno hotspots
        hot_col = cmap_hot(0.24 + 0.74 * inten)[:, :3]
        glass_col = np.array([0.34, 0.64, 0.96], dtype=np.float64)[None, :]
        mix_w = np.clip((inten - 0.12) / 0.55, 0.0, 1.0)[:, None]
        col = glass_col * (1.0 - mix_w) + hot_col * mix_w

        # Fresnel rim glow + subtle studio reflection highlight on front glass shell
        nv = np.clip(np.abs(Z[mask]) / radius_ang, 0.0, 1.0)
        fresnel = np.power(1.0 - nv, 2.8)
        if sign > 0:
            col = col + 0.42 * fresnel[:, None] * np.array([0.62, 0.85, 1.00])[None, :]
            # Upper-left studio softbox reflection streak
            nx_c, ny_c, nz_c = X[mask] / radius_ang, Y[mask] / radius_ang, nv
            spec = np.power(np.clip(-0.42 * nx_c + 0.58 * ny_c + 0.69 * nz_c, 0.0, 1.0), 42.0)
            col = col + 0.55 * spec[:, None]
            al = (0.065 + 0.42 * np.power(inten, 1.15) + 0.28 * fresnel + 0.22 * spec)
        else:
            al = (0.055 + 0.34 * np.power(inten, 1.15) + 0.14 * fresnel)

        al = np.clip(al * edge_r[mask] * edge_z[mask], 0.0, 0.78)
        out[..., :3][mask] = np.clip(col, 0.0, 1.0).astype(np.float32)
        out[..., 3][mask] = al.astype(np.float32)
        return out

    return _eval_shell(-1.0), _eval_shell(+1.0)


def _draw_diffraction_dome(
    ax: Axes,
    proj_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    origin: np.ndarray,
    radius_ang: float,
    *,
    width_px: int = 920,
    height_px: int = 740,
    center_ang: np.ndarray | None = None,
    world_span_ang: float = 19.2,
    elevate_deg: float = 24.0,
    azimuth_deg: float = -52.0,
    zorder_back: float = 4.5,
    zorder_front: float = 12.0,
) -> None:
    """Draw a smooth ray-traced translucent 3D hemispherical photoelectron detection dome."""
    if center_ang is None:
        center_ang = np.zeros(3, dtype=np.float64)
    back_rgba, front_rgba = _render_diffraction_dome_rgba(
        width_px, height_px, origin, radius_ang, center_ang, world_span_ang, elevate_deg, azimuth_deg
    )
    ax.imshow(back_rgba, origin="upper", extent=(0, width_px, height_px, 0), interpolation="bilinear", zorder=zorder_back)
    ax.imshow(front_rgba, origin="upper", extent=(0, width_px, height_px, 0), interpolation="bilinear", zorder=zorder_front)

    # Crisp glowing equator rim
    phi_eq = np.linspace(0.0, 2.0 * np.pi, 140)
    eq_w = origin[None, :] + radius_ang * np.stack([np.cos(phi_eq), np.sin(phi_eq), np.zeros_like(phi_eq)], axis=1)
    ex, ey, ez = proj_fn(eq_w)
    z_med = float(np.median(ez))
    front = ez >= z_med
    ax.plot(np.where(front, ex, np.nan), np.where(front, ey, np.nan), color="#7DD3FC", lw=1.45, alpha=0.72, zorder=zorder_front + 0.2)
    ax.plot(np.where(~front, ex, np.nan), np.where(~front, ey, np.nan), color="#38BDF8", lw=0.95, ls="--", alpha=0.35, zorder=zorder_back + 0.2)

    # Parallel arcs (theta = 30, 60 deg)
    for th_deg in (30.0, 60.0):
        th_r = np.deg2rad(th_deg)
        ph = np.linspace(0.0, 2.0 * np.pi, 120)
        w = origin[None, :] + radius_ang * np.stack([np.sin(th_r) * np.cos(ph), np.sin(th_r) * np.sin(ph), np.full_like(ph, np.cos(th_r))], axis=1)
        px, py, pz = proj_fn(w)
        fr = pz >= float(np.median(pz))
        ax.plot(np.where(fr, px, np.nan), np.where(fr, py, np.nan), color="#E0F2FE", lw=0.75, ls="--", alpha=0.40, zorder=zorder_front + 0.2)
        ax.plot(np.where(~fr, px, np.nan), np.where(~fr, py, np.nan), color="#7DD3FC", lw=0.55, ls=":", alpha=0.20, zorder=zorder_back + 0.2)

    # Meridian arcs (phi = 0, 90, 180, 270 deg)
    th_m = np.linspace(0.0, 0.5 * np.pi, 60)
    for ph_deg in (0.0, 90.0, 180.0, 270.0):
        ph_r = np.deg2rad(ph_deg)
        w = origin[None, :] + radius_ang * np.stack([np.sin(th_m) * np.cos(ph_r), np.sin(th_m) * np.sin(ph_r), np.cos(th_m)], axis=1)
        px, py, pz = proj_fn(w)
        fr = pz >= z_med
        ax.plot(np.where(fr, px, np.nan), np.where(fr, py, np.nan), color="#E0F2FE", lw=0.75, ls="--", alpha=0.38, zorder=zorder_front + 0.2)
        ax.plot(np.where(~fr, px, np.nan), np.where(~fr, py, np.nan), color="#7DD3FC", lw=0.55, ls=":", alpha=0.18, zorder=zorder_back + 0.2)


def _draw_analyzer_cone(
    ax: Axes,
    proj_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    apex_world: np.ndarray,
    khat_world: np.ndarray,
    cone_len: float = 2.6,
    r_front: float = 0.36,
    r_back: float = 1.05,
    zorder: float = 17.0,
) -> None:
    """Draw a sleek metallic 3D hemispherical electron analyzer snout aimed along ``khat_world``."""
    u = khat_world / np.linalg.norm(khat_world)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    p_f = apex_world
    p_b = apex_world + cone_len * u
    phi = np.linspace(0.0, 2.0 * np.pi, 48)
    ring_f = p_f[None, :] + r_front * (np.cos(phi)[:, None] * e1[None, :] + np.sin(phi)[:, None] * e2[None, :])
    ring_b = p_b[None, :] + r_back * (np.cos(phi)[:, None] * e1[None, :] + np.sin(phi)[:, None] * e2[None, :])
    fx, fy, fz = proj_fn(ring_f)
    bx, by, bz = proj_fn(ring_b)

    # Metallic conical body strips shaded by normal
    for k in range(len(phi) - 1):
        mid_n = np.cos(0.5 * (phi[k] + phi[k + 1])) * e1 + np.sin(0.5 * (phi[k] + phi[k + 1])) * e2
        shade = 0.35 + 0.55 * float(np.clip(np.dot(mid_n, np.array([-0.4, 0.6, 0.7])), 0.0, 1.0))
        col = (0.12 + 0.25 * shade, 0.22 + 0.34 * shade, 0.38 + 0.40 * shade)
        quad = np.array([[fx[k], fy[k]], [fx[k + 1], fy[k + 1]], [bx[k + 1], by[k + 1]], [bx[k], by[k]]])
        ax.add_patch(Polygon(quad, closed=True, facecolor=col, edgecolor=col, lw=0.4, zorder=zorder))

    # Glowing golden entrance aperture ring + dark interior throat
    ax.add_patch(Polygon(np.stack([fx, fy], axis=1), closed=True, facecolor="#0B1220", edgecolor="#FBBF24", lw=2.0, zorder=zorder + 0.4))
    ax.plot(bx, by, color="#93C5FD", lw=1.2, alpha=0.85, zorder=zorder + 0.5)
    # Lens ring detail
    p_mid = p_f + 0.42 * cone_len * u
    r_mid = r_front + 0.42 * (r_back - r_front)
    ring_m = p_mid[None, :] + r_mid * (np.cos(phi)[:, None] * e1[None, :] + np.sin(phi)[:, None] * e2[None, :])
    mx, my, _ = proj_fn(ring_m)
    ax.plot(mx, my, color="#E2E8F0", lw=0.9, alpha=0.55, zorder=zorder + 0.3)

    # Label positioned cleanly beside the analyzer body
    cx, cy, _ = proj_fn(p_b + 0.45 * u)
    ax.text(
        float(cx),
        float(cy) + 6.0,
        "Hemispherical\nAnalyzer",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#F8FAFC",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#0F172A", "edgecolor": "#FBBF24", "lw": 0.9, "alpha": 0.88},
        zorder=zorder + 1.0,
    )


def draw_ped_experiment_hero(
    figsize: tuple[float, float] = (14.5, 6.2),
    *,
    save_path: str | Path | None = None,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Draw the textbook hero Figure 1: a real-life 3D PED experiment + atomic-scale zoom.

    Panel (a) shows an ordered 4-layer fcc Cu(001) crystal slab (``a = 3.615 Å``)
    rendered via the pure-NumPy VESTA Phong ray-caster on a brushed-steel sample
    plate, an incoming synchrotron X-ray beam with polarization vector, a
    translucent 3D hemispherical photoelectron detection dome painted with a
    realistic 4-fold diffraction hotspot pattern, and a 3D hemispherical analyzer
    cone with labeled ``theta`` and ``phi`` angles.

    Panel (b) zooms into the top three ordered fcc Cu(001) layers around the
    glowing gold subsurface emitter ``E`` (Layer 2), showing outgoing spherical
    wave crests, direct wave ``psi_0``, single-scattered wave ``psi_1`` with the
    path-difference bracket ``Delta = R(1 - cos alpha)``, double-scattered wave
    ``psi_2``, and the vacuum-crystal inner-potential step ``V_0``.
    """
    fig = plt.figure(figsize=figsize, facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.14, 1.0], wspace=0.105, figure=fig)
    ax_exp = fig.add_subplot(gs[0])
    ax_zoom = fig.add_subplot(gs[1])

    # =========================================================================
    # PANEL (a): 3D Photoelectron Diffraction Experiment on fcc Cu(001)
    # =========================================================================
    a_cu = 3.615
    pos_slab, spec_slab, em_idx = _build_fcc_cu001_slab(a_ang=a_cu, n_layers=4)
    d_nn = a_cu / np.sqrt(2.0)

    w_px, h_px = 920, 740
    elev_a, azim_a = 24.0, -52.0
    slab_center = np.array([0.0, 0.0, 0.65])
    world_span_a = 19.6
    rgba_slab, proj_fn = render_vesta_cluster(
        pos_slab,
        spec_slab,
        emitter_idx=em_idx,
        bond_cutoff_ang=d_nn * 1.06,
        elevate=elev_a,
        azimuth=azim_a,
        width_px=w_px,
        height_px=h_px,
        radius_scale=0.44,
        bond_radius_ang=0.088,
        bg_color=None,
        unit_cell_bounds=((-1.5 * d_nn, -1.5 * d_nn, -1.5 * a_cu), (1.5 * d_nn, 1.5 * d_nn, 0.0)),
        unit_cell_color="#64748B",
        center_ang=slab_center,
        world_span_ang=world_span_a,
        show_emitter_halo=True,
        depth_cue=0.16,
    )

    # Rich dark-slate vacuum-chamber backdrop with subtle radial spotlight
    yy, xx = np.mgrid[0:h_px, 0:w_px]
    rr = np.hypot((xx - 0.48 * w_px) / (0.62 * w_px), (yy - 0.56 * h_px) / (0.65 * h_px))
    vign = np.clip(1.0 - 0.55 * rr * rr, 0.42, 1.0)
    bg_dark = np.zeros((h_px, w_px, 3), dtype=np.float32)
    bg_dark[..., 0] = 0.075 + 0.085 * vign
    bg_dark[..., 1] = 0.115 + 0.125 * vign
    bg_dark[..., 2] = 0.205 + 0.165 * vign
    ax_exp.imshow(bg_dark, origin="upper", extent=(0, w_px, h_px, 0), zorder=0)

    # Brushed-steel sample plate right under Layer 4
    _draw_brushed_sample_plate(ax_exp, proj_fn, half_xy=2.15 * d_nn, z_top=-1.5 * a_cu - 0.52, thickness=0.62)

    # Back/front smooth ray-traced translucent 3D hemispherical photoelectron detection dome
    dome_origin = np.array([0.0, 0.0, 0.42])
    dome_r = 5.65
    _draw_diffraction_dome(
        ax_exp,
        proj_fn,
        dome_origin,
        dome_r,
        width_px=w_px,
        height_px=h_px,
        center_ang=slab_center,
        world_span_ang=world_span_a,
        elevate_deg=elev_a,
        azimuth_deg=azim_a,
        zorder_back=4.5,
        zorder_front=12.0,
    )

    # Composite the VESTA ray-cast fcc Cu(001) crystal slab right between back and front dome shells
    ax_exp.imshow(rgba_slab, origin="upper", extent=(0, w_px, h_px, 0), interpolation="bilinear", zorder=8.0)

    # Emitter and crystallographic axes in pixel coords
    em_w = pos_slab[em_idx]
    em_x, em_y, _ = proj_fn(em_w)

    # Surface normal z-hat
    z_top_w = np.array([em_w[0], em_w[1], 6.45])
    zt_x, zt_y, _ = proj_fn(z_top_w)
    ax_exp.plot([em_x, zt_x], [em_y, zt_y], color="#E2E8F0", lw=1.35, ls="--", alpha=0.88, zorder=13.5)
    ax_exp.text(float(zt_x) - 10, float(zt_y) - 6, r"$\hat{\mathbf{z}}$ (normal)", color="#E2E8F0", fontsize=8.8, fontweight="bold", ha="right", va="bottom", zorder=20)

    # Emission wavevector k along (theta = 38 deg, phi = 28 deg)
    th_e = np.deg2rad(38.0)
    ph_e = np.deg2rad(28.0)
    khat = np.array([np.sin(th_e) * np.cos(ph_e), np.sin(th_e) * np.sin(ph_e), np.cos(th_e)])
    k_dome_w = dome_origin + dome_r * khat
    k_end_w = dome_origin + (dome_r + 1.15) * khat
    kd_x, kd_y, _ = proj_fn(k_dome_w)
    ke_x, ke_y, _ = proj_fn(k_end_w)

    # Outgoing photoelectron beam vector k
    ax_exp.annotate(
        "",
        xy=(float(ke_x), float(ke_y)),
        xytext=(float(em_x), float(em_y)),
        arrowprops={"arrowstyle": "-|>", "color": "#FDE047", "lw": 2.4, "mutation_scale": 14},
        zorder=15.0,
    )
    k_lbl_x, k_lbl_y, _ = proj_fn(dome_origin + 0.62 * dome_r * khat)
    ax_exp.text(float(k_lbl_x) + 12, float(k_lbl_y) + 16, r"$\mathbf{k}$ ($e^-$)", color="#FDE047", fontsize=9.8, fontweight="bold", zorder=21,
                path_effects=[pe.withStroke(linewidth=2.4, foreground="#0F172A")])

    # Polar angle arc theta (between +z and k)
    ts = np.linspace(0.0, th_e, 28)
    arc_th_w = em_w[None, :] + 2.75 * np.stack([np.sin(ts) * np.cos(ph_e), np.sin(ts) * np.sin(ph_e), np.cos(ts)], axis=1)
    atx, aty, _ = proj_fn(arc_th_w)
    ax_exp.plot(atx, aty, color="#FDE047", lw=1.7, zorder=15.5)
    t_mid_x, t_mid_y, _ = proj_fn(em_w + 3.25 * np.array([np.sin(0.5 * th_e) * np.cos(ph_e), np.sin(0.5 * th_e) * np.sin(ph_e), np.cos(0.5 * th_e)]))
    ax_exp.text(float(t_mid_x) + 2, float(t_mid_y), r"$\theta$", color="#FDE047", fontsize=11.0, fontweight="bold", ha="center", va="center", zorder=21,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="#0F172A")])

    # Azimuthal projection onto sample surface + phi angle arc
    proj_xy_w = np.array([dome_origin[0] + dome_r * np.sin(th_e) * np.cos(ph_e), dome_origin[1] + dome_r * np.sin(th_e) * np.sin(ph_e), 0.35])
    pxy_x, pxy_y, _ = proj_fn(proj_xy_w)
    ox0, oy0, _ = proj_fn(dome_origin)
    ref_x_w = dome_origin + np.array([4.0, 0.0, 0.0])
    rx0, ry0, _ = proj_fn(ref_x_w)
    ax_exp.plot([kd_x, pxy_x], [kd_y, pxy_y], color="#94A3B8", lw=1.0, ls=":", zorder=14.0)
    ax_exp.plot([ox0, pxy_x], [oy0, pxy_y], color="#38BDF8", lw=1.2, ls="--", zorder=14.0)
    ax_exp.plot([ox0, rx0], [oy0, ry0], color="#94A3B8", lw=1.0, ls="--", zorder=14.0)
    ps = np.linspace(0.0, ph_e, 24)
    arc_ph_w = dome_origin[None, :] + 2.55 * np.stack([np.cos(ps), np.sin(ps), np.zeros_like(ps)], axis=1)
    apx, apy, _ = proj_fn(arc_ph_w)
    ax_exp.plot(apx, apy, color="#38BDF8", lw=1.7, zorder=15.0)
    p_mid_x, p_mid_y, _ = proj_fn(dome_origin + 3.05 * np.array([np.cos(0.5 * ph_e), np.sin(0.5 * ph_e), 0.0]))
    ax_exp.text(float(p_mid_x) + 12, float(p_mid_y) + 2, r"$\phi$", color="#38BDF8", fontsize=11.0, fontweight="bold", ha="center", va="center", zorder=21,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="#0F172A")])

    # 3D Hemispherical Electron Analyzer Cone outside dome
    _draw_analyzer_cone(ax_exp, proj_fn, k_end_w, khat, cone_len=2.15, r_front=0.36, r_back=0.95, zorder=17.0)

    # Synchrotron X-ray photon beam (cyan-glow wavy beam) + polarization vector epsilon-hat
    photon_start_w = np.array([-7.6, -2.5, 4.9])
    ps_x, ps_y, _ = proj_fn(photon_start_w)
    # Build wavy beam directly in screen coordinates for uniform visual wavelength
    _draw_wavy_arrow(
        ax_exp,
        (float(ps_x), float(ps_y)),
        (float(em_x) - 10, float(em_y) - 8),
        amplitude=10.5,
        wavelengths=6.0,
        color="#22D3EE",
        lw=2.2,
        glow=True,
        zorder=16,
    )
    beam_mid = np.array([float(ps_x), float(ps_y)]) + 0.36 * (np.array([float(em_x), float(em_y)]) - np.array([float(ps_x), float(ps_y)]))
    ax_exp.text(
        beam_mid[0] + 18,
        beam_mid[1] - 46,
        "Synchrotron X-ray\n" + r"beam ($h\nu$)",
        color="#67E8F9",
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        zorder=21,
        path_effects=[pe.withStroke(linewidth=2.4, foreground="#0F172A")],
    )
    # Polarization double-arrow perpendicular to beam direction (clear of beam label)
    bvec = np.array([float(em_x) - float(ps_x), float(em_y) - float(ps_y)])
    bnorm = np.array([-bvec[1], bvec[0]]) / max(float(np.linalg.norm(bvec)), 1e-6)
    p_base = np.array([float(ps_x), float(ps_y)]) + 0.22 * bvec
    e_a = p_base - 32.0 * bnorm
    e_b = p_base + 32.0 * bnorm
    ax_exp.annotate(
        "",
        xy=(float(e_b[0]), float(e_b[1])),
        xytext=(float(e_a[0]), float(e_a[1])),
        arrowprops={"arrowstyle": "<->", "color": "#FB923C", "lw": 2.1, "mutation_scale": 11},
        zorder=18,
    )
    ax_exp.text(float(e_a[0]) - 6, float(e_a[1]) + 10, r"$\hat{\boldsymbol{\varepsilon}}$", color="#FDBA74", fontsize=11.5, fontweight="bold", ha="right", va="center", zorder=21,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="#0F172A")])

    # Slab material badge + corner crystallographic triad
    ax_exp.text(
        w_px - 22,
        h_px - 20,
        "fcc Cu(001) · 4 layers · 50 atoms\n" + "$a = 3.615$ Å · 4-fold diffraction dome",
        ha="right",
        va="bottom",
        fontsize=7.9,
        color="#E2E8F0",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#0F172A", "edgecolor": "#475569", "alpha": 0.88},
        zorder=22,
    )
    right_a, up_a, fwd_a = _camera_basis(elev_a, azim_a)
    _draw_axis_triad_overlay(ax_exp, right_a, up_a, fwd_a, origin=(0.085, 0.115), length=0.072, dark_bg=True)

    # Dashed golden zoom callout box around emitter & top-layer neighbors
    box_w = 152.0
    box_h = 112.0
    bx0 = float(em_x) - 0.50 * box_w
    by0 = float(em_y) - 0.58 * box_h
    callout = FancyBboxPatch(
        (bx0, by0),
        box_w,
        box_h,
        boxstyle="round,pad=0.0,rounding_size=8.0",
        facecolor="#FDE047",
        edgecolor="#FBBF24",
        lw=1.8,
        ls="--",
        alpha=0.10,
        zorder=18.5,
    )
    ax_exp.add_patch(callout)
    callout_border = FancyBboxPatch(
        (bx0, by0),
        box_w,
        box_h,
        boxstyle="round,pad=0.0,rounding_size=8.0",
        facecolor="none",
        edgecolor="#FBBF24",
        lw=1.8,
        ls="--",
        zorder=19.0,
    )
    ax_exp.add_patch(callout_border)

    ax_exp.set_xlim(0, w_px)
    ax_exp.set_ylim(h_px, 0)
    ax_exp.set_aspect("equal", adjustable="box")
    ax_exp.set_xticks([])
    ax_exp.set_yticks([])
    for sp in ax_exp.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.1)
    ax_exp.set_title("(a) 3D Photoelectron Diffraction Experiment — fcc Cu(001)", fontsize=10.3, fontweight="bold", color=PALETTE["navy"], pad=9)

    # =========================================================================
    # PANEL (b): Atomic-Scale Surface Zoom — Top 3 fcc Cu(001) Layers
    # =========================================================================
    # Build a crisp ordered 3-layer cross-section along [110] (exact ABAB fcc stacking!)
    # Layer 1 (top surface): z = 0.0
    # Layer 2 (emitter layer): z = -a/2 = -1.8075 Å
    # Layer 3 (bulk): z = -a = -3.615 Å
    z1, z2, z3 = 0.0, -0.5 * a_cu, -a_cu
    zoom_pts = []
    # x along [110] with spacing d_nn = 2.556 Å, slight depth row behind for real 3D perspective feel
    for y_row in (0.0, -d_nn):
        for x_idx in (-2, -1, 0, 1, 2):
            zoom_pts.append((x_idx * d_nn, y_row, z1))
            zoom_pts.append(((x_idx + 0.5) * d_nn, y_row, z2))
            zoom_pts.append((x_idx * d_nn, y_row, z3))
    zoom_arr = np.asarray(zoom_pts, dtype=np.float64)
    # Trim excess shifted atoms to keep a crisp balanced cross-section
    keep = (zoom_arr[:, 0] >= -2.15 * d_nn) & (zoom_arr[:, 0] <= 2.15 * d_nn)
    zoom_arr = zoom_arr[keep]
    # Subsurface emitter E in Layer 2, front row near x = -0.5 * d_nn
    e_target = np.array([-0.5 * d_nn, 0.0, z2])
    e_idx_z = int(np.argmin(np.linalg.norm(zoom_arr - e_target[None, :], axis=1)))
    s1_target = np.array([0.0, 0.0, z1])
    s1_idx_z = int(np.argmin(np.linalg.norm(zoom_arr - s1_target[None, :], axis=1)))
    s2_target = np.array([d_nn, 0.0, z1])
    s2_idx_z = int(np.argmin(np.linalg.norm(zoom_arr - s2_target[None, :], axis=1)))

    # Set up clean data coordinates in Ångström so every physics arc/bracket is exact
    ax_zoom.set_xlim(-5.9, 6.2)
    ax_zoom.set_ylim(-4.65, 5.15)
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.set_facecolor("#F8FAFC")
    ax_zoom.grid(False)
    ax_zoom.set_xticks([])
    ax_zoom.set_yticks([])

    # Background bands: vacuum above surface plane, subtle blue-slate inside crystal
    z_surf_vis = 0.62
    ax_zoom.add_patch(Rectangle((-5.9, z_surf_vis), 12.1, 5.15 - z_surf_vis, facecolor="#F8FAFC", edgecolor="none", zorder=0))
    ax_zoom.add_patch(Rectangle((-5.9, -4.65), 12.1, z_surf_vis + 4.65, facecolor="#E0ECFA", edgecolor="none", alpha=0.58, zorder=0))
    ax_zoom.axhline(z_surf_vis, color=PALETTE["navy"], lw=1.6, ls="-", alpha=0.85, zorder=2)

    # Layer depth guide lines & labels (using clean Unicode Å for Matplotlib stix mathtext)
    for ly, lbl in ((z1, "Layer 1 (z = 0)"), (z2, "Layer 2 (−1.81 Å)"), (z3, "Layer 3 (−3.62 Å)")):
        ax_zoom.axhline(ly, color=PALETTE["slate"], lw=0.85, ls=":", alpha=0.45, zorder=1)
        ax_zoom.text(5.95, ly, lbl, ha="right", va="center", fontsize=7.6, color=PALETTE["slate"], fontweight="bold",
                     bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.82}, zorder=14)

    # Vacuum vs Crystal inner-potential V0 step callout cleanly placed in upper-left vacuum band
    ax_zoom.text(-5.65, 4.78, "Vacuum  ($V = 0$,  $E$)", ha="left", va="top", fontsize=8.4, fontweight="bold", color=PALETTE["navy"], zorder=12)
    ax_zoom.text(-5.65, -0.78, "Crystal  ($V = -V_0$)", ha="left", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                 bbox={"boxstyle": "round,pad=0.14", "facecolor": "#E0ECFA", "edgecolor": "none", "alpha": 0.85}, zorder=12)
    # Mini V0 potential-step glyph hovering cleanly above surface
    ax_zoom.plot([-5.45, -4.85, -4.85, -4.18], [2.25, 2.25, 1.05, 1.05], color=PALETTE["navy"], lw=1.7, zorder=11)
    ax_zoom.annotate("", xy=(-4.52, 2.25), xytext=(-4.52, 1.05), arrowprops={"arrowstyle": "<->", "color": PALETTE["amber"], "lw": 1.4, "mutation_scale": 9}, zorder=12)
    ax_zoom.text(-4.40, 1.65, r"$V_0$", color=PALETTE["amber"], fontsize=8.8, fontweight="bold", va="center", zorder=12)

    # Render actual VESTA ray-shaded copper atoms for the 3-layer cross-section
    # Use subtle front/back depth ordering by y_row so rear row peeks out authentically!
    atom_draw_order = sorted(range(len(zoom_arr)), key=lambda i: zoom_arr[i, 1])
    # Faint interatomic bond rods between front-row nearest neighbors
    front_idx = [i for i in range(len(zoom_arr)) if abs(zoom_arr[i, 1]) < 0.1]
    for a_i in range(len(front_idx)):
        for b_i in range(a_i + 1, len(front_idx)):
            ia, ib = front_idx[a_i], front_idx[b_i]
            pa, pb = zoom_arr[ia, [0, 2]], zoom_arr[ib, [0, 2]]
            if np.linalg.norm(pa - pb) <= d_nn * 1.12:
                ax_zoom.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#7C4A2D", lw=2.4, alpha=0.28, zorder=3)

    for i in atom_draw_order:
        ax_p, ay_p = float(zoom_arr[i, 0]), float(zoom_arr[i, 2])
        is_back = zoom_arr[i, 1] < -0.5
        if is_back:
            _place_atom_sprite(ax_zoom, (ax_p + 0.34, ay_p + 0.28), 0.44, "#9A6B4F", alpha=0.34, metallic=0.65, shininess=50.0, zorder=2, size_px=96)
        elif i == e_idx_z:
            continue  # draw E on top with golden glow
        elif i == s1_idx_z:
            continue  # draw S1 on top with crisp highlight label
        elif i == s2_idx_z:
            continue  # draw S2 on top with crisp highlight label
        else:
            _place_atom_sprite(ax_zoom, (ax_p, ay_p), 0.56, "Cu", alpha=0.92, zorder=4, size_px=128)

    em_2d = zoom_arr[e_idx_z, [0, 2]]
    s1_2d = zoom_arr[s1_idx_z, [0, 2]]
    s2_2d = zoom_arr[s2_idx_z, [0, 2]]

    # Concentric outgoing spherical wave crests from emitter E (teal arcs)
    for r_w, al in ((1.05, 0.72), (1.85, 0.58), (2.65, 0.44), (3.45, 0.30)):
        ax_zoom.add_patch(Arc(tuple(em_2d), 2 * r_w, 2 * r_w, theta1=5.0, theta2=135.0, color=PALETTE["teal"], lw=1.25, ls=(0, (4, 3)), alpha=al, zorder=5))
    # Scattered wave crests from S1 (amber arcs)
    for r_w, al in ((0.92, 0.70), (1.62, 0.50), (2.32, 0.32)):
        ax_zoom.add_patch(Arc(tuple(s1_2d), 2 * r_w, 2 * r_w, theta1=5.0, theta2=120.0, color=PALETTE["amber"], lw=1.15, ls=(0, (3, 2.5)), alpha=al, zorder=5))

    # Direct wave psi_0 along emission vector k (theta = 36 deg)
    th_z = np.deg2rad(36.0)
    khat_2d = np.array([np.sin(th_z), np.cos(th_z)])
    # Subtle refraction kink at the vacuum-crystal interface
    k_int_2d = np.array([np.sin(np.deg2rad(31.0)), np.cos(np.deg2rad(31.0))])
    t_surf = (z_surf_vis - em_2d[1]) / k_int_2d[1]
    p_surf = em_2d + t_surf * k_int_2d
    p_dir_end = p_surf + 3.65 * khat_2d
    ax_zoom.plot([em_2d[0], p_surf[0]], [em_2d[1], p_surf[1]], color=PALETTE["navy"], lw=2.3, zorder=7)
    ax_zoom.annotate("", xy=tuple(p_dir_end), xytext=tuple(p_surf), arrowprops={"arrowstyle": "-|>", "color": PALETTE["navy"], "lw": 2.4, "mutation_scale": 14}, zorder=7)
    ax_zoom.text(p_dir_end[0] - 0.25, p_dir_end[1] + 0.16, r"$\psi_0$ ($\mathbf{k}$)", color=PALETTE["navy"], fontsize=9.8, fontweight="bold", ha="right", va="bottom", zorder=13)

    # Single-scattered path psi_1: E -> S1 -> detector
    r_es1 = s1_2d - em_2d
    u_es1 = r_es1 / np.linalg.norm(r_es1)
    ax_zoom.annotate("", xy=tuple(s1_2d - 0.56 * u_es1), xytext=tuple(em_2d + 0.58 * u_es1), arrowprops={"arrowstyle": "-|>", "color": PALETTE["teal"], "lw": 2.2, "mutation_scale": 13}, zorder=7)
    p_s1_end = s1_2d + 3.65 * khat_2d
    ax_zoom.annotate("", xy=tuple(p_s1_end), xytext=tuple(s1_2d + 0.56 * khat_2d), arrowprops={"arrowstyle": "-|>", "color": PALETTE["teal"], "lw": 2.3, "mutation_scale": 14}, zorder=7)
    ax_zoom.text(p_s1_end[0] + 0.18, p_s1_end[1] - 0.14, r"$\psi_1$ (SS)", color=PALETTE["teal"], fontsize=9.4, fontweight="bold", ha="left", va="center", zorder=13)

    # Double-scattered path psi_2: E -> S1 -> S2 -> detector
    r_s12 = s2_2d - s1_2d
    u_s12 = r_s12 / np.linalg.norm(r_s12)
    ax_zoom.annotate("", xy=tuple(s2_2d - 0.56 * u_s12), xytext=tuple(s1_2d + 0.56 * u_s12), arrowprops={"arrowstyle": "-|>", "color": PALETTE["amber"], "lw": 2.2, "mutation_scale": 13}, zorder=7)
    p_s2_end = s2_2d + 3.55 * khat_2d
    ax_zoom.annotate("", xy=tuple(p_s2_end), xytext=tuple(s2_2d + 0.56 * khat_2d), arrowprops={"arrowstyle": "-|>", "color": PALETTE["amber"], "lw": 2.3, "mutation_scale": 14}, zorder=7)
    ax_zoom.text(p_s2_end[0] + 0.10, p_s2_end[1] + 0.12, r"$\psi_2$ (MS)", color=PALETTE["amber"], fontsize=9.8, fontweight="bold", ha="left", va="bottom", zorder=13)

    # Path-difference projection & bracket Delta = R(1 - cos alpha)
    proj_len = float(np.dot(s1_2d - em_2d, khat_2d))
    proj_pt = em_2d + proj_len * khat_2d
    ax_zoom.plot([s1_2d[0], proj_pt[0]], [s1_2d[1], proj_pt[1]], color=PALETTE["slate"], lw=1.2, ls=":", zorder=6)
    ax_zoom.annotate(
        r"$\Delta = R(1 - \cos\alpha)$",
        xy=(0.5 * (em_2d[0] + proj_pt[0]), 0.5 * (em_2d[1] + proj_pt[1]) + 0.12),
        xytext=(-2.45, 2.55),
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["navy"],
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": PALETTE["navy"], "lw": 0.9, "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 1.1, "connectionstyle": "arc3,rad=0.14"},
        zorder=15,
    )

    # Key focal atoms drawn on top with glossy VESTA spheres
    _place_atom_sprite(ax_zoom, tuple(em_2d), 0.62, "Au", label="E", text_color=PALETTE["navy"], fontsize=11.0, glow=True, glow_color="#F59E0B", zorder=10, size_px=144)
    _place_atom_sprite(ax_zoom, tuple(s1_2d), 0.58, "#0E7C7B", label=r"$S_1$", text_color="white", fontsize=9.8, metallic=0.55, shininess=72.0, zorder=10, size_px=128)
    _place_atom_sprite(ax_zoom, tuple(s2_2d), 0.58, "#D97706", label=r"$S_2$", text_color="white", fontsize=9.8, metallic=0.65, shininess=74.0, zorder=10, size_px=128)

    # Formula strip at bottom
    ax_zoom.text(
        0.15,
        -4.32,
        r"Total wave:  $\psi(\mathbf{k}) = \psi_0 + \psi_1 + \psi_2 + \cdots$     $\Rightarrow$     $I(\theta, \phi) \propto |\psi(\mathbf{k})|^2$",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#94A3B8", "lw": 1.0, "alpha": 0.95},
        zorder=15,
    )

    for sp in ax_zoom.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#94A3B8")
        sp.set_linewidth(1.0)
    ax_zoom.set_title("(b) Atomic-Scale Zoom — Top 3 fcc Cu(001) Layers", fontsize=10.3, fontweight="bold", color=PALETTE["navy"], pad=9)

    # Connect callout frame in Panel (a) right edge to Panel (b) left edge across the figure
    fig.canvas.draw()
    for y_frac in (by0, by0 + box_h):
        pt_a = (bx0 + box_w, y_frac)
        pt_b = (-5.9, 4.9 if y_frac == by0 else -4.35)
        pa_fig = fig.transFigure.inverted().transform(ax_exp.transData.transform(pt_a))
        pb_fig = fig.transFigure.inverted().transform(ax_zoom.transData.transform(pt_b))
        conn = FancyArrowPatch(
            posA=pa_fig,
            posB=pb_fig,
            transform=fig.transFigure,
            arrowstyle="-",
            color="#D97706",
            lw=1.4,
            ls="--",
            alpha=0.82,
            zorder=30,
        )
        fig.add_artist(conn)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")

    return fig, (ax_exp, ax_zoom)


# ---------------------------------------------------------------------------
# Upgraded textbooks schematics with VESTA ray-shaded metallic atoms
# ---------------------------------------------------------------------------


def draw_photoemission_schematic(
    ax: Axes | None = None,
    *,
    theta_deg: float = 38.0,
    show_title: bool = True,
) -> Axes:
    """Draw a labeled textbook diagram of core-level photoelectron diffraction.

    Shows an incoming photon ejecting a spherical photoelectron wave from a
    metallic gold emitter inside an ordered fcc Cu(001) surface lattice,
    scattering off a neighboring glossy metallic atom, and interfering with
    the direct wave at a detector at polar angle ``theta_deg``.
    """
    ax = _setup_schematic_axes(ax, figsize=(8.2, 5.2), xlim=(-0.4, 9.8), ylim=(-0.6, 6.2))

    # Crystal surface slab shading (ordered fcc Cu(001) atomic layers)
    slab = Rectangle((-0.2, -0.45), 9.8, 2.05, facecolor="#DCE8F8", edgecolor="none", alpha=0.68, zorder=0)
    ax.add_patch(slab)
    ax.plot([-0.2, 9.6], [1.60, 1.60], color=PALETTE["navy"], lw=1.4, linestyle="-", alpha=0.72, zorder=1)
    ax.axhline(0.95, color=PALETTE["slate"], lw=0.7, ls=":", alpha=0.40, zorder=1)
    ax.axhline(0.18, color=PALETTE["slate"], lw=0.7, ls=":", alpha=0.40, zorder=1)
    ax.text(0.05, 1.72, "Cu(001) surface plane", fontsize=8.3, color=PALETTE["slate"], style="italic")

    emitter = np.array([2.5, 0.95])
    scatterer = np.array([5.1, 2.05])
    theta = np.deg2rad(theta_deg)
    khat = np.array([np.sin(theta), np.cos(theta)])

    # Ordered copper background lattice layers (glossy VESTA spheres, zero flat dots!)
    for bx in (0.65, 4.35, 6.20, 8.05):
        _place_atom_sprite(ax, (bx, 0.95), 0.30, "Cu", alpha=0.58, zorder=2, size_px=96)
    for bx in (1.58, 3.42, 5.28, 7.12, 8.95):
        _place_atom_sprite(ax, (bx, 0.18), 0.29, "Cu", alpha=0.42, zorder=1.5, size_px=96)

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
        2.32,
        2.54,
        "Outgoing\nspherical wave",
        fontsize=8.0,
        color=PALETTE["teal"],
        ha="right",
        va="center",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": PALETTE["soft_bg"], "edgecolor": "none", "alpha": 0.90},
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
        xy=scatterer - 0.41 * r_hat,
        xytext=emitter + 0.44 * r_hat,
        arrowprops={"arrowstyle": "-|>", "color": PALETTE["teal"], "lw": 2.0, "mutation_scale": 13},
        zorder=6,
    )
    mid_r = 0.5 * (emitter + scatterer)
    ax.text(mid_r[0] + 0.14, mid_r[1] - 0.46, r"Distance $R$", color=PALETTE["teal"], fontsize=9.0, fontweight="bold", ha="center")

    # Scattered wave arrow parallel to k_hat
    scat_end = scatterer + 3.35 * khat
    ax.annotate(
        "",
        xy=scat_end,
        xytext=scatterer + 0.42 * khat,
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
        xytext=(5.25, 4.18),
        fontsize=8.3,
        color=PALETTE["slate"],
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
        zorder=10,
    )

    # Glossy VESTA ray-shaded emitter & scatterer atoms on top
    _place_atom_sprite(ax, tuple(emitter), 0.42, "Au", label="E", text_color=PALETTE["navy"], fontsize=11.0, glow=True, glow_color="#F59E0B", zorder=8)
    ax.text(emitter[0], emitter[1] - 0.78, "Core emitter", fontsize=9.0, fontweight="bold", color=PALETTE["navy"], ha="center",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#DCE8F8", "edgecolor": "none", "alpha": 0.85}, zorder=9)
    _place_atom_sprite(ax, tuple(scatterer), 0.39, "O", label="S", text_color="white", fontsize=10.8, metallic=0.35, shininess=76.0, zorder=8)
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

    k_in = k * 1.35
    eps = 1e-4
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

    Uses glossy VESTA ray-shaded metallic atomic spheres inside ordered
    Cu(001) lattice hints to highlight direct emission (n = 0), single
    scattering (n = 1), and double scattering along a forward-focusing chain (n = 2).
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
            "atoms": [(0.95, 1.05, "Au", PALETTE["navy"], "E", True)],
            "bg_lattice": [(1.85, 1.05), (2.75, 1.05), (1.40, 1.68), (2.30, 1.68)],
            "arrows": [((0.95, 1.05), (2.95, 2.38), PALETTE["navy"])],
            "detector": (3.12, 2.50),
        },
        {
            "x0": 4.15,
            "color": PALETTE["teal"],
            "header": r"$n = 1$ : Single Scattering",
            "formula": r"$\psi_1 = G\,t_1\,\psi_0$",
            "caption": "Two-path interference\n(first diffraction fringes)",
            "atoms": [
                (0.75, 1.05, "Au", PALETTE["navy"], "E", True),
                (2.15, 1.48, "#0E7C7B", "white", r"$S_1$", False),
            ],
            "bg_lattice": [(1.48, 1.05), (2.90, 1.05), (1.28, 1.72)],
            "arrows": [
                ((0.75, 1.05), (2.15, 1.48), PALETTE["teal"]),
                ((2.15, 1.48), (2.95, 2.38), PALETTE["teal"]),
            ],
            "detector": (3.12, 2.50),
        },
        {
            "x0": 8.30,
            "color": PALETTE["amber"],
            "header": r"$n = 2$ : Double Scattering",
            "formula": r"$\psi_2 = G\,t_2\,G\,t_1\,\psi_0$",
            "caption": "Forward-focusing chain\n(defocusing & strong peaks)",
            "atoms": [
                (0.62, 1.02, "Au", PALETTE["navy"], "E", True),
                (1.48, 1.54, "#0E7C7B", "white", r"$S_1$", False),
                (2.30, 2.04, "#D97706", "white", r"$S_2$", False),
            ],
            "bg_lattice": [(1.52, 1.02), (2.42, 1.02), (2.78, 1.48)],
            "arrows": [
                ((0.62, 1.02), (1.48, 1.54), PALETTE["amber"]),
                ((1.48, 1.54), (2.30, 2.04), PALETTE["amber"]),
                ((2.30, 2.04), (3.16, 2.54), PALETTE["amber"]),
            ],
            "detector": (3.16, 2.54),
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

        # Subtle crystalline layer shading inside each card
        ax.add_patch(Rectangle((x0 + 0.08, 0.80), card_w - 0.16, 1.25, facecolor="#DCE8F8", edgecolor="none", alpha=0.45, zorder=1.5))
        ax.plot([x0 + 0.08, x0 + card_w - 0.08], [2.05, 2.05], color=PALETTE["slate"], lw=0.75, ls=":", alpha=0.45, zorder=1.6)

        # Faint background ordered lattice atoms (metallic copper spheres)
        for bx, by in p["bg_lattice"]:
            _place_atom_sprite(ax, (x0 + bx, by), 0.19, "Cu", alpha=0.28, zorder=2.0, size_px=80)

        # Header band
        ax.text(
            x0 + card_w / 2.0,
            2.90,
            p["header"],
            ha="center",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color=p["color"],
            zorder=3,
        )

        # Propagation arrows between metallic spheres
        for start, end, col in p["arrows"]:
            s = np.array([x0 + start[0], start[1]])
            e = np.array([x0 + end[0], end[1]])
            d = e - s
            dist = float(np.linalg.norm(d))
            u = d / dist
            ax.annotate(
                "",
                xy=e - 0.30 * u,
                xytext=s + 0.31 * u,
                arrowprops={"arrowstyle": "-|>", "color": col, "lw": 2.3, "mutation_scale": 13},
                zorder=4,
            )

        # Glossy VESTA ray-shaded foreground atoms
        for ax_x, ax_y, sp_col, tc, lbl, is_em in p["atoms"]:
            _place_atom_sprite(
                ax,
                (x0 + ax_x, ax_y),
                0.28 if is_em else 0.26,
                sp_col,
                label=lbl,
                text_color=tc,
                fontsize=8.6,
                glow=is_em,
                glow_color="#F59E0B",
                metallic=0.82 if is_em else 0.58,
                shininess=84.0 if is_em else 72.0,
                zorder=6,
                size_px=128,
            )

        # Detector diamond badge (label sits cleanly left of diamond, clear of header & arrows)
        dx, dy = x0 + p["detector"][0], p["detector"][1]
        det = Polygon([(dx - 0.16, dy), (dx, dy + 0.18), (dx + 0.16, dy), (dx, dy - 0.18)], closed=True, facecolor=PALETTE["navy"], edgecolor=PALETTE["gold"], lw=1.2, zorder=7)
        ax.add_patch(det)
        ax.text(dx - 0.25, dy, "det.", fontsize=7.6, color=PALETTE["slate"], ha="right", va="center")

        # Formula and caption
        ax.text(x0 + card_w / 2.0, 0.58, p["formula"], ha="center", va="center", fontsize=10.0, color=p["color"], fontweight="bold")
        ax.text(x0 + card_w / 2.0, 0.26, p["caption"], ha="center", va="center", fontsize=7.8, color=PALETTE["slate"])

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
    for an attractive crystal inner potential so ``theta' < theta``, shown
    above ordered glossy VESTA ray-shaded fcc Cu(001) atomic layers.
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
    ax.add_patch(Rectangle((-3.2, -2.9), 9.4, 2.9, facecolor="#DBEAFE", edgecolor="none", alpha=0.58, zorder=0))

    # Ordered glossy VESTA-shaded fcc Cu(001) crystal atomic layers (zero flat dots!)
    rows_y = (-0.68, -1.48, -2.28)
    cols_even = (-2.6, -1.6, -0.6, 0.4, 1.4, 2.4)
    cols_odd = (-2.1, -1.1, -0.1, 0.9, 1.9, 2.9)
    # Subtle lattice plane guides & faint nearest-neighbor bonds
    for r_idx, row_y in enumerate(rows_y):
        ax.plot([-3.1, 3.2], [row_y, row_y], color=PALETTE["slate"], lw=0.6, ls=":", alpha=0.28, zorder=1)
        cols = cols_even if r_idx % 2 == 0 else cols_odd
        for col_x in cols:
            if row_y <= -2.1 and col_x <= -0.35:
                continue  # keep bottom-left crystal label completely clear
            _place_atom_sprite(ax, (col_x, row_y), 0.25, "Cu", alpha=0.68 if r_idx == 0 else (0.52 if r_idx == 1 else 0.38), zorder=1.8, size_px=96)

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
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#EBF4FF", "edgecolor": "none", "alpha": 0.92},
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
    ax.text(
        -2.95,
        -2.62,
        "Crystal solid  (Cu(001))\n" + rf"$V = -V_0 = -{v0_ev:.0f}\ \mathrm{{eV}},\ \ E' = {energy_ev + v0_ev:.0f}\ \mathrm{{eV}}$",
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["teal"],
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#E6F0FC", "edgecolor": "none", "alpha": 0.85},
        zorder=6,
    )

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


# ---------------------------------------------------------------------------
# Stereograms, VESTA 3D clusters, and comparison panels
# ---------------------------------------------------------------------------


def _phi_order_and_wrap(phi_1d: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return ``(order_indices, should_append_360)`` without folding ``360°`` onto ``0°``."""
    p = np.asarray(phi_1d, dtype=float)
    if p.size < 2:
        return np.arange(p.size, dtype=int), False
    # Fast path: monotonic grid that already closes the full 360° circle
    diffs = np.diff(p)
    if np.all(diffs >= -1e-9):
        span = float(p[-1] - p[0])
        if span >= 359.5:
            return np.arange(p.size, dtype=int), False
        return np.arange(p.size, dtype=int), (0.0 < span < 359.5)
    if np.all(diffs <= 1e-9):
        span = float(p[0] - p[-1])
        order = np.arange(p.size - 1, -1, -1, dtype=int)
        return order, (0.0 < span < 359.5)
    # Unsorted grid: sort by raw value first if it already spans ~360°
    raw_order = np.argsort(p)
    raw_span = float(p[raw_order[-1]] - p[raw_order[0]])
    if raw_span >= 359.5:
        return raw_order, False
    mod_order = np.argsort(np.mod(p, 360.0))
    p_mod = np.mod(p[mod_order], 360.0)
    span_mod = float(p_mod[-1] - p_mod[0])
    return mod_order, (0.0 < span_mod < 359.5)


def _close_2d_phi_seam(theta_deg: np.ndarray, phi_deg: np.ndarray, data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Close the azimuthal ``phi = 360°`` seam on 2D ``(theta, phi)`` meshgrids when periodic."""
    # Detect which axis varies primarily along phi
    var_p0 = float(np.nanstd(phi_deg[:, 0])) if phi_deg.shape[1] > 0 else 0.0
    var_p1 = float(np.nanstd(phi_deg[0, :])) if phi_deg.shape[0] > 0 else 0.0
    if var_p1 >= var_p0 and phi_deg.shape[1] >= 2:
        order, wrap = _phi_order_and_wrap(phi_deg[0, :])
        th_s = theta_deg[:, order]
        ph_s = phi_deg[:, order]
        da_s = data[:, order]
        if wrap and float(np.nanstd(ph_s[:, -1] - ph_s[:, 0])) < 5.0:
            th_s = np.concatenate([th_s, th_s[:, :1]], axis=1)
            ph_s = np.concatenate([ph_s, ph_s[:, :1] + 360.0], axis=1)
            da_s = np.concatenate([da_s, da_s[:, :1]], axis=1)
        return th_s, ph_s, da_s
    if var_p0 > var_p1 and phi_deg.shape[0] >= 2:
        order, wrap = _phi_order_and_wrap(phi_deg[:, 0])
        th_s = theta_deg[order, :]
        ph_s = phi_deg[order, :]
        da_s = data[order, :]
        if wrap and float(np.nanstd(ph_s[-1, :] - ph_s[0, :])) < 5.0:
            th_s = np.concatenate([th_s, th_s[:1, :]], axis=0)
            ph_s = np.concatenate([ph_s, ph_s[:1, :] + 360.0], axis=0)
            da_s = np.concatenate([da_s, da_s[:1, :]], axis=0)
        return th_s, ph_s, da_s
    return theta_deg, phi_deg, data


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
    matching 2D meshgrids. Closes the azimuthal seam at 360 degrees for both
    1D and 2D grids so ``gouraud`` shading never shows a wedge gap.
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
        order, wrap = _phi_order_and_wrap(ph)
        ph_sorted = ph[order]
        data_sorted = data[:, order]
        if wrap:
            ph_sorted = np.concatenate([ph_sorted, [ph_sorted[0] + 360.0]])
            data_sorted = np.concatenate([data_sorted, data_sorted[:, :1]], axis=1)
        phi_grid, theta_grid = np.meshgrid(np.deg2rad(ph_sorted), th)
        z_plot = data_sorted
    elif th.ndim == 2 and ph.ndim == 2:
        if not (th.shape == ph.shape == data.shape):
            raise ValueError(
                f"2D grids must share the same shape; got theta={th.shape}, phi={ph.shape}, intensity={data.shape}."
            )
        th_c, ph_c, data_c = _close_2d_phi_seam(th, ph, data)
        phi_grid = np.deg2rad(ph_c)
        theta_grid = th_c
        z_plot = data_c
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
        if len(ring_vals) > 1:
            ring_labels = ["" if abs(r - r_lim) < 1e-6 else f"{int(round(r))}°" for r in ring_vals]
        else:
            ring_labels = [f"{int(round(r))}°" for r in ring_vals]
        ax.set_yticklabels(ring_labels, color="white", fontsize=8.5, fontweight="bold")
        for lbl in ax.get_yticklabels():
            lbl.set_path_effects([pe.withStroke(linewidth=2.2, foreground="#0F172A")])
        # Place polar angle labels midway between azimuthal 0° and 45° ticks to avoid rim collisions.
        ax.set_rlabel_position(22.5)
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
    *,
    show_triad: bool = True,
    show_legend: bool = True,
    planes_z_ang: Sequence[float] | None = None,
    unit_cell_bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    unit_cell_vectors: tuple[np.ndarray, np.ndarray] | None = None,
    radius_scale: float = 0.36,
    bond_radius_ang: float = 0.135,
    width_px: int = 760,
    height_px: int = 660,
    bg_color: str = "#F8FAFC",
) -> Axes:
    """Render a VESTA-grade Phong ray-shaded 3D atomic cluster.

    Accepts either a regular 2D Matplotlib ``Axes``, a ``3d`` ``Axes``
    (automatically overlaid with a crisp aspect-locked VESTA raster child axes
    so existing notebooks keep working untouched), or ``None`` to create a new
    figure.

    Parameters
    ----------
    ax:
        Target 2D or 3D Matplotlib axes, or ``None``.
    positions_ang:
        Atomic coordinates of shape ``(N, 3)`` in Ångström.
    species:
        Optional sequence of ``N`` element symbols used for VESTA metallic colors
        and covalent radii.
    emitter_idx:
        Index of the photoemitting atom highlighted in glowing gold with a halo ring.
    title:
        Optional plot title.
    bond_cutoff_ang:
        Optional maximum bond distance in Ångström. Defaults to ``1.22`` times
        the minimum interatomic spacing when ``N >= 2``.
    show_labels:
        If ``True``, annotate atom indices cleanly over the rendered spheres.
    """
    pos = np.asarray(positions_ang, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] == 0:
        raise ValueError(f"positions_ang must have shape (N, 3) with N >= 1, got {pos.shape}.")
    n_atoms = pos.shape[0]
    if not (0 <= emitter_idx < n_atoms):
        raise ValueError(f"emitter_idx={emitter_idx} is out of range for cluster of {n_atoms} atoms.")

    if species is None:
        spec_list = ["Cu"] * n_atoms
    else:
        spec_list = list(species)
        if len(spec_list) != n_atoms:
            raise ValueError(f"species length ({len(spec_list)}) must match number of atoms ({n_atoms}).")

    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 5.5))
        draw_ax = ax
    elif ax.name == "3d":
        ax.set_axis_off()
        # Remove any previous VESTA overlay so repeated calls stay clean
        for child in list(ax.child_axes):
            if child.get_gid() == "_pykkr_vesta_overlay":
                child.remove()
        draw_ax = ax.inset_axes([0.0, 0.0, 1.0, 1.0])
        draw_ax.set_gid("_pykkr_vesta_overlay")
    elif ax.name == "rectilinear":
        draw_ax = ax
    else:
        raise ValueError(f"plot_cluster_3d requires a 2D or 3D Axes, got {ax.name!r}.")

    rgba, proj_fn = render_vesta_cluster(
        pos,
        spec_list,
        emitter_idx=emitter_idx,
        bond_cutoff_ang=bond_cutoff_ang,
        elevate=elevate,
        azimuth=azimuth,
        width_px=width_px,
        height_px=height_px,
        radius_scale=radius_scale,
        bond_radius_ang=bond_radius_ang,
        bg_color=bg_color,
        planes_z_ang=planes_z_ang,
        unit_cell_bounds=unit_cell_bounds,
        unit_cell_vectors=unit_cell_vectors,
        show_emitter_halo=True,
        padding_frac=0.22,
    )

    draw_ax.clear()
    draw_ax.imshow(rgba, origin="upper", extent=(0, width_px, height_px, 0), interpolation="bilinear", zorder=1)
    draw_ax.set_xlim(0, width_px)
    draw_ax.set_ylim(height_px, 0)
    draw_ax.set_aspect("equal", adjustable="box")
    draw_ax.set_facecolor(bg_color)
    draw_ax.grid(False)
    draw_ax.set_xticks([])
    draw_ax.set_yticks([])
    for sp in draw_ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.95)

    # Atom index annotations
    if show_labels:
        pxs, pys, pzs = proj_fn(pos)
        for i in range(n_atoms):
            txt = draw_ax.text(
                float(pxs[i]),
                float(pys[i]),
                str(i),
                fontsize=7.2,
                fontweight="bold",
                color=PALETTE["navy"],
                ha="center",
                va="center",
                zorder=15 + float(pzs[i]) * 0.01,
            )
            txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white", alpha=0.88)])

    # Species legend with metallic swatch markers
    if show_legend:
        handles = []
        unique_species = list(dict.fromkeys(spec_list))
        fallback_idx = 0
        for sp in unique_species:
            idxs = [i for i in range(n_atoms) if i != emitter_idx and spec_list[i] == sp]
            if not idxs:
                continue
            rgb, _, _, _ = _element_material(sp, fallback_idx)
            if sp not in VESTAColorMap and sp not in ELEMENT_COLORS:
                fallback_idx += 1
            handles.append(
                mpl.lines.Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="None",
                    markersize=8.0,
                    markerfacecolor=rgb,
                    markeredgecolor="#1E293B",
                    markeredgewidth=0.75,
                    label=sp,
                )
            )
        em_lbl = f"Emitter ({spec_list[emitter_idx]})" if species is not None else "Emitter"
        handles.append(
            mpl.lines.Line2D(
                [],
                [],
                marker="o",
                linestyle="None",
                markersize=9.2,
                markerfacecolor="#F59E0B",
                markeredgecolor=PALETTE["navy"],
                markeredgewidth=1.2,
                label=em_lbl,
            )
        )
        draw_ax.legend(
            handles=handles,
            loc="upper left",
            frameon=True,
            facecolor="white",
            edgecolor="#CBD5E1",
            framealpha=0.90,
            fontsize=8.0,
            handletextpad=0.35,
            borderpad=0.40,
        )

    # Corner VESTA crystallographic axis triad
    if show_triad:
        right, up, forward = _camera_basis(elevate, azimuth)
        _draw_axis_triad_overlay(draw_ax, right, up, forward, origin=(0.115, 0.13), length=0.082, dark_bg=False)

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

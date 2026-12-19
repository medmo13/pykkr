"""Tests for pykkr.plotting textbook schematics, VESTA ray-caster, stereograms, and figures."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pykkr.plotting import (
    PALETTE,
    VESTAColorMap,
    VESTA_COLORS,
    VESTA_RADII_ANG,
    apply_book_style,
    draw_ped_experiment_hero,
    draw_phase_shift_schematic,
    draw_photoemission_schematic,
    draw_refraction_schematic,
    draw_scattering_orders_schematic,
    plot_cluster_3d,
    plot_comparison_panel,
    plot_stereogram,
    render_vesta_atom_sprite,
    render_vesta_cluster,
)


@pytest.fixture(autouse=True)
def _close_figures():
    apply_book_style()
    yield
    plt.close("all")


def test_palette_and_apply_book_style():
    expected_hex = {
        "navy": "#1B365D",
        "crimson": "#C0392B",
        "teal": "#0E7C7B",
        "amber": "#D97706",
        "plum": "#7C3AED",
        "slate": "#475569",
        "gold": "#EAB308",
        "soft_bg": "#F8FAFC",
    }
    assert PALETTE == expected_hex
    apply_book_style(font_size=11.0, dpi=140)
    assert matplotlib.rcParams["figure.dpi"] == 140
    assert matplotlib.rcParams["axes.spines.top"] is False
    assert matplotlib.rcParams["axes.spines.right"] is False
    assert matplotlib.rcParams["grid.linestyle"] == "--"


def test_vesta_material_library():
    required = {"Cu", "Ag", "Au", "Ni", "C", "O", "N", "S", "Mo", "Sb", "B", "Sn", "W", "Al", "Fe", "H"}
    assert required.issubset(VESTAColorMap.keys())
    assert required.issubset(VESTA_COLORS.keys())
    assert required.issubset(VESTA_RADII_ANG.keys())
    for el in required:
        assert VESTA_RADII_ANG[el] > 0.0
        rgb = VESTA_COLORS[el]
        assert len(rgb) == 3 and all(0.0 <= c <= 1.0 for c in rgb)


def test_render_vesta_cluster_and_sprite():
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.8, 0.0, 1.8],
            [-1.8, 0.0, 1.8],
            [0.0, 1.8, 1.8],
            [0.0, -1.8, 1.8],
        ]
    )
    species = ["Cu", "Cu", "O", "C", "Ni"]
    rgba, proj_fn = render_vesta_cluster(
        positions,
        species,
        emitter_idx=0,
        width_px=240,
        height_px=200,
        bg_color=None,
        planes_z_ang=[0.0, 1.8],
        unit_cell_bounds=((-2.0, -2.0, -0.5), (2.0, 2.0, 2.2)),
    )
    assert rgba.shape == (200, 240, 4)
    assert rgba.dtype == np.float32
    assert np.any(rgba[..., 3] > 0.9)  # solid atoms rendered
    assert np.any(rgba[..., 3] < 0.1)  # transparent backdrop preserved

    px, py, pz = proj_fn(positions)
    assert px.shape == (5,) and py.shape == (5,) and pz.shape == (5,)
    assert np.all(np.isfinite(px)) and np.all(np.isfinite(py))

    sprite = render_vesta_atom_sprite("Cu", size_px=64, glow=False)
    sprite_glow = render_vesta_atom_sprite("Au", size_px=64, glow=True)
    assert sprite.shape == (64, 64, 4)
    assert sprite_glow.shape == (64, 64, 4)
    assert np.any(sprite_glow[..., 3] > 0.1)


def test_draw_photoemission_schematic():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        returned = draw_photoemission_schematic(ax)
        fig.canvas.draw()
    assert returned is ax
    assert len(ax.images) >= 3  # VESTA ray-shaded metallic atoms
    assert len(ax.patches) >= 4
    assert len(caught) == 0


def test_draw_phase_shift_schematic():
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    returned = draw_phase_shift_schematic(ax, k=2.0, r_mt=2.0, delta_rad=0.85, l=1)
    fig.canvas.draw()
    assert returned is ax
    assert len(ax.lines) >= 2
    assert ax.get_xlabel() != ""
    assert ax.get_ylabel() != ""


def test_draw_scattering_orders_schematic():
    fig, ax = plt.subplots(figsize=(10.2, 4.1))
    returned = draw_scattering_orders_schematic(ax)
    fig.canvas.draw()
    assert returned is ax
    assert len(ax.images) >= 6  # glossy metallic atoms across 3 cards
    assert len(ax.patches) >= 7


def test_draw_refraction_schematic_and_validation():
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    returned = draw_refraction_schematic(ax, theta_ext_deg=55.0, energy_ev=100.0, v0_ev=14.0)
    fig.canvas.draw()
    assert returned is ax
    assert len(ax.images) >= 6  # ordered metallic crystal lattice atoms
    with pytest.raises(ValueError):
        draw_refraction_schematic(energy_ev=-10.0)


def test_draw_ped_experiment_hero(tmp_path: Path):
    save_file = tmp_path / "hero_test.png"
    fig, axes = draw_ped_experiment_hero(save_path=save_file)
    fig.canvas.draw()
    assert isinstance(axes, tuple) and len(axes) == 2
    assert save_file.exists() and save_file.stat().st_size > 10_000


def test_plot_stereogram_1d_and_2d():
    theta = np.linspace(0.0, 80.0, 25)
    phi = np.linspace(0.0, 355.0, 72)
    T, P = np.meshgrid(np.deg2rad(theta), np.deg2rad(phi), indexing="ij")
    intensity = 1.0 + 0.4 * np.cos(4.0 * P) * np.sin(T) ** 2

    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    mesh, cbar = plot_stereogram(ax, theta, phi, intensity, title="Test XPD", show_rings=True)
    fig.canvas.draw()
    assert mesh is not None
    assert cbar is not None
    assert len(ax.get_yticks()) == 3  # 30, 60, and 90 deg rings

    # Transposed 1D intensity and no colorbar / no rings
    fig2, ax2 = plt.subplots(subplot_kw={"projection": "polar"})
    mesh2, cbar2 = plot_stereogram(ax2, theta, phi, intensity.T, show_rings=False, colorbar=False)
    fig2.canvas.draw()
    assert mesh2 is not None
    assert cbar2 is None

    # 2D meshgrid input verifies automatic phi=360 seam closure
    fig3, ax3 = plt.subplots(subplot_kw={"projection": "polar"})
    T_deg, P_deg = np.meshgrid(theta, phi, indexing="ij")
    mesh3, _ = plot_stereogram(ax3, T_deg, P_deg, intensity)
    fig3.canvas.draw()
    assert mesh3 is not None
    assert mesh3._coordinates.shape[1] == len(phi) + 1  # seam closed!

    # Transposed 2D meshgrid (indexing='xy')
    fig4, ax4 = plt.subplots(subplot_kw={"projection": "polar"})
    mesh4, _ = plot_stereogram(ax4, T_deg.T, P_deg.T, intensity.T)
    fig4.canvas.draw()
    assert mesh4 is not None
    assert mesh4._coordinates.shape[0] == len(phi) + 1  # seam closed!

    # Already-closed 0..360 deg grids (1D & 2D) must NOT fold 360 onto 0
    phi_closed = np.linspace(0.0, 360.0, 181)
    T_cl, P_cl = np.meshgrid(theta, phi_closed, indexing="ij")
    I_cl = 1.0 + 0.3 * np.cos(4.0 * np.deg2rad(P_cl)) * np.sin(np.deg2rad(T_cl)) ** 2
    fig5, ax5 = plt.subplots(subplot_kw={"projection": "polar"})
    mesh5, _ = plot_stereogram(ax5, theta, phi_closed, I_cl)
    fig5.canvas.draw()
    assert mesh5._coordinates.shape[1] == len(phi_closed)
    assert np.isclose(mesh5._coordinates[0, -1, 0], 2.0 * np.pi)
    assert np.all(np.diff(mesh5._coordinates[0, :, 0]) >= 0.0)

    fig6, ax6 = plt.subplots(subplot_kw={"projection": "polar"})
    mesh6, _ = plot_stereogram(ax6, T_cl, P_cl, I_cl)
    fig6.canvas.draw()
    assert mesh6._coordinates.shape[1] == len(phi_closed)
    assert np.isclose(mesh6._coordinates[0, -1, 0], 2.0 * np.pi)
    assert np.all(np.diff(mesh6._coordinates[0, :, 0]) >= 0.0)

    # Non-polar axes must fail loudly
    _, ax_bad = plt.subplots()
    with pytest.raises(ValueError, match="polar"):
        plot_stereogram(ax_bad, theta, phi, intensity)


def test_plot_cluster_3d():
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.8, 0.0, 1.8],
            [-1.8, 0.0, 1.8],
            [0.0, 1.8, 1.8],
            [0.0, -1.8, 1.8],
        ]
    )
    species = ["Cu", "Cu", "O", "O", "Cu"]

    # 3D Axes backward-compatibility via VESTA inset overlay
    fig = plt.figure(figsize=(6.2, 5.4))
    ax = fig.add_subplot(111, projection="3d")
    returned = plot_cluster_3d(ax, positions, species=species, emitter_idx=0, title="Cluster", show_labels=True, width_px=240, height_px=200)
    fig.canvas.draw()
    assert returned is ax
    assert any(c.get_gid() == "_pykkr_vesta_overlay" for c in ax.child_axes)

    # Regular 2D Axes direct rendering
    fig2, ax2d = plt.subplots(figsize=(6.0, 5.0))
    returned2 = plot_cluster_3d(ax2d, positions, species=species, emitter_idx=0, title="2D VESTA", width_px=240, height_px=200)
    fig2.canvas.draw()
    assert returned2 is ax2d
    assert len(ax2d.images) == 1

    # None axes creates clean 2D figure
    ax_auto = plot_cluster_3d(None, positions, species=species, emitter_idx=0, width_px=200, height_px=180)
    assert ax_auto.name == "rectilinear"

    # Polar axes must fail loudly
    _, ax_bad = plt.subplots(subplot_kw={"projection": "polar"})
    with pytest.raises(ValueError, match="2D or 3D"):
        plot_cluster_3d(ax_bad, positions)

    # Bad emitter index must fail loudly
    with pytest.raises(ValueError, match="emitter_idx"):
        plot_cluster_3d(None, positions, emitter_idx=99)


def test_plot_comparison_panel():
    x = np.linspace(0.0, 10.0, 100)
    y_exact = np.sin(x)
    y_approx = np.sin(x) + 0.05 * np.cos(2.0 * x)

    fig, axes = plot_comparison_panel(
        x,
        {
            "Exact": y_exact,
            "Born": {"y": y_approx, "color": PALETTE["teal"], "ls": "--"},
        },
        xlabel="Energy (eV)",
        ylabel="Intensity",
        title="Comparison",
        residual_pair=("Exact", "Born"),
    )
    fig.canvas.draw()
    assert isinstance(axes, tuple) and len(axes) == 2

    fig2, ax_only = plot_comparison_panel(x, {"Exact": y_exact, "Born": y_approx})
    fig2.canvas.draw()
    assert not isinstance(ax_only, tuple)

    with pytest.raises(KeyError):
        plot_comparison_panel(x, {"Exact": y_exact}, residual_pair=("Exact", "Missing"))

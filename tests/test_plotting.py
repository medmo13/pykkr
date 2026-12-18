"""Tests for pyms.plotting textbook schematics, stereograms, and figures."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pyms.plotting import (
    PALETTE,
    apply_book_style,
    draw_phase_shift_schematic,
    draw_photoemission_schematic,
    draw_refraction_schematic,
    draw_scattering_orders_schematic,
    plot_cluster_3d,
    plot_comparison_panel,
    plot_stereogram,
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


def test_draw_photoemission_schematic():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        returned = draw_photoemission_schematic(ax)
        fig.canvas.draw()
    assert returned is ax
    assert len(ax.patches) >= 6
    assert len(caught) == 0


def test_draw_phase_shift_schematic():
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    returned = draw_phase_shift_schematic(ax, k=2.0, r_mt=2.0, delta_rad=0.85, l=1)
    fig.canvas.draw()
    assert returned is ax
    # At least the free wave and pulled-in wave are plotted.
    assert len(ax.lines) >= 2
    assert ax.get_xlabel() != ""
    assert ax.get_ylabel() != ""


def test_draw_scattering_orders_schematic():
    fig, ax = plt.subplots(figsize=(10.2, 4.1))
    returned = draw_scattering_orders_schematic(ax)
    fig.canvas.draw()
    assert returned is ax
    assert len(ax.patches) >= 10


def test_draw_refraction_schematic_and_validation():
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    returned = draw_refraction_schematic(ax, theta_ext_deg=55.0, energy_ev=100.0, v0_ev=14.0)
    fig.canvas.draw()
    assert returned is ax
    with pytest.raises(ValueError):
        draw_refraction_schematic(energy_ev=-10.0)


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

    # 2D meshgrid input
    fig3, ax3 = plt.subplots(subplot_kw={"projection": "polar"})
    T_deg, P_deg = np.meshgrid(theta, phi, indexing="ij")
    mesh3, _ = plot_stereogram(ax3, T_deg, P_deg, intensity)
    fig3.canvas.draw()
    assert mesh3 is not None

    # Non-polar axes must fail loudly
    _, ax_bad = plt.subplots()
    with pytest.raises(ValueError, match="polar"):
        plot_stereogram(ax_bad, theta, phi, intensity)


def test_plot_cluster_3d():
    # Simple Cu pyramid cluster in Angstrom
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
    fig = plt.figure(figsize=(6.2, 5.4))
    ax = fig.add_subplot(111, projection="3d")
    returned = plot_cluster_3d(ax, positions, species=species, emitter_idx=0, title="Cluster", show_labels=True)
    fig.canvas.draw()
    assert returned is ax

    # Non-3D axes must fail loudly
    _, ax_bad = plt.subplots()
    with pytest.raises(ValueError, match="3D"):
        plot_cluster_3d(ax_bad, positions)

    # Bad emitter index must fail loudly
    with pytest.raises(ValueError, match="emitter_idx"):
        plot_cluster_3d(None, positions, emitter_idx=99)


def test_plot_comparison_panel():
    x = np.linspace(0.0, 10.0, 100)
    y_exact = np.sin(x)
    y_approx = np.sin(x) + 0.05 * np.cos(2.0 * x)

    # With residual panel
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

    # Without residual panel
    fig2, ax_only = plot_comparison_panel(x, {"Exact": y_exact, "Born": y_approx})
    fig2.canvas.draw()
    assert not isinstance(ax_only, tuple)

    # Missing residual key fails loudly
    with pytest.raises(KeyError):
        plot_comparison_panel(x, {"Exact": y_exact}, residual_pair=("Exact", "Missing"))

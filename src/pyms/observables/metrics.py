"""Reliability factors (R-factors) and correlation metrics for PED and PhD spectra."""

from __future__ import annotations

import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def r_factor_ra(sim: np.ndarray, exp: np.ndarray) -> float:
    """Normalized absolute reliability factor R_a = sum|c * I_s - I_e| / sum|I_e|.

    Uses the optimal L2 scale factor c = dot(I_s, I_e) / dot(I_s, I_s) so that
    R_a is independent of arbitrary intensity units and satisfies R_a(x, x) == 0.0.
    """
    s = np.asarray(sim, dtype=float).ravel()
    e = np.asarray(exp, dtype=float).ravel()
    if s.shape != e.shape:
        raise ValueError(f"Shape mismatch between sim {s.shape} and exp {e.shape}.")
    if s.size == 0:
        return 0.0
    denom_e = float(np.sum(np.abs(e)))
    norm_s2 = float(np.dot(s, s))
    if denom_e == 0.0:
        return 0.0 if norm_s2 == 0.0 else float("inf")
    scale = float(np.dot(s, e)) / norm_s2 if norm_s2 > 0.0 else 0.0
    return float(np.sum(np.abs(scale * s - e)) / denom_e)


def r_factor_chi(sim_chi: np.ndarray, exp_chi: np.ndarray) -> float:
    """Woodruff / Van Hove chi reliability factor: sum(sim - exp)^2 / sum(sim^2 + exp^2).

    Satisfies r_factor_chi(x, x) == 0.0 and lies in [0, 2].
    """
    s = np.asarray(sim_chi, dtype=float).ravel()
    e = np.asarray(exp_chi, dtype=float).ravel()
    if s.shape != e.shape:
        raise ValueError(f"Shape mismatch between sim_chi {s.shape} and exp_chi {e.shape}.")
    if s.size == 0:
        return 0.0
    denom = float(np.sum(s * s + e * e))
    if denom == 0.0:
        return 0.0
    return float(np.sum((s - e) ** 2) / denom)


def _pendry_y(energy: np.ndarray, intensity: np.ndarray, vi_ev: float) -> np.ndarray:
    """Compute Pendry's Y-function: Y = L / (1 + Vi^2 * L^2), where L = I' / I."""
    dI = np.gradient(intensity, energy)
    # Handle zero/near-zero intensities without dividing by zero.
    floor = max(1e-30, 1e-12 * float(np.max(np.abs(intensity))))
    safe_I = np.where(np.abs(intensity) > floor, intensity, np.where(intensity >= 0.0, floor, -floor))
    L = dI / safe_I
    return L / (1.0 + (vi_ev ** 2) * (L ** 2))


def r_factor_pendry(
    energy: np.ndarray,
    sim: np.ndarray,
    exp: np.ndarray,
    vi_ev: float = 4.0,
) -> float:
    """Pendry reliability factor R_P based on logarithmic derivatives.

    Computes L(E) = I'(E) / I(E), Y(E) = L(E) / (1 + V_i^2 L(E)^2), and
        R_P = int (Y_sim - Y_exp)^2 dE / int (Y_sim^2 + Y_exp^2) dE.

    Guarantees r_factor_pendry(E, x, x) == 0.0.
    """
    E = np.asarray(energy, dtype=float).ravel()
    s = np.asarray(sim, dtype=float).ravel()
    e = np.asarray(exp, dtype=float).ravel()
    if not (E.shape == s.shape == e.shape):
        raise ValueError(f"Shapes must match: energy={E.shape}, sim={s.shape}, exp={e.shape}.")
    if E.size < 2:
        return 0.0
    if vi_ev <= 0.0:
        raise ValueError(f"vi_ev must be positive, got {vi_ev}.")

    order = np.argsort(E)
    E_s, s_s, e_s = E[order], s[order], e[order]

    y_sim = _pendry_y(E_s, s_s, float(vi_ev))
    y_exp = _pendry_y(E_s, e_s, float(vi_ev))
    num = float(_trapezoid((y_sim - y_exp) ** 2, E_s))
    den = float(_trapezoid(y_sim ** 2 + y_exp ** 2, E_s))
    if den == 0.0:
        return 0.0
    return float(num / den)


def pearson_r(sim: np.ndarray, exp: np.ndarray) -> float:
    """Pearson correlation coefficient in [-1, 1]. Guarantees pearson_r(x, x) == 1.0."""
    s = np.asarray(sim, dtype=float).ravel()
    e = np.asarray(exp, dtype=float).ravel()
    if s.shape != e.shape:
        raise ValueError(f"Shape mismatch between sim {s.shape} and exp {e.shape}.")
    if s.size == 0:
        return 0.0
    sc = s - np.mean(s)
    ec = e - np.mean(e)
    ns = float(np.linalg.norm(sc))
    ne = float(np.linalg.norm(ec))
    if ns == 0.0 and ne == 0.0:
        return 1.0 if np.allclose(s, e) else 0.0
    if ns == 0.0 or ne == 0.0:
        return 0.0
    val = float(np.dot(sc, ec) / (ns * ne))
    return float(np.clip(val, -1.0, 1.0))

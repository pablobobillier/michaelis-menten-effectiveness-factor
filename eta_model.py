"""
eta_model.py
============
Standalone module implementing effectiveness factor approximations and
numerical BVP reference solvers for isothermal planar (slab) catalyst pellets
obeying Michaelis-Menten kinetics.

Accompanying manuscript:
"A Computationally Efficient Approximation for the Effectiveness Factor in
Michaelis-Menten Kinetics" (Computers & Chemical Engineering).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp

# Calibrated parameters for eta_prop (Eq. 14 of manuscript)
N0 = 5.000
BETA_C0 = 2.34101743
A_W = 4.49631961e-3
A_CORR = 0.07091531
BETA0_CORR = 2.83553782
S_CORR = 0.67785185
PHI_C = 0.55916937

# Publication colorblind-safe palette (Okabe-Ito inspired)
COLORS = {
    "numeric_bvp":   "#222222",  # Dark charcoal (BVP reference)
    "aris_bischoff": "#D55E00",  # Vermilion (Aris-Bischoff)
    "hybrid":        "#009E73",  # Bluish green (uncorrected asymptotic blend)
    "hybrid_v4":     "#0072B2",  # Deep blue (final proposed model)
}

MARKERS = {
    "numeric_bvp":   "s",
    "aris_bischoff": "^",
    "hybrid_v4":     "o",
}

LINESTYLES = {
    "numeric_bvp":   "-",
    "aris_bischoff": "--",
    "hybrid_v4":     "-",
}

LABELS = {
    "numeric_bvp":   r"Numerical BVP ($\eta_{\mathrm{ref}}$)",
    "aris_bischoff": r"Aris–Bischoff ($\eta_{\mathrm{AB}}$)",
    "hybrid":        r"Hybrid ($\eta_{\mathrm{hybrid}}$)",
    "hybrid_v4":     r"Proposed ($\eta_{\mathrm{prop}}$)",
}


def apply_publication_style():
    """Configure Matplotlib for 300 DPI publication-quality figures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "lines.linewidth": 2.0,
        "lines.markersize": 5.5,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def eta_ab(phi, beta):
    """Classical Aris-Bischoff generalized modulus approximation (Eqs. 4-5)."""
    phi_arr = np.asarray(phi, dtype=float)
    beta_arr = np.asarray(beta, dtype=float)
    F1 = 1.0 / (1.0 + beta_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        G1 = np.where(
            beta_arr > 1e-8,
            1.0 - beta_arr * np.log1p(1.0 / np.maximum(beta_arr, 1e-300)),
            1.0,
        )
    G1 = np.clip(G1, 1e-12, None)
    Phi_gen = phi_arr * np.sqrt(F1 / (2.0 * G1))
    val = np.where(Phi_gen < 1e-8, 1.0, np.tanh(Phi_gen) / np.maximum(Phi_gen, 1e-12))
    return float(val) if np.ndim(phi) == 0 and np.ndim(beta) == 0 else val


def eta_zo(phi):
    """Exact zero-order asymptotic limit (beta -> 0) for a planar slab (Eq. 9)."""
    phi_arr = np.asarray(phi, dtype=float)
    val = np.where(phi_arr <= np.sqrt(2.0), 1.0, np.sqrt(2.0) / np.maximum(phi_arr, 1e-12))
    return float(val) if np.ndim(phi) == 0 else val


def eta_fo(phi, beta):
    """Exact first-order asymptotic limit (beta -> inf) for a planar slab."""
    phi_arr = np.asarray(phi, dtype=float)
    beta_arr = np.asarray(beta, dtype=float)
    phi1 = np.where(beta_arr > 1e-12, phi_arr / np.sqrt(np.maximum(beta_arr, 1e-12)), np.inf)
    val = np.where(phi1 < 1e-8, 1.0, np.where(np.isinf(phi1), 0.0, np.tanh(phi1) / np.maximum(phi1, 1e-12)))
    return float(val) if np.ndim(phi) == 0 and np.ndim(beta) == 0 else val


def eta_hybrid(phi, beta):
    """Uncorrected asymptotic blend of zero-order and first-order limits (Eqs. 10-11)."""
    phi_arr = np.asarray(phi, dtype=float)
    beta_arr = np.asarray(beta, dtype=float)
    beta_c = BETA_C0 / (1.0 + A_W * phi_arr)
    w = 1.0 / (1.0 + (beta_arr / np.maximum(beta_c, 1e-12)) ** N0)
    val = w * eta_zo(phi_arr) + (1.0 - w) * eta_fo(phi_arr, beta_arr)
    return float(val) if np.ndim(phi) == 0 and np.ndim(beta) == 0 else val


def eta_prop(phi, beta):
    """Proposed hybrid effectiveness factor with log-Gaussian correction (Eqs. 12-13)."""
    phi_arr = np.asarray(phi, dtype=float)
    beta_arr = np.asarray(beta, dtype=float)
    base = eta_hybrid(phi_arr, beta_arr)
    corr = (
        A_CORR
        * np.exp(-((np.log(np.maximum(beta_arr, 1e-12)) - np.log(BETA0_CORR)) ** 2) / (2.0 * S_CORR ** 2))
        * (phi_arr / (phi_arr + PHI_C))
    )
    val = np.clip(base + corr, 0.0, 1.0)
    return float(val) if np.ndim(phi) == 0 and np.ndim(beta) == 0 else val


def eta_bvp_continuation(phi, beta, cache=None):
    """
    High-accuracy numerical BVP reference solver using continuation in phi
    for Eq. (2): u'' = phi^2 * u / (beta + u), u'(0) = 0, u(1) = 1.
    Used in the 56-point dynamic batch reactor benchmark (Section 3.2).
    """
    key = (round(float(phi), 6), round(float(beta), 6))
    if cache is not None and key in cache:
        return cache[key]

    if phi < 1e-6:
        if cache is not None:
            cache[key] = 1.0
        return 1.0

    def ode(x, y, phi2, beta_):
        return np.vstack([y[1], phi2 * y[0] / (beta_ + y[0])])

    def bc(ya, yb):
        return np.array([ya[1], yb[0] - 1.0])

    n_steps = int(np.clip(15 + 8 * phi + 10 / max(beta, 0.05), 15, 150))
    phi_path = np.linspace(0.02, phi, n_steps)
    x = np.linspace(0.0, 1.0, 100)
    y0 = np.vstack([np.ones_like(x), np.zeros_like(x)])
    sol = None

    for p in phi_path:
        try:
            s = solve_bvp(lambda xx, yy: ode(xx, yy, p ** 2, beta), bc, x, y0, max_nodes=50000, tol=1e-9)
            if s.status == 0 and np.all(np.isfinite(s.y)):
                x, y0, sol = s.x, s.y, s
            else:
                x_r = np.linspace(0.0, 1.0, 200)
                y0_r = np.vstack([np.interp(x_r, x, y0[0]), np.interp(x_r, x, y0[1])])
                s2 = solve_bvp(lambda xx, yy: ode(xx, yy, p ** 2, beta), bc, x_r, y0_r, max_nodes=80000, tol=1e-9)
                if s2.status == 0 and np.all(np.isfinite(s2.y)):
                    x, y0, sol = s2.x, s2.y, s2
                else:
                    sol = None
        except Exception:
            sol = None

    if sol is None or sol.status != 0:
        if cache is not None:
            cache[key] = np.nan
        return np.nan

    eta_val = sol.y[1, -1] / (phi ** 2 / (1.0 + beta))
    if not np.isfinite(eta_val) or eta_val < 0.0 or eta_val > 1.5:
        if cache is not None:
            cache[key] = np.nan
        return np.nan

    if cache is not None:
        cache[key] = float(eta_val)
    return float(eta_val)


def eta_bvp_fast(phi, beta, cache=None, n_nodes=20, max_nodes=3000, tol=1e-5):
    """
    Fast BVP solver for embedding inside reactor ODE/OCP loops (Applications I & II).
    Pass a dict `cache` that is cleared before each cold-start benchmark run.
    """
    key = (round(float(phi), 4), round(float(beta), 4))
    if cache is not None and key in cache:
        return cache[key]

    def ode(x, y):
        u, dudx = y
        return np.vstack([dudx, phi ** 2 * u / (beta + u)])

    def bc(ya, yb):
        return np.array([ya[1], yb[0] - 1.0])

    x = np.linspace(0.0, 1.0, n_nodes)
    y0 = np.vstack([np.ones_like(x), np.zeros_like(x)])
    sol = solve_bvp(ode, bc, x, y0, max_nodes=max_nodes, tol=tol)
    val = (
        sol.y[1, -1] / (phi ** 2 / (1.0 + beta))
        if (sol.success and phi > 1e-8)
        else eta_ab(phi, beta)
    )
    if cache is not None:
        cache[key] = float(val)
    return float(val)

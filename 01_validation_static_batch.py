"""
01_validation_static_batch.py
=============================
Reproduces Section 3 (Static 225-point validation + Dynamic 56-point deactivating
batch reactor validation) and Appendix A of the manuscript.

Requires: data/eta_formulas_comparison_final.csv (or in current directory).
Outputs:
  - data/val_table1_static_global.csv
  - data/val_table2_static_regime.csv
  - data/val_appendix_batch_56pt.csv
  - figures/val_fig1_static_heatmaps.png
  - figures/val_fig2_eta_curves.png
  - figures/val_fig3_batch_validation.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.integrate import solve_ivp

from eta_model import (
    apply_publication_style,
    COLORS,
    eta_ab,
    eta_hybrid,
    eta_prop,
    eta_bvp_continuation,
)

warnings.filterwarnings("ignore")
np.random.seed(0)

os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)
apply_publication_style()

# ==============================================================================
# PART A: STATIC VALIDATION (225-POINT REFERENCE GRID)
# ==============================================================================
csv_path = (
    "data/eta_formulas_comparison_final.csv"
    if os.path.exists("data/eta_formulas_comparison_final.csv")
    else "eta_formulas_comparison_final.csv"
)
print(f"=== PART A: STATIC VALIDATION (reading {csv_path}) ===")
df_stat = pd.read_csv(csv_path)
df_stat["eta_hybrid"] = eta_hybrid(df_stat["phi"].values, df_stat["beta"].values)
df_stat["eta_prop"] = eta_prop(df_stat["phi"].values, df_stat["beta"].values)
df_stat["err_hybrid_pct"] = 100.0 * np.abs(df_stat["eta_hybrid"] - df_stat["eta_ref"]) / df_stat["eta_ref"]
df_stat["err_prop_pct"] = 100.0 * np.abs(df_stat["eta_prop"] - df_stat["eta_ref"]) / df_stat["eta_ref"]

# Table 1: Global static summary
tab_stat_global = df_stat[
    ["err_eta_old_pct", "err_eta_new_v1_pct", "err_hybrid_pct", "err_prop_pct"]
].agg(["mean", "max"]).T
tab_stat_global.index = ["eta_AB", "eta_v1", "eta_hybrid", "eta_prop"]
tab_stat_global.columns = ["Mean_error_pct", "Max_error_pct"]
print("\n[Table 1: Global Static Error]")
print(tab_stat_global.round(2))
tab_stat_global.to_csv("data/val_table1_static_global.csv")

# Table 2: Static error by beta regime
bins = [0.0, 0.1, 1.0, 10.0, np.inf]
reg_labels = [
    "beta<=0.1 (zero-order)",
    "0.1<beta<=1 (transition)",
    "1<beta<=10 (intermediate)",
    "beta>10 (first-order)",
]
df_stat["regime"] = pd.cut(df_stat["beta"], bins=bins, labels=reg_labels)
tab_stat_reg = df_stat.groupby("regime", observed=False)[["err_eta_old_pct", "err_prop_pct"]].agg(["mean", "max"])
print("\n[Table 2: Static Error by Regime]")
print(tab_stat_reg.round(2))
tab_stat_reg.to_csv("data/val_table2_static_regime.csv")

# Figure 1: Static Error Heatmaps (1x3 panel, shared color scale)
betas_u = np.sort(df_stat["beta"].unique())
phis_u = np.sort(df_stat["phi"].unique())

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), sharey=True)
cmap_stat = plt.cm.YlOrRd.copy()

panels_stat = [
    (axes[0], "err_eta_old_pct", r"(a) Aris–Bischoff ($\eta_{\mathrm{AB}}$)"),
    (axes[1], "err_hybrid_pct",  r"(b) Analytical blend ($\eta_{\mathrm{hybrid}}$)"),
    (axes[2], "err_prop_pct",    r"(c) Proposed ($\eta_{\mathrm{prop}}$)"),
]

for ax, col, title in panels_stat:
    piv = df_stat.pivot(index="beta", columns="phi", values=col)
    im = ax.imshow(piv.values, aspect="auto", origin="lower", cmap=cmap_stat, vmin=0.0, vmax=50.0)
    phi_idx = np.linspace(0, len(phis_u) - 1, 6, dtype=int)
    ax.set_xticks(phi_idx)
    ax.set_xticklabels([f"{phis_u[k]:.1f}" for k in phi_idx])
    ax.set_yticks(range(len(betas_u)))
    ax.set_yticklabels([f"{b:g}" for b in betas_u])
    ax.set_xlabel(r"Thiele modulus, $\phi$")
    ax.set_title(title, loc="left")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.grid(False)

axes[0].set_ylabel(r"Saturation parameter, $\beta$")
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02, extend="max")
cbar.set_label("Relative error vs. BVP (%)")
plt.savefig("figures/val_fig1_static_heatmaps.png")
plt.close(fig)

# Figure 2: Effectiveness factor curves eta(phi) across 4 regimes
betas_sel = [0.01, 0.5, 2.0, 50.0]
titles_sel = [
    r"(a) $\beta = 0.01$ (zero-order)",
    r"(b) $\beta = 0.5$ (transition)",
    r"(c) $\beta = 2.0$ (intermediate)",
    r"(d) $\beta = 50.0$ (first-order)",
]

fig, axes = plt.subplots(1, 4, figsize=(15.2, 3.8), sharey=True)
for ax, b, ttl in zip(axes, betas_sel, titles_sel):
    sub = df_stat[df_stat["beta"] == b].sort_values("phi")
    ax.plot(sub["phi"], sub["eta_ref"], color=COLORS["numeric_bvp"], marker="o", ms=3.5,
            lw=1.6, linestyle="None", label=r"Numerical BVP ($\eta_{\mathrm{ref}}$)")
    ax.plot(sub["phi"], sub["eta_old"], color=COLORS["aris_bischoff"], linestyle="--",
            lw=1.8, label=r"Aris–Bischoff ($\eta_{\mathrm{AB}}$)")
    ax.plot(sub["phi"], sub["eta_hybrid"], color=COLORS["hybrid"], linestyle="-.",
            lw=1.8, label=r"Hybrid ($\eta_{\mathrm{hybrid}}$)")
    ax.plot(sub["phi"], sub["eta_prop"], color=COLORS["hybrid_v4"], linestyle="-",
            lw=2.1, label=r"Proposed ($\eta_{\mathrm{prop}}$)")
    ax.set_title(ttl, loc="left")
    ax.set_xlabel(r"Thiele modulus, $\phi$")
    ax.set_ylim(0.0, 1.05)

axes[0].set_ylabel(r"Effectiveness factor, $\eta$")
axes[0].legend(loc="lower left", fontsize=8.2)
plt.tight_layout(pad=1.2)
plt.savefig("figures/val_fig2_eta_curves.png")
plt.close(fig)

# ==============================================================================
# PART B: DYNAMIC VALIDATION IN A DEACTIVATING BATCH REACTOR (56-POINT SWEEP)
# ==============================================================================
print("\n=== PART B: DYNAMIC BATCH REACTOR VALIDATION (56 POINTS) ===")
KM, KV, KD, T_FINAL = 1.0, 1.0, 0.02, 20.0
_bvp_cache = {}


def run_batch(phi0, method, c0=5.0, n_eval=200):
    state = {"invalid": False}

    def rhs(t, y):
        C = max(y[0], 1e-10)
        beta_t = max(KM / C, 1e-8)
        a_t = np.exp(-KD * t)
        if method == "bvp":
            eta_t = eta_bvp_continuation(phi0, beta_t, cache=_bvp_cache)
        elif method == "ab":
            eta_t = eta_ab(phi0, beta_t)
        else:
            eta_t = eta_prop(phi0, beta_t)
        if np.isnan(eta_t):
            state["invalid"] = True
            eta_t = 0.0
        return [-KV * a_t * eta_t * C / (KM + C)]

    t_eval = np.linspace(0.0, T_FINAL, n_eval)
    sol = solve_ivp(rhs, [0.0, T_FINAL], [c0], t_eval=t_eval, method="RK45", rtol=1e-6, atol=1e-9)
    return sol.t, sol.y[0], state["invalid"]


phi_grid = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
beta0_grid = np.array([0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0])

rows_dyn = []
for phi0 in phi_grid:
    for b0 in beta0_grid:
        c0_loc = KM / b0
        _, C_bvp, inv = run_batch(phi0, "bvp", c0=c0_loc)
        _, C_ab, _ = run_batch(phi0, "ab", c0=c0_loc)
        _, C_hy, _ = run_batch(phi0, "prop", c0=c0_loc)
        if inv:
            rows_dyn.append({"phi0": phi0, "beta0": b0, "err_ab_pct": np.nan, "err_prop_pct": np.nan})
        else:
            Xf_bvp = 1.0 - C_bvp[-1] / c0_loc
            Xf_ab = 1.0 - C_ab[-1] / c0_loc
            Xf_hy = 1.0 - C_hy[-1] / c0_loc
            rows_dyn.append({
                "phi0": phi0,
                "beta0": b0,
                "X_bvp": Xf_bvp,
                "X_ab": Xf_ab,
                "X_prop": Xf_hy,
                "err_ab_pct": 100.0 * abs(Xf_ab - Xf_bvp) / max(Xf_bvp, 1e-6),
                "err_prop_pct": 100.0 * abs(Xf_hy - Xf_bvp) / max(Xf_bvp, 1e-6),
            })

df_dyn = pd.DataFrame(rows_dyn)
df_dyn.to_csv("data/val_appendix_batch_56pt.csv", index=False)

df_valid = df_dyn.dropna(subset=["err_ab_pct", "err_prop_pct"]).copy()
df_valid["prop_closer"] = df_valid["err_prop_pct"] <= df_valid["err_ab_pct"]

print(f"\n[Table 4: Dynamic Batch Global Summary (N = {len(df_valid)} valid points)]")
for name, col, wins in [
    ("Aris-Bischoff", "err_ab_pct", (~df_valid["prop_closer"]).sum()),
    ("Proposed",      "err_prop_pct", df_valid["prop_closer"].sum()),
]:
    print(f"{name:15s} | Mean: {df_valid[col].mean():.2f}% | Median: {df_valid[col].median():.2e}% | "
          f"Max: {df_valid[col].max():.2f}% | Closest: {wins}/{len(df_valid)} ({100*wins/len(df_valid):.0f}%)")

# Figure 3: Dynamic Batch Validation (1x3 composite panel with dedicated colorbar axis)
fig = plt.figure(figsize=(15.5, 4.5))
gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 0.055, 0.24, 1.25], wspace=0.12)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
cax = fig.add_subplot(gs[0, 2])
ax3 = fig.add_subplot(gs[0, 4])

piv_ab = df_dyn.pivot(index="beta0", columns="phi0", values="err_ab_pct")
piv_prop = df_dyn.pivot(index="beta0", columns="phi0", values="err_prop_pct")
vmax_dyn = max(np.nanmax(piv_ab.values), np.nanmax(piv_prop.values))

cmap_dyn = plt.cm.YlOrRd.copy()
cmap_dyn.set_bad(color="#dddddd")

for ax, piv, title, mark_ab_wins in [
    (ax1, piv_ab,   r"(a) Conversion error: $\eta_{\mathrm{AB}}$ (%)", False),
    (ax2, piv_prop, r"(b) Conversion error: $\eta_{\mathrm{prop}}$ (%)", True),
]:
    im = ax.imshow(piv.values, aspect="auto", origin="lower", cmap=cmap_dyn, vmin=0.0, vmax=vmax_dyn)
    ax.set_xticks(range(len(phi_grid)))
    ax.set_xticklabels([f"{v:g}" for v in phi_grid])
    ax.set_yticks(range(len(beta0_grid)))
    ax.set_yticklabels([f"{v:g}" for v in beta0_grid])
    ax.set_xlabel(r"Initial Thiele modulus, $\phi_0$")
    ax.set_title(title, loc="left", pad=8)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.grid(False)

    for i in range(len(beta0_grid)):
        for j in range(len(phi_grid)):
            val = piv.values[i, j]
            if np.isfinite(val):
                txt = f"{val:.1f}" if val >= 0.1 else "<0.1"
                color = "white" if val > 0.6 * vmax_dyn else "#222222"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.8, color=color)
                if mark_ab_wins and val > piv_ab.values[i, j]:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                           edgecolor=COLORS["hybrid_v4"], linewidth=1.6, linestyle="--"))

ax1.set_ylabel(r"Initial saturation parameter, $\beta_0$")
ax2.tick_params(axis="y", labelleft=False)

cbar = fig.colorbar(im, cax=cax)
cbar.set_label(r"Relative error in $X_{\mathrm{final}}$ (%)", labelpad=8)

# Panel (c): Representative C(t) profile
phi_ex, c0_ex = 3.0, 5.0
for m, col, ls, lbl in [
    ("bvp",  COLORS["numeric_bvp"],   "--", r"Numerical BVP ($\eta_{\mathrm{ref}}$)"),
    ("ab",   COLORS["aris_bischoff"], "-.", r"Aris–Bischoff ($\eta_{\mathrm{AB}}$)"),
    ("prop", COLORS["hybrid_v4"],     "-",  r"Proposed ($\eta_{\mathrm{prop}}$)"),
]:
    t, C, _ = run_batch(phi_ex, m, c0=c0_ex, n_eval=100)
    ax3.plot(t, C, color=col, linestyle=ls, label=lbl)

ax3.set_xlabel("Time, $t$ (s)")
ax3.set_ylabel(r"Substrate concentration, $C(t)$ ($\mathrm{mol\,L^{-1}}$)")
ax3.set_title(rf"(c) Batch profile ($\phi_0 = {phi_ex:g},\,\beta_0 = {KM/c0_ex:.2f}$)", loc="left", pad=8)
ax3.legend(loc="upper right")

plt.savefig("figures/val_fig3_batch_validation.png")
plt.close(fig)
print("\nSaved figures/val_fig1_static_heatmaps.png, val_fig2_eta_curves.png, val_fig3_batch_validation.png")

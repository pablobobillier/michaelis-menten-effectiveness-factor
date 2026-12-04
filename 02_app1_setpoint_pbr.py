"""
02_app1_setpoint_pbr.py
=======================
Reproduces Section 4 (Application I: Optimal Setpoint Tracking in a Jacket-Cooled
Packed-Bed Reactor), including cold-start CPU benchmarking and plant-model mismatch.

Outputs:
  - data/app1_table_base_case.csv
  - data/app1_table_sweep_cpu.csv
  - data/app1_table_sweep_error.csv
  - figures/app1_fig1_base_case_analysis.png
  - figures/app1_fig2_xtarget_sweep.png
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from eta_model import (
    apply_publication_style,
    COLORS,
    MARKERS,
    LINESTYLES,
    LABELS,
    eta_ab,
    eta_prop,
    eta_bvp_fast,
)

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)
apply_publication_style()

# ------------------------------------------------------------------------------
# 1. REACTOR PARAMETERS (Table 5 of manuscript)
# ------------------------------------------------------------------------------
R_gas = 8.314
E_a = 55000.0
k_ref = 0.08
T_ref = 308.0
Km_ref = 2.0
dH_rxn = -60000.0
rho_cp = 4.0e6
U_ht = 1200.0
a_v = 150.0
D_e = 1.0e-9
Rp = 2.0e-3

L_reactor = 3.0
A_cross = 0.05
Q_flow = 2.0e-4
C_in = 8.0
T_in = 303.0

kd_ref = 2.0e-6
E_d = 90000.0

T_j_min = 295.0
T_j_max = 315.0

T_horizon = 10.0 * 3600.0
N_stages = 10
dt_stage = T_horizon / N_stages


def k_rate(T):
    return k_ref * np.exp(-E_a / R_gas * (1.0 / T - 1.0 / T_ref))


def Km_T(T):
    return Km_ref * np.exp(0.15 * (T - T_ref) / T_ref)


def kd_rate(T):
    return kd_ref * np.exp(-E_d / R_gas * (1.0 / T - 1.0 / T_ref))


def phi_local(T):
    return Rp * np.sqrt(k_rate(T) / D_e)


def beta_local(T, C):
    return Km_T(T) / max(C, 1e-8)


_bvp_cache = {}
ETA_METHODS = {
    "numeric_bvp":   lambda phi, beta: eta_bvp_fast(phi, beta, cache=_bvp_cache, n_nodes=20, max_nodes=3000, tol=1e-5),
    "aris_bischoff": eta_ab,
    "hybrid_v4":     eta_prop,
}


# ------------------------------------------------------------------------------
# 2. PBR SIMULATION & SETPOINT CONTROLLER
# ------------------------------------------------------------------------------
def pbr_rhs(z, y, T_j, activity, eta_method):
    C, T = y
    C = max(C, 1e-10)
    eta = ETA_METHODS[eta_method](phi_local(T), beta_local(T, C))
    rate_obs = activity * eta * k_rate(T) * C / (Km_T(T) + C)
    dCdz = -(A_cross / Q_flow) * rate_obs
    dTdz = (A_cross / Q_flow) * ((-dH_rxn) * rate_obs - U_ht * a_v * (T - T_j)) / rho_cp
    return [dCdz, dTdz]


def simulate_pbr(T_j, activity, eta_method):
    sol = solve_ivp(
        pbr_rhs,
        [0.0, L_reactor],
        [C_in, T_in],
        args=(T_j, activity, eta_method),
        method="LSODA",
        max_step=L_reactor / 40.0,
    )
    return float(sol.y[0, -1]), float(sol.y[1, -1])


def conversion_at_Tj(T_j, activity, eta_method):
    C_out, _ = simulate_pbr(T_j, activity, eta_method)
    return 1.0 - C_out / C_in


def find_Tj_for_target(activity, eta_method, X_target):
    f_lo = conversion_at_Tj(T_j_min, activity, eta_method) - X_target
    f_hi = conversion_at_Tj(T_j_max, activity, eta_method) - X_target
    if f_hi < 0.0:
        return T_j_max
    if f_lo > 0.0:
        return T_j_min
    return brentq(
        lambda Tj: conversion_at_Tj(Tj, activity, eta_method) - X_target,
        T_j_min,
        T_j_max,
        xtol=1e-3,
    )


def run_setpoint_policy(eta_method, X_target):
    activity = 1.0
    mass_total = 0.0
    T_out_trace, a_trace, Tj_trace, conv_trace = [], [], [], []
    for _ in range(N_stages):
        T_j = find_Tj_for_target(activity, eta_method, X_target)
        C_out, T_out = simulate_pbr(T_j, activity, eta_method)
        mass_total += Q_flow * (C_in - C_out) * dt_stage
        conv_trace.append(1.0 - C_out / C_in)
        activity *= np.exp(-kd_rate(T_j) * dt_stage)
        T_out_trace.append(T_out)
        a_trace.append(activity)
        Tj_trace.append(T_j)
    return mass_total, {
        "T_out": np.array(T_out_trace),
        "activity": np.array(a_trace),
        "T_j": np.array(Tj_trace),
        "conversion": np.array(conv_trace),
    }


def evaluate_policy_on_true_plant(Tj_policy):
    """Apply a designed T_j policy to the exact numerical BVP plant."""
    activity = 1.0
    true_conv, true_act = [], []
    for T_j in Tj_policy:
        C_out, _ = simulate_pbr(T_j, activity, "numeric_bvp")
        true_conv.append(1.0 - C_out / C_in)
        activity *= np.exp(-kd_rate(T_j) * dt_stage)
        true_act.append(activity)
    return np.array(true_conv), np.array(true_act)


def timed_policy(method_name, X_target, n_reps_bvp=3, n_reps_approx=7):
    """Cold-start CPU benchmark: clears BVP cache before EVERY repetition."""
    n_reps = n_reps_bvp if method_name == "numeric_bvp" else n_reps_approx
    times = []
    mass_opt, traj = None, None
    for _ in range(n_reps):
        _bvp_cache.clear()
        t0 = time.perf_counter()
        mass_opt, traj = run_setpoint_policy(method_name, X_target)
        times.append(time.perf_counter() - t0)
    times = np.array(times)
    return {
        "mass": mass_opt,
        "traj": traj,
        "cpu_median": float(np.median(times)),
        "cpu_mean": float(np.mean(times)),
        "cpu_std": float(np.std(times)),
    }


# ------------------------------------------------------------------------------
# 3. BASE CASE EVALUATION & PLANT-MODEL MISMATCH
# ------------------------------------------------------------------------------
conv_mid = conversion_at_Tj(0.5 * (T_j_min + T_j_max), 1.0, "hybrid_v4")
conv_dec = conversion_at_Tj(T_j_max, 0.6, "hybrid_v4")
X_TARGET_BASE = round(0.5 * (conv_mid + conv_dec), 4)
print(f"Calibrated base-case target conversion: X_target = {X_TARGET_BASE:.4f}")

base_results = {}
rows_base = []
for m in ETA_METHODS:
    res = timed_policy(m, X_TARGET_BASE)
    true_conv, true_act = evaluate_policy_on_true_plant(res["traj"]["T_j"])
    res["true_conv"] = true_conv
    res["true_act"] = true_act
    base_results[m] = res
    rows_base.append({
        "Method": m,
        "CPU_median_s": res["cpu_median"],
        "CPU_mean_s": res["cpu_mean"],
        "CPU_std_s": res["cpu_std"],
        "Final_Activity": res["traj"]["activity"][-1],
        "Activity_Loss_pct": 100.0 * (1.0 - res["traj"]["activity"][-1]),
        "True_Conv_MAE_pct": 100.0 * np.mean(np.abs(true_conv - X_TARGET_BASE)),
        "Tj_init_K": res["traj"]["T_j"][0],
        "Tj_final_K": res["traj"]["T_j"][-1],
    })

df_base = pd.DataFrame(rows_base)
print("\n=== APPLICATION I: BASE CASE SUMMARY ===")
print(df_base.to_string(index=False))
df_base.to_csv("data/app1_table_base_case.csv", index=False)

# ------------------------------------------------------------------------------
# 4. PARAMETRIC SWEEP OVER X_TARGET
# ------------------------------------------------------------------------------
X_target_sweep = np.round(np.linspace(0.6 * X_TARGET_BASE, 1.15 * X_TARGET_BASE, 6), 4)
print(f"\nRunning X_target sweep: {X_target_sweep}")

rows_sweep = []
sweep_policies = {}
for X_t in X_target_sweep:
    for m in ETA_METHODS:
        res = timed_policy(m, X_t)
        sweep_policies[(X_t, m)] = res["traj"]
        rows_sweep.append({
            "X_target": X_t,
            "Method": m,
            "CPU_median_s": res["cpu_median"],
            "CPU_mean_s": res["cpu_mean"],
            "CPU_std_s": res["cpu_std"],
            "Final_Activity": res["traj"]["activity"][-1],
        })

df_sweep = pd.DataFrame(rows_sweep)
df_sweep.to_csv("data/app1_table_sweep_cpu.csv", index=False)

rows_err = []
for X_t in X_target_sweep:
    Tj_ref = sweep_policies[(X_t, "numeric_bvp")]["T_j"]
    for m in ["aris_bischoff", "hybrid_v4"]:
        Tj_m = sweep_policies[(X_t, m)]["T_j"]
        diff = np.abs(Tj_m - Tj_ref)
        rows_err.append({
            "X_target": X_t,
            "Method": m,
            "Mean_Abs_Err_K": float(np.mean(diff)),
            "Max_Abs_Err_K": float(np.max(diff)),
        })

df_sweep_err = pd.DataFrame(rows_err)
df_sweep_err.to_csv("data/app1_table_sweep_error.csv", index=False)

cpu_agg = df_sweep.groupby("Method")["CPU_median_s"].agg(
    Median_s="median", Mean_s="mean", Std_s="std", Min_s="min", Max_s="max"
).reset_index()
cpu_agg["CV_pct"] = 100.0 * cpu_agg["Std_s"] / cpu_agg["Mean_s"]
bvp_med = cpu_agg.loc[cpu_agg["Method"] == "numeric_bvp", "Median_s"].values[0]
cpu_agg["Speedup_vs_BVP"] = bvp_med / cpu_agg["Median_s"]

err_agg = df_sweep_err.groupby("Method")["Mean_Abs_Err_K"].agg(
    Median_K="median", Mean_K="mean", Std_K="std", Max_K="max"
).reset_index()
err_agg["CV_pct"] = 100.0 * err_agg["Std_K"] / err_agg["Mean_K"]

print("\n=== AGGREGATED CPU STATISTICS (Table 6) ===")
print(cpu_agg.to_string(index=False))
print("\n=== AGGREGATED POLICY ERROR STATISTICS (Table 7) ===")
print(err_agg.to_string(index=False))

# ------------------------------------------------------------------------------
# 5. FIGURE 4: BASE CASE 2x2 PANEL
# ------------------------------------------------------------------------------
t_step = np.arange(N_stages + 1) * (dt_stage / 3600.0)
t_mid = np.arange(N_stages) * (dt_stage / 3600.0)

fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
ax1, ax2, ax3, ax4 = axes.ravel()

for m in ETA_METHODS:
    Tj = base_results[m]["traj"]["T_j"]
    ax1.step(t_step, np.append(Tj, Tj[-1]), where="post",
             color=COLORS[m], linestyle=LINESTYLES[m], label=LABELS[m])
ax1.set_xlabel("Operating time (h)")
ax1.set_ylabel(r"Jacket temperature, $T_j$ (K)")
ax1.set_title("(a) Optimal jacket temperature policy", loc="left")
ax1.legend(loc="upper left")

Tj_bvp = base_results["numeric_bvp"]["traj"]["T_j"]
for m in ["aris_bischoff", "hybrid_v4"]:
    err = base_results[m]["traj"]["T_j"] - Tj_bvp
    ax2.plot(t_mid + 0.5, err, color=COLORS[m], marker=MARKERS[m],
             linestyle=LINESTYLES[m], label=LABELS[m])
ax2.axhline(0.0, color="#222222", linewidth=1.0, linestyle=":")
ax2.set_xlabel("Operating time (h)")
ax2.set_ylabel(r"Policy error, $T_j^{\mathrm{method}} - T_j^{\mathrm{BVP}}$ (K)")
ax2.set_title("(b) Stage-wise temperature policy bias", loc="left")
ax2.legend(loc="center right")

for m in ETA_METHODS:
    act = np.insert(base_results[m]["traj"]["activity"], 0, 1.0)
    ax3.plot(t_step, act, color=COLORS[m], linestyle=LINESTYLES[m],
             marker=MARKERS[m], markersize=4.5, label=LABELS[m])
ax3.set_xlabel("Operating time (h)")
ax3.set_ylabel(r"Normalized catalyst activity, $a(t)$")
ax3.set_title("(c) Catalyst deactivation trajectory", loc="left")
ax3.legend(loc="lower left")

ax4.axhline(X_TARGET_BASE, color="#222222", linewidth=1.4, linestyle=":",
            label=rf"Target ($X_{{\mathrm{{target}}}} = {X_TARGET_BASE:.3f}$)")
for m in ["aris_bischoff", "hybrid_v4"]:
    ax4.plot(t_mid + 0.5, base_results[m]["true_conv"], color=COLORS[m],
             marker=MARKERS[m], linestyle=LINESTYLES[m], label=LABELS[m])
ax4.set_xlabel("Operating time (h)")
ax4.set_ylabel(r"True outlet conversion, $X_{\mathrm{true}}$")
ax4.set_title("(d) Closed-loop tracking on exact BVP plant", loc="left")
ax4.legend(loc="best")

plt.tight_layout(pad=1.6)
plt.savefig("figures/app1_fig1_base_case_analysis.png")
plt.close(fig)

# ------------------------------------------------------------------------------
# 6. FIGURE 5: X_TARGET SWEEP (1x3 PANEL)
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
ax1, ax2, ax3 = axes

for m in ["aris_bischoff", "hybrid_v4"]:
    sub = df_sweep_err[df_sweep_err["Method"] == m]
    ax1.plot(sub["X_target"], sub["Mean_Abs_Err_K"], color=COLORS[m],
             marker=MARKERS[m], linestyle=LINESTYLES[m], label=LABELS[m])
    ax1.fill_between(sub["X_target"], sub["Mean_Abs_Err_K"], sub["Max_Abs_Err_K"],
                     color=COLORS[m], alpha=0.12)
ax1.set_xlabel(r"Target conversion, $X_{\mathrm{target}}$")
ax1.set_ylabel(r"Policy error, $|\Delta T_j|$ (K)")
ax1.set_title("(a) Policy error (mean & max band)", loc="left")
ax1.legend(loc="upper left")

for m in ETA_METHODS:
    sub = df_sweep[df_sweep["Method"] == m]
    ax2.errorbar(sub["X_target"], sub["CPU_median_s"], yerr=sub["CPU_std_s"],
                 color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                 capsize=3, label=LABELS[m])
ax2.set_yscale("log")
ax2.set_xlabel(r"Target conversion, $X_{\mathrm{target}}$")
ax2.set_ylabel("Wall-clock CPU time (s)")
ax2.set_title("(b) Computational cost (cold-start)", loc="left")
ax2.legend(loc="center right")

piv = df_sweep.pivot(index="X_target", columns="Method", values="CPU_median_s")
for m in ["aris_bischoff", "hybrid_v4"]:
    ax3.plot(piv.index, piv["numeric_bvp"] / piv[m], color=COLORS[m],
             marker=MARKERS[m], linestyle=LINESTYLES[m], label=LABELS[m])
ax3.set_xlabel(r"Target conversion, $X_{\mathrm{target}}$")
ax3.set_ylabel(r"Speedup vs. BVP ($\times$)")
ax3.set_title("(c) Computational speedup", loc="left")
ax3.legend(loc="best")

plt.tight_layout(pad=1.5)
plt.savefig("figures/app1_fig2_xtarget_sweep.png")
plt.close(fig)
print("\nSaved figures/app1_fig1_base_case_analysis.png & figures/app1_fig2_xtarget_sweep.png")

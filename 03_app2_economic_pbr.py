"""
03_app2_economic_pbr.py
=======================
Reproduces Section 5 (Application II: 24-Variable Economic Dynamic Optimization
of a Packed-Bed Reactor), including cold-start CPU benchmarking, product price
sweep, and plant-model mismatch evaluation.

Outputs:
  - data/app2_table_base_case.csv
  - data/app2_table_price_sweep.csv
  - figures/app2_fig1_base_case.png
  - figures/app2_fig2_price_sweep.png
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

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
# 1. REACTOR & ECONOMIC PARAMETERS (Tables 5 & 8 of manuscript)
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
C_in = 8.0
T_in = 303.0

kd_ref = 2.0e-6
E_d = 90000.0

T_horizon = 24.0 * 3600.0
N_stages = 12
dt_stage = T_horizon / N_stages

T_j_min, T_j_max = 295.0, 315.0
Q_min, Q_max = 0.4e-4, 2.5e-4

PRICE_PROD_BASE = 400.0
COST_SUB = 25.0
COST_UTIL = 0.02
A_MIN_FINAL = 0.78
OBJ_SCALE = 5000.0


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
    "numeric_bvp":   lambda phi, beta: eta_bvp_fast(phi, beta, cache=_bvp_cache, n_nodes=18, max_nodes=2500, tol=1e-5),
    "aris_bischoff": eta_ab,
    "hybrid_v4":     eta_prop,
}


# ------------------------------------------------------------------------------
# 2. PBR SIMULATION & NORMALIZED 24-VARIABLE ECONOMIC OCP (SLSQP)
# ------------------------------------------------------------------------------
def simulate_pbr_stage(T_j, Q, activity, eta_method):
    def rhs(z, y):
        C = max(y[0], 1e-10)
        T = y[1]
        eta = ETA_METHODS[eta_method](phi_local(T), beta_local(T, C))
        rate_obs = activity * eta * k_rate(T) * C / (Km_T(T) + C)
        dCdz = -(A_cross / Q) * rate_obs
        dTdz = (A_cross / Q) * ((-dH_rxn) * rate_obs - U_ht * a_v * (T - T_j)) / rho_cp
        return [dCdz, dTdz]

    sol = solve_ivp(
        rhs, [0.0, L_reactor], [C_in, T_in],
        method="RK45", rtol=1e-5, atol=1e-7, max_step=L_reactor / 25.0
    )
    return float(sol.y[0, -1]), float(sol.y[1, -1])


def unpack_controls(u_norm):
    Tj = T_j_min + u_norm[:N_stages] * (T_j_max - T_j_min)
    Q = Q_min + u_norm[N_stages:] * (Q_max - Q_min)
    return Tj, Q


def evaluate_horizon(Tj_vec, Q_vec, eta_method, price_prod):
    activity = 1.0
    profit = 0.0
    mass_prod = 0.0
    a_trace, conv_trace = [], []
    dt_h = dt_stage / 3600.0

    for i in range(N_stages):
        C_out, _ = simulate_pbr_stage(Tj_vec[i], Q_vec[i], activity, eta_method)
        m_i = Q_vec[i] * (C_in - C_out) * dt_stage
        s_i = Q_vec[i] * C_in * dt_stage
        util_i = COST_UTIL * ((Tj_vec[i] - T_j_min) ** 2) * dt_h

        mass_prod += m_i
        profit += price_prod * m_i - COST_SUB * s_i - util_i
        conv_trace.append(1.0 - C_out / C_in)

        activity *= np.exp(-kd_rate(Tj_vec[i]) * dt_stage)
        a_trace.append(activity)

    return profit, mass_prod, np.array(a_trace), np.array(conv_trace)


def solve_economic_ocp(eta_method, price_prod):
    u0 = np.concatenate([np.full(N_stages, 0.65), np.full(N_stages, 0.40)])
    bounds = [(0.0, 1.0)] * (2 * N_stages)

    def obj(u):
        Tj, Q = unpack_controls(u)
        profit, _, _, _ = evaluate_horizon(Tj, Q, eta_method, price_prod)
        return -profit / OBJ_SCALE

    def act_constraint(u):
        Tj, _ = unpack_controls(u)
        return np.exp(-np.sum(kd_rate(Tj) * dt_stage)) - A_MIN_FINAL

    res = minimize(
        obj, u0, method="SLSQP", bounds=bounds,
        constraints=[{"type": "ineq", "fun": act_constraint}],
        options={"ftol": 1e-4, "eps": 2e-3, "maxiter": 50, "disp": False},
    )
    Tj_opt, Q_opt = unpack_controls(res.x)
    profit_m, mass_m, a_trace, conv_trace = evaluate_horizon(Tj_opt, Q_opt, eta_method, price_prod)
    return {
        "Tj": Tj_opt, "Q": Q_opt,
        "profit_model": profit_m, "mass_model": mass_m,
        "activity": a_trace, "conversion": conv_trace,
        "converged": res.success, "nit": res.nit, "nfev": res.nfev,
    }


def benchmark_ocp(eta_method, price_prod, n_reps_bvp=1, n_reps_approx=3):
    n_reps = n_reps_bvp if eta_method == "numeric_bvp" else n_reps_approx
    times = []
    out = None
    for _ in range(n_reps):
        _bvp_cache.clear()
        t0 = time.perf_counter()
        out = solve_economic_ocp(eta_method, price_prod)
        times.append(time.perf_counter() - t0)
    out["cpu_median"] = float(np.median(times))
    out["cpu_std"] = float(np.std(times))
    return out


# ------------------------------------------------------------------------------
# 3. BASE CASE EVALUATION & PLANT-MODEL MISMATCH
# ------------------------------------------------------------------------------
print(f"=== APPLICATION II: 24h BASE CASE (price={PRICE_PROD_BASE} $/mol, a_N >= {A_MIN_FINAL}) ===")
base_res = {}
rows_base = []

for m in ETA_METHODS:
    print(f"Solving 24-variable OCP with {m}...")
    res = benchmark_ocp(m, PRICE_PROD_BASE)
    profit_true, mass_true, _, _ = evaluate_horizon(res["Tj"], res["Q"], "numeric_bvp", PRICE_PROD_BASE)
    res["profit_true"] = profit_true
    res["mass_true"] = mass_true
    base_res[m] = res

Tj_ref_base = base_res["numeric_bvp"]["Tj"]
Q_ref_base = base_res["numeric_bvp"]["Q"]
J_ref_base = base_res["numeric_bvp"]["profit_true"]

for m in ETA_METHODS:
    res = base_res[m]
    rows_base.append({
        "Method": m,
        "CPU_s": res["cpu_median"],
        "Converged": res["converged"],
        "Nit": res["nit"],
        "Profit_Model_$": res["profit_model"],
        "Profit_True_BVP_$": res["profit_true"],
        "Pred_Err_pct": 100.0 * abs(res["profit_model"] - res["profit_true"]) / res["profit_true"],
        "True_Profit_Loss_pct": 100.0 * (J_ref_base - res["profit_true"]) / J_ref_base,
        "Tj_MAE_K": float(np.mean(np.abs(res["Tj"] - Tj_ref_base))),
        "Q_MAPE_pct": float(100.0 * np.mean(np.abs(res["Q"] - Q_ref_base) / Q_ref_base)),
        "Final_Activity": res["activity"][-1],
    })

df_base = pd.DataFrame(rows_base)
print("\n=== BASE CASE SUMMARY ===")
print(df_base.to_string(index=False))
df_base.to_csv("data/app2_table_base_case.csv", index=False)

# ------------------------------------------------------------------------------
# 4. PRODUCT PRICE SWEEP
# ------------------------------------------------------------------------------
PRICE_SWEEP = [320.0, 400.0, 480.0]
print(f"\nRunning product price sweep: {PRICE_SWEEP}")

rows_sweep = []
for p in PRICE_SWEEP:
    if p == PRICE_PROD_BASE:
        res_p = base_res
    else:
        res_p = {}
        for m in ETA_METHODS:
            print(f"  Price={p} | Method={m}...")
            r = benchmark_ocp(m, p)
            r["profit_true"], _, _, _ = evaluate_horizon(r["Tj"], r["Q"], "numeric_bvp", p)
            res_p[m] = r

    J_ref = res_p["numeric_bvp"]["profit_true"]
    Tj_ref = res_p["numeric_bvp"]["Tj"]
    Q_ref = res_p["numeric_bvp"]["Q"]
    for m in ETA_METHODS:
        r = res_p[m]
        rows_sweep.append({
            "Price": p,
            "Method": m,
            "CPU_s": r["cpu_median"],
            "Profit_Model_$": r["profit_model"],
            "Profit_True_$": r["profit_true"],
            "Pred_Err_pct": 100.0 * abs(r["profit_model"] - r["profit_true"]) / r["profit_true"],
            "True_Profit_Loss_pct": 100.0 * (J_ref - r["profit_true"]) / J_ref,
            "Tj_MAE_K": float(np.mean(np.abs(r["Tj"] - Tj_ref))),
            "Q_MAPE_pct": float(100.0 * np.mean(np.abs(r["Q"] - Q_ref) / Q_ref)),
        })

df_sweep = pd.DataFrame(rows_sweep)
print("\n=== PRICE SWEEP SUMMARY (Table 9) ===")
print(df_sweep.to_string(index=False))
df_sweep.to_csv("data/app2_table_price_sweep.csv", index=False)

# ------------------------------------------------------------------------------
# 5. FIGURE 6: BASE CASE 2x2 PANEL
# ------------------------------------------------------------------------------
t_step = np.arange(N_stages + 1) * (dt_stage / 3600.0)

fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2))
ax1, ax2, ax3, ax4 = axes.ravel()

for m in ETA_METHODS:
    Tj = base_res[m]["Tj"]
    ax1.step(t_step, np.append(Tj, Tj[-1]), where="post",
             color=COLORS[m], linestyle=LINESTYLES[m], label=LABELS[m])
ax1.set_xlabel("Operating time (h)")
ax1.set_ylabel(r"Jacket temperature, $T_j$ (K)")
ax1.set_title("(a) Optimal jacket temperature policy", loc="left")
ax1.legend(loc="upper left")

for m in ETA_METHODS:
    Q_plot = 1e4 * base_res[m]["Q"]
    ax2.step(t_step, np.append(Q_plot, Q_plot[-1]), where="post",
             color=COLORS[m], linestyle=LINESTYLES[m], label=LABELS[m])
ax2.set_xlabel("Operating time (h)")
ax2.set_ylabel(r"Feed flow rate, $Q$ ($10^{-4}\,\mathrm{m^3\,s^{-1}}$)")
ax2.set_title("(b) Optimal feed flow rate policy", loc="left")
ax2.legend(loc="lower left")

ax3.axhline(A_MIN_FINAL, color="#CC79A7", linestyle=":", linewidth=1.6,
            label=rf"Lower bound ($a_{{\min}} = {A_MIN_FINAL:.2f}$)")
for m in ETA_METHODS:
    act = np.insert(base_res[m]["activity"], 0, 1.0)
    ax3.plot(t_step, act, color=COLORS[m], linestyle=LINESTYLES[m],
             marker=MARKERS[m], markersize=4.5, label=LABELS[m])
ax3.set_xlabel("Operating time (h)")
ax3.set_ylabel(r"Normalized catalyst activity, $a(t)$")
ax3.set_title("(c) Catalyst activity trajectory", loc="left")
ax3.legend(loc="lower left")

methods_ord = ["numeric_bvp", "aris_bischoff", "hybrid_v4"]
x_pos = np.arange(len(methods_ord))
w_bar = 0.34
p_mod = [base_res[m]["profit_model"] for m in methods_ord]
p_true = [base_res[m]["profit_true"] for m in methods_ord]

b1 = ax4.bar(x_pos - w_bar / 2, p_mod, w_bar, color="#999999", alpha=0.80, label="Model-predicted profit")
b2 = ax4.bar(x_pos + w_bar / 2, p_true, w_bar, color=[COLORS[m] for m in methods_ord], label="True profit on BVP plant")
ax4.set_xticks(x_pos)
ax4.set_xticklabels([r"BVP ($\eta_{\mathrm{ref}}$)", r"AB ($\eta_{\mathrm{AB}}$)", r"Prop. ($\eta_{\mathrm{prop}}$)"])
ax4.set_ylabel("Cumulative net profit ($)")
ax4.set_title("(d) Predicted vs. true plant profit", loc="left")
ymax_bar = max(max(p_mod), max(p_true))
ax4.set_ylim(0, ymax_bar * 1.28)
for rect in list(b1) + list(b2):
    h = rect.get_height()
    ax4.text(rect.get_x() + rect.get_width() / 2, h + ymax_bar * 0.015, f"{h:,.0f}",
             ha="center", va="bottom", fontsize=8.2)
ax4.legend(loc="upper left", ncol=2, fontsize=8.2)

plt.tight_layout(pad=1.6)
plt.savefig("figures/app2_fig1_base_case.png")
plt.close(fig)

# ------------------------------------------------------------------------------
# 6. FIGURE 7: PRICE SWEEP (1x3 PANEL)
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
ax1, ax2, ax3 = axes

for m in ["aris_bischoff", "hybrid_v4"]:
    sub = df_sweep[df_sweep["Method"] == m]
    ax1.plot(sub["Price"], sub["Pred_Err_pct"], color=COLORS[m],
             marker=MARKERS[m], linestyle=LINESTYLES[m], label=LABELS[m])
ax1.set_xlabel(r"Product price, $p_{\mathrm{prod}}$ ($\mathrm{\$\,mol^{-1}}$)")
ax1.set_ylabel("Profit prediction error vs. BVP (%)")
ax1.set_title("(a) Economic model mismatch", loc="left")
ax1.legend(loc="best")

for m in ETA_METHODS:
    sub = df_sweep[df_sweep["Method"] == m]
    ax2.plot(sub["Price"], sub["CPU_s"], color=COLORS[m],
             marker=MARKERS[m], linestyle=LINESTYLES[m], label=LABELS[m])
ax2.set_yscale("log")
ax2.set_xlabel(r"Product price, $p_{\mathrm{prod}}$ ($\mathrm{\$\,mol^{-1}}$)")
ax2.set_ylabel("Wall-clock CPU time (s)")
ax2.set_title("(b) Computational cost (cold-start)", loc="left")
ax2.legend(loc="center right")

piv_cpu = df_sweep.pivot(index="Price", columns="Method", values="CPU_s")
for m in ["aris_bischoff", "hybrid_v4"]:
    ax3.plot(piv_cpu.index, piv_cpu["numeric_bvp"] / piv_cpu[m],
             color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m], label=LABELS[m])
ax3.set_xlabel(r"Product price, $p_{\mathrm{prod}}$ ($\mathrm{\$\,mol^{-1}}$)")
ax3.set_ylabel(r"Speedup vs. BVP ($\times$)")
ax3.set_title("(c) Computational speedup", loc="left")
ax3.legend(loc="best")

plt.tight_layout(pad=1.5)
plt.savefig("figures/app2_fig2_price_sweep.png")
plt.close(fig)
print("\nSaved figures/app2_fig1_base_case.png & figures/app2_fig2_price_sweep.png")

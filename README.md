# A Computationally Efficient Approximation for the Effectiveness Factor in Michaelis–Menten Kinetics

This repository contains the Python source code, reference datasets, and publication-quality figures accompanying the manuscript:

> **A Computationally Efficient Approximation for the Effectiveness Factor in Michaelis–Menten Kinetics**  
> *Submitted to Computers & Chemical Engineering*

## Overview

Evaluating the intraparticle effectiveness factor ($\eta$) for Michaelis–Menten kinetics inside dynamic reactor simulation and optimal control loops requires balancing the computational cost of solving a nonlinear boundary value problem (BVP) against the structural bias of classical Aris–Bischoff ($\eta_{\mathrm{AB}}$) approximations.

This repository provides:
- The closed-form, differentiable hybrid approximation ($\eta_{\mathrm{prop}}$) anchoring exact zero-order and first-order asymptotic limits with a localized log-Gaussian correction.
- Complete scripts to reproduce the **225-point static validation**, the **56-point deactivating batch reactor benchmark**, **Application I** (10-stage PBR setpoint tracking), and **Application II** (24-variable economic dynamic optimization).
- All generated CSV tables and 300 DPI figures included in the manuscript.

## Repository Structure

```text
├── eta_model.py                    # Standalone module: eta_prop, eta_hybrid, eta_ab, and numerical BVP solver
├── 01_validation_static_batch.py   # Section 3: 225-pt static grid + 56-pt batch reactor validation (Figs. 1–3, Tables 1–4, Appendix A)
├── 02_app1_setpoint_pbr.py         # Section 4: Application I – PBR setpoint tracking & plant-model mismatch (Figs. 4–5, Tables 6–7)
├── 03_app2_economic_pbr.py         # Section 5: Application II – 24-variable economic OCP & price sweep (Figs. 6–7, Table 9)
├── data/                           # Reference 225-pt BVP grid and output CSV tables
├── figures/                        # Publication-quality figures (300 DPI)
├── requirements.txt                # Python dependencies
└── README.md

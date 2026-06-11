#!/usr/bin/env python3
"""
chao0.py — Chaos & parametric sensitivity of the 10-species
           Boehm-2014 JAK-STAT5 + SOCS feedback reaction-diffusion PDE.

Model
-----
8 observable species: nucpApA, pApA, STAT5A, pApB, nucpApB, STAT5B, nucpBpB, pBpB
2 hidden species: RJ_active (receptor-JAK), SOCS (negative-feedback inhibitor)

PDE form:  ∂u_i/∂t = D_i ∇²u_i + R_i(u),   i = 0..9
           on [0,1] with periodic BC (1-D simplification for computational speed).

Chemical reactions → ODE:
  - Phosphorylation (mass-action, 2nd order, JAK-gated): 2·STAT5A → pApA, etc.
  - Nuclear import / export (1st order)
  - Cytosolic & nuclear dephosphorylation (1st order)
  - JAK activation by EPO / deactivation (1st order)
  - SOCS induction (nuclear dimers → SOCS) and decay (1st order)
  - SOCS inhibition of JAK (2nd order)

Selected parameters for perturbation (5 key feedback-loop parameters):
  P1: k_phos            — phosphorylation rate (signal amplification)
  P2: k_socs_inhibition — SOCS→JAK negative feedback
  P3: k_jak_activation  — EPO→JAK positive feedback
  P4: k_exp_homo        — nuclear export of homodimers (delay control)
  P5: k_nuc_dephos_homo — nuclear dephosphorylation (signal termination)

Analyses:
  (A) Baseline ODE trajectory (T = 4800 min, pure physics, no data fitting)
  (B) Parameter perturbation: δ ∈ {±0.1%, ±1%, ±5%} → trajectory divergence
  (C) IC-based Lyapunov exponent estimation (Benettin renormalization)
  (D) Bifurcation scan: k_socs_inhibition × [0.2, 8.0]
  (E) 1-D PDE simulation: baseline vs perturbed spatial patterns
  (F) Multi-parameter simultaneous perturbation (interaction effects)

All rate constants use sum16 learned values (Boehm base × learned scale).
SOCS feedback is activated by setting total_stat5 = 1.0 (matching the
normalised IC where STAT5A(0) = STAT5B(0) = 1.0).

Usage:
  python chao0.py [--T 4800] [--outdir chao0] [--pde-Nx 128] [--pde-T 600]
"""

import argparse
import csv
import json
import os
import time as timer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.fft import irfft, rfft, rfftfreq
from scipy.integrate import solve_ivp

# ═════════════════════════════════════════════════════════════════════
# 1.  MODEL DEFINITION
# ═════════════════════════════════════════════════════════════════════

SPECIES = [
    "nucpApA", "pApA", "STAT5A", "pApB", "nucpApB",
    "STAT5B", "nucpBpB", "pBpB", "RJ_active", "SOCS",
]
NS = 10

# ── Boehm 2014 base rate constants ──────────────────────────────────
BOEHM_BASE = dict(
    epo_degradation     = 0.0,              # constant EPO (autonomous system)
    k_phos              = 1.57676469913504e4,
    phos_prefactor      = 1.25e-7,
    k_imp_homo          = 9.68076817909446e4,
    k_imp_hetero        = 0.0163701561812467,
    k_exp_homo          = 0.0061723799618614,
    k_exp_hetero        = 1.00097114635938e-5,
    total_stat5         = 1.0,              # normalised (SOCS feedback active)
    ratio               = 0.693,
    k_dephos_homo       = 0.08,
    k_dephos_hetero     = 0.06,
    k_nuc_dephos_homo   = 0.12,
    k_nuc_dephos_hetero = 0.10,
    k_jak_activation    = 1.50,
    k_jak_deactivation  = 0.20,
    k_socs_induction    = 2.00,
    k_socs_decay        = 0.08,
    k_socs_inhibition   = 0.80,
)

# ── Sum16 learned scale factors (Arm A inverse stage) ───────────────
SUM16_SCALES = dict(
    s_phos_aa       = 0.80040365,
    s_phos_ab       = 0.89234996,
    s_phos_bb       = 1.77442193,
    s_imp_aa        = 0.95702255,
    s_imp_ab        = 1.16532362,
    s_imp_bb        = 0.95583892,
    s_exp_aa        = 0.15498252,
    s_exp_ab        = 0.80826837,
    s_exp_bb        = 0.15478498,
    s_epo_decay     = 0.86526328,
    s_dephos_aa     = 1.39994693,
    s_dephos_ab     = 0.92630845,
    s_dephos_bb     = 1.19994390,
    s_nuc_dephos_aa = 1.19496799,
    s_nuc_dephos_ab = 0.86977655,
    s_nuc_dephos_bb = 1.09566534,
    s_jak_act       = 0.87668091,
    s_jak_deact     = 1.12412798,
    s_socs_ind      = 0.90307045,
    s_socs_dec      = 1.00168228,
    s_socs_inh      = 1.06303287,
)

# ── Sum16 learned diffusion coefficients ────────────────────────────
SUM16_DIFFUSION = dict(
    D_nucpApA   = 0.00085906,
    D_pApA      = 0.00997781,
    D_STAT5A    = 0.02640924,
    D_pApB      = 0.01001566,
    D_nucpApB   = 0.00088149,
    D_STAT5B    = 0.02489195,
    D_nucpBpB   = 0.00085948,
    D_pBpB      = 0.00996914,
    D_RJ_active = 0.00175844,
    D_SOCS      = 0.00192747,
)

# ── Merge into single parameter dict ───────────────────────────────
BASE_PARAMS = {**BOEHM_BASE, **SUM16_SCALES, **SUM16_DIFFUSION}

# ── Initial conditions (normalised) ────────────────────────────────
IC = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.02])

# ── Parameters selected for perturbation ───────────────────────────
PERTURB_KEYS = [
    "k_phos",            # signal amplification
    "k_socs_inhibition", # SOCS→JAK negative feedback
    "k_jak_activation",  # EPO→JAK positive feedback
    "k_exp_homo",        # nuclear export (delay control)
    "k_nuc_dephos_homo", # nuclear dephosphorylation
]
PERTURB_DELTAS = [-0.05, -0.01, -0.001, 0.001, 0.01, 0.05]


# ═════════════════════════════════════════════════════════════════════
# 2.  ODE RIGHT-HAND SIDE (10-species)
# ═════════════════════════════════════════════════════════════════════

def rhs(t, y, p):
    """Right-hand side of the 10-species ODE (autonomous, epo_deg=0)."""
    (nucpApA, pApA, STAT5A, pApB, nucpApB,
     STAT5B, nucpBpB, pBpB, RJ, SOCS) = np.maximum(y, 0.0)

    # EPO signal (constant since epo_degradation = 0)
    epo = np.exp(-p["epo_degradation"] * p["s_epo_decay"] * t)

    # Phosphorylation rate (JAK-gated, mass-action)
    phos = p["phos_prefactor"] * p["k_phos"] * epo * RJ

    # Phosphorylation + dimerisation (2nd order)
    r1 = p["s_phos_aa"] * phos * STAT5A ** 2
    r2 = p["s_phos_ab"] * phos * STAT5A * STAT5B
    r3 = p["s_phos_bb"] * phos * STAT5B ** 2

    # Nuclear import (1st order)
    r4 = p["s_imp_aa"] * p["k_imp_homo"]   * pApA
    r5 = p["s_imp_ab"] * p["k_imp_hetero"] * pApB
    r6 = p["s_imp_bb"] * p["k_imp_homo"]   * pBpB

    # Nuclear export + dissociation (1st order)
    r7 = p["s_exp_aa"] * p["k_exp_homo"]   * nucpApA
    r8 = p["s_exp_ab"] * p["k_exp_hetero"] * nucpApB
    r9 = p["s_exp_bb"] * p["k_exp_homo"]   * nucpBpB

    # Cytosolic dephosphorylation (1st order)
    d1 = p["s_dephos_aa"] * p["k_dephos_homo"]   * pApA
    d2 = p["s_dephos_ab"] * p["k_dephos_hetero"] * pApB
    d3 = p["s_dephos_bb"] * p["k_dephos_homo"]   * pBpB

    # Nuclear dephosphorylation (1st order)
    nd1 = p["s_nuc_dephos_aa"] * p["k_nuc_dephos_homo"]   * nucpApA
    nd2 = p["s_nuc_dephos_ab"] * p["k_nuc_dephos_hetero"] * nucpApB
    nd3 = p["s_nuc_dephos_bb"] * p["k_nuc_dephos_homo"]   * nucpBpB

    # JAK receptor dynamics
    jak_act   = p["s_jak_act"]   * p["k_jak_activation"]   * epo * max(1 - RJ, 0)
    jak_deact = p["s_jak_deact"] * p["k_jak_deactivation"] * RJ

    # SOCS negative feedback loop
    nuc_sum  = nucpApA + nucpApB + nucpBpB
    socs_ind = p["s_socs_ind"] * p["k_socs_induction"]  * nuc_sum / p["total_stat5"]
    socs_dec = p["s_socs_dec"] * p["k_socs_decay"]      * SOCS
    socs_inh = p["s_socs_inh"] * p["k_socs_inhibition"] * RJ * SOCS

    return np.array([
        r4 - r7 - nd1,                                                    # nucpApA
        r1 - r4 - d1,                                                     # pApA
        -2*r1 - r2 + 2*r7 + r8 + 2*d1 + d2 + 2*nd1 + nd2,              # STAT5A
        r2 - r5 - d2,                                                     # pApB
        r5 - r8 - nd2,                                                    # nucpApB
        -r2 - 2*r3 + r8 + 2*r9 + d2 + 2*d3 + nd2 + 2*nd3,             # STAT5B
        r6 - r9 - nd3,                                                    # nucpBpB
        r3 - r6 - d3,                                                     # pBpB
        jak_act - jak_deact - socs_inh,                                   # RJ_active
        socs_ind - socs_dec,                                              # SOCS
    ])


# ═════════════════════════════════════════════════════════════════════
# 3.  1-D PDE (METHOD OF LINES)
# ═════════════════════════════════════════════════════════════════════

def spectral_lap_1d(u, Nx, L):
    """∂²u/∂x² via FFT on periodic [0, L), u shape (NS, Nx)."""
    freq = rfftfreq(Nx, d=L / Nx)         # cycles per unit length
    k_sq = -(2 * np.pi * freq) ** 2       # Laplacian multiplier
    lap = np.zeros_like(u)
    for i in range(NS):
        lap[i] = irfft(rfft(u[i]) * k_sq, n=Nx)
    return lap


def rhs_pde_1d(t, Y, p, Nx, L):
    """RHS for 1-D PDE via method of lines.  Y shape (NS*Nx,)."""
    u = Y.reshape(NS, Nx)
    D = np.array([
        p["D_nucpApA"], p["D_pApA"], p["D_STAT5A"], p["D_pApB"],
        p["D_nucpApB"], p["D_STAT5B"], p["D_nucpBpB"], p["D_pBpB"],
        p["D_RJ_active"], p["D_SOCS"],
    ])
    diff = D[:, None] * spectral_lap_1d(u, Nx, L)
    react = np.zeros_like(u)
    for j in range(Nx):
        react[:, j] = rhs(t, u[:, j], p)
    return (diff + react).ravel()


# ═════════════════════════════════════════════════════════════════════
# 4.  SOLVERS & ANALYSIS HELPERS
# ═════════════════════════════════════════════════════════════════════

def solve_ode(p, ic, T, rtol=1e-10, atol=1e-12, max_step=0.5):
    return solve_ivp(lambda t, y: rhs(t, y, p), [0, T], ic,
                     method="Radau", rtol=rtol, atol=atol,
                     max_step=max_step, dense_output=True)


def divergence(y_base, y_pert):
    """L2 norm of trajectory difference at each time point."""
    return np.sqrt(np.sum((y_base - y_pert) ** 2, axis=0))


def estimate_lyapunov(p, ic, delta0, T, n_renorm=200):
    """Max Lyapunov exponent via Benettin renormalization."""
    seg = T / n_renorm
    d0_norm = np.linalg.norm(delta0)
    y_b, y_p = ic.copy(), ic + delta0
    log_sum, t_cur = 0.0, 0.0
    for _ in range(n_renorm):
        t_end = t_cur + seg
        sb = solve_ivp(lambda t, y: rhs(t, y, p), [t_cur, t_end], y_b,
                       method="Radau", rtol=1e-11, atol=1e-13, max_step=0.2)
        sp = solve_ivp(lambda t, y: rhs(t, y, p), [t_cur, t_end], y_p,
                       method="Radau", rtol=1e-11, atol=1e-13, max_step=0.2)
        if not (sb.success and sp.success):
            break
        y_b, y_p = sb.y[:, -1], sp.y[:, -1]
        delta = y_p - y_b
        d_norm = np.linalg.norm(delta)
        if d_norm < 1e-30:
            break
        log_sum += np.log(d_norm / d0_norm)
        y_p = y_b + delta * (d0_norm / d_norm)   # renormalize
        t_cur = t_end
    return log_sum / T if T > 0 else 0.0


def bifurcation_scan(base_p, key, factors, T, n_late=500):
    """Scan one parameter; record min/max of late-time species."""
    results = []
    for fac in factors:
        p = dict(base_p); p[key] = base_p[key] * fac
        sol = solve_ode(p, IC, T, max_step=1.0)
        if not sol.success:
            continue
        t_late = np.linspace(T * 0.8, T, n_late)
        y = sol.sol(t_late)
        for si, sn in [(2, "STAT5A"), (8, "RJ_active"), (9, "SOCS")]:
            results.append(dict(
                parameter=key, factor=fac, value=p[key],
                species=sn, ymin=float(y[si].min()), ymax=float(y[si].max()),
                amplitude=float(y[si].max() - y[si].min()),
            ))
    return results


def power_spectrum(y, dt):
    """Single-sided amplitude spectrum."""
    N = len(y)
    yf = np.abs(rfft(y - y.mean())) / N
    freq = rfftfreq(N, d=dt)
    return freq, yf


# ═════════════════════════════════════════════════════════════════════
# 5.  MAIN
# ═════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T",       type=float, default=4800.0, help="ODE time horizon (min)")
    ap.add_argument("--n-eval",  type=int,   default=4000,   help="ODE eval points")
    ap.add_argument("--outdir",  type=str,   default=os.path.join(os.path.dirname(__file__), ""))
    ap.add_argument("--pde-Nx",  type=int,   default=128,    help="1-D PDE grid")
    ap.add_argument("--pde-T",   type=float, default=600.0,  help="PDE integration time")
    ap.add_argument("--seed",    type=int,   default=42)
    ap.add_argument("--quick",   action="store_true",        help="Reduced resolution for quick test")
    args = ap.parse_args()

    if args.quick:
        args.T, args.n_eval = 480.0, 400
        args.pde_Nx, args.pde_T = 32, 60.0

    outd = args.outdir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(outd, exist_ok=True)
    np.random.seed(args.seed)
    t_eval = np.linspace(0, args.T, args.n_eval)
    p_base = dict(BASE_PARAMS)
    t0_wall = timer.time()

    print("=" * 72)
    print("CHAOS ANALYSIS — 10-species STAT5 + SOCS signaling PDE")
    print("=" * 72)
    print(f"  Time horizon : {args.T:.0f} min   ({args.n_eval} points)")
    print(f"  PDE grid     : Nx={args.pde_Nx},  T_pde={args.pde_T:.0f} min")
    print(f"  Output       : {outd}")
    print(f"  total_stat5  : {p_base['total_stat5']}  (SOCS feedback active)")
    print()

    # ════════════════════════════════════════════════════════════════
    # A.  BASELINE ODE
    # ════════════════════════════════════════════════════════════════
    print("[A] Solving baseline ODE …")
    sol_base = solve_ode(p_base, IC, args.T)
    assert sol_base.success, f"Baseline failed: {sol_base.message}"
    y_base = sol_base.sol(t_eval)
    hdr = "time," + ",".join(SPECIES)
    np.savetxt(os.path.join(outd, "baseline_trajectory.csv"),
               np.vstack([t_eval, y_base]).T, delimiter=",",
               header=hdr, comments="")
    print(f"    saved baseline_trajectory.csv  ({args.n_eval} rows)")

    # ════════════════════════════════════════════════════════════════
    # B.  PARAMETER PERTURBATION  (no data loss — pure physics)
    # ════════════════════════════════════════════════════════════════
    print(f"\n[B] Parameter perturbation study  ({len(PERTURB_KEYS)} params × "
          f"{len(PERTURB_DELTAS)} deltas) …")
    div_rows, pert_rows = [], []
    for key in PERTURB_KEYS:
        for delta in PERTURB_DELTAS:
            label = f"{key}  δ={delta:+.3f}"
            p_p = dict(p_base); p_p[key] = p_base[key] * (1 + delta)
            sol = solve_ode(p_p, IC, args.T)
            if not sol.success:
                print(f"    WARN  {label}: {sol.message}")
                continue
            y_p = sol.sol(t_eval)
            d = divergence(y_base, y_p)

            # fit exponential growth  d(t) ≈ d₀ exp(λt)
            mask = d > 1e-15
            lam = float("nan")
            if mask.sum() > 20:
                t_m, ld = t_eval[mask], np.log(d[mask] + 1e-30)
                n_h = min(len(t_m) // 2, 500)
                if n_h > 10:
                    lam = float(np.polyfit(t_m[:n_h], ld[:n_h], 1)[0])

            div_rows.append(dict(
                parameter=key, delta=delta,
                base_value=p_base[key], pert_value=p_p[key],
                div_final=float(d[-1]), div_max=float(d.max()), lambda_est=lam,
            ))

            # subsample perturbed trajectory for CSV
            stride = max(1, len(t_eval) // 200)
            for ti in range(0, len(t_eval), stride):
                row = dict(parameter=key, delta=delta, time=t_eval[ti],
                           divergence=d[ti])
                for si, sn in enumerate(SPECIES):
                    row[sn] = y_p[si, ti]
                pert_rows.append(row)

            print(f"    {label:45s}  d_final={d[-1]:.4e}  λ≈{lam:+.6f}")

    _write_csv(os.path.join(outd, "divergence_metrics.csv"), div_rows)
    _write_csv(os.path.join(outd, "perturbed_trajectories.csv"), pert_rows)
    print(f"    saved divergence_metrics.csv  ({len(div_rows)} rows)")

    # ════════════════════════════════════════════════════════════════
    # C.  LYAPUNOV EXPONENT  (IC perturbation, Benettin)
    # ════════════════════════════════════════════════════════════════
    n_trials = 8
    print(f"\n[C] Lyapunov exponent ({n_trials} random directions, T={args.T}) …")
    lyap_rows = []
    for trial in range(n_trials):
        d0 = np.random.randn(NS); d0 /= np.linalg.norm(d0); d0 *= 1e-8
        lam = estimate_lyapunov(p_base, IC, d0, args.T,
                                n_renorm=max(50, int(args.T / 24)))
        lyap_rows.append(dict(trial=trial, lambda_max=lam))
        print(f"    trial {trial}: λ_max = {lam:+.8f}")
    _write_csv(os.path.join(outd, "lyapunov_estimates.csv"), lyap_rows)
    lam_mean = np.mean([r["lambda_max"] for r in lyap_rows])
    print(f"    mean λ_max = {lam_mean:+.8f}  →  "
          f"{'CHAOS (λ>0)' if lam_mean > 0 else 'regular (λ≤0)'}")

    # ════════════════════════════════════════════════════════════════
    # D.  BIFURCATION SCAN  (k_socs_inhibition)
    # ════════════════════════════════════════════════════════════════
    n_bif = 80 if not args.quick else 20
    print(f"\n[D] Bifurcation scan: k_socs_inhibition × [{0.2:.1f}, {8.0:.1f}]  "
          f"({n_bif} points) …")
    bif_factors = np.linspace(0.2, 8.0, n_bif)
    bif_rows = bifurcation_scan(p_base, "k_socs_inhibition", bif_factors,
                                args.T, n_late=600)
    _write_csv(os.path.join(outd, "bifurcation_scan.csv"), bif_rows)
    print(f"    saved bifurcation_scan.csv  ({len(bif_rows)} rows)")

    # ════════════════════════════════════════════════════════════════
    # E.  MULTI-PARAMETER SIMULTANEOUS PERTURBATION
    # ════════════════════════════════════════════════════════════════
    print("\n[E] Multi-parameter perturbation (+1% on all 5 simultaneously) …")
    p_multi = dict(p_base)
    for key in PERTURB_KEYS:
        p_multi[key] = p_base[key] * 1.01
    sol_multi = solve_ode(p_multi, IC, args.T)
    multi_div = None
    if sol_multi.success:
        y_multi = sol_multi.sol(t_eval)
        multi_div = divergence(y_base, y_multi)
        print(f"    final divergence = {multi_div[-1]:.6e}")
    else:
        print(f"    WARN: multi-param solve failed")

    # ════════════════════════════════════════════════════════════════
    # F.  1-D PDE SIMULATION
    # ════════════════════════════════════════════════════════════════
    print(f"\n[F] 1-D PDE: Nx={args.pde_Nx}, T={args.pde_T} min …")
    Nx, L = args.pde_Nx, 1.0
    np.random.seed(args.seed)
    u0 = np.outer(IC, np.ones(Nx)) + 1e-3 * np.random.randn(NS, Nx)
    u0 = np.clip(u0, 0, None)

    pde_ok = [False, False]
    u_finals = [None, None]
    for idx, (lab, p_pde) in enumerate([
        ("baseline", p_base),
        ("k_socs_inh+5%", {**p_base, "k_socs_inhibition": p_base["k_socs_inhibition"] * 1.05}),
    ]):
        print(f"    solving PDE ({lab}) …", end=" ", flush=True)
        t_pde0 = timer.time()
        sol_pde = solve_ivp(
            lambda t, Y, _p=p_pde: rhs_pde_1d(t, Y, _p, Nx, L),
            [0, args.pde_T], u0.ravel(),
            method="Radau", rtol=1e-6, atol=1e-8,
            max_step=max(0.1, args.pde_T / 200))
        dt_pde = timer.time() - t_pde0
        if sol_pde.success:
            u_finals[idx] = sol_pde.y[:, -1].reshape(NS, Nx)
            pde_ok[idx] = True
            print(f"OK  ({dt_pde:.1f}s)")
        else:
            print(f"FAILED  ({sol_pde.message})")

    # ════════════════════════════════════════════════════════════════
    # G.  FIGURES
    # ════════════════════════════════════════════════════════════════
    print("\n[G] Generating figures …")
    _make_figures(args, outd, t_eval, y_base, p_base, div_rows, lyap_rows,
                  lam_mean, bif_rows, bif_factors, pde_ok, u_finals, Nx, L,
                  multi_div)

    # ════════════════════════════════════════════════════════════════
    # H.  SUMMARY REPORT
    # ════════════════════════════════════════════════════════════════
    report = dict(
        model="10-species STAT5 + SOCS (Boehm 2014 extended, sum16 params)",
        species=SPECIES, n_observable=8, n_hidden=2,
        total_stat5=p_base["total_stat5"],
        T_ode=args.T, T_pde=args.pde_T, pde_Nx=args.pde_Nx,
        perturbed_parameters=PERTURB_KEYS,
        deltas=PERTURB_DELTAS,
        lyapunov_mean=float(lam_mean),
        chaos_detected=bool(lam_mean > 0),
        lyapunov_trials=[r["lambda_max"] for r in lyap_rows],
        max_div_by_param={
            k: max((r["div_final"] for r in div_rows if r["parameter"] == k), default=0)
            for k in PERTURB_KEYS
        },
        wall_time_s=round(timer.time() - t0_wall, 1),
    )
    with open(os.path.join(outd, "summary_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"  Lyapunov exponent (mean) : {lam_mean:+.8f}")
    print(f"  Chaos detected           : {'YES  (λ > 0)' if lam_mean > 0 else 'NO   (λ ≤ 0)'}")
    print(f"  Max divergence by param  :")
    for k in PERTURB_KEYS:
        print(f"      {k:25s}: {report['max_div_by_param'][k]:.6e}")
    multi_str = f"{multi_div[-1]:.6e}" if multi_div is not None else "N/A"
    print(f"  Multi-param divergence   : {multi_str}")
    print(f"  Wall time                : {report['wall_time_s']:.1f} s")
    print(f"\n  Outputs in: {outd}/")
    print("  Done.\n")


# ═════════════════════════════════════════════════════════════════════
# 6.  FIGURE GENERATION
# ═════════════════════════════════════════════════════════════════════

def _make_figures(args, outd, t_eval, y_base, p_base, div_rows, lyap_rows,
                  lam_mean, bif_rows, bif_factors, pde_ok, u_finals, Nx, L,
                  multi_div):

    # ── F1: baseline time series ────────────────────────────────────
    fig, axes = plt.subplots(5, 2, figsize=(16, 16), sharex=True)
    for i, ax in enumerate(axes.ravel()):
        ax.plot(t_eval, y_base[i], "k-", lw=1)
        ax.set_ylabel(SPECIES[i], fontsize=10)
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("Time (min)")
    axes[-1, 1].set_xlabel("Time (min)")
    fig.suptitle("Baseline trajectory — 10-species STAT5 + SOCS (total_stat5=1.0)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "fig_baseline_timeseries.png"), dpi=150)
    plt.close(fig)

    # ── F2: divergence curves (+5%, all params) ─────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    cmap = plt.cm.tab10
    for ki, key in enumerate(PERTURB_KEYS):
        p_p = dict(p_base); p_p[key] = p_base[key] * 1.05
        sol = solve_ode(p_p, IC, args.T)
        if not sol.success:
            continue
        y_p = sol.sol(t_eval)
        d = divergence(y_base, y_p)
        ax.semilogy(t_eval, d + 1e-30, color=cmap(ki), lw=1.5, label=f"{key} +5%")
    ax.set_xlabel("Time (min)", fontsize=12)
    ax.set_ylabel("‖δ(t)‖₂  (trajectory divergence)", fontsize=12)
    ax.set_title("Trajectory divergence under 5 % parameter perturbation", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "fig_divergence_5pct.png"), dpi=150)
    plt.close(fig)

    # ── F3: divergence vs perturbation magnitude ────────────────────
    fig, axes = plt.subplots(1, len(PERTURB_KEYS), figsize=(4.2 * len(PERTURB_KEYS), 5),
                             sharey=True)
    for ki, key in enumerate(PERTURB_KEYS):
        ax = axes[ki]
        for delta in [0.001, 0.01, 0.05]:
            p_p = dict(p_base); p_p[key] = p_base[key] * (1 + delta)
            sol = solve_ode(p_p, IC, args.T)
            if not sol.success:
                continue
            y_p = sol.sol(t_eval)
            d = divergence(y_base, y_p)
            ax.semilogy(t_eval, d + 1e-30, lw=1.2, label=f"+{delta*100:.1f}%")
        ax.set_xlabel("Time (min)", fontsize=9)
        ax.set_title(key.replace("_", "\n"), fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("‖δ(t)‖₂")
    fig.suptitle("Divergence versus perturbation magnitude", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "fig_divergence_magnitude.png"), dpi=150)
    plt.close(fig)

    # ── F4: selected species comparison (baseline vs +5%) ──────────
    show_species = [(2, "STAT5A"), (8, "RJ_active"), (9, "SOCS"), (0, "nucpApA")]
    fig, axes = plt.subplots(len(show_species), len(PERTURB_KEYS),
                             figsize=(4.2 * len(PERTURB_KEYS), 3.5 * len(show_species)),
                             sharex=True)
    for ki, key in enumerate(PERTURB_KEYS):
        p_p = dict(p_base); p_p[key] = p_base[key] * 1.05
        sol = solve_ode(p_p, IC, args.T)
        if not sol.success:
            continue
        y_p = sol.sol(t_eval)
        for si, (sp_idx, sp_name) in enumerate(show_species):
            ax = axes[si, ki]
            ax.plot(t_eval, y_base[sp_idx], "k-", lw=0.8, alpha=0.6, label="base")
            ax.plot(t_eval, y_p[sp_idx], "r-", lw=0.8, alpha=0.6, label="+5%")
            ax.grid(alpha=0.2)
            if ki == 0:
                ax.set_ylabel(sp_name, fontsize=9)
            if si == 0:
                ax.set_title(key.replace("_", " "), fontsize=8)
            if si == len(show_species) - 1:
                ax.set_xlabel("t (min)", fontsize=8)
            if si == 0 and ki == 0:
                ax.legend(fontsize=6)
    fig.suptitle("Species comparison: baseline (black) vs +5% perturbation (red)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "fig_species_comparison.png"), dpi=150)
    plt.close(fig)

    # ── F5: phase portraits (STAT5A vs RJ) ─────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    axes[0].plot(y_base[2], y_base[8], "k-", lw=0.4)
    axes[0].set_title("Baseline", fontsize=10)
    axes[0].set_xlabel("STAT5A"); axes[0].set_ylabel("RJ_active")
    for ki, key in enumerate(PERTURB_KEYS):
        ax = axes[ki + 1]
        p_p = dict(p_base); p_p[key] = p_base[key] * 1.05
        sol = solve_ode(p_p, IC, args.T)
        if not sol.success:
            continue
        y_p = sol.sol(t_eval)
        ax.plot(y_base[2], y_base[8], "k-", lw=0.3, alpha=0.25)
        ax.plot(y_p[2], y_p[8], "r-", lw=0.4)
        ax.set_title(f"{key} +5%", fontsize=9)
        ax.set_xlabel("STAT5A"); ax.set_ylabel("RJ_active")
    fig.suptitle("Phase portrait: STAT5A vs RJ_active", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "fig_phase_portrait.png"), dpi=150)
    plt.close(fig)

    # ── F6: bifurcation diagram ─────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, sp_name in zip(axes, ["STAT5A", "RJ_active", "SOCS"]):
        recs = [r for r in bif_rows if r["species"] == sp_name]
        if not recs:
            continue
        facs = [r["factor"] for r in recs]
        ymins = [r["ymin"] for r in recs]
        ymaxs = [r["ymax"] for r in recs]
        ax.fill_between(facs, ymins, ymaxs, alpha=0.3, color="steelblue")
        ax.plot(facs, ymins, "b.", ms=2)
        ax.plot(facs, ymaxs, "r.", ms=2)
        ax.axvline(1.0, color="gray", ls="--", lw=0.8, label="baseline")
        ax.set_xlabel("k_socs_inhibition multiplier")
        ax.set_ylabel(sp_name)
        ax.set_title(f"Bifurcation: {sp_name}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Bifurcation diagram — k_socs_inhibition scan", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "fig_bifurcation.png"), dpi=150)
    plt.close(fig)

    # ── F7: Lyapunov bar chart ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    lams = [r["lambda_max"] for r in lyap_rows]
    trials = list(range(len(lams)))
    colors = ["#2ca02c" if l > 0 else "#1f77b4" for l in lams]
    ax.bar(trials, lams, color=colors)
    ax.axhline(0, color="red", ls="--", lw=1)
    ax.axhline(lam_mean, color="orange", lw=1.5,
               label=f"mean = {lam_mean:.6f}")
    ax.set_xlabel("Trial (random direction)")
    ax.set_ylabel("λ_max estimate")
    ax.set_title("Maximum Lyapunov exponent (IC perturbation)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "fig_lyapunov.png"), dpi=150)
    plt.close(fig)

    # ── F8: power spectrum ──────────────────────────────────────────
    dt = t_eval[1] - t_eval[0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (si, sn) in zip(axes, [(2, "STAT5A"), (8, "RJ_active"), (9, "SOCS")]):
        f, amp = power_spectrum(y_base[si], dt)
        ax.semilogy(f, amp + 1e-20, "k-", lw=0.8, label="baseline")
        # overlay +5% k_socs_inhibition
        p_p = dict(p_base); p_p["k_socs_inhibition"] = p_base["k_socs_inhibition"] * 1.05
        sol = solve_ode(p_p, IC, args.T)
        if sol.success:
            y_p = sol.sol(t_eval)
            f2, amp2 = power_spectrum(y_p[si], dt)
            ax.semilogy(f2, amp2 + 1e-20, "r-", lw=0.8, alpha=0.7, label="k_socs +5%")
        ax.set_xlabel("Frequency (1/min)")
        ax.set_ylabel("|FFT|")
        ax.set_title(sn)
        ax.legend(fontsize=8)
        ax.set_xlim(0, 0.1)
        ax.grid(alpha=0.3)
    fig.suptitle("Power spectrum comparison", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "fig_power_spectrum.png"), dpi=150)
    plt.close(fig)

    # ── F9: 1D PDE spatial pattern ──────────────────────────────────
    if pde_ok[0] and pde_ok[1]:
        x_grid = np.linspace(0, L, Nx, endpoint=False)
        fig, axes = plt.subplots(5, 2, figsize=(14, 14))
        for i, ax in enumerate(axes.ravel()):
            ax.plot(x_grid, u_finals[0][i], "k-", lw=1.2, label="baseline")
            ax.plot(x_grid, u_finals[1][i], "r-", lw=1.2, label="k_socs +5%")
            ax.set_ylabel(SPECIES[i], fontsize=9)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.legend(fontsize=8)
        axes[-1, 0].set_xlabel("x")
        axes[-1, 1].set_xlabel("x")
        fig.suptitle(f"1-D PDE spatial pattern at t = {args.pde_T:.0f} min "
                     f"(Nx = {Nx})", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(outd, "fig_pde_1d_pattern.png"), dpi=150)
        plt.close(fig)

        # PDE divergence heatmap over time
        # Re-solve with dense output for a few species
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, (si, sn) in zip(axes.ravel(),
                                [(2, "STAT5A"), (8, "RJ"), (9, "SOCS"), (0, "nucpApA")]):
            diff_final = np.abs(u_finals[0][si] - u_finals[1][si])
            ax.bar(x_grid, diff_final, width=L / Nx * 0.8, color="steelblue")
            ax.set_ylabel(f"|Δ{sn}|")
            ax.set_xlabel("x")
            ax.set_title(f"PDE spatial divergence: {sn}")
            ax.grid(alpha=0.3)
        fig.suptitle("Spatial divergence at final time (baseline vs k_socs +5%)",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(outd, "fig_pde_spatial_divergence.png"), dpi=150)
        plt.close(fig)

    # ── F10: multi-param divergence ─────────────────────────────────
    if multi_div is not None:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.semilogy(t_eval, multi_div + 1e-30, "purple", lw=1.5,
                    label="all 5 params +1% simultaneously")
        # overlay single +1%
        for ki, key in enumerate(PERTURB_KEYS):
            p_p = dict(p_base); p_p[key] = p_base[key] * 1.01
            sol = solve_ode(p_p, IC, args.T)
            if sol.success:
                y_p = sol.sol(t_eval)
                d = divergence(y_base, y_p)
                ax.semilogy(t_eval, d + 1e-30, color=cmap(ki), lw=1, alpha=0.6,
                            label=f"{key} +1%")
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("‖δ(t)‖₂")
        ax.set_title("Multi-param vs single-param divergence (+1%)")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(outd, "fig_multi_param_divergence.png"), dpi=150)
        plt.close(fig)

    print("    figures saved.")


# ═════════════════════════════════════════════════════════════════════
# 7.  UTILITIES
# ═════════════════════════════════════════════════════════════════════

def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

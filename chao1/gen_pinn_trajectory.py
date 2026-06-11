"""
Generate PINN-corrected trajectory for k_phos +5%, n_data=32.
Saves three CSVs needed by plot_chaos_reduction.py:
  chao1/pinn_trajectory_n32.csv     — time, species columns for PINN
  chao1/divergence_timeseries_n32.csv — time, d_ode, d_pinn
Run with:  conda run -n ann python chao1/gen_pinn_trajectory.py
"""

import os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.integrate import solve_ivp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

# ── Reproduce model from chao1.py ────────────────────────────────────────────
from chao1 import (BOEHM_BASE, SUM16_SCALES, SPECIES, NS, IC,
                   solve_ode, l2_divergence,
                   TrajectoryPINN, train_pinn, evaluate_pinn)

# Build BASE_PARAMS exactly as in chao1.py
SUM16_DIFFUSION = dict(
    D_pApA=0.0, D_pApB=0.0, D_pBpB=0.0,
    D_STAT5A=0.0, D_STAT5B=0.0,
    D_nucpApA=0.0, D_nucpApB=0.0, D_nucpBpB=0.0,
    D_RJ_active=0.0, D_SOCS=0.0,
)
BASE_PARAMS = {**BOEHM_BASE, **SUM16_SCALES, **SUM16_DIFFUSION}

# ── Hyper-params (same as full run) ─────────────────────────────────────────
T          = 2400.0
N_EVAL     = 2000
HIDDEN_DIM = 128
N_LAYERS   = 4
N_FREQ     = 8
WS_STEPS   = 1000
FT_STEPS   = 2000
LR_WS      = 2e-3
LR_FT      = 5e-4
W_PHYS     = 1.0
W_DATA     = 5.0
W_IC       = 100.0
N_DENSE    = 200
N_DATA     = 32
DELTA      = 0.05
KEY        = "k_phos"
SEED       = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ── Namespace for args ───────────────────────────────────────────────────────
class Args:
    T                 = T
    n_eval            = N_EVAL
    hidden_dim        = HIDDEN_DIM
    n_layers          = N_LAYERS
    n_freq            = N_FREQ
    warmstart_steps   = WS_STEPS
    lr_warmstart      = LR_WS
    n_dense_warmstart = N_DENSE
    finetune_steps    = FT_STEPS
    lr_finetune       = LR_FT
    w_phys            = W_PHYS
    w_data            = W_DATA
    w_ic              = W_IC

args = Args()
ic_t = torch.tensor(IC, dtype=torch.float32, device=device)

# ── Baseline ODE ─────────────────────────────────────────────────────────────
print("[1] Baseline ODE ...")
t_eval, y_base = solve_ode(BASE_PARAMS, IC, T, N_EVAL)
print(f"    shape {y_base.shape}")

# ── Perturbed ODE ─────────────────────────────────────────────────────────────
print(f"\n[2] Perturbed ODE ({KEY} +{int(DELTA*100)}%) ...")
p_pert = dict(BASE_PARAMS)
p_pert[KEY] = BASE_PARAMS[KEY] * (1 + DELTA)
_, y_pert = solve_ode(p_pert, IC, T, N_EVAL)
d_ode = l2_divergence(y_base, y_pert)
print(f"    div_final={d_ode[-1]:.4e}  div_max={d_ode.max():.4e}")

# ── Sparse baseline data (n=32 evenly spaced) ─────────────────────────────────
print(f"\n[3] Building n={N_DATA} sparse data points ...")
idx = np.linspace(0, len(t_eval) - 1, N_DATA, dtype=int)
t_d = torch.tensor(t_eval[idx], dtype=torch.float32).unsqueeze(1)
y_d = torch.tensor(y_base[:, idx].T, dtype=torch.float32)
print(f"    t=[{t_eval[idx[0]]:.0f}..{t_eval[idx[-1]]:.0f}]")

# ── Train PINN ────────────────────────────────────────────────────────────────
print(f"\n[4] Training PINN ...")
pinn = TrajectoryPINN(
    n_species=NS, hidden_dim=HIDDEN_DIM, n_layers=N_LAYERS,
    T=T, ic=IC, n_freq=N_FREQ,
).to(device)

pinn = train_pinn(pinn, p_pert, y_pert, t_eval, t_d, y_d, T, ic_t, args, device)

# ── Evaluate ──────────────────────────────────────────────────────────────────
print("\n[5] Evaluating ...")
y_pinn = evaluate_pinn(pinn, t_eval, device)
d_pinn = l2_divergence(y_base, y_pinn)
red = 1 - d_pinn[-1] / max(d_ode[-1], 1e-30)
print(f"    div_final(pinn)={d_pinn[-1]:.4e}  reduction={red:.4f}")
print(f"    div_max(pinn)={d_pinn.max():.4e}")

# ── Save CSVs ─────────────────────────────────────────────────────────────────
out1 = os.path.join(SCRIPT_DIR, "pinn_trajectory_n32.csv")
df_pinn = pd.DataFrame(y_pinn.T, columns=SPECIES)
df_pinn.insert(0, "time", t_eval)
df_pinn.to_csv(out1, index=False)
print(f"\nSaved PINN trajectory → {out1}")

out2 = os.path.join(SCRIPT_DIR, "perturbed_trajectory_kphos5.csv")
df_pert = pd.DataFrame(y_pert.T, columns=SPECIES)
df_pert.insert(0, "time", t_eval)
df_pert.to_csv(out2, index=False)
print(f"Saved perturbed trajectory → {out2}")

out3 = os.path.join(SCRIPT_DIR, "baseline_trajectory_n2000.csv")
df_base = pd.DataFrame(y_base.T, columns=SPECIES)
df_base.insert(0, "time", t_eval)
df_base.to_csv(out3, index=False)
print(f"Saved baseline trajectory → {out3}")

out4 = os.path.join(SCRIPT_DIR, "divergence_timeseries_n32.csv")
df_div = pd.DataFrame({
    "time":   t_eval,
    "d_ode":  d_ode,
    "d_pinn": d_pinn,
})
df_div.to_csv(out4, index=False)
print(f"Saved divergence time series → {out4}")

# Save data-point times for triangle markers
out5 = os.path.join(SCRIPT_DIR, "data_point_times_n32.csv")
pd.DataFrame({"time": t_eval[idx]}).to_csv(out5, index=False)
print(f"Saved data point times → {out5}")
print("\nDone.")

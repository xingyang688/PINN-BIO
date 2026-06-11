"""
Figure: Data-guided chaos reduction.
(a) Divergence d(t) for perturbed ODE (red) and PINN-corrected (blue)
    with n=32 data points (k_phos, +5%).  Triangles: data locations.
(b) Species trajectories: black=baseline, red=perturbed ODE, blue=PINN.
    Three species (STAT5A, RJ_active, SOCS) stacked vertically.
(c) Reduction ratio R(t) = 1 - d_PINN(t) / d_ODE(t) over time.

Saves: chao1/fig_chaos_reduction.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PNG_PATH   = SCRIPT_DIR / "fig_chaos_reduction.png"

SMOOTH_WIN = 80   # rolling-mean window (≈96 min, ~1.2× data-point spacing)


def _rolling_mean(arr, w):
    """Centred rolling mean, edge-padded with boundary values."""
    out = np.convolve(arr, np.ones(w) / w, mode="same")
    half = w // 2
    out[:half]  = out[half]
    out[-half:] = out[-half - 1]
    return out


# ── Load data ────────────────────────────────────────────────────────────────
div  = pd.read_csv(SCRIPT_DIR / "divergence_timeseries_n32.csv")
bl   = pd.read_csv(SCRIPT_DIR / "baseline_trajectory_n2000.csv")
pt   = pd.read_csv(SCRIPT_DIR / "perturbed_trajectory_kphos5.csv")
pn   = pd.read_csv(SCRIPT_DIR / "pinn_trajectory_n32.csv")
t_dp = pd.read_csv(SCRIPT_DIR / "data_point_times_n32.csv")["time"].values

t_arr     = div["time"].values
d_ode     = div["d_ode"].values
d_pinn    = div["d_pinn"].values
d_pinn_sm = _rolling_mean(d_pinn, SMOOTH_WIN)
T_TOTAL   = t_arr[-1]   # 2400 min

SPECIES_SHOW  = ["STAT5A", "RJ_active", "SOCS"]
SPECIES_LABEL = {
    "STAT5A":    r"STAT5A$_{\rm nuc}$",
    "RJ_active": r"RJ$_{\rm active}$",
    "SOCS":      "SOCS",
}

C_BASE = "#1e293b"   # near-black (baseline)
C_PERT = "#dc2626"   # red (perturbed ODE)
C_PINN = "#2563eb"   # blue (PINN)
C_DATA = "#7c3aed"   # purple (data triangles)


# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(15.5, 6.0))
gs_outer = gridspec.GridSpec(
    1, 3, figure=fig,
    left=0.06, right=0.97, top=0.91, bottom=0.16,
    wspace=0.32,
)

# (a) divergence
ax_a = fig.add_subplot(gs_outer[0, 0])

# (b) species — 3 stacked sub-panels
gs_b = gridspec.GridSpecFromSubplotSpec(
    3, 1, subplot_spec=gs_outer[0, 1], hspace=0.06,
)
ax_b = [fig.add_subplot(gs_b[i]) for i in range(3)]

# (c) reduction ratio
ax_c = fig.add_subplot(gs_outer[0, 2])


# ── Panel (a): d(t) on log scale ─────────────────────────────────────────────
ax_a.semilogy(t_arr, np.maximum(d_ode,  1e-8),
              color=C_PERT, lw=1.8, zorder=4, label="Perturbed ODE")
# Raw d_pinn (thin, semi-transparent to show oscillation between data points)
ax_a.semilogy(t_arr, np.maximum(d_pinn,    1e-8),
              color=C_PINN, lw=0.6, alpha=0.30, zorder=3)
# Smoothed mean (thick, opaque)
ax_a.semilogy(t_arr, np.maximum(d_pinn_sm, 1e-8),
              color=C_PINN, lw=2.0, zorder=5, label="PINN + 32 data (smoothed)")

# Data triangles at actual d_pinn values at each data location
y_dp = np.array([d_pinn[np.argmin(np.abs(t_arr - t))] for t in t_dp])
ax_a.scatter(t_dp, np.maximum(y_dp, 1e-8),
             marker="^", s=22, color=C_DATA, zorder=6,
             label=f"Data locations ($n=32$)")

ax_a.set_xlim(0, T_TOTAL)
ax_a.set_ylim(1e-7, 0.5)
ax_a.set_xlabel("$t$  (min)", fontsize=10)
ax_a.set_ylabel(r"$d(t) = \|\delta\mathbf{y}(t)\|_2$", fontsize=10)
ax_a.set_title("(a)  Divergence $d(t)$", fontsize=11, loc="left", pad=4)
ax_a.xaxis.set_major_locator(mticker.MultipleLocator(600))
ax_a.tick_params(labelsize=8)
ax_a.grid(True, alpha=0.18, which="both")

# Annotate final values
ax_a.annotate(
    f"$d_{{\\rm ODE}}^{{\\rm final}}={d_ode[-1]:.3f}$",
    xy=(T_TOTAL, d_ode[-1]), xytext=(-110, 10), textcoords="offset points",
    fontsize=7.5, color=C_PERT,
    arrowprops=dict(arrowstyle="->", color=C_PERT, lw=0.8),
)
ax_a.annotate(
    f"$d_{{\\rm PINN}}^{{\\rm final}}={d_pinn[-1]:.2e}$",
    xy=(T_TOTAL, d_pinn_sm[-1]), xytext=(-130, -22), textcoords="offset points",
    fontsize=7.5, color=C_PINN,
    arrowprops=dict(arrowstyle="->", color=C_PINN, lw=0.8),
)

legend_a = ax_a.legend(fontsize=8.0, framealpha=0.92, loc="upper right",
                        handlelength=1.8)


# ── Panel (b): species trajectories ──────────────────────────────────────────
for i, sp in enumerate(SPECIES_SHOW):
    ax = ax_b[i]
    t_b = bl["time"].values
    t_p = pt["time"].values
    t_n = pn["time"].values

    ax.plot(t_b, bl[sp].values,  color=C_BASE, lw=1.6, zorder=4)
    ax.plot(t_p, pt[sp].values,  color=C_PERT, lw=1.2, alpha=0.85, zorder=3)
    ax.plot(t_n, pn[sp].values,  color=C_PINN, lw=1.2, alpha=0.85,
            ls="--", zorder=5)

    ax.set_ylabel(SPECIES_LABEL[sp], fontsize=8.5)
    ax.set_xlim(0, T_TOTAL)
    ax.tick_params(labelsize=7.5)
    ax.grid(True, alpha=0.18)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(600))

    if i < 2:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("$t$  (min)", fontsize=10)

    # Shade early-time region (first data interval, before first constraint)
    first_dp_nonzero = t_dp[t_dp > 0][0] if (t_dp > 0).any() else 80
    ax.axvspan(0, first_dp_nonzero, color="#fef3c7", alpha=0.45, zorder=0)

ax_b[0].set_title("(b)  Species trajectories", fontsize=11, loc="left", pad=4)

# Add early-transient bracket label to top sub-panel
ax_b[0].text(
    first_dp_nonzero / 2, 0.98,
    "no data\nconstraint",
    fontsize=6.5, color="#92400e", ha="center", va="top",
    transform=ax_b[0].get_xaxis_transform(),
)

# Legend for (b) — attach to top sub-panel
leg_b = [
    Line2D([0], [0], color=C_BASE, lw=1.6, label="Baseline"),
    Line2D([0], [0], color=C_PERT, lw=1.2, label="Perturbed ODE (+5%)"),
    Line2D([0], [0], color=C_PINN, lw=1.2, ls="--", label="PINN + 32 data"),
]
ax_b[0].legend(handles=leg_b, fontsize=7.5, framealpha=0.92,
               loc="lower right", handlelength=2.0)


# ── Panel (c): reduction ratio over time ─────────────────────────────────────
eps = 1e-10
# Raw ratio (noisy) and smoothed ratio (for trend)
ratio_raw = 1.0 - d_pinn    / (d_ode + eps)
ratio_sm  = 1.0 - d_pinn_sm / (d_ode + eps)

R_LO, R_HI = -1.0, 1.05
r_raw_c = np.clip(ratio_raw, R_LO, R_HI)
r_sm_c  = np.clip(ratio_sm,  R_LO, R_HI)

# Background shading: positive = PINN better (green), negative = PINN worse (red)
ax_c.fill_between(t_arr, 0, np.clip(r_sm_c, 0, R_HI),
                  color="#bbf7d0", alpha=0.55, zorder=1)
ax_c.fill_between(t_arr, R_LO, np.clip(r_sm_c, R_LO, 0),
                  color="#fecaca", alpha=0.50, zorder=1)

# Raw ratio (thin, alpha)
ax_c.plot(t_arr, r_raw_c, color="#0f172a", lw=0.55, alpha=0.25, zorder=3)
# Smoothed ratio (thick, opaque)
ax_c.plot(t_arr, r_sm_c,  color="#0f172a", lw=2.0,  zorder=4)

ax_c.axhline(0, color="#6b7280", lw=0.9, ls="--", zorder=3)
ax_c.axhline(1, color="#6b7280", lw=0.8, ls=":",  zorder=2)

# Annotate FINAL raw reduction value (use raw for accuracy)
r_final_raw = float(1.0 - d_pinn[-1] / (d_ode[-1] + eps))
ax_c.annotate(
    f"$R_{{\\rm final}} = {r_final_raw:.3f}$\n({r_final_raw*100:.1f}% reduction)",
    xy=(T_TOTAL, np.clip(r_sm_c[-1], R_LO, R_HI)),
    xytext=(-135, -30), textcoords="offset points",
    fontsize=8.5, color="#0f172a",
    arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.9),
)

# Mark break-even crossing of smoothed ratio
cross_idx = np.argmax(ratio_sm > 0)
if cross_idx > 0:
    t_cross = t_arr[cross_idx]
    ax_c.axvline(t_cross, color="#6b7280", lw=0.8, ls=":", alpha=0.60, zorder=2)
    ax_c.text(t_cross + 15, 0.07,
              f"$t_{{\\rm break}}≈{t_cross:.0f}$ min",
              fontsize=7, color="#6b7280")

ax_c.set_xlim(0, T_TOTAL)
ax_c.set_ylim(R_LO, R_HI)
ax_c.set_xlabel("$t$  (min)", fontsize=10)
ax_c.set_ylabel(
    r"$R(t) = 1 - d_{\rm PINN}\,/\,d_{\rm ODE}$", fontsize=9.5,
)
ax_c.set_title("(c)  Chaos reduction ratio $R(t)$", fontsize=11, loc="left", pad=4)
ax_c.xaxis.set_major_locator(mticker.MultipleLocator(600))
ax_c.tick_params(labelsize=8)
ax_c.grid(True, alpha=0.18)

# Region labels
ax_c.text(0.02, 0.90, "PINN better", fontsize=7.5, color="#166534",
          transform=ax_c.transAxes)
ax_c.text(0.02, 0.07, "PINN worse",  fontsize=7.5, color="#991b1b",
          transform=ax_c.transAxes)


# ── Super-title ────────────────────────────────────────────────────────────────
fig.suptitle(
    r"Data-guided chaos reduction — 10-species STAT5+SOCS model"
    "\n"
    r"$k_{\rm phos}$ +5%  ·  $n=32$ baseline observations  ·  two-phase PINN",
    fontsize=11, y=1.00,
)

fig.savefig(PNG_PATH, dpi=180, bbox_inches="tight")
print(f"Saved → {PNG_PATH}")

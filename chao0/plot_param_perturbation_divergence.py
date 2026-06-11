"""
Figure: Parameter perturbation divergence.
d(t) for five parameters (columns) at six perturbation levels (colored lines).
Dashed: exponential fits on first-half trajectories.

Saves: chao0/fig_param_perturbation_divergence.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PNG_PATH   = SCRIPT_DIR / "fig_param_perturbation_divergence.png"
TRAJ_CSV   = SCRIPT_DIR / "perturbed_trajectories.csv"
METR_CSV   = SCRIPT_DIR / "divergence_metrics.csv"

PARAMS = [
    "k_phos",
    "k_socs_inhibition",
    "k_jak_activation",
    "k_exp_homo",
    "k_nuc_dephos_homo",
]
PARAM_LABELS = {
    "k_phos":            r"$k_{\rm phos}$",
    "k_socs_inhibition": r"$k_{\rm SOCS}$",
    "k_jak_activation":  r"$k_{\rm JAK}$",
    "k_exp_homo":        r"$k_{\rm exp}$",
    "k_nuc_dephos_homo": r"$k_{\rm ndp}$",
}

DELTAS = [-0.05, -0.01, -0.001, 0.001, 0.01, 0.05]

# Symmetric blue/red palette: magnitude encodes |δ|, hue encodes sign
DELTA_COLORS = [
    "#1e3a8a",  # δ = −5 %  (dark blue)
    "#3b82f6",  # δ = −1 %  (medium blue)
    "#93c5fd",  # δ = −0.1% (light blue)
    "#fca5a5",  # δ = +0.1% (light red)
    "#ef4444",  # δ = +1 %  (medium red)
    "#991b1b",  # δ = +5 %  (dark red)
]

T_TOTAL = 4800.0
T_HALF  = T_TOTAL / 2   # first-half boundary  (2400 min)


def _fmt_delta(d):
    pct = d * 100
    return f"$\\delta={pct:+.1g}\\%$"


def make_figure():
    traj = pd.read_csv(TRAJ_CSV)
    metr = pd.read_csv(METR_CSV)

    fig, axes = plt.subplots(1, len(PARAMS), figsize=(16, 4.2), sharey=False)

    for col, (param, ax) in enumerate(zip(PARAMS, axes)):
        sub_t = traj[traj["parameter"] == param]
        sub_m = metr[metr["parameter"] == param]

        for delta, color in zip(DELTAS, DELTA_COLORS):
            g    = sub_t[sub_t["delta"] == delta].sort_values("time")
            t_arr = g["time"].values
            d_arr = g["divergence"].values

            # ── Solid: actual d(t), skip t=0 where d=0 ──────────────
            pos = d_arr > 1e-18
            if pos.any():
                ax.plot(t_arr[pos], d_arr[pos],
                        color=color, lw=1.7, alpha=0.90, zorder=3)

            # ── Horizontal plateau line for |delta| == 5% ───────────
            # The divergence saturates within ~48 min (1% of the time axis).
            # An exponential fit anchored at the already-plateaued first CSV
            # point would overestimate long-term divergence by 2–23×, so we
            # mark the actual plateau instead.
            if abs(delta) == 0.05:
                d_plateau = d_arr[d_arr > 1e-18][-1]   # last (= plateau) value
                ax.axhline(d_plateau, color=color, lw=1.0, ls="--",
                           alpha=0.55, zorder=2)

        # ── Axes cosmetics ───────────────────────────────────────────
        ax.set_yscale("log")
        ax.set_xlim(0, T_TOTAL)
        ax.set_title(PARAM_LABELS[param], fontsize=13)
        ax.set_xlabel("$t$  (min)", fontsize=10)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(1200))
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.18, which="both")

        # Plateau annotation for +5% (dark red) only
        g5 = sub_t[sub_t["delta"] == 0.05].sort_values("time")
        d5 = g5["divergence"].values
        d5_pos = d5[d5 > 1e-18]
        if len(d5_pos):
            d_plat = d5_pos[-1]
            ax.text(T_TOTAL * 0.97, d_plat * 1.25,
                    f"$d^*={d_plat:.2e}$",
                    fontsize=6.5, color=DELTA_COLORS[-1],
                    ha="right", va="bottom")

        if col == 0:
            ax.set_ylabel(r"$d(t) = \|\delta\mathbf{y}(t)\|_2$", fontsize=10)

    # ── Legend ────────────────────────────────────────────────────────
    delta_handles = [
        Line2D([0], [0], color=c, lw=1.7, label=_fmt_delta(d))
        for d, c in zip(DELTAS, DELTA_COLORS)
    ]
    style_handles = [
        Line2D([0], [0], color="#555555", lw=1.7, ls="-",
               label="Trajectory $d(t)$"),
        Line2D([0], [0], color="#555555", lw=1.0, ls="--", alpha=0.55,
               label=r"Plateau $d^*$ ($|\delta|=5\%$)"),
    ]
    all_handles = delta_handles + style_handles
    fig.legend(handles=all_handles,
               loc="lower center", ncol=len(all_handles),
               fontsize=8.8, framealpha=0.92,
               bbox_to_anchor=(0.5, -0.09))

    fig.suptitle(
        "Parameter perturbation divergence\n"
        "10-species STAT5+SOCS model — five feedback-loop parameters, "
        "six perturbation levels",
        fontsize=11, y=1.03,
    )
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved → {PNG_PATH}")


if __name__ == "__main__":
    make_figure()

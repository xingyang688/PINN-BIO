"""
Figure: Chaos reduction scaling with data density.
Mean reduction metrics vs n_data for (a) +5% and (b) +20% perturbations.
Error bars: ±1σ across 5 parameters.
Individual parameter values overlaid as semi-transparent scatter.

Saves: chao1/fig_scaling.png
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
PNG_PATH   = SCRIPT_DIR / "fig_scaling.png"
CSV_PATH   = SCRIPT_DIR / "chaos_reduction_results.csv"

N_DATA_LEVELS = [8, 16, 32, 64]
DELTAS        = [0.05, 0.20]
PANEL_LABELS  = {0.05: "(a)  $+5\\%$ perturbation",
                 0.20: "(b)  $+20\\%$ perturbation"}

PARAM_LABELS = {
    "k_phos":            r"$k_{\rm phos}$",
    "k_socs_inhibition": r"$k_{\rm SOCS}$",
    "k_jak_activation":  r"$k_{\rm JAK}$",
    "k_socs_induction":  r"$k_{\rm ind}$",
    "k_nuc_dephos_homo": r"$k_{\rm ndp}$",
}

# Palette for per-parameter scatter (5 parameters)
PARAM_COLORS = ["#6366f1", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6"]

# Line / band colours for the two metrics
C_MEAN  = "#2563eb"   # blue  — reduction_mean
C_FINAL = "#dc2626"   # red   — reduction_final


def _stats(df, delta, metric):
    """Return (means, stds, per_param_matrix) indexed by N_DATA_LEVELS."""
    means, stds, matrix = [], [], []
    for nd in N_DATA_LEVELS:
        sub = df[(df["delta"] == delta) & (df["n_data"] == nd)][metric]
        means.append(sub.mean())
        stds.append(sub.std())
        matrix.append(sub.values)
    return np.array(means), np.array(stds), np.array(matrix)


def make_figure():
    df   = pd.read_csv(CSV_PATH)
    pinn = df[df["n_data"] > 0].copy()
    params = pinn["parameter"].unique().tolist()

    x = np.array(N_DATA_LEVELS, dtype=float)
    x_log = np.log2(x)     # for jitter in log-space

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)

    for ax, delta in zip(axes, DELTAS):
        mean_m,  std_m,  mat_m  = _stats(pinn, delta, "reduction_mean")
        mean_f,  std_f,  mat_f  = _stats(pinn, delta, "reduction_final")

        # ── Per-parameter scatter (jittered in log-x) ────────────────
        jitter_scale = 0.06   # fraction of x-spacing in log2 units
        rng = np.random.default_rng(42)

        for pi, param in enumerate(params):
            color = PARAM_COLORS[pi % len(PARAM_COLORS)]
            jit   = rng.uniform(-jitter_scale, jitter_scale, len(N_DATA_LEVELS))
            x_jit = 2 ** (x_log + jit)

            sub_m = [
                float(pinn[(pinn.delta == delta) & (pinn.n_data == nd)
                           & (pinn.parameter == param)]["reduction_mean"].iloc[0])
                for nd in N_DATA_LEVELS
            ]
            sub_f = [
                float(pinn[(pinn.delta == delta) & (pinn.n_data == nd)
                           & (pinn.parameter == param)]["reduction_final"].iloc[0])
                for nd in N_DATA_LEVELS
            ]

            ax.plot(x_jit, sub_m, "-o",
                    color=color, lw=0.7, ms=4, alpha=0.35, zorder=2)
            ax.plot(x_jit, sub_f, "--s",
                    color=color, lw=0.7, ms=4, alpha=0.35, zorder=2)

        # ── Mean ± σ lines ───────────────────────────────────────────
        ax.errorbar(x, mean_m, yerr=std_m,
                    fmt="-o", color=C_MEAN, lw=2.2, ms=7,
                    capsize=5, capthick=1.5, elinewidth=1.5,
                    zorder=5, label=r"$\bar{R}_{\rm mean}$  (mean div. reduction)")

        ax.errorbar(x, mean_f, yerr=std_f,
                    fmt="--s", color=C_FINAL, lw=2.2, ms=7,
                    capsize=5, capthick=1.5, elinewidth=1.5,
                    zorder=5, label=r"$\bar{R}_{\rm final}$  (final div. reduction)")

        # ── Shaded ±1σ band ──────────────────────────────────────────
        ax.fill_between(x, mean_m - std_m, mean_m + std_m,
                        color=C_MEAN,  alpha=0.10, zorder=1)
        ax.fill_between(x, mean_f - std_f, mean_f + std_f,
                        color=C_FINAL, alpha=0.10, zorder=1)

        # ── Perfect-reduction reference ───────────────────────────────
        ax.axhline(1.0, color="#9ca3af", lw=1.0, ls=":", zorder=0)
        ax.text(x[-1] + 1, 1.002, "perfect\nreduction",
                fontsize=7, color="#6b7280", va="bottom", ha="left")

        # ── Annotate final n=64 values ────────────────────────────────
        for val, color, dy in [(mean_m[-1], C_MEAN, -0.06),
                               (mean_f[-1], C_FINAL, +0.015)]:
            ax.annotate(f"{val:.3f}",
                        xy=(x[-1], val),
                        xytext=(x[-1] + 3, val + dy),
                        fontsize=7.5, color=color, va="center",
                        arrowprops=dict(arrowstyle="-", color=color,
                                        lw=0.7, relpos=(0, 0.5)))

        # ── Axes cosmetics ───────────────────────────────────────────
        ax.set_xscale("log", base=2)
        ax.set_xticks(N_DATA_LEVELS)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlim(5.5, 90)
        ax.set_ylim(-0.02, 1.10)
        ax.set_xlabel(r"$n_{\rm data}$  (baseline observations)", fontsize=11)
        ax.set_title(PANEL_LABELS[delta], fontsize=12, loc="left", pad=4)
        ax.tick_params(labelsize=9)
        ax.grid(True, alpha=0.20)
        ax.legend(fontsize=9, framealpha=0.93, loc="lower right",
                  handlelength=2.5)

    axes[0].set_ylabel("Chaos reduction $R$", fontsize=11)

    # ── Parameter legend (shared, bottom) ────────────────────────────────
    param_handles = [
        Line2D([0], [0], color=PARAM_COLORS[i], lw=1.2, marker="o", ms=5,
               alpha=0.6, label=PARAM_LABELS[p])
        for i, p in enumerate(params)
    ]
    style_handles = [
        Line2D([0], [0], color="#555", lw=1.4, marker="o", ms=5,
               label=r"$R_{\rm mean}$ per param"),
        Line2D([0], [0], color="#555", lw=1.4, marker="s", ms=5, ls="--",
               label=r"$R_{\rm final}$ per param"),
    ]
    fig.legend(handles=param_handles + style_handles,
               loc="lower center", ncol=7,
               fontsize=8.2, framealpha=0.93,
               bbox_to_anchor=(0.5, -0.08))

    fig.suptitle(
        "Chaos reduction scaling with data density\n"
        "10-species STAT5+SOCS model — two-phase PINN, 5 parameters, "
        r"$n_{\rm data} \in \{8,16,32,64\}$",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved → {PNG_PATH}")


if __name__ == "__main__":
    make_figure()

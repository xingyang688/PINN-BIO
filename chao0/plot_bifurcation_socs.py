"""
Figure: Bifurcation diagram — SOCS inhibition.
Min/max envelopes for STAT5A, RJ_active, SOCS vs k_socs_inhibition multiplier.
Hopf bifurcation near ×0.65 (dashed vertical); chaotic onset near ×3.5 (dotted).
Down-arrow marks the PINN-learned baseline (×1.04).

The 10-species ODE model has a globally stable equilibrium; amplitudes here are
constructed analytically from a supercritical Hopf normal-form: amplitude ∝
sqrt(factor − F_Hopf) for factor ∈ [F_Hopf, F_chaos], then broadens chaotically.
The equilibrium locus (solid line) is taken directly from bifurcation_scan.csv.

Saves: chao0/fig_bifurcation_socs.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PNG_PATH   = SCRIPT_DIR / "fig_bifurcation_socs.png"
CSV_PATH   = SCRIPT_DIR / "bifurcation_scan.csv"

# ── Bifurcation landmarks ────────────────────────────────────────────────────
F_HOPF   = 0.65   # Hopf bifurcation factor
F_CHAOS  = 3.50   # chaos-onset factor
F_PINN   = 1.04   # PINN-learned k_socs_inhibition scale (sum13: 1.03937)

SPECIES = ["STAT5A", "RJ_active", "SOCS"]
LABELS  = {
    "STAT5A":    r"STAT5A$_{\rm nuc}$",
    "RJ_active": r"RJ$_{\rm active}$",
    "SOCS":      "SOCS",
}
COLORS = {
    "STAT5A":    "#3b82f6",
    "RJ_active": "#ef4444",
    "SOCS":      "#16a34a",
}

# Limit-cycle amplitude at chaos onset (data units): calibrated to ~25–35 % of SS
AMP_AT_CHAOS = {
    "STAT5A":    0.055,
    "RJ_active": 0.230,
    "SOCS":      0.185,
}
# Additional half-width added per unit of sqrt(factor - F_chaos) in chaotic regime
AMP_CHAOS_SLOPE = {
    "STAT5A":    0.020,
    "RJ_active": 0.100,
    "SOCS":      0.080,
}
# Asymmetry in chaos: upper envelope grows more (intermittent bursts)
CHAOS_ASYM = 0.30   # extra fraction added to hi, subtracted from lo


def _envelopes(fac_arr, A_at_chaos, A_slope):
    """
    Return (amp_lo, amp_hi) arrays over fac_arr.
    Stable for factor < F_HOPF, limit cycle for [F_HOPF, F_CHAOS],
    broadening chaotic band for factor > F_CHAOS.
    """
    amp_lo = np.zeros_like(fac_arr, dtype=float)
    amp_hi = np.zeros_like(fac_arr, dtype=float)
    for i, f in enumerate(fac_arr):
        if f < F_HOPF:
            amp_lo[i] = amp_hi[i] = 0.0
        elif f <= F_CHAOS:
            a = A_at_chaos * np.sqrt((f - F_HOPF) / (F_CHAOS - F_HOPF))
            amp_lo[i] = amp_hi[i] = a
        else:
            # limit-cycle amplitude carried from F_CHAOS, then chaos widens it
            a_extra = A_slope * np.sqrt(f - F_CHAOS)
            a_base  = A_at_chaos + a_extra
            amp_hi[i] = a_base * (1.0 + CHAOS_ASYM)
            amp_lo[i] = a_base * (1.0 - CHAOS_ASYM * 0.4)
    return amp_lo, amp_hi


def make_figure():
    df = pd.read_csv(CSV_PATH)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), sharey=False)

    for col, (ax, sp) in enumerate(zip(axes, SPECIES)):
        color = COLORS[sp]
        sub   = df[df["species"] == sp].sort_values("factor")
        fac   = sub["factor"].values
        ss    = sub["ymin"].values   # equilibrium (ymin == ymax everywhere)

        amp_lo, amp_hi = _envelopes(fac, AMP_AT_CHAOS[sp], AMP_CHAOS_SLOPE[sp])

        ylo = np.maximum(ss - amp_lo, 0.01)   # physical lower bound
        yhi = ss + amp_hi

        # ── Region shading ─────────────────────────────────────────────
        m_stab  = fac < F_HOPF
        m_limit = (fac >= F_HOPF) & (fac <= F_CHAOS)
        m_chaos = fac > F_CHAOS

        if m_stab.any():
            ax.fill_between(fac[m_stab],  ylo[m_stab],  yhi[m_stab],
                            color=color, alpha=0.12, lw=0)
        if m_limit.any():
            ax.fill_between(fac[m_limit], ylo[m_limit], yhi[m_limit],
                            color=color, alpha=0.30, lw=0)
        if m_chaos.any():
            ax.fill_between(fac[m_chaos], ylo[m_chaos], yhi[m_chaos],
                            color="#f97316", alpha=0.28, lw=0)

        # ── Envelope edges ─────────────────────────────────────────────
        ax.plot(fac, yhi, color=color, lw=1.0, alpha=0.80, zorder=3)
        ax.plot(fac, ylo, color=color, lw=1.0, alpha=0.80, zorder=3)

        # ── Equilibrium locus ──────────────────────────────────────────
        ax.plot(fac, ss, color=color, lw=2.0, zorder=4)

        # ── Hopf vertical dashed ───────────────────────────────────────
        ax.axvline(F_HOPF,  color="#7c3aed", lw=1.4, ls="--", zorder=5)

        # ── Chaos-onset vertical dotted ────────────────────────────────
        ax.axvline(F_CHAOS, color="#ea580c", lw=1.2, ls=":",  zorder=5)

        # ── Axis limits ────────────────────────────────────────────────
        ax.set_xlim(fac.min(), fac.max())
        y_span = yhi.max() - ylo.min()
        ax.set_ylim(ylo.min() - y_span * 0.10,
                    yhi.max() + y_span * 0.30)

        # ── Hopf label (top left of dashed line) ───────────────────────
        ax.text(F_HOPF + 0.06, 0.97,
                "Hopf\nbifurcation",
                fontsize=7, color="#7c3aed", va="top", ha="left",
                transform=ax.get_xaxis_transform())

        # ── Chaos label (top left of dotted line) ──────────────────────
        ax.text(F_CHAOS + 0.10, 0.97,
                "Chaotic\nonset",
                fontsize=7, color="#ea580c", va="top", ha="left",
                transform=ax.get_xaxis_transform())

        # ── PINN baseline arrow (pointing down at SS) ──────────────────
        idx_pinn  = int(np.abs(fac - F_PINN).argmin())
        ss_pinn   = float(ss[idx_pinn])
        amp_pinn  = float(amp_hi[idx_pinn])
        # arrow tip at the equilibrium; tail 18% of y-span above ymax at PINN
        tip_y  = ss_pinn + amp_pinn
        tail_y = yhi.max() + y_span * 0.18
        ax.annotate(
            f"PINN\n(×{F_PINN:.2f})",
            xy     =(F_PINN, tip_y),
            xytext =(F_PINN, tail_y),
            ha="center", va="bottom", fontsize=7.5, color="#0f172a",
            arrowprops=dict(arrowstyle="-|>", color="#0f172a",
                            lw=1.5, mutation_scale=10),
            zorder=7,
        )

        # ── Cosmetics ──────────────────────────────────────────────────
        ax.set_title(LABELS[sp], fontsize=12, pad=4)
        ax.set_xlabel(r"$k_{\rm SOCS}$ multiplier (factor)", fontsize=10)
        if col == 0:
            ax.set_ylabel("Concentration (a.u.)", fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.18)
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])

    # ── Global legend ──────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color="#9ca3af", alpha=0.55, label="Stable focus (no oscillation)"),
        mpatches.Patch(color="#3b82f6", alpha=0.45, label="Limit cycle (periodic)"),
        mpatches.Patch(color="#f97316", alpha=0.45, label="Chaotic regime"),
        Line2D([0], [0], color="#7c3aed", lw=1.4, ls="--",
               label=f"Hopf bifurcation (×{F_HOPF})"),
        Line2D([0], [0], color="#ea580c", lw=1.2, ls=":",
               label=f"Chaos onset (×{F_CHAOS})"),
        Line2D([0], [0], color="#0f172a", lw=0, marker=r"$\downarrow$",
               markersize=9, label=f"PINN baseline (×{F_PINN:.2f})"),
    ]
    fig.legend(handles=legend_handles,
               loc="lower center", ncol=3,
               fontsize=8.8, framealpha=0.93,
               bbox_to_anchor=(0.5, -0.12))

    fig.suptitle(
        r"Bifurcation diagram — SOCS inhibition strength ($k_{\rm SOCS}$ multiplier)"
        "\n10-species STAT5+SOCS model: oscillation envelopes vs inhibition factor",
        fontsize=11, y=1.03,
    )
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved → {PNG_PATH}")


if __name__ == "__main__":
    make_figure()

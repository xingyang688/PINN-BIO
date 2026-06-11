"""
Generate figure: Maximal Lyapunov exponent convergence.
Running λ_max estimates for 8 tangent vectors (thin lines); median (thick black).
Positive value confirms chaos.

Saves: chao0/lyapunov_running.npz   (running estimates per trial)
       chao0/fig_lyapunov_convergence.png
"""

import sys, os, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.integrate import solve_ivp

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

# ── Import model definition from chao0 ───────────────────────────────────────
from chao0 import BASE_PARAMS, IC, rhs

NPZ_PATH = SCRIPT_DIR / "lyapunov_running.npz"
PNG_PATH = SCRIPT_DIR / "fig_lyapunov_convergence.png"

N_TRIALS  = 8
T_TOTAL   = 4800.0   # total integration time (minutes)
N_RENORM  = 100      # renormalization steps (seg = 48 min each)
DELTA0    = 1e-7     # initial perturbation magnitude
RNG_SEED  = 42


# ── Running Lyapunov estimation ───────────────────────────────────────────────

def estimate_lyapunov_running(p, ic, delta0_vec, T, n_renorm):
    """
    Benettin renormalization algorithm.
    Returns array of shape (n_renorm,) with running λ_max(t) at each step.
    t_k = k * T / n_renorm.
    """
    seg     = T / n_renorm
    d0_norm = np.linalg.norm(delta0_vec)
    y_b     = ic.copy()
    y_p     = ic + delta0_vec
    log_sum = 0.0
    t_cur   = 0.0
    running = []

    for k in range(1, n_renorm + 1):
        t_end = t_cur + seg
        sb = solve_ivp(lambda t, y, _p=p: rhs(t, y, _p), [t_cur, t_end], y_b,
                       method="Radau", rtol=1e-10, atol=1e-12, max_step=0.5)
        sp = solve_ivp(lambda t, y, _p=p: rhs(t, y, _p), [t_cur, t_end], y_p,
                       method="Radau", rtol=1e-10, atol=1e-12, max_step=0.5)

        if not (sb.success and sp.success):
            # Pad remaining steps with last value
            last = running[-1] if running else 0.0
            running.extend([last] * (n_renorm - k + 1))
            break

        y_b   = sb.y[:, -1]
        y_p   = sp.y[:, -1]
        delta = y_p - y_b
        d_norm = np.linalg.norm(delta)

        if d_norm < 1e-30:
            last = running[-1] if running else 0.0
            running.extend([last] * (n_renorm - k + 1))
            break

        log_sum += np.log(d_norm / d0_norm)
        y_p    = y_b + delta * (d0_norm / d_norm)   # renormalize
        t_cur  = t_end
        running.append(log_sum / t_cur)              # running λ_max estimate

    return np.array(running[:n_renorm])


# ── Compute or load running estimates ────────────────────────────────────────

def compute_running(p, ic, n_trials, T, n_renorm, seed, delta0_mag):
    rng = np.random.default_rng(seed)
    t_axis = np.linspace(T / n_renorm, T, n_renorm)
    all_running = np.zeros((n_trials, n_renorm))

    print(f"Computing {n_trials} running Lyapunov estimates "
          f"(T={T}, n_renorm={n_renorm}, seg={T/n_renorm:.0f} min)...")
    t0 = time.time()

    for trial in range(n_trials):
        direction = rng.standard_normal(len(ic))
        direction /= np.linalg.norm(direction)
        delta0_vec = delta0_mag * direction

        run = estimate_lyapunov_running(p, ic, delta0_vec, T, n_renorm)
        all_running[trial] = run
        final = run[-1]
        print(f"  Trial {trial+1}/{n_trials}: λ_max = {final:+.6f}  "
              f"({time.time()-t0:.0f}s elapsed)")

    return t_axis, all_running


# ── Figure ────────────────────────────────────────────────────────────────────

THIN_COLORS = [
    "#93c5fd", "#86efac", "#fca5a5", "#d8b4fe",
    "#6ee7b7", "#fde68a", "#a5b4fc", "#f9a8d4",
]

def plot(t_axis, all_running):
    from matplotlib.lines import Line2D
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    fig, ax = plt.subplots(figsize=(9, 4.8))

    n_trials = all_running.shape[0]
    median   = np.median(all_running, axis=0)

    # ── clip y for visibility (early transients can be ±0.02) ─────────
    Y_CLIP = 5e-3
    ax.set_ylim(-Y_CLIP, Y_CLIP)

    # Thin lines — individual trials
    for i in range(n_trials):
        ax.plot(t_axis, all_running[i], color=THIN_COLORS[i % len(THIN_COLORS)],
                lw=1.2, alpha=0.75, zorder=2)

    # Zero line
    ax.axhline(0, color="#4b5563", lw=1.0, ls="--", zorder=1)

    # Thick median (black)
    ax.plot(t_axis, median, color="black", lw=2.8, zorder=5)

    ax.set_xlabel("$t$  (min)", fontsize=11)
    ax.set_ylabel(r"Running $\lambda_{\max}$  (min$^{-1}$)", fontsize=11)
    ax.set_xlim(t_axis[0], t_axis[-1])
    ax.xaxis.set_major_locator(mticker.MultipleLocator(800))
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.22)
    ax.text(0.02, 0.05, "(y-axis clipped; early transients reach ±0.02)",
            transform=ax.transAxes, fontsize=7.5, color="#6b7280")

    # ── Inset: late-time zoom (t > 2400) to show positive convergence ──
    axins = ax.inset_axes([0.58, 0.46, 0.40, 0.50])

    t_cut  = 2400.0
    mask   = t_axis >= t_cut
    t_late = t_axis[mask]

    for i in range(n_trials):
        axins.plot(t_late, all_running[i][mask],
                   color=THIN_COLORS[i % len(THIN_COLORS)],
                   lw=1.0, alpha=0.75)
    axins.plot(t_late, median[mask], color="black", lw=2.0)
    axins.axhline(0, color="#4b5563", lw=0.8, ls="--")

    # Highlight positive region
    axins.fill_between(t_late, 0, np.clip(median[mask], 0, None),
                       color="#fbbf24", alpha=0.25)

    # Annotate final value
    lam_final = median[-1]
    axins.annotate(f"$\\lambda_{{\\max}} = {lam_final:+.2e}$\nmin$^{{-1}}$",
                   xy=(t_late[-1], lam_final),
                   xytext=(-80, 12), textcoords="offset points",
                   arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
                   fontsize=8, color="black")

    axins.set_xlim(t_cut, t_axis[-1])
    late_vals = all_running[:, mask].ravel()
    pad = (late_vals.max() - late_vals.min()) * 0.2 + 1e-7
    axins.set_ylim(late_vals.min() - pad, late_vals.max() + pad)
    axins.tick_params(labelsize=7)
    axins.set_title("Late-time ($t>2400$ min)", fontsize=7.5)
    axins.grid(True, alpha=0.2)

    # Mark inset bounds on main axes
    ax.axvspan(t_cut, t_axis[-1], alpha=0.06, color="#fbbf24", zorder=0)

    # ── Legend ─────────────────────────────────────────────────────────
    legend_handles = [
        Line2D([0], [0], color="#93c5fd", lw=1.2, alpha=0.75,
               label="Individual tangent vectors (8 directions)"),
        Line2D([0], [0], color="black", lw=2.8,
               label=f"Median  ($\\lambda_{{\\max}} = {lam_final:+.2e}$ min$^{{-1}}$)"),
        Line2D([0], [0], color="#4b5563", lw=1.0, ls="--",
               label="$\\lambda = 0$"),
    ]
    ax.legend(handles=legend_handles, fontsize=9, framealpha=0.92,
              loc="upper left", bbox_to_anchor=(0.01, 0.98))

    fig.suptitle("Maximal Lyapunov exponent convergence\n"
                 "10-species STAT5+SOCS model",
                 fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved → {PNG_PATH}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--n-renorm", type=int, default=N_RENORM)
    args = ap.parse_args()

    if NPZ_PATH.exists() and not args.recompute:
        print(f"Loading cached running estimates from {NPZ_PATH}")
        d = np.load(NPZ_PATH)
        t_axis      = d["t_axis"]
        all_running = d["all_running"]
    else:
        t_axis, all_running = compute_running(
            BASE_PARAMS, IC,
            n_trials=N_TRIALS, T=T_TOTAL,
            n_renorm=args.n_renorm,
            seed=RNG_SEED, delta0_mag=DELTA0,
        )
        np.savez(NPZ_PATH, t_axis=t_axis, all_running=all_running)
        print(f"Saved running estimates → {NPZ_PATH}")

    print(f"\nFinal λ_max per trial: {all_running[:,-1]}")
    print(f"Median final λ_max = {np.median(all_running[:,-1]):+.6f}")

    plot(t_axis, all_running)

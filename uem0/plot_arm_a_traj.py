"""
Generate publication figure: Ultradian insulin-glucose oscillatory dynamics (Arm A).
Spatially averaged PINN predictions (solid) vs ODE reference (dashed) for all six
species over T=720 min, with ±1σ spatial variability shaded bands.

Saves:  uem0/arm_a_traj_std_run0.npz   (mean + std trajectories)
        uem0/arm_a_traj_formal.png      (6-panel figure)
"""

import sys, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import everything from sum0
from uem0.sum0 import (
    SPECIES, NS, IC0, STURIS, Cfg,
    solve_sturis_ode, SpeciesNorm,
    PINN_MLP, LearnablePDE, SturisReaction,
    make_grid, train_pinn, train_lbfgs, train_tail,
    compute_rmse,
)

NPZ_PATH = SCRIPT_DIR / "arm_a_traj_std_run0.npz"
PNG_PATH = SCRIPT_DIR / "arm_a_traj_formal.png"

# ── Species display settings ──────────────────────────────────────────────────
LABELS = {
    "Ip": r"$I_p$  (µU ml$^{-1}$)",
    "Ii": r"$I_i$  (µU ml$^{-1}$)",
    "G":  r"$G$  (mg l$^{-1}$)",
    "h1": r"$h_1$  (µU ml$^{-1}$)",
    "h2": r"$h_2$  (µU ml$^{-1}$)",
    "h3": r"$h_3$  (µU ml$^{-1}$)",
}
PANEL_LETTERS = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
COLORS = ["#1d4ed8", "#dc2626", "#16a34a", "#7c3aed", "#0891b2", "#d97706"]


# ── Evaluation with spatial std ───────────────────────────────────────────────

def eval_with_std(model, sn, cfg, dev):
    """Return (mean, std) both shape (n_t, 6) in physical units."""
    xx, yy, zz = make_grid(cfg, dev)
    means, stds = [], []
    model.eval()
    with torch.no_grad():
        for t in cfg.times:
            tn = t / max(cfg.T, 1e-8)
            inp = torch.stack([xx, yy, zz, torch.full_like(xx, tn)], dim=0).unsqueeze(0)
            raw   = model(inp)
            phys  = sn.denorm_field(raw)          # (1, 6, nx, ny, nz)
            means.append(phys.mean(dim=(2, 3, 4)).squeeze(0).cpu())
            stds.append(phys.std(dim=(2, 3, 4)).squeeze(0).cpu())
    return torch.stack(means, dim=0), torch.stack(stds, dim=0)


# ── Arm A training ────────────────────────────────────────────────────────────

def run_arm_a(cfg, ode_traj, sn):
    dev = cfg.device
    print("\n[A.1] Inverse ...")
    model, pde, rxn, _, t1 = train_pinn(cfg, ode_traj, sn,
                                         steps=cfg.inv_steps, lr=cfg.lr, tag="fig_inv")
    print(f"  RMSE = {compute_rmse(t1, ode_traj.cpu()):.6f}")

    print("[A.2] Forward ...")
    model, pde, rxn, _, t2 = train_pinn(cfg, ode_traj, sn,
                                         model=model, pde=pde, rxn=rxn,
                                         freeze_pde=True,
                                         pde_w=cfg.pde_w * 0.5, ode_w=cfg.fwd_ode_w,
                                         anchor=t1, anchor_w=cfg.anchor_w,
                                         steps=cfg.fwd_steps, tag="fig_fwd")
    print(f"  RMSE = {compute_rmse(t2, ode_traj.cpu()):.6f}")

    print("[A.3] L-BFGS ...")
    _, t3 = train_lbfgs(cfg, ode_traj, sn, model, pde, rxn,
                         steps=cfg.lbfgs_steps, lr=cfg.lbfgs_lr, tag="fig_lbfgs")
    print(f"  RMSE = {compute_rmse(t3, ode_traj.cpu()):.6f}")

    print("[A.4] AdamW tail ...")
    _, t4 = train_tail(cfg, ode_traj, sn, model, pde, rxn,
                        anchor=t3, steps=cfg.tail_steps, lr=cfg.tail_lr, tag="fig_tail")
    r4 = compute_rmse(t4, ode_traj.cpu())
    print(f"  RMSE = {r4:.6f}")

    # Pick best by RMSE
    best = min([(t1,t1),(t2,t2),(t3,t3),(t4,t4)],
               key=lambda x: compute_rmse(x[0], ode_traj.cpu()))
    print(f"\n  Final best RMSE = {compute_rmse(best[0], ode_traj.cpu()):.6f}")

    print("\nComputing spatial mean ± std ...")
    mean_traj, std_traj = eval_with_std(model, sn, cfg, dev)
    return mean_traj, std_traj, r4


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot(mean_traj, std_traj, ode_traj, times):
    t   = np.array(times)
    mu  = np.array(mean_traj)    # (16, 6)
    sig = np.array(std_traj)     # (16, 6)
    ref = np.array(ode_traj)     # (16, 6)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.flatten()

    for idx, (sp, ax) in enumerate(zip(SPECIES, axes)):
        col    = COLORS[idx]
        letter = PANEL_LETTERS[idx]

        # ±1σ shaded band
        ax.fill_between(t,
                        mu[:, idx] - sig[:, idx],
                        mu[:, idx] + sig[:, idx],
                        color=col, alpha=0.20, linewidth=0,
                        label=r"$\pm 1\sigma$")

        # PINN mean (solid)
        ax.plot(t, mu[:, idx],  color=col, lw=2.0, ls="-",
                label="PINN (mean)", zorder=4)

        # ODE reference (dashed)
        ax.plot(t, ref[:, idx], color="black", lw=1.5, ls="--",
                label="ODE reference", zorder=3)

        ax.set_title(f"{letter} {LABELS[sp]}", fontsize=11)
        ax.set_xlabel("$t$ (min)", fontsize=10)
        ax.set_xlim(0, 720)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(120))
        ax.tick_params(labelsize=9)
        ax.grid(True, alpha=0.25)

    # Shared y-label per row
    axes[0].set_ylabel("Concentration", fontsize=10)
    axes[3].set_ylabel("Concentration", fontsize=10)

    # Global legend
    handles, labels = axes[0].get_legend_handles_labels()
    # Order: PINN mean, ±1σ band, ODE reference
    fig.legend(handles, labels,
               loc="lower center", ncol=3, fontsize=10,
               framealpha=0.92, bbox_to_anchor=(0.5, -0.04))

    fig.suptitle(
        "Ultradian insulin–glucose oscillatory dynamics (Arm A)\n"
        r"Spatially averaged PINN predictions vs ODE reference, $T = 720$ min",
        fontsize=12, y=1.01,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(PNG_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved → {PNG_PATH}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--retrain", action="store_true", help="Re-run training even if NPZ exists")
    args = ap.parse_args()

    cfg = Cfg(
        nx=30, ny=30, nz=30, width=128, depth=6, n_harmonics=16,
        inv_steps=400, fwd_steps=400, lbfgs_steps=200, tail_steps=120,
        lr=2e-4, lbfgs_lr=5e-5, tail_lr=1e-5,
        pde_w=0.15, ode_w=2.0, ic_w=1.0,
        fwd_ode_w=0.5, anchor_w=10.0,
        T=720.0, n_t=16, tbatch=2, pde_warmup=80,
        device=args.device, tag="fig_run0",
    )

    # ODE reference
    print("Solving Sturis 1991 ODE ...")
    ode_traj = solve_sturis_ode(cfg.times)
    sn = SpeciesNorm(ode_traj).to(cfg.device)

    if NPZ_PATH.exists() and not args.retrain:
        print(f"Loading cached trajectories from {NPZ_PATH}")
        d = np.load(NPZ_PATH)
        mean_traj = torch.from_numpy(d["mean"])
        std_traj  = torch.from_numpy(d["std"])
    else:
        t0 = time.time()
        mean_traj, std_traj, rmse = run_arm_a(cfg, ode_traj, sn)
        print(f"\nTraining done in {time.time()-t0:.1f}s  RMSE={rmse:.6f}")
        np.savez(NPZ_PATH, mean=mean_traj.numpy(), std=std_traj.numpy(),
                 ode=ode_traj.numpy(), times=np.array(cfg.times))
        print(f"Saved trajectories → {NPZ_PATH}")

    plot(mean_traj, std_traj, ode_traj, list(cfg.times))

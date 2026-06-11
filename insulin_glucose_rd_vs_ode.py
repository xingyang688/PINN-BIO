import math
import csv
from pathlib import Path
from dataclasses import dataclass

import torch
import matplotlib.pyplot as plt


@dataclass
class Config:
    nx: int = 24
    ny: int = 24
    nz: int = 24
    t_end: float = 1.0
    dt: float = 1e-3
    record_every: int = 20

    D_g: float = 0.01
    D_i: float = 0.005

    # Chemical-reaction-based kinetics:
    # R1: ∅ -> G, rate p0
    # R2: G -> ∅, rate k1*G
    # R3: G + I -> I, rate k2*G*I (insulin-mediated glucose uptake)
    # R4: G -> G + I, rate k3*G (glucose-stimulated insulin secretion)
    # R5: I -> ∅, rate k4*I
    p0: float = 0.9
    k1: float = 0.08
    k2: float = 0.08
    k3: float = 0.10
    k4: float = 0.50

    # Meal pulse M(t)
    meal_amp: float = 1.2
    meal_t0: float = 0.30
    meal_tau: float = 0.08

    G0: float = 5.0
    I0: float = 0.5

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def make_grid(cfg: Config):
    x = torch.linspace(0.0, 1.0, cfg.nx, device=cfg.device)
    y = torch.linspace(0.0, 1.0, cfg.ny, device=cfg.device)
    z = torch.linspace(0.0, 1.0, cfg.nz, device=cfg.device)
    return torch.meshgrid(x, y, z, indexing="ij")


def spectral_laplacian(u: torch.Tensor):
    # u: (1, 1, nx, ny, nz)
    nx, ny, nz = u.shape[-3:]
    kx = 2.0 * math.pi * torch.fft.fftfreq(nx, d=1.0 / nx, device=u.device)
    ky = 2.0 * math.pi * torch.fft.fftfreq(ny, d=1.0 / ny, device=u.device)
    kz = 2.0 * math.pi * torch.fft.rfftfreq(nz, d=1.0 / nz, device=u.device)
    kx, ky, kz = torch.meshgrid(kx, ky, kz, indexing="ij")
    k2 = kx**2 + ky**2 + kz**2

    u_ft = torch.fft.rfftn(u, dim=(-3, -2, -1))
    lap_ft = -k2 * u_ft
    return torch.fft.irfftn(lap_ft, s=(nx, ny, nz), dim=(-3, -2, -1)).real


def meal_input(cfg: Config, t: float):
    return cfg.meal_amp * math.exp(-((t - cfg.meal_t0) / cfg.meal_tau) ** 2)


def reaction_terms(cfg: Config, g: torch.Tensor, i: torch.Tensor, t: float):
    meal = meal_input(cfg, t)
    r_g = cfg.p0 + meal - cfg.k1 * g - cfg.k2 * g * i
    r_i = cfg.k3 * g - cfg.k4 * i
    return r_g, r_i


def init_fields(cfg: Config, xx: torch.Tensor, yy: torch.Tensor, zz: torch.Tensor):
    g = (
        cfg.G0
        + 0.5 * torch.exp(-((xx - 0.25) ** 2 + (yy - 0.25) ** 2 + (zz - 0.25) ** 2) / 0.02)
        - 0.3 * torch.exp(-((xx - 0.70) ** 2 + (yy - 0.65) ** 2 + (zz - 0.70) ** 2) / 0.03)
    )
    i = cfg.I0 + 0.1 * torch.exp(-((xx - 0.60) ** 2 + (yy - 0.50) ** 2 + (zz - 0.60) ** 2) / 0.04)
    g = g.clamp_min(1e-4).unsqueeze(0).unsqueeze(0)
    i = i.clamp_min(1e-4).unsqueeze(0).unsqueeze(0)
    return g, i


def simulate_rd_pde(cfg: Config):
    xx, yy, zz = make_grid(cfg)
    g, i = init_fields(cfg, xx, yy, zz)

    n_steps = int(cfg.t_end / cfg.dt)
    times = []
    g_mean = []
    i_mean = []

    for step in range(n_steps + 1):
        t = step * cfg.dt

        if step % cfg.record_every == 0:
            times.append(t)
            g_mean.append(g.mean().item())
            i_mean.append(i.mean().item())

        lap_g = spectral_laplacian(g)
        lap_i = spectral_laplacian(i)
        r_g, r_i = reaction_terms(cfg, g, i, t)

        g = g + cfg.dt * (cfg.D_g * lap_g + r_g)
        i = i + cfg.dt * (cfg.D_i * lap_i + r_i)

        g = g.clamp_min(1e-6)
        i = i.clamp_min(1e-6)

    return torch.tensor(times), torch.tensor(g_mean), torch.tensor(i_mean)


def simulate_well_mixed_ode(cfg: Config, times: torch.Tensor):
    g = torch.tensor(cfg.G0, device=cfg.device)
    i = torch.tensor(cfg.I0, device=cfg.device)

    dt = cfg.dt
    n_steps = int(cfg.t_end / dt)
    record_every = cfg.record_every

    g_traj = []
    i_traj = []
    rec_idx = 0

    for step in range(n_steps + 1):
        t = step * dt

        if step % record_every == 0:
            g_traj.append(g.item())
            i_traj.append(i.item())
            rec_idx += 1

        meal = meal_input(cfg, t)
        dg = cfg.p0 + meal - cfg.k1 * g - cfg.k2 * g * i
        di = cfg.k3 * g - cfg.k4 * i

        g = g + dt * dg
        i = i + dt * di

        g = torch.clamp(g, min=1e-6)
        i = torch.clamp(i, min=1e-6)

    g_traj = torch.tensor(g_traj)
    i_traj = torch.tensor(i_traj)

    # Align length with PDE records (defensive)
    min_len = min(times.numel(), g_traj.numel())
    return g_traj[:min_len], i_traj[:min_len]


def rmse(a: torch.Tensor, b: torch.Tensor):
    return torch.sqrt(torch.mean((a - b) ** 2)).item()


def main():
    torch.manual_seed(42)
    cfg = Config()
    print(f"device={cfg.device}")

    times, g_pde, i_pde = simulate_rd_pde(cfg)
    g_ode, i_ode = simulate_well_mixed_ode(cfg, times)

    min_len = min(times.numel(), g_ode.numel(), g_pde.numel())
    times = times[:min_len]
    g_pde = g_pde[:min_len]
    i_pde = i_pde[:min_len]
    g_ode = g_ode[:min_len]
    i_ode = i_ode[:min_len]

    g_err = rmse(g_pde, g_ode)
    i_err = rmse(i_pde, i_ode)

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "gi_trajectories_pde_vs_ode.csv"
    fig_path = out_dir / "gi_trajectories_pde_vs_ode.png"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "G_pde_mean", "I_pde_mean", "G_ode", "I_ode", "dG", "dI"])
        for idx in range(min_len):
            d_g = g_pde[idx].item() - g_ode[idx].item()
            d_i = i_pde[idx].item() - i_ode[idx].item()
            writer.writerow(
                [
                    f"{times[idx].item():.6f}",
                    f"{g_pde[idx].item():.10f}",
                    f"{i_pde[idx].item():.10f}",
                    f"{g_ode[idx].item():.10f}",
                    f"{i_ode[idx].item():.10f}",
                    f"{d_g:.10f}",
                    f"{d_i:.10f}",
                ]
            )

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(times.numpy(), g_pde.numpy(), label="G PDE mean", linewidth=2)
    axes[0].plot(times.numpy(), g_ode.numpy(), "--", label="G ODE", linewidth=2)
    axes[0].set_ylabel("Glucose G")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(times.numpy(), i_pde.numpy(), label="I PDE mean", linewidth=2)
    axes[1].plot(times.numpy(), i_ode.numpy(), "--", label="I ODE", linewidth=2)
    axes[1].set_ylabel("Insulin I")
    axes[1].set_xlabel("Time t")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Insulin-Glucose Trajectories: RD-PDE vs Time-only ODE")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print("\n=== Comparison: RD-PDE vs time-only ODE ===")
    print(f"RMSE(G_mean) = {g_err:.6f}")
    print(f"RMSE(I_mean) = {i_err:.6f}")
    print(f"CSV saved to: {csv_path}")
    print(f"Plot saved to: {fig_path}")

    idxs = [0, min_len // 4, min_len // 2, (3 * min_len) // 4, min_len - 1]
    print("\nSamples [t, G_pde_mean, G_ode, I_pde_mean, I_ode]:")
    for idx in idxs:
        print(
            f"{times[idx].item():.3f}, "
            f"{g_pde[idx].item():.4f}, {g_ode[idx].item():.4f}, "
            f"{i_pde[idx].item():.4f}, {i_ode[idx].item():.4f}"
        )


if __name__ == "__main__":
    main()

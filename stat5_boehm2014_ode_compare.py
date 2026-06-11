import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch


SPECIES = [
    "nucpApA",
    "pApA",
    "STAT5A",
    "pApB",
    "nucpApB",
    "STAT5B",
    "nucpBpB",
    "pBpB",
]


@dataclass
class Config:
    ode_dt: float = 1e-4
    max_adaptive_dt: float = 1e-2
    max_relative_step: float = 0.02
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0
    z_min: float = 0.0
    z_max: float = 1.0
    device: str = "cpu"
    output_tag: str = ""

    epo_degradation_baf3: float = 0.0269765368088175
    k_exp_hetero: float = 1.00097114635938e-5
    k_exp_homo: float = 0.0061723799618614
    k_imp_hetero: float = 0.0163701561812467
    k_imp_homo: float = 9.68076817909446e4
    k_phos: float = 1.57676469913504e4
    phos_prefactor: float = 1.25e-7


def boehm2014_rhs(cfg: Config, state: torch.Tensor, t: float) -> torch.Tensor:
    nucp_ap_a = state[0]
    p_ap_a = state[1]
    stat5a = state[2]
    p_ap_b = state[3]
    nucp_ap_b = state[4]
    stat5b = state[5]
    nucp_bp_b = state[6]
    p_bp_b = state[7]

    epo_drive = math.exp(-cfg.epo_degradation_baf3 * t)
    phos_rate = cfg.phos_prefactor * cfg.k_phos * epo_drive

    v1 = phos_rate * stat5a.square()
    v2 = phos_rate * stat5a * stat5b
    v3 = phos_rate * stat5b.square()
    v4 = cfg.k_imp_homo * p_ap_a
    v5 = cfg.k_imp_hetero * p_ap_b
    v6 = cfg.k_imp_homo * p_bp_b
    v7 = cfg.k_exp_homo * nucp_ap_a
    v8 = cfg.k_exp_hetero * nucp_ap_b
    v9 = cfg.k_exp_homo * nucp_bp_b

    return torch.stack(
        [
            v4 - v7,
            v1 - v4,
            -2.0 * v1 - v2 + 2.0 * v7 + v8,
            v2 - v5,
            v5 - v8,
            -v2 - 2.0 * v3 + v8 + 2.0 * v9,
            v6 - v9,
            v3 - v6,
        ]
    )


def rk4_integrate(cfg: Config, initial_state: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    state = initial_state.to(dtype=torch.float64, device=cfg.device)
    traj = []
    current_t = 0.0

    for target_t in times.tolist():
        while current_t + 1e-12 < target_t:
            rhs_now = boehm2014_rhs(cfg, state, current_t)
            state_scale = torch.max(state.abs(), torch.full_like(state, 1e-8))
            rel_rate = torch.max((rhs_now.abs() / state_scale)).item()
            if rel_rate > 0.0:
                adaptive_dt = min(cfg.max_adaptive_dt, cfg.max_relative_step / rel_rate)
            else:
                adaptive_dt = cfg.max_adaptive_dt

            dt = min(cfg.ode_dt, adaptive_dt, target_t - current_t)
            k1 = boehm2014_rhs(cfg, state, current_t)
            k2 = boehm2014_rhs(cfg, state + 0.5 * dt * k1, current_t + 0.5 * dt)
            k3 = boehm2014_rhs(cfg, state + 0.5 * dt * k2, current_t + 0.5 * dt)
            k4 = boehm2014_rhs(cfg, state + dt * k3, current_t + dt)
            state = state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            state = state.clamp_min(0.0)
            if not torch.isfinite(state).all():
                raise RuntimeError(f"Non-finite ODE state encountered near t={current_t:.6f}")
            current_t += dt
        traj.append(state.detach().cpu().unsqueeze(0))

    return torch.cat(traj, dim=0).to(dtype=torch.float32)


def read_pinn_csv(csv_path: Path):
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))

    times = torch.tensor([float(row["t"]) for row in rows], dtype=torch.float32)
    pinn = torch.tensor(
        [[float(row[f"{name}_pinn_mean"]) for name in SPECIES] for row in rows],
        dtype=torch.float32,
    )
    return times, pinn


def spatial_volume(cfg: Config) -> float:
    return (cfg.x_max - cfg.x_min) * (cfg.y_max - cfg.y_min) * (cfg.z_max - cfg.z_min)


def spatial_integrate_pinn(cfg: Config, pinn_mean: torch.Tensor) -> torch.Tensor:
    return pinn_mean * spatial_volume(cfg)


def rmse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((a - b) ** 2, dim=0))


def save_outputs(
    cfg: Config,
    times: torch.Tensor,
    pinn_spatial_integral: torch.Tensor,
    boehm_default: torch.Tensor,
    boehm_matched: torch.Tensor,
    source_csv: Path,
):
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_{cfg.output_tag}" if cfg.output_tag else ""
    csv_path = out_dir / f"stat5_boehm2014_ode_vs_3d_pinn{suffix}.csv"
    fig_path = out_dir / f"stat5_boehm2014_ode_vs_3d_pinn{suffix}.png"
    report_path = out_dir / f"stat5_boehm2014_ode_vs_3d_pinn{suffix}.md"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        header = ["t"]
        for name in SPECIES:
            header.extend(
                [
                    f"{name}_pinn_spatial_integral",
                    f"{name}_boehm_default_ic",
                    f"{name}_boehm_matched_ic",
                    f"{name}_diff_default",
                    f"{name}_diff_matched",
                ]
            )
        writer.writerow(header)
        for idx, t_val in enumerate(times.tolist()):
            row = [f"{t_val:.6f}"]
            for sp_idx in range(len(SPECIES)):
                pinn_val = pinn_spatial_integral[idx, sp_idx].item()
                default_val = boehm_default[idx, sp_idx].item()
                matched_val = boehm_matched[idx, sp_idx].item()
                row.extend(
                    [
                        f"{pinn_val:.10f}",
                        f"{default_val:.10f}",
                        f"{matched_val:.10f}",
                        f"{(pinn_val - default_val):.10f}",
                        f"{(pinn_val - matched_val):.10f}",
                    ]
                )
            writer.writerow(row)

    fig, axes = plt.subplots(4, 2, figsize=(12, 14), sharex=True)
    axes = axes.ravel()
    time_axis = times.numpy()
    for idx, name in enumerate(SPECIES):
        axes[idx].plot(time_axis, pinn_spatial_integral[:, idx].numpy(), linewidth=2.2, label="3D PINN spatial integral")
        axes[idx].plot(time_axis, boehm_default[:, idx].numpy(), "--", linewidth=1.8, label="Boehm ODE default IC")
        axes[idx].plot(time_axis, boehm_matched[:, idx].numpy(), ":", linewidth=2.0, label="Boehm ODE matched IC")
        axes[idx].set_title(name)
        axes[idx].grid(True, alpha=0.3)
        if idx >= 6:
            axes[idx].set_xlabel("t")
    axes[0].legend()
    fig.suptitle("Boehm 2014 ODE vs current 3D PINN mean trajectories")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    rmse_default = rmse(pinn_spatial_integral, boehm_default)
    rmse_matched = rmse(pinn_spatial_integral, boehm_matched)
    global_default = torch.sqrt(torch.mean((pinn_spatial_integral - boehm_default) ** 2)).item()
    global_matched = torch.sqrt(torch.mean((pinn_spatial_integral - boehm_matched) ** 2)).item()

    with report_path.open("w") as f:
        f.write("# Boehm 2014 ODE vs Current 3D PINN\n\n")
        f.write(f"Source 3D PINN CSV: {source_csv}\n\n")
        f.write("## Spatial Integration of the 3D PINN\n\n")
        f.write(f"The 3D PINN field is integrated over the spatial domain [x_min, x_max] x [y_min, y_max] x [z_min, z_max] = [{cfg.x_min}, {cfg.x_max}] x [{cfg.y_min}, {cfg.y_max}] x [{cfg.z_min}, {cfg.z_max}].\n\n")
        f.write(f"The domain volume is {spatial_volume(cfg):.6f}. Because the current domain is the unit cube, the spatial integral is numerically identical to the spatial mean stored in the 3D PINN CSV.\n\n")
        f.write("## Boehm 2014 ODE\n\n")
        f.write("The ODE right-hand side is taken from BIOMD0000000591 and includes an exponentially decaying Epo-driven phosphorylation term and distinct homo/hetero nuclear import/export rates.\n\n")
        f.write("## Initial Conditions\n\n")
        f.write("- Default IC: Boehm SBML initial concentrations [0, 0, 1, 0, 0, 1, 0, 0] in the repository species order [nucpApA, pApA, STAT5A, pApB, nucpApB, STAT5B, nucpBpB, pBpB].\n")
        f.write("- Matched IC: the t=0 mean values read from the current 3D PINN CSV.\n\n")
        f.write("## Global RMSE\n\n")
        f.write(f"- Spatial-integrated 3D PINN vs Boehm ODE default IC: {global_default:.8f}\n")
        f.write(f"- Spatial-integrated 3D PINN vs Boehm ODE matched IC: {global_matched:.8f}\n\n")
        f.write("## Per-species RMSE\n\n")
        for idx, name in enumerate(SPECIES):
            f.write(f"- {name}: default={rmse_default[idx].item():.8f}, matched={rmse_matched[idx].item():.8f}\n")
        f.write("\n## Interpretation\n\n")
        f.write("Because the current 3D PINN script still uses a simplified surrogate reaction network, this comparison isolates the gap between the literature-faithful Boehm ODE dynamics and the repository's current 3D reaction-diffusion PINN dynamics after spatial integration.\n")

    return csv_path, fig_path, report_path, global_default, global_matched, rmse_default, rmse_matched


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare the exact Boehm 2014 ODE model against a current 3D PINN output CSV.")
    parser.add_argument(
        "--pinn-csv",
        type=str,
        default="outputs/stat5_rd_3d_pinn_vs_ode_tuned_global_best.csv",
        help="Path to the 3D PINN comparison CSV containing *_pinn_mean columns.",
    )
    parser.add_argument("--ode-dt", type=float, default=1e-3)
    parser.add_argument("--max-adaptive-dt", type=float, default=1e-2)
    parser.add_argument("--max-relative-step", type=float, default=0.02)
    parser.add_argument("--output-tag", type=str, default="")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config(
        ode_dt=args.ode_dt,
        max_adaptive_dt=args.max_adaptive_dt,
        max_relative_step=args.max_relative_step,
        output_tag=args.output_tag,
    )

    source_csv = Path(args.pinn_csv)
    if not source_csv.is_absolute():
        source_csv = (Path(__file__).resolve().parent / source_csv).resolve()

    times, pinn_mean = read_pinn_csv(source_csv)
    pinn_spatial_integral = spatial_integrate_pinn(cfg, pinn_mean)

    default_initial = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    matched_initial = pinn_spatial_integral[0].clone()

    boehm_default = rk4_integrate(cfg, default_initial, times)
    boehm_matched = rk4_integrate(cfg, matched_initial, times)

    csv_path, fig_path, report_path, global_default, global_matched, rmse_default, rmse_matched = save_outputs(
        cfg=cfg,
        times=times,
        pinn_spatial_integral=pinn_spatial_integral,
        boehm_default=boehm_default,
        boehm_matched=boehm_matched,
        source_csv=source_csv,
    )

    print("=== Boehm 2014 ODE vs spatial-integrated current 3D PINN ===")
    print(f"Source PINN CSV: {source_csv}")
    print(f"Global RMSE (default IC) = {global_default:.8f}")
    print(f"Global RMSE (matched IC) = {global_matched:.8f}")
    for idx, name in enumerate(SPECIES):
        print(
            f"RMSE({name}) default={rmse_default[idx].item():.8f} "
            f"matched={rmse_matched[idx].item():.8f}"
        )
    print(f"CSV saved to: {csv_path}")
    print(f"Plot saved to: {fig_path}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
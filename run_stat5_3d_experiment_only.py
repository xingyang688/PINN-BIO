import argparse
from pathlib import Path

import torch

import stat5_rd_3d_8species_pinn_vs_ode as m


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run strict 8-species 3D STAT5 experiment-only fitting without ODE alignment.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-tag", type=str, default="stat5_3d_experiment_only")
    parser.add_argument("--pinn-backbone", type=str, choices=["mlp", "lfno"], default="mlp")
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--ny", type=int, default=16)
    parser.add_argument("--nz", type=int, default=16)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--modes-x", type=int, default=8)
    parser.add_argument("--modes-y", type=int, default=8)
    parser.add_argument("--modes-z", type=int, default=8)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--time-batch", type=int, default=4)
    parser.add_argument("--time-batch-strategy", type=str, choices=["random", "sequential"], default="sequential")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--pde-weight", type=float, default=0.15)
    parser.add_argument("--ic-weight", type=float, default=1.0)
    parser.add_argument("--experiment-weight", type=float, default=3.0)
    parser.add_argument("--experiment-absolute-multiplier", type=float, default=1.0)
    parser.add_argument("--experiment-data-csv", type=str, default="")
    parser.add_argument("--experiment-observable-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-data-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-observable-csv", type=str, default="")
    parser.add_argument("--absolute-preset", type=str, choices=["none", "pxd004539", "pxd035181"], default="none")
    return parser.parse_args()


def resolve_experiment_paths(args: argparse.Namespace) -> tuple[str, str, str, str]:
    default_dir = Path(__file__).resolve().parent / "external_data" / "petab_boehm2014"
    relative_data = args.experiment_data_csv or str(default_dir / "boehm2014_experiment_observations.csv")
    relative_observable = args.experiment_observable_csv or str(default_dir / "boehm2014_observable_definitions.csv")

    absolute_data = args.experiment_absolute_data_csv
    absolute_observable = args.experiment_absolute_observable_csv
    if args.absolute_preset == "pxd004539":
        absolute_data = absolute_data or str(default_dir / "pxd004539_timecourse_absolute_observations.csv")
        absolute_observable = absolute_observable or str(default_dir / "pride_stat5_absolute_observable_definitions.csv")
    elif args.absolute_preset == "pxd035181":
        absolute_data = absolute_data or str(default_dir / "pxd035181_epo5h_absolute_observations.csv")
        absolute_observable = absolute_observable or str(default_dir / "pride_stat5_absolute_observable_definitions.csv")

    return relative_data, relative_observable, absolute_data, absolute_observable


def build_config(args: argparse.Namespace) -> m.Config:
    relative_data, relative_observable, absolute_data, absolute_observable = resolve_experiment_paths(args)
    return m.Config(
        pinn_backbone=args.pinn_backbone,
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        width=args.width,
        depth=args.depth,
        modes_x=args.modes_x,
        modes_y=args.modes_y,
        modes_z=args.modes_z,
        steps=args.steps,
        time_batch=args.time_batch,
        time_batch_strategy=args.time_batch_strategy,
        lr=args.lr,
        pde_weight=args.pde_weight,
        ic_weight=args.ic_weight,
        boehm_weight=0.0,
        experiment_weight=args.experiment_weight,
        experiment_absolute_multiplier=args.experiment_absolute_multiplier,
        experiment_focus_multiplier=6.0,
        experiment_peak_weight=4.0,
        experiment_peak_window_weight=1.5,
        experiment_trend_weight=2.0,
        experiment_early_time_end=20.0,
        experiment_early_time_multiplier=4.0,
        learn_initial_state=True,
        initial_state_max_log_offset=14.0,
        initial_state_reg_weight=1e-5,
        learn_pde_coefficients=True,
        pde_coefficient_reg_weight=1e-5,
        diffusion_max_log_offset=2.0,
        reaction_rate_max_log_offset=2.0,
        time_sampling_strategy="hybrid",
        observation_time_fraction=0.9,
        early_observation_fraction=0.75,
        observation_time_jitter=0.01,
        early_time_fraction=0.5,
        early_time_horizon_fraction=0.0833333333,
        reaction_reg_weight=1e-6,
        pde_warmup_steps=max(args.steps // 2, 1),
        grad_clip=0.5,
        max_log_deviation=4.0,
        skip_ode_eval=True,
        output_tag=args.output_tag,
        experiment_data_csv=relative_data,
        experiment_observable_csv=relative_observable,
        experiment_absolute_data_csv=absolute_data,
        experiment_absolute_observable_csv=absolute_observable,
        device=args.device,
    )


def main() -> None:
    torch.manual_seed(42)
    args = parse_args()
    cfg = build_config(args)

    experiment = m.load_experiment_dataset(cfg)
    m.finalize_time_configuration(cfg, experiment)

    print("Running strict 8-species 3D STAT5 experiment-only fit.")
    print(f"Using device: {cfg.device}")
    print(f"Relative experiment CSV: {cfg.experiment_data_csv}")
    print(f"Relative observable CSV: {cfg.experiment_observable_csv}")
    if cfg.experiment_absolute_data_csv:
        print(f"Absolute experiment CSV: {cfg.experiment_absolute_data_csv}")
        print(f"Absolute observable CSV: {cfg.experiment_absolute_observable_csv}")
    else:
        print("Absolute abundance experiment: disabled")

    model, physical_parameter_model, history, coords, initial_state, _ = m.train_pinn(cfg, experiment)
    field, mean_traj = m.evaluate_pinn(cfg, model, *coords, initial_state)
    results = m.save_outputs(
        cfg,
        physical_parameter_model,
        history,
        field,
        mean_traj,
        None,
        experiment,
    )

    report_path = results[3]
    experiment_csv_path = results[5]
    experiment_fig_path = results[6]
    print(f"Report saved to: {report_path}")
    print(f"Experiment fit CSV saved to: {experiment_csv_path}")
    print(f"Experiment fit plot saved to: {experiment_fig_path}")


if __name__ == "__main__":
    main()
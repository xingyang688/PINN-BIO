import argparse
from pathlib import Path

import torch

import stat5_rd_3d_pinn_vs_ode as m


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 10-species hidden-state STAT5 model against ODE and relative experimental observables.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-tag", type=str, default="hidden10_3d_ode_rel_v1")
    parser.add_argument("--pinn-backbone", type=str, choices=["mlp", "lfno"], default="mlp")
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--ny", type=int, default=16)
    parser.add_argument("--nz", type=int, default=16)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--modes-x", type=int, default=8)
    parser.add_argument("--modes-y", type=int, default=8)
    parser.add_argument("--modes-z", type=int, default=8)
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--time-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--pde-weight", type=float, default=0.25)
    parser.add_argument("--ic-weight", type=float, default=1.0)
    parser.add_argument("--boehm-weight", type=float, default=0.2)
    parser.add_argument("--experiment-weight", type=float, default=3.0)
    parser.add_argument("--experiment-data-csv", type=str, default="")
    parser.add_argument("--experiment-observable-csv", type=str, default="")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> m.Config:
    default_experiment_dir = Path(__file__).resolve().parent / "external_data" / "petab_boehm2014"
    experiment_data_csv = args.experiment_data_csv or str(default_experiment_dir / "boehm2014_experiment_observations.csv")
    experiment_observable_csv = args.experiment_observable_csv or str(default_experiment_dir / "boehm2014_observable_definitions.csv")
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
        time_batch_strategy="sequential",
        lr=args.lr,
        pde_weight=args.pde_weight,
        ic_weight=args.ic_weight,
        boehm_weight=args.boehm_weight,
        experiment_weight=args.experiment_weight,
        experiment_focus_multiplier=6.0,
        experiment_peak_weight=4.0,
        experiment_peak_window_weight=1.5,
        experiment_trend_weight=2.0,
        experiment_early_time_end=20.0,
        experiment_early_time_multiplier=4.0,
        experiment_late_time_start=30.0,
        experiment_late_time_multiplier=1.5,
        experiment_decay_weight=0.5,
        reaction_reg_weight=1e-6,
        reaction_residual_scale=0.05,
        reaction_import_residual_scale=0.03,
        reaction_export_residual_scale=0.08,
        reaction_homodimer_residual_scale=0.06,
        reaction_heterodimer_residual_scale=0.20,
        reaction_zero_residual_scale=0.05,
        reaction_ab_branch_multiplier=1.5,
        reaction_b_branch_multiplier=4.0,
        reaction_init_phos_aa_scale=0.801100,
        reaction_init_phos_ab_scale=0.905050,
        reaction_init_phos_bb_scale=1.773314,
        reaction_init_imp_aa_scale=1.001534,
        reaction_init_imp_ab_scale=1.301213,
        reaction_init_imp_bb_scale=1.022384,
        reaction_init_exp_aa_scale=0.155411,
        reaction_init_exp_ab_scale=0.808611,
        reaction_init_exp_bb_scale=0.155335,
        reaction_init_epo_decay_scale=0.798869,
        reaction_init_dephos_aa_scale=1.4,
        reaction_init_dephos_ab_scale=1.1,
        reaction_init_dephos_bb_scale=1.2,
        reaction_init_nuc_dephos_aa_scale=1.2,
        reaction_init_nuc_dephos_ab_scale=1.0,
        reaction_init_nuc_dephos_bb_scale=1.1,
        reaction_init_jak_activation_scale=1.0,
        reaction_init_jak_deactivation_scale=1.0,
        reaction_init_socs_induction_scale=1.0,
        reaction_init_socs_decay_scale=1.0,
        reaction_init_socs_inhibition_scale=1.0,
        residual_w_STAT5B=2.5,
        residual_w_nucpBpB=2.0,
        residual_w_pBpB=2.0,
        residual_w_RJ_active=0.5,
        residual_w_SOCS=0.5,
        learn_pde_coefficients=True,
        pde_coefficient_reg_weight=1e-5,
        diffusion_max_log_offset=2.0,
        reaction_rate_max_log_offset=2.4,
        pde_warmup_steps=max(args.steps // 2, 1),
        grad_clip=0.5,
        max_log_deviation=4.0,
        state_density_parameterization="absolute_softplus",
        state_time_gate="exp",
        state_time_gate_beta=6.0,
        time_sampling_strategy="hybrid",
        observation_time_fraction=0.9,
        early_observation_fraction=0.75,
        observation_time_jitter=0.01,
        early_time_fraction=0.5,
        early_time_horizon_fraction=0.0833333333,
        skip_ode_eval=False,
        output_tag=args.output_tag,
        experiment_data_csv=experiment_data_csv,
        experiment_observable_csv=experiment_observable_csv,
        device=args.device,
    )


def main() -> None:
    torch.manual_seed(42)
    args = parse_args()
    cfg = build_config(args)

    experiment = m.load_experiment_dataset(cfg)
    m.finalize_time_configuration(cfg, experiment)

    print("Running 10-species hidden-state 3D STAT5 fit against ODE and relative experiments.")
    print("Hidden species: RJ_active, SOCS")
    print(f"Using device: {cfg.device}")
    print(f"Relative experiment CSV: {cfg.experiment_data_csv}")
    print(f"Relative observable CSV: {cfg.experiment_observable_csv}")

    model, reaction_model, physical_parameter_model, history, coords, initial_state, ode_traj = m.train_pinn(cfg, experiment)
    field, mean_traj = m.evaluate_pinn(cfg, model, *coords, initial_state)
    results = m.save_outputs(
        cfg,
        reaction_model,
        physical_parameter_model,
        history,
        field,
        mean_traj,
        ode_traj,
        experiment,
    )

    print(f"Report saved to: {results[3]}")
    print(f"ODE comparison CSV saved to: {results[0]}")
    print(f"Experiment fit CSV saved to: {results[5]}")
    print(f"Experiment fit plot saved to: {results[6]}")


if __name__ == "__main__":
    main()
import argparse
from pathlib import Path

import torch

import stat5_rd_3d_pinn_vs_ode as m


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 30x30x30 STAT5 experiment-aligned training configuration.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-tag", type=str, default="mechanistic_gpu_30grid_experiment_aligned_trajanchor_mlp_w128_d32_feedback_v1")
    parser.add_argument("--experiment-data-csv", type=str, default="")
    parser.add_argument("--experiment-observable-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-data-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-observable-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-observable-cap", type=float, default=1e6)
    parser.add_argument("--experiment-absolute-multiplier", type=float, default=1.0)
    parser.add_argument("--experiment-weight", type=float, default=4.0)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> m.Config:
    default_experiment_dir = Path(__file__).resolve().parent / "external_data" / "petab_boehm2014"
    experiment_data_csv = args.experiment_data_csv or str(default_experiment_dir / "boehm2014_experiment_observations.csv")
    experiment_observable_csv = args.experiment_observable_csv or str(default_experiment_dir / "boehm2014_observable_definitions.csv")
    return m.Config(
        pinn_backbone="mlp",
        nx=30,
        ny=30,
        nz=30,
        modes_x=10,
        modes_y=10,
        modes_z=10,
        width=128,
        depth=32,
        steps=180,
        time_batch=4,
        time_batch_strategy="sequential",
        lr=2e-4,
        pde_weight=0.15,
        ic_weight=1.0,
        boehm_weight=0.0,
        experiment_weight=args.experiment_weight,
        experiment_absolute_multiplier=args.experiment_absolute_multiplier,
        experiment_focus_multiplier=6.0,
        experiment_peak_weight=8.0,
        experiment_peak_window_weight=3.0,
        experiment_trend_weight=4.0,
        experiment_early_time_end=20.0,
        experiment_early_time_multiplier=10.0,
        learn_initial_state=True,
        initial_state_max_log_offset=14.0,
        initial_state_reg_weight=1e-5,
        time_sampling_strategy="hybrid",
        observation_time_fraction=1.0,
        early_observation_fraction=1.0,
        observation_time_jitter=0.01,
        early_time_fraction=0.75,
        early_time_horizon_fraction=0.0833333333,
        reaction_reg_weight=1e-6,
        reaction_residual_scale=0.05,
        reaction_import_residual_scale=0.03,
        reaction_export_residual_scale=0.10,
        reaction_homodimer_residual_scale=0.06,
        reaction_heterodimer_residual_scale=0.28,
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
        reaction_init_dephos_aa_scale=1.0,
        reaction_init_dephos_ab_scale=1.0,
        reaction_init_dephos_bb_scale=1.0,
        reaction_init_nuc_dephos_aa_scale=1.0,
        reaction_init_nuc_dephos_ab_scale=1.0,
        reaction_init_nuc_dephos_bb_scale=1.0,
        reaction_init_jak_activation_scale=1.0,
        reaction_init_jak_deactivation_scale=1.0,
        reaction_init_socs_induction_scale=1.0,
        reaction_init_socs_decay_scale=1.0,
        reaction_init_socs_inhibition_scale=1.0,
        reaction_anchor_weight=0.0,
        initial_state_anchor_weight=0.0,
        trajectory_anchor_weight=0.5,
        trajectory_anchor_csv=str(Path(__file__).resolve().parent / "outputs" / "stat5_reaction_channel_fit_reaction_channel_fit_v1.csv"),
        trajectory_anchor_nucpApA_init=49.085014,
        trajectory_anchor_pApA_init=5.594528,
        trajectory_anchor_STAT5A_init=107.883726,
        trajectory_anchor_pApB_init=0.013256,
        trajectory_anchor_nucpApB_init=0.007636,
        trajectory_anchor_STAT5B_init=68.285517,
        trajectory_anchor_nucpBpB_init=0.219644,
        trajectory_anchor_pBpB_init=2.892867,
        residual_w_STAT5B=2.5,
        residual_w_nucpBpB=2.0,
        residual_w_pBpB=2.0,
        residual_w_RJ_active=0.5,
        residual_w_SOCS=0.5,
        phospho_papa_init_boost=1.0,
        phospho_papb_init_boost=1.0,
        phospho_pbpb_init_boost=1.0,
        phospho_bias_decay=12.0,
        phospho_bias_papa=0.5,
        phospho_bias_papb=0.8,
        phospho_bias_pbpb=1.0,
        learn_pde_coefficients=True,
        pde_coefficient_reg_weight=1e-5,
        diffusion_max_log_offset=2.0,
        reaction_rate_max_log_offset=2.4,
        pde_warmup_steps=240,
        grad_clip=0.5,
        max_log_deviation=4.0,
        state_density_parameterization="absolute_softplus",
        state_time_gate="exp",
        state_time_gate_beta=6.0,
        skip_ode_eval=True,
        output_tag=args.output_tag,
        experiment_data_csv=experiment_data_csv,
        experiment_observable_csv=experiment_observable_csv,
        experiment_absolute_data_csv=args.experiment_absolute_data_csv,
        experiment_absolute_observable_csv=args.experiment_absolute_observable_csv,
        experiment_absolute_observable_cap=args.experiment_absolute_observable_cap,
        device=args.device,
    )


def main() -> None:
    torch.manual_seed(42)
    args = parse_args()
    cfg = build_config(args)

    experiment = m.load_experiment_dataset(cfg)
    m.finalize_time_configuration(cfg, experiment)

    print("Running 30x30x30 GPU experiment-aligned fit with observation-time sampling and slope loss.")
    print(f"Using device: {cfg.device}")
    if cfg.experiment_absolute_data_csv:
        print(f"Using absolute abundance observations: {cfg.experiment_absolute_data_csv}")
        print(f"Using absolute abundance formulas: {cfg.experiment_absolute_observable_csv}")

    model, reaction_model, physical_parameter_model, history, coords, initial_state, ode_traj = m.train_pinn(cfg, experiment)
    if cfg.skip_ode_eval:
        ode_traj = None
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

    report_path = results[3]
    experiment_csv_path = results[5]
    print(f"Report saved to: {report_path}")
    print(f"Experiment fit CSV saved to: {experiment_csv_path}")


if __name__ == "__main__":
    main()
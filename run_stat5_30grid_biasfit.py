import torch
from pathlib import Path

import stat5_rd_3d_pinn_vs_ode as m


def main() -> None:
    torch.manual_seed(42)
    default_experiment_dir = Path(__file__).resolve().parent / "external_data" / "petab_boehm2014"
    cfg = m.Config(
        nx=30,
        ny=30,
        nz=30,
        modes_x=10,
        modes_y=10,
        modes_z=10,
        width=64,
        depth=4,
        steps=60,
        time_batch=4,
        time_batch_strategy="sequential",
        lr=2e-4,
        pde_weight=0.35,
        ic_weight=1.0,
        boehm_weight=0.0,
        experiment_weight=2.5,
        experiment_focus_multiplier=8.0,
        experiment_peak_weight=6.0,
        experiment_peak_window_weight=2.5,
        reaction_reg_weight=1e-6,
        reaction_residual_scale=0.05,
        reaction_import_residual_scale=0.03,
        reaction_export_residual_scale=0.06,
        reaction_homodimer_residual_scale=0.04,
        reaction_heterodimer_residual_scale=0.20,
        reaction_zero_residual_scale=0.05,
        reaction_ab_branch_multiplier=1.5,
        reaction_b_branch_multiplier=4.0,
        residual_w_STAT5B=2.5,
        residual_w_nucpBpB=2.0,
        residual_w_pBpB=2.0,
        phospho_papa_init_boost=1.5,
        phospho_papb_init_boost=2.0,
        phospho_pbpb_init_boost=1.5,
        phospho_bias_decay=12.0,
        phospho_bias_papa=0.6,
        phospho_bias_papb=0.9,
        phospho_bias_pbpb=0.6,
        pde_warmup_steps=200,
        grad_clip=0.5,
        max_log_deviation=1.10,
        skip_ode_eval=True,
        output_tag="mechanistic_gpu_30grid_biasfit",
        experiment_data_csv=str(default_experiment_dir / "boehm2014_experiment_observations.csv"),
        experiment_observable_csv=str(default_experiment_dir / "boehm2014_observable_definitions.csv"),
        device="cuda",
    )

    experiment = m.load_experiment_dataset(cfg)
    m.finalize_time_configuration(cfg, experiment)

    print("Running 30x30x30 GPU experiment fit with early phosphorylated-branch activation biases.")
    print(f"Using device: {cfg.device}")

    model, reaction_model, history, coords, initial_state, ode_traj = m.train_pinn(cfg, experiment)
    if cfg.skip_ode_eval:
        ode_traj = None
    field, mean_traj = m.evaluate_pinn(cfg, model, *coords)
    results = m.save_outputs(
        cfg,
        reaction_model,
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
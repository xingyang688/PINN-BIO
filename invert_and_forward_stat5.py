import argparse
import csv
import json
from pathlib import Path

import torch

import stat5_rd_3d_pinn_vs_ode as m


def build_config(args: argparse.Namespace) -> m.Config:
    default_experiment_dir = Path(__file__).resolve().parent / "external_data" / "petab_boehm2014"
    return m.Config(
        pinn_backbone="mlp",
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        modes_x=args.modes_x,
        modes_y=args.modes_y,
        modes_z=args.modes_z,
        width=args.width,
        depth=args.depth,
        steps=args.steps,
        time_batch=args.time_batch,
        time_batch_strategy="sequential",
        lr=args.lr,
        pde_weight=args.pde_weight,
        ic_weight=1.0,
        boehm_weight=0.0,
        experiment_weight=args.experiment_weight,
        experiment_focus_multiplier=6.0,
        experiment_peak_weight=4.0,
        experiment_peak_window_weight=1.5,
        experiment_trend_weight=6.0,
        experiment_early_time_end=20.0,
        experiment_early_time_multiplier=3.0,
        experiment_late_time_start=32.0,
        experiment_late_time_multiplier=6.0,
        experiment_decay_weight=8.0,
        learn_initial_state=True,
        initial_state_max_log_offset=14.0,
        initial_state_reg_weight=1e-5,
        time_sampling_strategy="hybrid",
        observation_time_fraction=1.0,
        early_observation_fraction=0.35,
        observation_time_jitter=0.01,
        early_time_fraction=0.35,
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
        reaction_init_dephos_aa_scale=2.1513669158913062,
        reaction_init_dephos_ab_scale=0.43006244139090594,
        reaction_init_dephos_bb_scale=0.7044191442769628,
        reaction_init_nuc_dephos_aa_scale=1.300872570230726,
        reaction_init_nuc_dephos_ab_scale=0.4296794282589271,
        reaction_init_nuc_dephos_bb_scale=0.5663564628270705,
        reaction_init_jak_activation_scale=0.505923890105362,
        reaction_init_jak_deactivation_scale=0.5905087048984721,
        reaction_init_socs_induction_scale=3.3469504765298477,
        reaction_init_socs_decay_scale=1.517002349944562,
        reaction_init_socs_inhibition_scale=0.2910984666620524,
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
        forward_min_substeps=96,
        forward_weak_state_projection_strength=args.forward_weak_state_projection_strength,
        forward_weak_state_projection_buffer=args.forward_weak_state_projection_buffer,
        enforce_observable_total_source_terms_only=True,
        skip_ode_eval=True,
        output_tag=args.output_tag,
        experiment_data_csv=args.experiment_data_csv or str(default_experiment_dir / "boehm2014_experiment_observations.csv"),
        experiment_observable_csv=args.experiment_observable_csv or str(default_experiment_dir / "boehm2014_observable_definitions.csv"),
        experiment_absolute_data_csv=args.experiment_absolute_data_csv,
        experiment_absolute_observable_csv=args.experiment_absolute_observable_csv,
        experiment_absolute_observable_cap=args.experiment_absolute_observable_cap,
        experiment_absolute_multiplier=args.experiment_absolute_multiplier,
        device=args.device,
    )


def save_forward_outputs(
    cfg: m.Config,
    experiment: m.ExperimentalDataset,
    forward_mean_traj: torch.Tensor,
    forward_observables: torch.Tensor,
    inverse_mean_traj: torch.Tensor,
    inverse_observables: torch.Tensor,
) -> tuple[Path, Path, Path, Path, Path]:
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{cfg.output_tag}" if cfg.output_tag else ""
    csv_path = out_dir / f"stat5_inverse_then_forward_observables{suffix}.csv"
    report_path = out_dir / f"stat5_inverse_then_forward_report{suffix}.txt"
    diagnostic_path = out_dir / f"stat5_inverse_then_forward_diagnostics{suffix}.csv"
    state_diagnostic_path = out_dir / f"stat5_inverse_then_forward_state_diagnostics{suffix}.csv"
    state_trajectory_path = out_dir / f"stat5_inverse_then_forward_state_trajectories{suffix}.csv"

    measurements = experiment.measurements.detach().cpu()
    measurement_mask = experiment.observed_mask.detach().cpu()
    times = experiment.times.detach().cpu()
    forward_observables = forward_observables.detach().cpu()
    inverse_observables = inverse_observables.detach().cpu()
    forward_mean_traj = forward_mean_traj.detach().cpu()
    inverse_mean_traj = inverse_mean_traj.detach().cpu()

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        header = ["t"]
        for observable_id in experiment.observable_ids:
            header.extend([
                f"{observable_id}_measurement",
                f"{observable_id}_inverse_fit",
                f"{observable_id}_forward_from_inferred",
            ])
        writer.writerow(header)
        for idx, t_val in enumerate(times.tolist()):
            row = [f"{t_val:.6f}"]
            for obs_idx in range(len(experiment.observable_ids)):
                if bool(measurement_mask[idx, obs_idx].item()):
                    row.extend(
                        [
                            f"{measurements[idx, obs_idx].item():.10f}",
                            f"{inverse_observables[idx, obs_idx].item():.10f}",
                            f"{forward_observables[idx, obs_idx].item():.10f}",
                        ]
                    )
                else:
                    row.extend(["", f"{inverse_observables[idx, obs_idx].item():.10f}", f"{forward_observables[idx, obs_idx].item():.10f}"])
            writer.writerow(row)

    mask_float = measurement_mask.to(dtype=measurements.dtype)
    inverse_rmse = torch.sqrt((((inverse_observables - measurements).square()) * mask_float).sum(dim=0) / mask_float.sum(dim=0).clamp_min(1.0))
    forward_rmse = torch.sqrt((((forward_observables - measurements).square()) * mask_float).sum(dim=0) / mask_float.sum(dim=0).clamp_min(1.0))
    state_forward_rmse = torch.sqrt(torch.mean((forward_mean_traj - inverse_mean_traj) ** 2, dim=0))
    inverse_abs_error = torch.where(measurement_mask, torch.abs(inverse_observables - measurements), torch.zeros_like(measurements))
    forward_abs_error = torch.where(measurement_mask, torch.abs(forward_observables - measurements), torch.zeros_like(measurements))
    forward_minus_inverse_abs = torch.abs(forward_observables - inverse_observables)
    state_abs_error = torch.abs(forward_mean_traj - inverse_mean_traj)
    inverse_total_observable_mass = inverse_mean_traj[:, : len(m.OBSERVABLE_SPECIES)].sum(dim=1)
    forward_total_observable_mass = forward_mean_traj[:, : len(m.OBSERVABLE_SPECIES)].sum(dim=1)

    with diagnostic_path.open("w", newline="") as f:
        writer = csv.writer(f)
        header = ["t"]
        for observable_id in experiment.observable_ids:
            header.extend(
                [
                    f"{observable_id}_inverse_abs_error",
                    f"{observable_id}_forward_abs_error",
                    f"{observable_id}_forward_minus_inverse_abs",
                ]
            )
        header.extend(
            [
                "inverse_total_observable_mass",
                "forward_total_observable_mass",
                "forward_minus_inverse_total_observable_mass",
            ]
        )
        writer.writerow(header)
        for idx, t_val in enumerate(times.tolist()):
            row = [f"{t_val:.6f}"]
            for obs_idx in range(len(experiment.observable_ids)):
                if bool(measurement_mask[idx, obs_idx].item()):
                    row.extend(
                        [
                            f"{inverse_abs_error[idx, obs_idx].item():.10f}",
                            f"{forward_abs_error[idx, obs_idx].item():.10f}",
                            f"{forward_minus_inverse_abs[idx, obs_idx].item():.10f}",
                        ]
                    )
                else:
                    row.extend(["", "", f"{forward_minus_inverse_abs[idx, obs_idx].item():.10f}"])
            row.extend(
                [
                    f"{inverse_total_observable_mass[idx].item():.10f}",
                    f"{forward_total_observable_mass[idx].item():.10f}",
                    f"{(forward_total_observable_mass[idx] - inverse_total_observable_mass[idx]).item():.10f}",
                ]
            )
            writer.writerow(row)

    with state_diagnostic_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", *[f"{species_name}_forward_minus_inverse_abs" for species_name in m.SPECIES]])
        for idx, t_val in enumerate(times.tolist()):
            row = [f"{t_val:.6f}"]
            row.extend(f"{state_abs_error[idx, species_idx].item():.10f}" for species_idx in range(len(m.SPECIES)))
            writer.writerow(row)

    with state_trajectory_path.open("w", newline="") as f:
        writer = csv.writer(f)
        header = ["t"]
        for species_name in m.SPECIES:
            header.extend(
                [
                    f"{species_name}_inverse_fit",
                    f"{species_name}_forward_from_inferred",
                    f"{species_name}_forward_minus_inverse_abs",
                ]
            )
        writer.writerow(header)
        for idx, t_val in enumerate(times.tolist()):
            row = [f"{t_val:.6f}"]
            for species_idx in range(len(m.SPECIES)):
                row.extend(
                    [
                        f"{inverse_mean_traj[idx, species_idx].item():.10f}",
                        f"{forward_mean_traj[idx, species_idx].item():.10f}",
                        f"{state_abs_error[idx, species_idx].item():.10f}",
                    ]
                )
            writer.writerow(row)

    with report_path.open("w") as f:
        f.write("STAT5 inverse-then-forward report\n\n")
        f.write("This report first fits parameters against experiment, then forward integrates the inferred learned-reaction ODE without using the trained PINN field as the trajectory predictor.\n\n")
        for idx, observable_id in enumerate(experiment.observable_ids):
            f.write(f"RMSE_inverse({observable_id}) = {inverse_rmse[idx].item():.8f}\n")
            f.write(f"RMSE_forward({observable_id}) = {forward_rmse[idx].item():.8f}\n")
        f.write("\n")
        for idx, species_name in enumerate(m.SPECIES):
            f.write(f"State_RMSE_forward_vs_inverse({species_name}) = {state_forward_rmse[idx].item():.8f}\n")
        f.write("\n")
        f.write(f"inverse_total_observable_mass(start) = {inverse_total_observable_mass[0].item():.8f}\n")
        f.write(f"inverse_total_observable_mass(end) = {inverse_total_observable_mass[-1].item():.8f}\n")
        f.write(f"forward_total_observable_mass(start) = {forward_total_observable_mass[0].item():.8f}\n")
        f.write(f"forward_total_observable_mass(end) = {forward_total_observable_mass[-1].item():.8f}\n")
        f.write(f"inverse_total_observable_mass(delta) = {(inverse_total_observable_mass[-1] - inverse_total_observable_mass[0]).item():.8f}\n")
        f.write(f"forward_total_observable_mass(delta) = {(forward_total_observable_mass[-1] - forward_total_observable_mass[0]).item():.8f}\n")

    return csv_path, report_path, diagnostic_path, state_diagnostic_path, state_trajectory_path


def save_run_metadata(
    cfg: m.Config,
    experiment: m.ExperimentalDataset,
    bundle_path: Path,
    observable_csv_path: Path,
    report_path: Path,
    diagnostic_path: Path,
    state_diagnostic_path: Path,
    state_trajectory_path: Path,
) -> Path:
    out_dir = Path(__file__).resolve().parent / "outputs"
    suffix = f"_{cfg.output_tag}" if cfg.output_tag else ""
    metadata_path = out_dir / f"stat5_inverse_then_forward_metadata{suffix}.json"
    payload = {
        "output_tag": cfg.output_tag,
        "device": cfg.device,
        "grid": {"nx": cfg.nx, "ny": cfg.ny, "nz": cfg.nz},
        "model": {
            "pinn_backbone": cfg.pinn_backbone,
            "width": cfg.width,
            "depth": cfg.depth,
            "modes_x": cfg.modes_x,
            "modes_y": cfg.modes_y,
            "modes_z": cfg.modes_z,
        },
        "training": {
            "steps": cfg.steps,
            "time_batch": cfg.time_batch,
            "lr": cfg.lr,
            "pde_weight": cfg.pde_weight,
            "experiment_weight": cfg.experiment_weight,
            "experiment_absolute_multiplier": cfg.experiment_absolute_multiplier,
            "experiment_peak_weight": cfg.experiment_peak_weight,
            "experiment_peak_window_weight": cfg.experiment_peak_window_weight,
            "experiment_trend_weight": cfg.experiment_trend_weight,
            "experiment_decay_weight": cfg.experiment_decay_weight,
            "experiment_early_time_end": cfg.experiment_early_time_end,
            "experiment_early_time_multiplier": cfg.experiment_early_time_multiplier,
            "experiment_late_time_start": cfg.experiment_late_time_start,
            "experiment_late_time_multiplier": cfg.experiment_late_time_multiplier,
        },
        "forward_constraints": {
            "state_floor": cfg.forward_state_floor,
            "rhs_limit": cfg.forward_rhs_limit,
            "log_rate_cap": cfg.forward_log_rate_cap,
            "min_substeps": cfg.forward_min_substeps,
            "use_bdf_segments": cfg.forward_use_bdf_segments,
            "socs_cap_multiplier": cfg.forward_socs_cap_multiplier,
            "socs_min_cap_multiplier": cfg.forward_socs_min_cap_multiplier,
            "socs_cap_buffer": cfg.forward_socs_cap_buffer,
            "socs_cap_relaxation": cfg.forward_socs_cap_relaxation,
            "weak_state_projection_strength": cfg.forward_weak_state_projection_strength,
            "weak_state_projection_buffer": cfg.forward_weak_state_projection_buffer,
        },
        "experiment_observables": experiment.observable_ids,
        "experiment_observable_groups": experiment.observable_groups,
        "paths": {
            "bundle": str(bundle_path),
            "observable_csv": str(observable_csv_path),
            "report": str(report_path),
            "diagnostic_csv": str(diagnostic_path),
            "state_diagnostic_csv": str(state_diagnostic_path),
            "state_trajectory_csv": str(state_trajectory_path),
        },
    }
    with metadata_path.open("w") as f:
        json.dump(payload, f, indent=2)
    return metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Invert STAT5 parameters from experiment, then forward simulate using the inferred learned-reaction model.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--nx", type=int, default=30)
    parser.add_argument("--ny", type=int, default=30)
    parser.add_argument("--nz", type=int, default=30)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--modes-x", type=int, default=10)
    parser.add_argument("--modes-y", type=int, default=10)
    parser.add_argument("--modes-z", type=int, default=10)
    parser.add_argument("--time-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--pde-weight", type=float, default=0.15)
    parser.add_argument("--experiment-weight", type=float, default=4.0)
    parser.add_argument("--experiment-data-csv", type=str, default="")
    parser.add_argument("--experiment-observable-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-data-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-observable-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-observable-cap", type=float, default=1e6)
    parser.add_argument("--experiment-absolute-multiplier", type=float, default=1.0)
    parser.add_argument("--forward-weak-state-projection-strength", type=float, default=0.08)
    parser.add_argument("--forward-weak-state-projection-buffer", type=float, default=1.10)
    parser.add_argument("--output-tag", type=str, default="inverse_then_forward_full_weakstate_latedecay_v1")
    args = parser.parse_args()

    torch.manual_seed(42)
    cfg = build_config(args)
    experiment = m.load_experiment_dataset(cfg)
    m.finalize_time_configuration(cfg, experiment)

    print("Running inverse fit against experiment.")
    model, reaction_model, physical_parameter_model, history, coords, initial_state, _ = m.train_pinn(cfg, experiment)

    print("Evaluating inverse-fit PINN trajectory.")
    field, inverse_mean_traj = m.evaluate_pinn(cfg, model, *coords, initial_state)
    inverse_observables = m.evaluate_experimental_observables(cfg, inverse_mean_traj, experiment)

    print("Forward integrating inferred learned-reaction model.")
    forward_mean_traj = m.solve_learned_reaction_ode(cfg, reaction_model, initial_state, tuple(float(t) for t in experiment.times.tolist()))
    forward_observables = m.evaluate_experimental_observables(cfg, forward_mean_traj, experiment)

    bundle_path = m.save_inferred_parameter_bundle(cfg, reaction_model, physical_parameter_model, initial_state, cfg.output_tag)
    csv_path, report_path, diagnostic_path, state_diagnostic_path, state_trajectory_path = save_forward_outputs(
        cfg,
        experiment,
        forward_mean_traj,
        forward_observables,
        inverse_mean_traj,
        inverse_observables,
    )
    metadata_path = save_run_metadata(
        cfg,
        experiment,
        bundle_path,
        csv_path,
        report_path,
        diagnostic_path,
        state_diagnostic_path,
        state_trajectory_path,
    )

    m.save_outputs(
        cfg,
        reaction_model,
        physical_parameter_model,
        history,
        field,
        inverse_mean_traj,
        None,
        experiment,
    )

    print(f"Inferred parameter bundle saved to: {bundle_path}")
    print(f"Inverse-then-forward observable CSV saved to: {csv_path}")
    print(f"Inverse-then-forward report saved to: {report_path}")
    print(f"Inverse-then-forward diagnostic CSV saved to: {diagnostic_path}")
    print(f"Inverse-then-forward state diagnostic CSV saved to: {state_diagnostic_path}")
    print(f"Inverse-then-forward state trajectory CSV saved to: {state_trajectory_path}")
    print(f"Inverse-then-forward metadata JSON saved to: {metadata_path}")


if __name__ == "__main__":
    main()
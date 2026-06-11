import csv
import gc
import math
from pathlib import Path

import torch

import stat5_rd_3d_pinn_vs_ode as m


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
EXPERIMENT_DIR = ROOT / "external_data" / "petab_boehm2014"

MECHANISM_RATE_NAMES = [
    "reaction_init_dephos_aa_scale",
    "reaction_init_dephos_ab_scale",
    "reaction_init_dephos_bb_scale",
    "reaction_init_nuc_dephos_aa_scale",
    "reaction_init_nuc_dephos_ab_scale",
    "reaction_init_nuc_dephos_bb_scale",
    "reaction_init_jak_activation_scale",
    "reaction_init_jak_deactivation_scale",
    "reaction_init_socs_induction_scale",
    "reaction_init_socs_decay_scale",
    "reaction_init_socs_inhibition_scale",
]


def base_config() -> dict:
    return dict(
        pinn_backbone="mlp",
        nx=30,
        ny=30,
        nz=30,
        modes_x=10,
        modes_y=10,
        modes_z=10,
        width=128,
        depth=32,
        steps=90,
        time_batch=4,
        time_batch_strategy="sequential",
        lr=2e-4,
        pde_weight=0.15,
        ic_weight=1.0,
        boehm_weight=0.0,
        experiment_weight=4.0,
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
        trajectory_anchor_csv=str(OUTPUT_DIR / "stat5_reaction_channel_fit_reaction_channel_fit_v1.csv"),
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
        experiment_data_csv=str(EXPERIMENT_DIR / "boehm2014_experiment_observations.csv"),
        experiment_observable_csv=str(EXPERIMENT_DIR / "boehm2014_observable_definitions.csv"),
        device="cuda",
    )


def search_center() -> dict[str, float]:
    return {
        "reaction_init_dephos_aa_scale": 1.0,
        "reaction_init_dephos_ab_scale": 1.0,
        "reaction_init_dephos_bb_scale": 1.0,
        "reaction_init_nuc_dephos_aa_scale": 1.0,
        "reaction_init_nuc_dephos_ab_scale": 1.0,
        "reaction_init_nuc_dephos_bb_scale": 1.0,
        "reaction_init_jak_activation_scale": 1.0,
        "reaction_init_jak_deactivation_scale": 1.0,
        "reaction_init_socs_induction_scale": 1.0,
        "reaction_init_socs_decay_scale": 1.0,
        "reaction_init_socs_inhibition_scale": 1.0,
    }


def search_half_width_log() -> dict[str, float]:
    return {
        "reaction_init_dephos_aa_scale": math.log(3.5),
        "reaction_init_dephos_ab_scale": math.log(3.5),
        "reaction_init_dephos_bb_scale": math.log(3.5),
        "reaction_init_nuc_dephos_aa_scale": math.log(4.0),
        "reaction_init_nuc_dephos_ab_scale": math.log(4.0),
        "reaction_init_nuc_dephos_bb_scale": math.log(4.0),
        "reaction_init_jak_activation_scale": math.log(2.5),
        "reaction_init_jak_deactivation_scale": math.log(3.0),
        "reaction_init_socs_induction_scale": math.log(4.0),
        "reaction_init_socs_decay_scale": math.log(3.0),
        "reaction_init_socs_inhibition_scale": math.log(4.0),
    }


def score_row(
    experiment_rmse: torch.Tensor,
    predicted_observables: torch.Tensor,
    experiment: m.ExperimentalDataset,
) -> dict[str, float]:
    times = experiment.times.to(device=predicted_observables.device, dtype=predicted_observables.dtype)
    measurements = experiment.measurements.to(device=predicted_observables.device, dtype=predicted_observables.dtype)
    tail_mask = times >= 30.0
    tail_pred = predicted_observables[tail_mask, :2]
    tail_target = measurements[tail_mask, :2]
    tail_rmse = torch.sqrt(torch.mean((tail_pred - tail_target).square(), dim=0))
    rmse_sum = float(experiment_rmse.sum().item())
    tail_sum = float(tail_rmse.sum().item())
    return {
        "rmse_pSTAT5A_rel": float(experiment_rmse[0].item()),
        "rmse_pSTAT5B_rel": float(experiment_rmse[1].item()),
        "rmse_rSTAT5A_rel": float(experiment_rmse[2].item()),
        "score_sum": rmse_sum,
        "tail_rmse_pSTAT_sum": tail_sum,
        "composite_score": rmse_sum + 0.35 * tail_sum,
    }


def make_candidate_from_sample(
    sample: torch.Tensor,
    center: dict[str, float],
    half_width: dict[str, float],
    name: str,
) -> dict:
    params = {}
    for idx, key in enumerate(MECHANISM_RATE_NAMES):
        signed = 2.0 * float(sample[idx].item()) - 1.0
        params[key] = center[key] * math.exp(signed * half_width[key])
    return {"name": name, "params": params}


def candidate_configs(n_random: int = 8) -> list[dict]:
    center = search_center()
    half_width = search_half_width_log()
    sobol = torch.quasirandom.SobolEngine(dimension=len(MECHANISM_RATE_NAMES), scramble=True, seed=123)
    candidates = [{"name": "center_baseline", "params": dict(center)}]
    for idx, sample in enumerate(sobol.draw(n_random)):
        candidates.append(make_candidate_from_sample(sample, center, half_width, f"feedback_{idx:02d}"))
    return candidates


def run_candidate(candidate: dict, stage: str, steps: int) -> dict:
    torch.manual_seed(42)
    kwargs = base_config()
    kwargs.update(candidate["params"])
    kwargs["steps"] = steps
    kwargs["output_tag"] = f"feedback_search_{stage}_{candidate['name']}"
    cfg = m.Config(**kwargs)
    experiment = m.load_experiment_dataset(cfg)
    m.finalize_time_configuration(cfg, experiment)
    print(f"=== RUN {stage} {candidate['name']} ===", flush=True)
    model, reaction_model, physical_parameter_model, history, coords, initial_state, _ = m.train_pinn(cfg, experiment)
    field, mean_traj = m.evaluate_pinn(cfg, model, *coords, initial_state)
    predicted_observables = m.evaluate_experimental_observables(cfg, mean_traj, experiment)
    results = m.save_outputs(
        cfg,
        reaction_model,
        physical_parameter_model,
        history,
        field,
        mean_traj,
        None,
        experiment,
    )
    experiment_rmse = results[9]
    row = {
        "stage": stage,
        "candidate": candidate["name"],
        "report_path": str(results[3]),
        "experiment_csv_path": str(results[5]),
        **score_row(experiment_rmse, predicted_observables, experiment),
    }
    for name, value in candidate["params"].items():
        row[f"candidate_{name}"] = float(value)
    row.update({f"current_{name}": value for name, value in reaction_model.mechanistic_scale_dict().items()})
    if physical_parameter_model is not None:
        for name, value in physical_parameter_model.rate_scale_dict().items():
            row[f"learned_rate_scale({name})"] = float(value)
    del model, reaction_model, physical_parameter_model, history, coords, initial_state, field, mean_traj, predicted_observables
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def write_summary(rows: list[dict], path: Path) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    coarse_candidates = candidate_configs(n_random=8)
    coarse_rows = [run_candidate(candidate, stage="coarse", steps=90) for candidate in coarse_candidates]
    coarse_rows.sort(key=lambda item: item["composite_score"])

    coarse_lookup = {candidate["name"]: candidate for candidate in coarse_candidates}
    top_candidates = [coarse_lookup[row["candidate"]] for row in coarse_rows[:2]]
    refine_rows = [run_candidate(candidate, stage="refine", steps=180) for candidate in top_candidates]
    refine_rows.sort(key=lambda item: item["composite_score"])

    summary_rows = coarse_rows + refine_rows
    summary_path = OUTPUT_DIR / "stat5_feedback_rate_search_summary.csv"
    write_summary(summary_rows, summary_path)

    print("=== BEST COARSE ===", flush=True)
    print(coarse_rows[0], flush=True)
    print("=== BEST REFINE ===", flush=True)
    print(refine_rows[0], flush=True)
    print(f"Summary saved to: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
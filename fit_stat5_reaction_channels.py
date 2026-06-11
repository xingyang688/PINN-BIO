import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

import stat5_rd_3d_pinn_vs_ode as stat5


CHANNEL_NAMES = (
    "phos_AA",
    "phos_AB",
    "phos_BB",
    "imp_AA",
    "imp_AB",
    "imp_BB",
    "exp_AA",
    "exp_AB",
    "exp_BB",
)
FOCUS_OBSERVABLES = ("pSTAT5A_rel", "pSTAT5B_rel")
SPECIES_TERM_SIGNS = {
    "nucpApA": (("imp_AA", 1.0), ("exp_AA", -1.0)),
    "pApA": (("phos_AA", 1.0), ("imp_AA", -1.0)),
    "STAT5A": (("exp_AA", 2.0), ("exp_AB", 1.0), ("phos_AA", -2.0), ("phos_AB", -1.0)),
    "pApB": (("phos_AB", 1.0), ("imp_AB", -1.0)),
    "nucpApB": (("imp_AB", 1.0), ("exp_AB", -1.0)),
    "STAT5B": (("exp_AB", 1.0), ("exp_BB", 2.0), ("phos_AB", -1.0), ("phos_BB", -2.0)),
    "nucpBpB": (("imp_BB", 1.0), ("exp_BB", -1.0)),
    "pBpB": (("phos_BB", 1.0), ("imp_BB", -1.0)),
}


@dataclass
class FitConfig:
    max_nfev: int = 250
    restarts: int = 4
    output_tag: str = "reaction_channel_fit"
    rate_log_bound: float = 2.0
    init_log_bound: float = 5.0
    focus_weight: float = 4.0
    early_time_end: float = 20.0
    early_time_multiplier: float = 5.0
    peak_weight: float = 3.0
    peak_time_weight: float = 2.0
    trend_weight: float = 1.5
    late_weight: float = 2.0
    reg_weight: float = 0.03
    observable_cap: float = 100.0
    softmax_temperature: float = 8.0
    dense_dt: float = 1.0
    report_times: tuple[float, ...] = (0.0, 10.0, 15.0, 20.0, 120.0, 240.0)


def parse_args() -> FitConfig:
    parser = argparse.ArgumentParser(description="Fit STAT5 reaction channels to early-peak and late-decay experimental observables.")
    parser.add_argument("--max-nfev", type=int, default=250)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--output-tag", type=str, default="reaction_channel_fit")
    parser.add_argument("--rate-log-bound", type=float, default=2.0)
    parser.add_argument("--init-log-bound", type=float, default=5.0)
    parser.add_argument("--focus-weight", type=float, default=4.0)
    parser.add_argument("--early-time-end", type=float, default=20.0)
    parser.add_argument("--early-time-multiplier", type=float, default=5.0)
    parser.add_argument("--peak-weight", type=float, default=3.0)
    parser.add_argument("--peak-time-weight", type=float, default=2.0)
    parser.add_argument("--trend-weight", type=float, default=1.5)
    parser.add_argument("--late-weight", type=float, default=2.0)
    parser.add_argument("--reg-weight", type=float, default=0.03)
    parser.add_argument("--observable-cap", type=float, default=100.0)
    parser.add_argument("--softmax-temperature", type=float, default=8.0)
    parser.add_argument("--dense-dt", type=float, default=1.0)
    args = parser.parse_args()
    return FitConfig(
        max_nfev=args.max_nfev,
        restarts=args.restarts,
        output_tag=args.output_tag,
        rate_log_bound=args.rate_log_bound,
        init_log_bound=args.init_log_bound,
        focus_weight=args.focus_weight,
        early_time_end=args.early_time_end,
        early_time_multiplier=args.early_time_multiplier,
        peak_weight=args.peak_weight,
        peak_time_weight=args.peak_time_weight,
        trend_weight=args.trend_weight,
        late_weight=args.late_weight,
        reg_weight=args.reg_weight,
        observable_cap=args.observable_cap,
        softmax_temperature=args.softmax_temperature,
        dense_dt=args.dense_dt,
    )


def build_base_config() -> stat5.Config:
    default_experiment_dir = Path(__file__).resolve().parent / "external_data" / "petab_boehm2014"
    return stat5.Config(
        device="cpu",
        experiment_weight=1.0,
        experiment_data_csv=str(default_experiment_dir / "boehm2014_experiment_observations.csv"),
        experiment_observable_csv=str(default_experiment_dir / "boehm2014_observable_definitions.csv"),
    )


def default_initial_state(cfg: stat5.Config) -> np.ndarray:
    stat5a_base = cfg.total_stat5 * cfg.ratio
    stat5b_base = cfg.total_stat5 * (1.0 - cfg.ratio)
    hetero_base = 0.02 * min(stat5a_base, stat5b_base)
    nucp_ap_a = 0.006 * stat5a_base
    p_ap_a = 0.020 * stat5a_base
    p_ap_b = hetero_base
    nucp_ap_b = 0.006 * hetero_base
    nucp_bp_b = 0.006 * stat5b_base
    p_bp_b = 0.020 * stat5b_base
    stat5a_free = max(stat5a_base - (2.0 * nucp_ap_a + 2.0 * p_ap_a + nucp_ap_b + p_ap_b), 1e-6)
    stat5b_free = max(stat5b_base - (2.0 * nucp_bp_b + 2.0 * p_bp_b + nucp_ap_b + p_ap_b), 1e-6)
    return np.array(
        [nucp_ap_a, p_ap_a, stat5a_free, p_ap_b, nucp_ap_b, stat5b_free, nucp_bp_b, p_bp_b],
        dtype=np.float64,
    )


def unpack_parameters(params: np.ndarray, reference_initial: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    channel_scales = np.exp(params[: len(CHANNEL_NAMES)])
    epo_decay_scale = float(np.exp(params[len(CHANNEL_NAMES)]))
    initial_state = reference_initial * np.exp(params[len(CHANNEL_NAMES) + 1 :])
    return channel_scales, epo_decay_scale, np.clip(initial_state, 1e-8, None)


def reaction_flux_vector(cfg: stat5.Config, state: np.ndarray, t: float, channel_scales: np.ndarray, epo_decay_scale: float) -> np.ndarray:
    phos_drive = cfg.phos_prefactor * cfg.k_phos * math.exp(-(cfg.epo_degradation_baf3 * epo_decay_scale) * t)
    return np.array(
        [
            channel_scales[0] * phos_drive * state[2] * state[2],
            channel_scales[1] * phos_drive * state[2] * state[5],
            channel_scales[2] * phos_drive * state[5] * state[5],
            channel_scales[3] * cfg.k_imp_homo * state[1],
            channel_scales[4] * cfg.k_imp_hetero * state[3],
            channel_scales[5] * cfg.k_imp_homo * state[7],
            channel_scales[6] * cfg.k_exp_homo * state[0],
            channel_scales[7] * cfg.k_exp_hetero * state[4],
            channel_scales[8] * cfg.k_exp_homo * state[6],
        ],
        dtype=np.float64,
    )


def rhs(cfg: stat5.Config, t: float, state: np.ndarray, channel_scales: np.ndarray, epo_decay_scale: float) -> np.ndarray:
    r1, r2, r3, r4, r5, r6, r7, r8, r9 = reaction_flux_vector(cfg, state, t, channel_scales, epo_decay_scale)
    return np.array(
        [
            r4 - r7,
            r1 - r4,
            -2.0 * r1 - r2 + 2.0 * r7 + r8,
            r2 - r5,
            r5 - r8,
            -r2 - 2.0 * r3 + r8 + 2.0 * r9,
            r6 - r9,
            r3 - r6,
        ],
        dtype=np.float64,
    )


def solve_trajectory(
    cfg: stat5.Config,
    times: np.ndarray,
    channel_scales: np.ndarray,
    epo_decay_scale: float,
    initial_state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    solution = solve_ivp(
        fun=lambda t, y: rhs(cfg, t, y, channel_scales, epo_decay_scale),
        t_span=(float(times[0]), float(times[-1])),
        y0=initial_state,
        t_eval=times,
        method="BDF",
        rtol=1e-6,
        atol=1e-9,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    states = np.clip(solution.y.T, 0.0, None)
    fluxes = np.stack([reaction_flux_vector(cfg, state, float(t), channel_scales, epo_decay_scale) for t, state in zip(times, states)], axis=0)
    return states, fluxes


def evaluate_observables(
    formula_strings: dict[str, str],
    fixed_parameters: dict[str, float],
    states: np.ndarray,
    observable_ids: list[str],
    observable_cap: float,
) -> np.ndarray:
    env = {species_name: states[:, idx] for idx, species_name in enumerate(stat5.SPECIES)}
    for key, value in fixed_parameters.items():
        env[key] = float(value)
    predictions = []
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for observable_id in observable_ids:
            value = eval(formula_strings[observable_id], {"__builtins__": {}}, env)
            value = np.nan_to_num(value, nan=0.0, posinf=observable_cap, neginf=0.0)
            predictions.append(np.clip(value, 0.0, observable_cap))
    return np.stack(predictions, axis=1)


def soft_peak_time(times: np.ndarray, series: np.ndarray, temperature: float) -> float:
    centered = series - np.max(series)
    weights = np.exp(centered / max(temperature, 1e-6))
    return float(np.sum(weights * times) / max(np.sum(weights), 1e-12))


def objective_factory(
    fit_cfg: FitConfig,
    cfg: stat5.Config,
    times: np.ndarray,
    measurements: np.ndarray,
    sigmas: np.ndarray,
    observable_ids: list[str],
    formula_strings: dict[str, str],
    fixed_parameters: dict[str, float],
    reference_initial: np.ndarray,
):
    focus_indices = [idx for idx, obs_id in enumerate(observable_ids) if obs_id in FOCUS_OBSERVABLES]
    obs_weights = np.ones(len(observable_ids), dtype=np.float64)
    for idx in focus_indices:
        obs_weights[idx] = fit_cfg.focus_weight
    time_weights = np.ones_like(times, dtype=np.float64)
    time_weights[times <= fit_cfg.early_time_end] = fit_cfg.early_time_multiplier
    sqrt_obs_weights = np.sqrt(obs_weights)
    sqrt_time_weights = np.sqrt(time_weights)

    def objective(params: np.ndarray) -> np.ndarray:
        try:
            channel_scales, epo_decay_scale, initial_state = unpack_parameters(params, reference_initial)
            states, _ = solve_trajectory(cfg, times, channel_scales, epo_decay_scale, initial_state)
            predictions = evaluate_observables(formula_strings, fixed_parameters, states, observable_ids, fit_cfg.observable_cap)
        except Exception:
            return np.full(times.shape[0] * len(observable_ids) + 64, 1e3, dtype=np.float64)

        residuals = []
        normalized = (predictions - measurements) / np.clip(sigmas, 1e-6, None)
        weighted = normalized * sqrt_obs_weights.reshape(1, -1) * sqrt_time_weights.reshape(-1, 1)
        residuals.append(weighted.reshape(-1))

        for obs_idx in focus_indices:
            target_series = measurements[:, obs_idx]
            pred_series = predictions[:, obs_idx]
            sigma_series = np.clip(sigmas[:, obs_idx], 1e-6, None)
            peak_idx = int(np.argmax(target_series))
            target_peak = target_series[peak_idx]
            peak_sigma = sigma_series[peak_idx]

            residuals.append(np.array([math.sqrt(fit_cfg.peak_weight) * (pred_series[peak_idx] - target_peak) / peak_sigma]))
            residuals.append(np.array([math.sqrt(fit_cfg.peak_weight) * (np.max(pred_series) - target_peak) / peak_sigma]))

            pred_peak_t = soft_peak_time(times, pred_series, fit_cfg.softmax_temperature)
            data_peak_t = float(times[peak_idx])
            residuals.append(np.array([math.sqrt(fit_cfg.peak_time_weight) * (pred_peak_t - data_peak_t) / 10.0]))

            late_pred = np.diff(pred_series[peak_idx:])
            late_data = np.diff(target_series[peak_idx:])
            if late_pred.size > 0:
                late_sigma = sigma_series[peak_idx + 1 :]
                residuals.append(math.sqrt(fit_cfg.late_weight) * (late_pred - late_data) / np.clip(late_sigma, 1e-6, None))

        slope_pred = np.diff(predictions, axis=0)
        slope_data = np.diff(measurements, axis=0)
        slope_sigma = np.sqrt(sigmas[1:] ** 2 + sigmas[:-1] ** 2)
        interval_times = 0.5 * (times[1:] + times[:-1])
        interval_weights = np.ones_like(interval_times)
        interval_weights[interval_times <= fit_cfg.early_time_end] = fit_cfg.early_time_multiplier
        slope_residual = (slope_pred - slope_data) / np.clip(slope_sigma, 1e-6, None)
        slope_residual = slope_residual * math.sqrt(fit_cfg.trend_weight) * np.sqrt(interval_weights).reshape(-1, 1) * sqrt_obs_weights.reshape(1, -1)
        residuals.append(slope_residual.reshape(-1))

        residuals.append(math.sqrt(fit_cfg.reg_weight) * params)
        return np.concatenate(residuals)

    return objective


def species_term_breakdown(fluxes: np.ndarray) -> dict[str, tuple[list[tuple[str, float]], list[tuple[str, float]]]]:
    flux_map = {channel_name: float(fluxes[idx]) for idx, channel_name in enumerate(CHANNEL_NAMES)}
    breakdown = {}
    for species_name in stat5.SPECIES:
        positive_terms = []
        negative_terms = []
        for channel_name, coeff in SPECIES_TERM_SIGNS[species_name]:
            contribution = coeff * flux_map[channel_name]
            if contribution >= 0.0:
                positive_terms.append((channel_name, contribution))
            else:
                negative_terms.append((channel_name, contribution))
        positive_terms.sort(key=lambda item: item[1], reverse=True)
        negative_terms.sort(key=lambda item: item[1])
        breakdown[species_name] = (positive_terms, negative_terms)
    return breakdown


def fit_model(fit_cfg: FitConfig, cfg: stat5.Config, experiment: stat5.ExperimentalDataset) -> dict:
    times = experiment.times.detach().cpu().numpy().astype(np.float64)
    measurements = experiment.measurements.detach().cpu().numpy().astype(np.float64)
    sigmas = experiment.sigmas.detach().cpu().numpy().astype(np.float64)
    reference_initial = default_initial_state(cfg)

    objective = objective_factory(
        fit_cfg,
        cfg,
        times,
        measurements,
        sigmas,
        experiment.observable_ids,
        experiment.formula_strings,
        experiment.fixed_parameters,
        reference_initial,
    )

    lower = np.concatenate(
        [
            np.full(len(CHANNEL_NAMES) + 1, -fit_cfg.rate_log_bound, dtype=np.float64),
            np.full(len(stat5.SPECIES), -fit_cfg.init_log_bound, dtype=np.float64),
        ]
    )
    upper = np.concatenate(
        [
            np.full(len(CHANNEL_NAMES) + 1, fit_cfg.rate_log_bound, dtype=np.float64),
            np.full(len(stat5.SPECIES), fit_cfg.init_log_bound, dtype=np.float64),
        ]
    )

    best_result = None
    restart_summaries = []
    rng = np.random.default_rng(42)
    for restart_idx in range(fit_cfg.restarts):
        x0 = np.zeros_like(lower)
        if restart_idx > 0:
            x0 += 0.25 * rng.standard_normal(size=x0.shape)
            x0 = np.clip(x0, lower, upper)
        result = least_squares(objective, x0=x0, bounds=(lower, upper), max_nfev=fit_cfg.max_nfev, verbose=0)
        restart_summaries.append((restart_idx, float(result.cost), int(result.nfev), bool(result.success), result.message))
        print(f"restart={restart_idx} cost={result.cost:.6f} nfev={result.nfev} success={result.success}")
        if best_result is None or result.cost < best_result.cost:
            best_result = result

    if best_result is None:
        raise RuntimeError("No optimization result generated.")

    channel_scales, epo_decay_scale, initial_state = unpack_parameters(best_result.x, reference_initial)
    states_obs, fluxes_obs = solve_trajectory(cfg, times, channel_scales, epo_decay_scale, initial_state)
    predictions_obs = evaluate_observables(experiment.formula_strings, experiment.fixed_parameters, states_obs, experiment.observable_ids, fit_cfg.observable_cap)

    dense_times = np.arange(float(times[0]), float(times[-1]) + fit_cfg.dense_dt, fit_cfg.dense_dt, dtype=np.float64)
    states_dense, fluxes_dense = solve_trajectory(cfg, dense_times, channel_scales, epo_decay_scale, initial_state)
    predictions_dense = evaluate_observables(experiment.formula_strings, experiment.fixed_parameters, states_dense, experiment.observable_ids, fit_cfg.observable_cap)

    return {
        "result": best_result,
        "restart_summaries": restart_summaries,
        "times": times,
        "states_obs": states_obs,
        "fluxes_obs": fluxes_obs,
        "predictions_obs": predictions_obs,
        "dense_times": dense_times,
        "states_dense": states_dense,
        "fluxes_dense": fluxes_dense,
        "predictions_dense": predictions_dense,
        "channel_scales": channel_scales,
        "epo_decay_scale": epo_decay_scale,
        "initial_state": initial_state,
    }


def nearest_time_index(times: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(times - target)))


def save_outputs(fit_cfg: FitConfig, experiment: stat5.ExperimentalDataset, fit_data: dict) -> tuple[Path, Path, Path]:
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{fit_cfg.output_tag}" if fit_cfg.output_tag else ""
    csv_path = out_dir / f"stat5_reaction_channel_fit{suffix}.csv"
    fig_path = out_dir / f"stat5_reaction_channel_fit{suffix}.png"
    report_path = out_dir / f"stat5_reaction_channel_fit_report{suffix}.md"

    times = fit_data["times"]
    predictions = fit_data["predictions_obs"]
    states = fit_data["states_obs"]
    fluxes = fit_data["fluxes_obs"]
    dense_times = fit_data["dense_times"]
    predictions_dense = fit_data["predictions_dense"]
    fluxes_dense = fit_data["fluxes_dense"]
    measurements = experiment.measurements.detach().cpu().numpy()
    sigmas = experiment.sigmas.detach().cpu().numpy()

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        header = ["t"]
        for observable_id in experiment.observable_ids:
            header.extend([f"{observable_id}_pred", f"{observable_id}_data", f"{observable_id}_sigma"])
        for species_name in stat5.SPECIES:
            header.append(f"{species_name}_state")
        for channel_name in CHANNEL_NAMES:
            header.append(f"{channel_name}_flux")
        writer.writerow(header)

        for idx, t_val in enumerate(times):
            row = [f"{t_val:.6f}"]
            for obs_idx in range(len(experiment.observable_ids)):
                row.extend([f"{predictions[idx, obs_idx]:.10f}", f"{measurements[idx, obs_idx]:.10f}", f"{sigmas[idx, obs_idx]:.10f}"])
            row.extend(f"{states[idx, species_idx]:.10f}" for species_idx in range(len(stat5.SPECIES)))
            row.extend(f"{fluxes[idx, channel_idx]:.10f}" for channel_idx in range(len(CHANNEL_NAMES)))
            writer.writerow(row)

    fig, axes = plt.subplots(len(experiment.observable_ids), 1, figsize=(9, 10), sharex=True)
    if len(experiment.observable_ids) == 1:
        axes = [axes]
    for obs_idx, observable_id in enumerate(experiment.observable_ids):
        axes[obs_idx].plot(dense_times, predictions_dense[:, obs_idx], linewidth=2.0, label="fit")
        axes[obs_idx].errorbar(times, measurements[:, obs_idx], yerr=sigmas[:, obs_idx], fmt="o", capsize=3, label="data")
        axes[obs_idx].set_title(observable_id)
        axes[obs_idx].grid(True, alpha=0.3)
    axes[0].legend()
    axes[-1].set_xlabel("time (min)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    rmse = np.sqrt(np.mean((predictions - measurements) ** 2, axis=0))
    peak_lines = []
    for obs_idx, observable_id in enumerate(experiment.observable_ids):
        if observable_id not in FOCUS_OBSERVABLES:
            continue
        data_peak_idx = int(np.argmax(measurements[:, obs_idx]))
        pred_peak_idx = int(np.argmax(predictions_dense[:, obs_idx]))
        peak_lines.append((observable_id, float(predictions_dense[pred_peak_idx, obs_idx]), float(np.max(measurements[:, obs_idx])), float(dense_times[pred_peak_idx]), float(times[data_peak_idx])))

    with report_path.open("w") as f:
        f.write("# STAT5 八物质反应通道自动拟合报告\n\n")
        f.write("## 拟合对象\n\n")
        f.write("直接拟合 9 条反应通道、1 个 Epo 衰减尺度和 8 个物质初值。由于扩散项对空间均值没有净生成效应，这个均值解与反应扩散 PDE 的反应项分析是一致的。\n\n")
        f.write("## 八个物质的增减关系\n\n")
        for species_name in stat5.SPECIES:
            terms = []
            for channel_name, coeff in SPECIES_TERM_SIGNS[species_name]:
                sign = "+" if coeff > 0 else "-"
                if abs(abs(coeff) - 1.0) < 1e-8:
                    terms.append(f"{sign}{channel_name}")
                else:
                    terms.append(f"{sign}{abs(coeff):.0f}{channel_name}")
            f.write(f"- {species_name}: {' '.join(terms)}\n")
        f.write("\n")
        f.write("## 自动拟合得到的系数倍率\n\n")
        for idx, channel_name in enumerate(CHANNEL_NAMES):
            f.write(f"- {channel_name}: scale = {fit_data['channel_scales'][idx]:.6f}\n")
        f.write(f"- epo_decay: scale = {fit_data['epo_decay_scale']:.6f}\n\n")
        f.write("## 拟合初值\n\n")
        for idx, species_name in enumerate(stat5.SPECIES):
            f.write(f"- {species_name}: {fit_data['initial_state'][idx]:.6f}\n")
        f.write("\n")
        f.write("## 观测拟合误差\n\n")
        for idx, observable_id in enumerate(experiment.observable_ids):
            f.write(f"- RMSE_obs({observable_id}) = {rmse[idx]:.6f}\n")
        f.write("\n")
        f.write("## 峰值诊断\n\n")
        for observable_id, pred_peak, data_peak, pred_t, data_t in peak_lines:
            f.write(f"- {observable_id}: pred_peak={pred_peak:.6f}, data_peak={data_peak:.6f}, pred_t={pred_t:.6f}, data_t={data_t:.6f}\n")
        f.write("\n")
        f.write("## 关键时刻的反应项分解\n\n")
        for target_time in fit_cfg.report_times:
            idx = nearest_time_index(dense_times, target_time)
            actual_time = dense_times[idx]
            breakdown = species_term_breakdown(fluxes_dense[idx])
            f.write(f"### t = {actual_time:.1f} min\n\n")
            for species_name in stat5.SPECIES:
                positive_terms, negative_terms = breakdown[species_name]
                positive_text = ", ".join(f"{name}:{value:.4f}" for name, value in positive_terms) if positive_terms else "none"
                negative_text = ", ".join(f"{name}:{value:.4f}" for name, value in negative_terms) if negative_terms else "none"
                f.write(f"- {species_name}: 正向 {positive_text}; 负向 {negative_text}\n")
            f.write("\n")
        f.write("## 多起点优化结果\n\n")
        for restart_idx, cost, nfev, success, message in fit_data["restart_summaries"]:
            f.write(f"- restart {restart_idx}: cost={cost:.6f}, nfev={nfev}, success={success}, message={message}\n")

    return csv_path, fig_path, report_path


def main() -> None:
    fit_cfg = parse_args()
    cfg = build_base_config()
    experiment = stat5.load_experiment_dataset(cfg)
    if experiment is None:
        raise RuntimeError("Failed to load experimental dataset.")
    fit_data = fit_model(fit_cfg, cfg, experiment)
    csv_path, fig_path, report_path = save_outputs(fit_cfg, experiment, fit_data)
    print(f"Saved fit CSV to: {csv_path}")
    print(f"Saved fit figure to: {fig_path}")
    print(f"Saved fit report to: {report_path}")


if __name__ == "__main__":
    main()
import argparse
import ast
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from insulin_glucose_rd_lfno import LFNO3d, build_model_input, make_grid, spectral_laplacian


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
    nx: int = 16
    ny: int = 16
    nz: int = 16
    pinn_backbone: str = "mlp"
    modes_x: int = 8
    modes_y: int = 8
    modes_z: int = 8
    width: int = 64
    depth: int = 6

    steps: int = 240
    time_batch: int = 4
    time_batch_strategy: str = "sequential"
    lr: float = 2e-4
    pde_weight: float = 0.15
    ic_weight: float = 1.0
    boehm_weight: float = 0.0
    boehm_loss_mode: str = "mse"
    boehm_relative_epsilon: float = 1e-12
    reaction_reg_weight: float = 1e-6
    pde_coefficient_reg_weight: float = 1e-5
    pde_huber_beta: float = 1.0
    pde_soft_cap: float = 25.0
    pde_warmup_steps: int = 120
    grad_clip: float = 0.5
    weight_decay: float = 1e-6

    max_log_deviation: float = 4.0
    state_density_parameterization: str = "absolute_softplus"
    state_time_gate: str = "exp"
    state_time_gate_power: float = 1.0
    state_time_gate_beta: float = 6.0
    state_absolute_scale_floor: float = 1.0
    residual_floor: float = 1e-4

    eval_times: tuple[float, ...] = (0.0, 30.0, 60.0, 120.0, 240.0)
    time_horizon: float = 240.0
    ode_dt: float = 0.25
    output_tag: str = ""
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    experiment_weight: float = 0.0
    experiment_data_csv: str = ""
    experiment_observable_csv: str = ""
    experiment_observable_cap: float = 1e6
    experiment_absolute_data_csv: str = ""
    experiment_absolute_observable_csv: str = ""
    experiment_absolute_observable_cap: float = 1e9
    experiment_absolute_multiplier: float = 1.0
    experiment_huber_beta: float = 5.0
    experiment_focus_observables: tuple[str, ...] = ("pSTAT5A_rel", "pSTAT5B_rel")
    experiment_focus_multiplier: float = 3.0
    experiment_peak_weight: float = 2.0
    experiment_peak_window_weight: float = 1.0
    experiment_peak_window_radius: int = 1
    experiment_trend_weight: float = 0.0
    experiment_early_time_end: float = 20.0
    experiment_early_time_multiplier: float = 1.0
    experiment_late_time_start: float = 30.0
    experiment_late_time_multiplier: float = 1.0
    experiment_decay_weight: float = 0.0

    learn_initial_state: bool = True
    initial_state_max_log_offset: float = 14.0
    initial_state_reg_weight: float = 1e-5
    time_sampling_strategy: str = "hybrid"
    observation_time_fraction: float = 0.9
    early_observation_fraction: float = 0.75
    observation_time_jitter: float = 0.01
    early_time_fraction: float = 0.5
    early_time_horizon_fraction: float = 0.0833333333
    skip_ode_eval: bool = True
    learn_pde_coefficients: bool = True
    diffusion_max_log_offset: float = 2.0
    reaction_rate_max_log_offset: float = 2.0

    d_nucpApA: float = 0.001
    d_pApA: float = 0.010
    d_STAT5A: float = 0.030
    d_pApB: float = 0.012
    d_nucpApB: float = 0.001
    d_STAT5B: float = 0.028
    d_nucpBpB: float = 0.001
    d_pBpB: float = 0.010

    k_aa_dim: float = 0.90
    k_ab_dim: float = 0.75
    k_bb_dim: float = 0.80
    k_aa_imp: float = 0.55
    k_ab_imp: float = 0.50
    k_bb_imp: float = 0.52
    k_aa_rel: float = 0.20
    k_ab_rel: float = 0.18
    k_bb_rel: float = 0.22

    total_stat5: float = 207.6
    ratio: float = 0.693


@dataclass
class ExperimentalDataset:
    times: torch.Tensor
    measurements: torch.Tensor
    sigmas: torch.Tensor
    observed_mask: torch.Tensor
    observable_ids: list[str]
    observable_groups: list[str]
    observable_caps: list[float]
    formula_strings: dict[str, str]
    formula_trees: dict[str, ast.AST]
    fixed_parameters: dict[str, float]


@dataclass
class ExperimentalComponent:
    times: torch.Tensor
    measurements: torch.Tensor
    sigmas: torch.Tensor
    observable_ids: list[str]
    formula_strings: dict[str, str]
    formula_trees: dict[str, ast.AST]
    fixed_parameters: dict[str, float]
    observable_group: str
    observable_cap: float


def parse_observable_list(raw: str) -> tuple[str, ...]:
    items = [item.strip() for item in raw.split(",")]
    return tuple(item for item in items if item)


class LearnableInitialState(nn.Module):
    def __init__(self, cfg: Config, reference_state: torch.Tensor):
        super().__init__()
        self.max_log_offset = max(cfg.initial_state_max_log_offset, 0.0)
        self.register_buffer("log_reference_state", torch.log(reference_state.clamp_min(1e-6)))
        self.log_offsets = nn.Parameter(torch.zeros((1, len(SPECIES), 1, 1, 1), device=reference_state.device))

    def forward(self) -> torch.Tensor:
        if self.max_log_offset <= 0.0:
            return torch.exp(self.log_reference_state)
        bounded_offset = self.max_log_offset * torch.tanh(self.log_offsets)
        return torch.exp(self.log_reference_state + bounded_offset)

    def regularization(self) -> torch.Tensor:
        return torch.mean(torch.tanh(self.log_offsets).square())


class PointwiseMLP3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, width: int, depth: int):
        super().__init__()
        hidden_layers = []
        input_dim = in_channels
        for _ in range(max(depth, 1)):
            hidden_layers.append(nn.Linear(input_dim, width))
            input_dim = width
        self.hidden_layers = nn.ModuleList(hidden_layers)
        self.output_layer = nn.Linear(input_dim, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, nx, ny, nz = x.shape
        points = x.permute(0, 2, 3, 4, 1).reshape(-1, channels)
        for layer in self.hidden_layers:
            points = F.gelu(layer(points))
        points = self.output_layer(points)
        return points.view(batch, nx, ny, nz, -1).permute(0, 4, 1, 2, 3).contiguous()


class LearnablePDECoefficients(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.diffusion_max_log_offset = max(cfg.diffusion_max_log_offset, 0.0)
        self.reaction_rate_max_log_offset = max(cfg.reaction_rate_max_log_offset, 0.0)
        self.diffusion_names = tuple(SPECIES)
        self.rate_names = (
            "k_aa_dim",
            "k_ab_dim",
            "k_bb_dim",
            "k_aa_imp",
            "k_ab_imp",
            "k_bb_imp",
            "k_aa_rel",
            "k_ab_rel",
            "k_bb_rel",
        )
        self.register_buffer(
            "diffusion_reference",
            torch.tensor(
                [
                    cfg.d_nucpApA,
                    cfg.d_pApA,
                    cfg.d_STAT5A,
                    cfg.d_pApB,
                    cfg.d_nucpApB,
                    cfg.d_STAT5B,
                    cfg.d_nucpBpB,
                    cfg.d_pBpB,
                ],
                dtype=torch.float32,
            ).clamp_min(1e-8),
        )
        self.register_buffer(
            "rate_reference",
            torch.tensor(
                [
                    cfg.k_aa_dim,
                    cfg.k_ab_dim,
                    cfg.k_bb_dim,
                    cfg.k_aa_imp,
                    cfg.k_ab_imp,
                    cfg.k_bb_imp,
                    cfg.k_aa_rel,
                    cfg.k_ab_rel,
                    cfg.k_bb_rel,
                ],
                dtype=torch.float32,
            ).clamp_min(1e-8),
        )
        self.diffusion_offsets = nn.Parameter(torch.zeros_like(self.diffusion_reference))
        self.rate_offsets = nn.Parameter(torch.zeros_like(self.rate_reference))

    def _offset_to_scale(self, offsets: torch.Tensor, max_log_offset: float) -> torch.Tensor:
        if max_log_offset <= 0.0:
            return torch.ones_like(offsets)
        return torch.exp(max_log_offset * torch.tanh(offsets))

    def current_diffusion(self) -> torch.Tensor:
        return self.diffusion_reference * self._offset_to_scale(self.diffusion_offsets, self.diffusion_max_log_offset)

    def current_rates(self) -> torch.Tensor:
        return self.rate_reference * self._offset_to_scale(self.rate_offsets, self.reaction_rate_max_log_offset)

    def regularization(self) -> torch.Tensor:
        return 0.5 * (
            torch.mean(torch.tanh(self.diffusion_offsets).square())
            + torch.mean(torch.tanh(self.rate_offsets).square())
        )

    def diffusion_dict(self) -> dict[str, float]:
        values = self.current_diffusion().detach().cpu().tolist()
        return {name: float(value) for name, value in zip(self.diffusion_names, values)}

    def rate_dict(self) -> dict[str, float]:
        values = self.current_rates().detach().cpu().tolist()
        return {name: float(value) for name, value in zip(self.rate_names, values)}


def build_pinn_model(cfg: Config, device: str) -> nn.Module:
    if cfg.pinn_backbone == "mlp":
        return PointwiseMLP3d(4, len(SPECIES), cfg.width, cfg.depth).to(device)
    if cfg.pinn_backbone == "lfno":
        return LFNO3d(4, len(SPECIES), cfg.width, cfg.depth, cfg.modes_x, cfg.modes_y, cfg.modes_z).to(device)
    raise ValueError(f"Unsupported PINN backbone: {cfg.pinn_backbone}")


def diffusion_tensor(cfg: Config, device: str, physical_parameter_model: LearnablePDECoefficients | None = None) -> torch.Tensor:
    if physical_parameter_model is not None:
        values = physical_parameter_model.current_diffusion().to(device=device, dtype=torch.float32)
    else:
        values = torch.tensor(
            [
                cfg.d_nucpApA,
                cfg.d_pApA,
                cfg.d_STAT5A,
                cfg.d_pApB,
                cfg.d_nucpApB,
                cfg.d_STAT5B,
                cfg.d_nucpBpB,
                cfg.d_pBpB,
            ],
            device=device,
            dtype=torch.float32,
        )
    return values.view(1, len(SPECIES), 1, 1, 1)


def normalized_time_tensor(cfg: Config, t_grid: torch.Tensor) -> torch.Tensor:
    return t_grid / max(cfg.time_horizon, 1e-8)


def state_time_gate_tensor(cfg: Config, t_grid: torch.Tensor) -> torch.Tensor:
    normalized_t = normalized_time_tensor(cfg, t_grid).clamp(0.0, 1.0)
    if cfg.state_time_gate == "linear":
        return normalized_t
    if cfg.state_time_gate == "power":
        return normalized_t.pow(max(cfg.state_time_gate_power, 1e-6))
    if cfg.state_time_gate == "exp":
        beta = max(cfg.state_time_gate_beta, 1e-6)
        denominator = math.expm1(-beta)
        return torch.expm1(-beta * normalized_t) / denominator
    raise ValueError(f"Unsupported state_time_gate: {cfg.state_time_gate}")


def build_pinn_input(cfg: Config, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    return build_model_input(x, y, z, normalized_time_tensor(cfg, t_grid))


def decode_state(raw_out: torch.Tensor, cfg: Config, initial_state: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    time_factor = state_time_gate_tensor(cfg, t_grid).unsqueeze(0).unsqueeze(0)
    if cfg.state_density_parameterization == "log_perturbation":
        log_initial = torch.log(initial_state.clamp_min(1e-6))
        bounded_delta = cfg.max_log_deviation * torch.tanh(raw_out)
        return torch.exp(log_initial + time_factor * bounded_delta)
    if cfg.state_density_parameterization == "absolute_softplus":
        reference_scale = initial_state.mean(dim=(-1, -2, -3), keepdim=True).clamp_min(cfg.state_absolute_scale_floor)
        absolute_candidate = reference_scale * F.softplus(raw_out)
        return (1.0 - time_factor) * initial_state + time_factor * absolute_candidate
    raise ValueError(f"Unsupported state_density_parameterization: {cfg.state_density_parameterization}")


def initial_conditions(cfg: Config, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    phase = 2.0 * math.pi * (x + y + z) / 3.0
    if cfg.experiment_weight > 0.0:
        stat5a_base = cfg.total_stat5 * cfg.ratio
        stat5b_base = cfg.total_stat5 * (1.0 - cfg.ratio)
        hetero_base = 0.02 * min(stat5a_base, stat5b_base)
        nucp_ap_a_base = 0.006 * stat5a_base
        p_ap_a_base = 0.020 * stat5a_base
        p_ap_b_base = hetero_base
        nucp_ap_b_base = 0.006 * hetero_base
        nucp_bp_b_base = 0.006 * stat5b_base
        p_bp_b_base = 0.020 * stat5b_base
        stat5a_free_base = max(
            stat5a_base - (2.0 * nucp_ap_a_base + 2.0 * p_ap_a_base + nucp_ap_b_base + p_ap_b_base),
            cfg.residual_floor,
        )
        stat5b_free_base = max(
            stat5b_base - (2.0 * nucp_bp_b_base + 2.0 * p_bp_b_base + nucp_ap_b_base + p_ap_b_base),
            cfg.residual_floor,
        )
        nucp_ap_a = nucp_ap_a_base * (1.0 + 0.05 * torch.cos(phase))
        p_ap_a = p_ap_a_base * (1.0 + 0.05 * torch.sin(phase + 0.2))
        stat5a = stat5a_free_base * (1.0 + 0.01 * torch.cos(phase))
        p_ap_b = p_ap_b_base * (1.0 + 0.05 * torch.sin(phase + 0.4))
        nucp_ap_b = nucp_ap_b_base * (1.0 + 0.05 * torch.cos(phase + 0.6))
        stat5b = stat5b_free_base * (1.0 + 0.01 * torch.cos(phase + 0.5))
        nucp_bp_b = nucp_bp_b_base * (1.0 + 0.05 * torch.sin(phase + 0.3))
        p_bp_b = p_bp_b_base * (1.0 + 0.05 * torch.cos(phase + 0.1))
    else:
        nucp_ap_a = 0.03 + 0.01 * torch.cos(phase)
        p_ap_a = 0.05 + 0.01 * torch.sin(phase + 0.2)
        stat5a = 1.20 + 0.10 * torch.cos(phase) + 0.08 * torch.exp(-((x - 0.25) ** 2 + (y - 0.25) ** 2 + (z - 0.25) ** 2) / 0.03)
        p_ap_b = 0.04 + 0.01 * torch.sin(phase + 0.4)
        nucp_ap_b = 0.03 + 0.01 * torch.cos(phase + 0.6)
        stat5b = 0.95 + 0.08 * torch.cos(phase + 0.5) + 0.06 * torch.exp(-((x - 0.70) ** 2 + (y - 0.65) ** 2 + (z - 0.70) ** 2) / 0.04)
        nucp_bp_b = 0.02 + 0.01 * torch.sin(phase + 0.3)
        p_bp_b = 0.04 + 0.01 * torch.cos(phase + 0.1)
    state = torch.stack(
        [
            nucp_ap_a,
            p_ap_a,
            stat5a,
            p_ap_b,
            nucp_ap_b,
            stat5b,
            nucp_bp_b,
            p_bp_b,
        ],
        dim=0,
    )
    return state.clamp_min(1e-6).unsqueeze(0)


def reaction_terms(cfg: Config, state: torch.Tensor, physical_parameter_model: LearnablePDECoefficients | None = None) -> torch.Tensor:
    rates = (
        physical_parameter_model.current_rates().to(device=state.device, dtype=state.dtype)
        if physical_parameter_model is not None
        else torch.tensor(
            [
                cfg.k_aa_dim,
                cfg.k_ab_dim,
                cfg.k_bb_dim,
                cfg.k_aa_imp,
                cfg.k_ab_imp,
                cfg.k_bb_imp,
                cfg.k_aa_rel,
                cfg.k_ab_rel,
                cfg.k_bb_rel,
            ],
            device=state.device,
            dtype=state.dtype,
        )
    )
    nucp_ap_a = state[:, 0:1]
    p_ap_a = state[:, 1:2]
    stat5a = state[:, 2:3]
    p_ap_b = state[:, 3:4]
    nucp_ap_b = state[:, 4:5]
    stat5b = state[:, 5:6]
    nucp_bp_b = state[:, 6:7]
    p_bp_b = state[:, 7:8]

    r1 = rates[0] * stat5a.square()
    r2 = rates[1] * stat5a * stat5b
    r3 = rates[2] * stat5b.square()
    r4 = rates[3] * p_ap_a
    r5 = rates[4] * p_ap_b
    r6 = rates[5] * p_bp_b
    r7 = rates[6] * nucp_ap_a
    r8 = rates[7] * nucp_ap_b
    r9 = rates[8] * nucp_bp_b

    return torch.cat(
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
        dim=1,
    )


def characteristic_scale(cfg: Config, initial_state: torch.Tensor) -> torch.Tensor:
    return initial_state.mean(dim=(-1, -2, -3), keepdim=True).clamp_min(cfg.residual_floor)


def safe_formula_eval(node: ast.AST, env: dict[str, torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
    if isinstance(node, ast.Expression):
        return safe_formula_eval(node.body, env, reference)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise KeyError(f"Unknown symbol in observable formula: {node.id}")
        return env[node.id]
    if isinstance(node, ast.Constant):
        return torch.as_tensor(float(node.value), dtype=reference.dtype, device=reference.device)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -safe_formula_eval(node.operand, env, reference)
    if isinstance(node, ast.BinOp):
        left = safe_formula_eval(node.left, env, reference)
        right = safe_formula_eval(node.right, env, reference)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            right_safe = torch.where(right >= 0.0, right.clamp_min(1e-6), right.clamp_max(-1e-6))
            return left / right_safe
    raise TypeError(f"Unsupported observable expression node: {ast.dump(node)}")


def experiment_time_key(value: float) -> str:
    return f"{float(value):.8f}"


def load_experiment_component(data_path: Path, observable_path: Path, observable_group: str, observable_cap: float) -> ExperimentalComponent:
    if not data_path.exists():
        raise FileNotFoundError(f"Experiment data CSV not found: {data_path}")
    if not observable_path.exists():
        raise FileNotFoundError(f"Experiment observable CSV not found: {observable_path}")
    with data_path.open() as f:
        data_rows = list(csv.DictReader(f))
    if not data_rows:
        raise ValueError(f"Experiment data CSV is empty: {data_path}")
    observable_ids = [key for key in data_rows[0].keys() if key not in {"time_minutes", "time_normalized"} and not key.endswith("_sigma")]
    times = torch.tensor([float(row["time_minutes"]) for row in data_rows], dtype=torch.float32)
    measurements = torch.tensor([[float(row[obs_id]) for obs_id in observable_ids] for row in data_rows], dtype=torch.float32)
    sigmas = torch.tensor([[float(row[f"{obs_id}_sigma"]) for obs_id in observable_ids] for row in data_rows], dtype=torch.float32)
    with observable_path.open() as f:
        observable_rows = list(csv.DictReader(f))
    if not observable_rows:
        raise ValueError(f"Experiment observable CSV is empty: {observable_path}")
    formula_strings = {row["observable_id"]: row["observable_formula"] for row in observable_rows}
    formula_trees = {observable_id: ast.parse(formula, mode="eval") for observable_id, formula in formula_strings.items()}
    fixed_parameters = {
        key: float(observable_rows[0][key])
        for key in observable_rows[0].keys()
        if key not in {"observable_id", "observable_formula", "noise_parameter", "observable_transformation", "noise_distribution"}
        and observable_rows[0][key] != ""
    }
    return ExperimentalComponent(
        times=times,
        measurements=measurements,
        sigmas=sigmas.clamp_min(1e-6),
        observable_ids=observable_ids,
        formula_strings=formula_strings,
        formula_trees=formula_trees,
        fixed_parameters=fixed_parameters,
        observable_group=observable_group,
        observable_cap=float(observable_cap),
    )


def merge_experiment_components(components: list[ExperimentalComponent]) -> ExperimentalDataset:
    all_time_keys: dict[str, float] = {}
    observable_ids: list[str] = []
    observable_groups: list[str] = []
    observable_caps: list[float] = []
    formula_strings: dict[str, str] = {}
    formula_trees: dict[str, ast.AST] = {}
    fixed_parameters: dict[str, float] = {}
    for component in components:
        for time_value in component.times.tolist():
            all_time_keys[experiment_time_key(time_value)] = float(time_value)
        for observable_id in component.observable_ids:
            if observable_id in formula_strings:
                raise ValueError(f"Duplicate experiment observable id across datasets: {observable_id}")
            observable_ids.append(observable_id)
            observable_groups.append(component.observable_group)
            observable_caps.append(component.observable_cap)
            formula_strings[observable_id] = component.formula_strings[observable_id]
            formula_trees[observable_id] = component.formula_trees[observable_id]
        for key, value in component.fixed_parameters.items():
            if key in fixed_parameters and not math.isclose(fixed_parameters[key], value, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Conflicting fixed observable parameter '{key}' across experiment datasets.")
            fixed_parameters[key] = value
    merged_times_list = sorted(all_time_keys.values())
    merged_times = torch.tensor(merged_times_list, dtype=torch.float32)
    measurements = torch.zeros((len(merged_times_list), len(observable_ids)), dtype=torch.float32)
    sigmas = torch.ones((len(merged_times_list), len(observable_ids)), dtype=torch.float32)
    observed_mask = torch.zeros((len(merged_times_list), len(observable_ids)), dtype=torch.bool)
    time_index = {experiment_time_key(time_value): idx for idx, time_value in enumerate(merged_times_list)}
    observable_index = {observable_id: idx for idx, observable_id in enumerate(observable_ids)}
    for component in components:
        for row_idx, time_value in enumerate(component.times.tolist()):
            merged_row_idx = time_index[experiment_time_key(time_value)]
            for component_obs_idx, observable_id in enumerate(component.observable_ids):
                merged_obs_idx = observable_index[observable_id]
                measurements[merged_row_idx, merged_obs_idx] = component.measurements[row_idx, component_obs_idx]
                sigmas[merged_row_idx, merged_obs_idx] = component.sigmas[row_idx, component_obs_idx]
                observed_mask[merged_row_idx, merged_obs_idx] = True
    return ExperimentalDataset(
        times=merged_times,
        measurements=measurements,
        sigmas=sigmas.clamp_min(1e-6),
        observed_mask=observed_mask,
        observable_ids=observable_ids,
        observable_groups=observable_groups,
        observable_caps=observable_caps,
        formula_strings=formula_strings,
        formula_trees=formula_trees,
        fixed_parameters=fixed_parameters,
    )


def load_experiment_dataset(cfg: Config) -> ExperimentalDataset | None:
    if cfg.experiment_weight <= 0.0:
        return None
    components = [
        load_experiment_component(Path(cfg.experiment_data_csv), Path(cfg.experiment_observable_csv), "relative", cfg.experiment_observable_cap)
    ]
    if cfg.experiment_absolute_data_csv or cfg.experiment_absolute_observable_csv:
        if not cfg.experiment_absolute_data_csv or not cfg.experiment_absolute_observable_csv:
            raise ValueError("Absolute abundance experiment support requires both --experiment-absolute-data-csv and --experiment-absolute-observable-csv.")
        components.append(
            load_experiment_component(
                Path(cfg.experiment_absolute_data_csv),
                Path(cfg.experiment_absolute_observable_csv),
                "absolute",
                cfg.experiment_absolute_observable_cap,
            )
        )
    return merge_experiment_components(components)


def finalize_time_configuration(cfg: Config, experiment: ExperimentalDataset | None) -> None:
    if experiment is not None:
        cfg.eval_times = tuple(float(item) for item in experiment.times.tolist())
    cfg.time_horizon = max(max(cfg.eval_times), 1.0)


def evaluate_experimental_observables(mean_traj: torch.Tensor, experiment: ExperimentalDataset) -> torch.Tensor:
    env = {name: mean_traj[:, idx] for idx, name in enumerate(SPECIES)}
    reference = mean_traj[:, 0]
    for key, value in experiment.fixed_parameters.items():
        env[key] = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    predictions = []
    for observable_id in experiment.observable_ids:
        predictions.append(safe_formula_eval(experiment.formula_trees[observable_id], env, reference))
    prediction_tensor = torch.stack(predictions, dim=1)
    cap_tensor = torch.tensor(experiment.observable_caps, device=prediction_tensor.device, dtype=prediction_tensor.dtype).view(1, -1)
    return torch.minimum(prediction_tensor.clamp_min(0.0), cap_tensor)


def predict_mean_trajectory(cfg: Config, model: nn.Module, initial_state: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, times: list[float] | tuple[float, ...]) -> torch.Tensor:
    means = []
    for t_eval in times:
        t_grid = torch.full_like(x, float(t_eval))
        raw_out = model(build_pinn_input(cfg, x, y, z, t_grid))
        state = decode_state(raw_out, cfg, initial_state, t_grid)
        means.append(state.mean(dim=(-1, -2, -3)).squeeze(0))
    return torch.stack(means, dim=0)


def sample_training_times(cfg: Config, experiment: ExperimentalDataset | None, device: str) -> torch.Tensor:
    horizon = max(cfg.time_horizon, 1e-8)
    if experiment is None or cfg.time_sampling_strategy == "uniform":
        return horizon * torch.rand(cfg.time_batch, device=device)
    batches = []
    remaining = cfg.time_batch
    observed_times = experiment.times.to(device=device, dtype=torch.float32)
    if cfg.time_sampling_strategy in {"hybrid", "observation"} and remaining > 0:
        observation_count = min(remaining, max(1, int(round(cfg.time_batch * cfg.observation_time_fraction))))
        early_observed = observed_times[observed_times <= float(cfg.experiment_early_time_end)]
        early_observation_count = min(observation_count, int(round(observation_count * max(cfg.early_observation_fraction, 0.0))))
        sampled_batches = []
        if early_observation_count > 0 and early_observed.numel() > 0:
            early_indices = torch.randint(low=0, high=early_observed.numel(), size=(early_observation_count,), device=device)
            sampled_batches.append(early_observed[early_indices])
        remaining_observation_count = observation_count - sum(batch.numel() for batch in sampled_batches)
        if remaining_observation_count > 0:
            indices = torch.randint(low=0, high=observed_times.numel(), size=(remaining_observation_count,), device=device)
            sampled_batches.append(observed_times[indices])
        sampled_observation_times = torch.cat(sampled_batches, dim=0) if sampled_batches else observed_times[:0]
        jitter_scale = max(cfg.observation_time_jitter, 0.0) * horizon
        if jitter_scale > 0.0:
            sampled_observation_times = sampled_observation_times + jitter_scale * torch.randn_like(sampled_observation_times)
        batches.append(sampled_observation_times.clamp(0.0, horizon))
        remaining -= observation_count
    if cfg.time_sampling_strategy in {"hybrid", "early"} and remaining > 0:
        early_count = min(remaining, int(round(cfg.time_batch * cfg.early_time_fraction)))
        if early_count > 0:
            early_horizon = max(cfg.early_time_horizon_fraction, 1e-6) * horizon
            batches.append(early_horizon * torch.rand(early_count, device=device))
            remaining -= early_count
    if remaining > 0:
        batches.append(horizon * torch.rand(remaining, device=device))
    samples = torch.cat(batches, dim=0)
    permutation = torch.randperm(samples.numel(), device=device)
    return samples[permutation][: cfg.time_batch]


def observable_weight_vector(cfg: Config, experiment: ExperimentalDataset, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    focus_ids = set(cfg.experiment_focus_observables)
    weights = []
    for observable_id, observable_group in zip(experiment.observable_ids, experiment.observable_groups):
        weight = cfg.experiment_absolute_multiplier if observable_group == "absolute" else 1.0
        if observable_id in focus_ids:
            weight *= cfg.experiment_focus_multiplier
        weights.append(weight)
    return torch.tensor(weights, device=device, dtype=dtype).view(1, -1)


def experiment_time_weight_vector(cfg: Config, times: torch.Tensor, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    weights = torch.ones_like(times, device=device, dtype=dtype)
    aligned_times = times.to(device=device, dtype=dtype)
    if cfg.experiment_early_time_multiplier > 1.0:
        early_mask = aligned_times <= float(cfg.experiment_early_time_end)
        weights = torch.where(early_mask, weights * float(cfg.experiment_early_time_multiplier), weights)
    if cfg.experiment_late_time_multiplier > 1.0:
        late_mask = aligned_times >= float(cfg.experiment_late_time_start)
        weights = torch.where(late_mask, weights * float(cfg.experiment_late_time_multiplier), weights)
    return weights.view(-1, 1)


def weighted_smooth_l1_zero(residual: torch.Tensor, weights: torch.Tensor, beta: float) -> torch.Tensor:
    per_entry_loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=beta, reduction="none")
    weighted_loss = per_entry_loss * weights
    return weighted_loss.sum() / weights.sum().clamp_min(1e-6)


def focused_peak_losses(cfg: Config, predicted_observables: torch.Tensor, measurements: torch.Tensor, sigmas: torch.Tensor, experiment: ExperimentalDataset) -> tuple[torch.Tensor, torch.Tensor]:
    focus_ids = set(cfg.experiment_focus_observables)
    zero = predicted_observables.new_zeros(())
    peak_terms = []
    window_terms = []
    peak_weights = []
    window_weights = []
    for observable_idx, observable_id in enumerate(experiment.observable_ids):
        if observable_id not in focus_ids:
            continue
        observed_mask = experiment.observed_mask[:, observable_idx].to(device=predicted_observables.device)
        if int(observed_mask.sum().item()) < 1:
            continue
        observable_weight = cfg.experiment_absolute_multiplier if experiment.observable_groups[observable_idx] == "absolute" else 1.0
        target_series = measurements[observed_mask, observable_idx]
        pred_series = predicted_observables[observed_mask, observable_idx]
        sigma_series = sigmas[observed_mask, observable_idx]
        peak_idx = int(torch.argmax(target_series).item())
        peak_sigma = sigma_series[peak_idx].clamp_min(1e-6)
        anchor_residual = (pred_series[peak_idx] - target_series[peak_idx]) / peak_sigma
        peak_terms.append(F.smooth_l1_loss(anchor_residual.view(1), torch.zeros(1, device=predicted_observables.device, dtype=predicted_observables.dtype), beta=cfg.experiment_huber_beta, reduction="mean"))
        peak_weights.append(observable_weight)
        peak_height_residual = (pred_series.max() - target_series[peak_idx]) / peak_sigma
        peak_terms.append(F.smooth_l1_loss(peak_height_residual.view(1), torch.zeros(1, device=predicted_observables.device, dtype=predicted_observables.dtype), beta=cfg.experiment_huber_beta, reduction="mean"))
        peak_weights.append(observable_weight)
        window_start = max(0, peak_idx - cfg.experiment_peak_window_radius)
        window_end = min(target_series.shape[0], peak_idx + cfg.experiment_peak_window_radius + 1)
        window_residual = (pred_series[window_start:window_end] - target_series[window_start:window_end]) / sigma_series[window_start:window_end]
        window_terms.append(F.smooth_l1_loss(window_residual, torch.zeros_like(window_residual), beta=cfg.experiment_huber_beta, reduction="mean"))
        window_weights.append(observable_weight)
    if peak_terms:
        peak_weight_tensor = torch.tensor(peak_weights, device=predicted_observables.device, dtype=predicted_observables.dtype)
        peak_loss = (torch.stack(peak_terms) * peak_weight_tensor).sum() / peak_weight_tensor.sum().clamp_min(1e-6)
    else:
        peak_loss = zero
    if window_terms:
        window_weight_tensor = torch.tensor(window_weights, device=predicted_observables.device, dtype=predicted_observables.dtype)
        window_loss = (torch.stack(window_terms) * window_weight_tensor).sum() / window_weight_tensor.sum().clamp_min(1e-6)
    else:
        window_loss = zero
    return peak_loss, window_loss


def experimental_trend_loss(cfg: Config, predicted_observables: torch.Tensor, measurements: torch.Tensor, sigmas: torch.Tensor, experiment: ExperimentalDataset) -> torch.Tensor:
    if predicted_observables.shape[0] < 2 or cfg.experiment_trend_weight <= 0.0:
        return predicted_observables.new_zeros(())
    residual_blocks = []
    weight_blocks = []
    time_axis = experiment.times.to(device=predicted_observables.device, dtype=predicted_observables.dtype)
    for observable_idx in range(len(experiment.observable_ids)):
        observed_mask = experiment.observed_mask[:, observable_idx].to(device=predicted_observables.device)
        if int(observed_mask.sum().item()) < 2:
            continue
        obs_times = time_axis[observed_mask]
        obs_pred = predicted_observables[observed_mask, observable_idx]
        obs_meas = measurements[observed_mask, observable_idx]
        obs_sigmas = sigmas[observed_mask, observable_idx]
        delta_t = (obs_times[1:] - obs_times[:-1]).clamp_min(1e-6).unsqueeze(1)
        predicted_slope = (obs_pred[1:] - obs_pred[:-1]).unsqueeze(1) / delta_t
        measurement_slope = (obs_meas[1:] - obs_meas[:-1]).unsqueeze(1) / delta_t
        sigma_slope = torch.sqrt(obs_sigmas[1:].square() + obs_sigmas[:-1].square()).unsqueeze(1) / delta_t
        residual_blocks.append((predicted_slope - measurement_slope) / sigma_slope.clamp_min(1e-6))
        interval_times = 0.5 * (obs_times[1:] + obs_times[:-1])
        interval_weights = experiment_time_weight_vector(cfg, interval_times, predicted_observables.device, predicted_observables.dtype)
        observable_weight = observable_weight_vector(cfg, experiment, predicted_observables.device, predicted_observables.dtype)[:, observable_idx:observable_idx + 1]
        weight_blocks.append(interval_weights * observable_weight)
    if not residual_blocks:
        return predicted_observables.new_zeros(())
    return weighted_smooth_l1_zero(torch.cat(residual_blocks, dim=0), torch.cat(weight_blocks, dim=0), cfg.experiment_huber_beta)


def experimental_decay_loss(cfg: Config, predicted_observables: torch.Tensor, measurements: torch.Tensor, sigmas: torch.Tensor, experiment: ExperimentalDataset) -> torch.Tensor:
    if predicted_observables.shape[0] < 2 or cfg.experiment_decay_weight <= 0.0:
        return predicted_observables.new_zeros(())
    focus_ids = set(cfg.experiment_focus_observables)
    residual_blocks = []
    weight_blocks = []
    time_axis = experiment.times.to(device=predicted_observables.device, dtype=predicted_observables.dtype)
    for observable_idx, observable_id in enumerate(experiment.observable_ids):
        if observable_id not in focus_ids:
            continue
        observed_mask = experiment.observed_mask[:, observable_idx].to(device=predicted_observables.device)
        if int(observed_mask.sum().item()) < 2:
            continue
        obs_times = time_axis[observed_mask]
        obs_pred = predicted_observables[observed_mask, observable_idx]
        obs_meas = measurements[observed_mask, observable_idx]
        obs_sigmas = sigmas[observed_mask, observable_idx]
        delta_t = (obs_times[1:] - obs_times[:-1]).clamp_min(1e-6).unsqueeze(1)
        predicted_slope = (obs_pred[1:] - obs_pred[:-1]).unsqueeze(1) / delta_t
        measurement_slope = (obs_meas[1:] - obs_meas[:-1]).unsqueeze(1) / delta_t
        sigma_slope = torch.sqrt(obs_sigmas[1:].square() + obs_sigmas[:-1].square()).unsqueeze(1) / delta_t
        interval_times = 0.5 * (obs_times[1:] + obs_times[:-1])
        late_mask = (interval_times >= float(cfg.experiment_late_time_start)).to(dtype=predicted_observables.dtype).view(-1, 1)
        negative_slope_mask = (measurement_slope < 0.0).to(dtype=predicted_observables.dtype)
        combined_mask = late_mask * negative_slope_mask
        if combined_mask.sum().item() <= 0.0:
            continue
        residual_blocks.append((predicted_slope - measurement_slope) / sigma_slope.clamp_min(1e-6))
        time_weights = experiment_time_weight_vector(cfg, interval_times, predicted_observables.device, predicted_observables.dtype)
        observable_weight = observable_weight_vector(cfg, experiment, predicted_observables.device, predicted_observables.dtype)[:, observable_idx:observable_idx + 1]
        weight_blocks.append(combined_mask * time_weights * observable_weight)
    if not residual_blocks:
        return predicted_observables.new_zeros(())
    return weighted_smooth_l1_zero(torch.cat(residual_blocks, dim=0), torch.cat(weight_blocks, dim=0), cfg.experiment_huber_beta)


def state_time_derivative(state: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    derivatives = []
    for idx in range(state.shape[1]):
        du_dt = torch.autograd.grad(state[:, idx:idx + 1], t_grid, grad_outputs=torch.ones_like(state[:, idx:idx + 1]), create_graph=True)[0]
        derivatives.append(du_dt.unsqueeze(0).unsqueeze(0))
    return torch.cat(derivatives, dim=1)


def smooth_cap(value: torch.Tensor, cap: float) -> torch.Tensor:
    if cap <= 0.0:
        return value
    return cap * torch.log1p(value / cap)


def residual_loss(cfg: Config, model: nn.Module, physical_parameter_model: LearnablePDECoefficients | None, initial_state: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, t_val: float) -> torch.Tensor:
    t_grid = torch.full_like(x, t_val, requires_grad=True)
    raw_out = model(build_pinn_input(cfg, x, y, z, t_grid))
    state = decode_state(raw_out, cfg, initial_state, t_grid)
    du_dt = state_time_derivative(state, t_grid)
    lap = spectral_laplacian(state)
    reaction = reaction_terms(cfg, state, physical_parameter_model)
    residual = du_dt - (diffusion_tensor(cfg, state.device, physical_parameter_model) * lap + reaction)
    residual = residual / characteristic_scale(cfg, initial_state)
    base_loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=cfg.pde_huber_beta, reduction="mean")
    return smooth_cap(base_loss, cfg.pde_soft_cap)


def initial_condition_loss(cfg: Config, model: nn.Module, initial_state: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    t_grid = torch.zeros_like(x)
    raw_out = model(build_pinn_input(cfg, x, y, z, t_grid))
    state = decode_state(raw_out, cfg, initial_state, t_grid)
    return F.mse_loss(state, initial_state)


def boehm_trajectory_loss(cfg: Config, model: nn.Module, initial_state: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, boehm_target: torch.Tensor) -> torch.Tensor:
    integral_traj = predict_mean_trajectory(cfg, model, initial_state, x, y, z, cfg.eval_times)
    target = boehm_target.to(device=integral_traj.device, dtype=integral_traj.dtype)
    if cfg.boehm_loss_mode == "strict_relative_l2":
        denominator = target.square().clamp_min(cfg.boehm_relative_epsilon)
        return torch.mean((integral_traj - target).square() / denominator)
    return F.mse_loss(integral_traj, target)


def experimental_data_loss(cfg: Config, model: nn.Module, initial_state: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, experiment: ExperimentalDataset) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean_traj = predict_mean_trajectory(cfg, model, initial_state, x, y, z, tuple(float(t) for t in experiment.times.tolist()))
    predicted_observables = evaluate_experimental_observables(mean_traj, experiment)
    measurements = experiment.measurements.to(device=predicted_observables.device, dtype=predicted_observables.dtype)
    sigmas = experiment.sigmas.to(device=predicted_observables.device, dtype=predicted_observables.dtype)
    observed_mask = experiment.observed_mask.to(device=predicted_observables.device, dtype=predicted_observables.dtype)
    normalized_residual = torch.where(observed_mask > 0.0, (predicted_observables - measurements) / sigmas, torch.zeros_like(predicted_observables))
    observable_weights = observable_weight_vector(cfg, experiment, predicted_observables.device, predicted_observables.dtype)
    time_weights = experiment_time_weight_vector(cfg, experiment.times, predicted_observables.device, predicted_observables.dtype)
    pointwise_loss = weighted_smooth_l1_zero(normalized_residual, time_weights * observable_weights * observed_mask, cfg.experiment_huber_beta)
    peak_loss, peak_window_loss = focused_peak_losses(cfg, predicted_observables, measurements, sigmas, experiment)
    trend_loss = experimental_trend_loss(cfg, predicted_observables, measurements, sigmas, experiment)
    decay_loss = experimental_decay_loss(cfg, predicted_observables, measurements, sigmas, experiment)
    total_loss = pointwise_loss + cfg.experiment_peak_weight * peak_loss + cfg.experiment_peak_window_weight * peak_window_loss + cfg.experiment_trend_weight * trend_loss + cfg.experiment_decay_weight * decay_loss
    return total_loss, pointwise_loss, peak_loss, peak_window_loss, trend_loss, decay_loss, mean_traj


def rk4_step(cfg: Config, state: torch.Tensor, dt: float, physical_parameter_model: LearnablePDECoefficients | None) -> torch.Tensor:
    def rhs(cur_state: torch.Tensor) -> torch.Tensor:
        return reaction_terms(cfg, cur_state.unsqueeze(0), physical_parameter_model).squeeze(0)
    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    return (state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0).clamp_min(1e-6)


def solve_ode(cfg: Config, initial_state: torch.Tensor, physical_parameter_model: LearnablePDECoefficients | None = None) -> torch.Tensor:
    solver_device = initial_state.device
    x_ref = torch.linspace(0.0, 1.0, 2048, device=solver_device)
    xx, yy, zz = torch.meshgrid(x_ref, x_ref[:1], x_ref[:1], indexing="ij")
    if initial_state.ndim == 5:
        initial_mean = initial_state.mean(dim=(-1, -2, -3)).squeeze(0)
    else:
        reference_state = initial_conditions(cfg, xx, yy, zz)
        initial_mean = reference_state.mean(dim=(-1, -2, -3)).squeeze(0)
    trajectory = []
    state = initial_mean.clone()
    current_t = 0.0
    for target_t in cfg.eval_times:
        target_t = float(target_t)
        while current_t + 1e-12 < target_t:
            step = min(cfg.ode_dt, target_t - current_t)
            state = rk4_step(cfg, state, step, physical_parameter_model)
            current_t += step
        trajectory.append(state.unsqueeze(0))
    return torch.cat(trajectory, dim=0)


def evaluate_pinn(cfg: Config, model: nn.Module, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, initial_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    snapshots = []
    with torch.no_grad():
        for t_eval in cfg.eval_times:
            t_grid = torch.full_like(x, float(t_eval))
            raw_out = model(build_pinn_input(cfg, x, y, z, t_grid))
            state = decode_state(raw_out, cfg, initial_state, t_grid)
            snapshots.append(state.unsqueeze(0))
    field = torch.cat(snapshots, dim=0).cpu()
    mean_traj = field.mean(dim=(-1, -2, -3)).squeeze(1)
    return field, mean_traj


def train_pinn(
    cfg: Config,
    experiment: ExperimentalDataset | None = None,
    *,
    model_override: nn.Module | None = None,
    physical_parameter_model_override: LearnablePDECoefficients | None = None,
    reference_initial_state_override: torch.Tensor | None = None,
    boehm_target_override: torch.Tensor | None = None,
    freeze_physical_parameter_model: bool = False,
):
    device = cfg.device
    x, y, z = make_grid(cfg, device)
    if cfg.learn_initial_state and reference_initial_state_override is not None:
        raise ValueError("learn_initial_state cannot be combined with reference_initial_state_override.")
    reference_initial_state = (
        initial_conditions(cfg, x, y, z)
        if reference_initial_state_override is None
        else reference_initial_state_override.to(device=device, dtype=torch.float32)
    )
    initial_state_model = LearnableInitialState(cfg, reference_initial_state).to(device) if cfg.learn_initial_state else None
    if physical_parameter_model_override is not None:
        physical_parameter_model = physical_parameter_model_override.to(device)
    else:
        physical_parameter_model = LearnablePDECoefficients(cfg).to(device) if cfg.learn_pde_coefficients else None
    model = model_override.to(device) if model_override is not None else build_pinn_model(cfg, device)
    if freeze_physical_parameter_model and physical_parameter_model is not None:
        physical_parameter_model.requires_grad_(False)
    boehm_target = None
    if boehm_target_override is not None:
        boehm_target = boehm_target_override.to(device=device, dtype=torch.float32)
    elif cfg.boehm_weight > 0.0 and initial_state_model is None and physical_parameter_model is None:
        boehm_target = solve_ode(cfg, reference_initial_state, physical_parameter_model).detach().to(device)
    params = list(model.parameters())
    if initial_state_model is not None:
        params += list(initial_state_model.parameters())
    if physical_parameter_model is not None and not freeze_physical_parameter_model:
        params += list(physical_parameter_model.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = []
    for step in range(cfg.steps):
        optimizer.zero_grad()
        current_initial_state = initial_state_model() if initial_state_model is not None else reference_initial_state
        current_boehm_target = boehm_target
        if cfg.boehm_weight > 0.0 and current_boehm_target is None:
            current_boehm_target = solve_ode(cfg, current_initial_state, physical_parameter_model)
        t_samples = sample_training_times(cfg, experiment, device)
        pde_weight = cfg.pde_weight * min(1.0, float(step + 1) / float(max(cfg.pde_warmup_steps, 1))) if cfg.pde_warmup_steps > 0 else cfg.pde_weight
        pde_terms = [residual_loss(cfg, model, physical_parameter_model, current_initial_state, x, y, z, float(t_sample.item())) for t_sample in t_samples]
        pde_loss = torch.stack(pde_terms).mean() if pde_terms else torch.zeros((), device=device)
        ic_loss = initial_condition_loss(cfg, model, current_initial_state, x, y, z)
        ode_loss = boehm_trajectory_loss(cfg, model, current_initial_state, x, y, z, current_boehm_target) if current_boehm_target is not None else torch.zeros((), device=device)
        if experiment is not None:
            data_loss, data_pointwise, data_peak, data_peak_window, data_trend, data_decay, _ = experimental_data_loss(cfg, model, current_initial_state, x, y, z, experiment)
        else:
            zero = torch.zeros((), device=device)
            data_loss = data_pointwise = data_peak = data_peak_window = data_trend = data_decay = zero
        coeff_reg = physical_parameter_model.regularization() if physical_parameter_model is not None else torch.zeros((), device=device)
        init_reg = initial_state_model.regularization() if initial_state_model is not None else torch.zeros((), device=device)
        total_loss = pde_weight * pde_loss + cfg.ic_weight * ic_loss + cfg.boehm_weight * ode_loss + cfg.experiment_weight * data_loss + cfg.pde_coefficient_reg_weight * coeff_reg + cfg.initial_state_reg_weight * init_reg
        total_loss.backward()
        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(params, max_norm=cfg.grad_clip)
        optimizer.step()
        history.append((step, total_loss.item(), pde_loss.item(), ic_loss.item(), ode_loss.item(), data_loss.item(), data_pointwise.item(), data_peak.item(), data_peak_window.item(), data_trend.item(), data_decay.item(), coeff_reg.item(), init_reg.item(), pde_weight))
        if step == 0 or (step + 1) % 20 == 0 or step + 1 == cfg.steps:
            print(
                f"step={step:04d} loss={total_loss.item():.6f} pde={pde_loss.item():.6f} ic={ic_loss.item():.6f} "
                f"ode={ode_loss.item():.6f} data={data_loss.item():.6f} data_pt={data_pointwise.item():.6f} "
                f"data_peak={data_peak.item():.6f} data_win={data_peak_window.item():.6f} data_trend={data_trend.item():.6f} "
                f"data_decay={data_decay.item():.6f} coeff_reg={coeff_reg.item():.6f} init_reg={init_reg.item():.6f} pde_w={pde_weight:.4f}"
            )
    final_initial_state = (initial_state_model() if initial_state_model is not None else reference_initial_state).detach()
    if boehm_target_override is not None:
        ode_traj = boehm_target_override.detach().cpu()
    else:
        ode_traj = None if cfg.skip_ode_eval else solve_ode(cfg, final_initial_state, physical_parameter_model).detach().cpu()
    return model, physical_parameter_model, history, (x, y, z), final_initial_state.detach(), ode_traj


def rmse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((a - b) ** 2, dim=0))


def save_outputs(cfg: Config, physical_parameter_model: LearnablePDECoefficients | None, history, field: torch.Tensor, mean_traj: torch.Tensor, ode_traj: torch.Tensor | None, experiment: ExperimentalDataset | None = None):
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{cfg.output_tag}" if cfg.output_tag else ""
    csv_path = out_dir / f"stat5_rd_3d_8species_pinn_vs_ode{suffix}.csv"
    fig_path = out_dir / f"stat5_rd_3d_8species_pinn_vs_ode{suffix}.png"
    slice_path = out_dir / f"stat5_rd_3d_8species_pinn_slices{suffix}.png"
    report_path = out_dir / f"stat5_rd_3d_8species_pinn_report{suffix}.txt"
    loss_path = out_dir / f"stat5_rd_3d_8species_pinn_loss{suffix}.csv"
    experiment_csv_path = out_dir / f"stat5_rd_3d_8species_pinn_experiment_fit{suffix}.csv"
    experiment_fig_path = out_dir / f"stat5_rd_3d_8species_pinn_experiment_fit{suffix}.png"

    with loss_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "pde", "ic", "ode", "data", "data_pointwise", "data_peak", "data_peak_window", "data_trend", "data_decay", "coeff_reg", "initial_state_reg", "pde_weight"])
        for item in history:
            writer.writerow(item)

    if ode_traj is not None:
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            header = ["t"]
            for name in SPECIES:
                header.extend([f"{name}_pinn_mean", f"{name}_ode", f"{name}_diff"])
            writer.writerow(header)
            for idx, t_val in enumerate(cfg.eval_times):
                row = [f"{t_val:.6f}"]
                for sp_idx in range(len(SPECIES)):
                    pinn_val = mean_traj[idx, sp_idx].item()
                    ode_val = ode_traj[idx, sp_idx].item()
                    row.extend([f"{pinn_val:.10f}", f"{ode_val:.10f}", f"{(pinn_val - ode_val):.10f}"])
                writer.writerow(row)

        ncols = 2
        nrows = math.ceil(len(SPECIES) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.2 * nrows), sharex=True)
        axes = axes.ravel()
        time_axis = list(cfg.eval_times)
        for idx, name in enumerate(SPECIES):
            axes[idx].plot(time_axis, mean_traj[:, idx].numpy(), linewidth=2.0, label="PINN spatial mean")
            axes[idx].plot(time_axis, ode_traj[:, idx].numpy(), "--", linewidth=1.8, label="ODE")
            axes[idx].set_title(name)
            axes[idx].grid(True, alpha=0.3)
        for ax in axes[len(SPECIES):]:
            ax.axis("off")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(fig_path, dpi=160)
        plt.close(fig)

    mid_z = field.shape[-1] // 2
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    selected = [2, 5, 1, 7]
    final_field = field[-1, 0]
    for ax, sp_idx in zip(axes.ravel(), selected):
        image = ax.imshow(final_field[sp_idx, :, :, mid_z].numpy(), origin="lower", cmap="viridis")
        ax.set_title(f"t={cfg.eval_times[-1]:.2f}, z-mid, {SPECIES[sp_idx]}")
        fig.colorbar(image, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(slice_path, dpi=160)
    plt.close(fig)

    global_rmse = None
    per_species_rmse = None
    if ode_traj is not None:
        per_species_rmse = rmse(mean_traj, ode_traj)
        global_rmse = torch.sqrt(torch.mean((mean_traj - ode_traj) ** 2)).item()

    experiment_rmse = None
    if experiment is not None:
        experiment_predictions = evaluate_experimental_observables(mean_traj, experiment).detach().cpu()
        experiment_measurements = experiment.measurements.detach().cpu()
        experiment_sigmas = experiment.sigmas.detach().cpu()
        experiment_mask = experiment.observed_mask.detach().cpu().to(dtype=experiment_predictions.dtype)
        experiment_rmse = torch.sqrt(((experiment_predictions - experiment_measurements).square() * experiment_mask).sum(dim=0) / experiment_mask.sum(dim=0).clamp_min(1.0))
        with experiment_csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            header = ["t"]
            for observable_id in experiment.observable_ids:
                header.extend([f"{observable_id}_pred", f"{observable_id}_data", f"{observable_id}_sigma", f"{observable_id}_diff"])
            writer.writerow(header)
            for idx, time_value in enumerate(cfg.eval_times):
                row = [f"{time_value:.6f}"]
                for observable_idx in range(len(experiment.observable_ids)):
                    pred_val = experiment_predictions[idx, observable_idx].item()
                    if bool(experiment.observed_mask[idx, observable_idx].item()):
                        data_val = experiment_measurements[idx, observable_idx].item()
                        sigma_val = experiment_sigmas[idx, observable_idx].item()
                        row.extend([f"{pred_val:.10f}", f"{data_val:.10f}", f"{sigma_val:.10f}", f"{(pred_val - data_val):.10f}"])
                    else:
                        row.extend([f"{pred_val:.10f}", "", "", ""])
                writer.writerow(row)
        fig, axes = plt.subplots(len(experiment.observable_ids), 1, figsize=(9, 10), sharex=True)
        if len(experiment.observable_ids) == 1:
            axes = [axes]
        time_axis = list(cfg.eval_times)
        for idx, observable_id in enumerate(experiment.observable_ids):
            axes[idx].plot(time_axis, experiment_predictions[:, idx].numpy(), linewidth=2.0, label="PINN observable")
            observed_mask = experiment.observed_mask[:, idx].numpy().astype(bool)
            axes[idx].errorbar([time_axis[i] for i, flag in enumerate(observed_mask) if flag], experiment_measurements[observed_mask, idx].numpy(), yerr=experiment_sigmas[observed_mask, idx].numpy(), fmt="o", capsize=3, label="measurement")
            axes[idx].set_title(observable_id)
            axes[idx].grid(True, alpha=0.3)
        axes[0].legend()
        axes[-1].set_xlabel("t")
        fig.tight_layout()
        fig.savefig(experiment_fig_path, dpi=160)
        plt.close(fig)

    with report_path.open("w") as f:
        f.write("Strict 8-species 3D STAT5 reaction-diffusion PINN\n")
        f.write("No hidden RJ_active or SOCS states are included.\n\n")
        f.write(f"device = {cfg.device}\n")
        f.write(f"grid = ({cfg.nx}, {cfg.ny}, {cfg.nz})\n")
        f.write(f"pinn_backbone = {cfg.pinn_backbone}\n")
        f.write(f"steps = {cfg.steps}\n")
        f.write(f"ode_dt = {cfg.ode_dt}\n")
        f.write(f"pde_weight = {cfg.pde_weight}\n")
        f.write(f"ic_weight = {cfg.ic_weight}\n")
        f.write(f"boehm_weight = {cfg.boehm_weight}\n")
        f.write(f"experiment_weight = {cfg.experiment_weight}\n")
        if physical_parameter_model is not None:
            for name, value in physical_parameter_model.diffusion_dict().items():
                f.write(f"learned_diffusion({name}) = {value:.8f}\n")
            for name, value in physical_parameter_model.rate_dict().items():
                f.write(f"learned_rate({name}) = {value:.8f}\n")
        if global_rmse is not None and per_species_rmse is not None:
            f.write(f"global_rmse = {global_rmse:.8f}\n")
            for idx, name in enumerate(SPECIES):
                f.write(f"RMSE({name}) = {per_species_rmse[idx].item():.8f}\n")
        if experiment is not None and experiment_rmse is not None:
            for idx, observable_id in enumerate(experiment.observable_ids):
                f.write(f"RMSE_obs({observable_id}) = {experiment_rmse[idx].item():.8f}\n")

    return csv_path, fig_path, slice_path, report_path, loss_path, experiment_csv_path if experiment is not None else None, experiment_fig_path if experiment is not None else None, global_rmse, per_species_rmse, experiment_rmse


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Strict 8-species 3D STAT5 reaction-diffusion PINN.")
    default_experiment_dir = Path(__file__).resolve().parent / "external_data" / "petab_boehm2014"
    parser.add_argument("--pinn-backbone", type=str, choices=["lfno", "mlp"], default="mlp")
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--ny", type=int, default=16)
    parser.add_argument("--nz", type=int, default=16)
    parser.add_argument("--modes-x", type=int, default=8)
    parser.add_argument("--modes-y", type=int, default=8)
    parser.add_argument("--modes-z", type=int, default=8)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--time-batch", type=int, default=4)
    parser.add_argument("--time-batch-strategy", type=str, choices=["full", "sequential"], default="sequential")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ode-dt", type=float, default=0.25)
    parser.add_argument("--pde-weight", type=float, default=0.15)
    parser.add_argument("--ic-weight", type=float, default=1.0)
    parser.add_argument("--boehm-weight", type=float, default=0.0)
    parser.add_argument("--experiment-weight", type=float, default=0.0)
    parser.add_argument("--experiment-data-csv", type=str, default=str(default_experiment_dir / "boehm2014_experiment_observations.csv"))
    parser.add_argument("--experiment-observable-csv", type=str, default=str(default_experiment_dir / "boehm2014_observable_definitions.csv"))
    parser.add_argument("--experiment-absolute-data-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-observable-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-multiplier", type=float, default=1.0)
    parser.add_argument("--learn-initial-state", action="store_true")
    parser.add_argument("--initial-state-max-log-offset", type=float, default=14.0)
    parser.add_argument("--initial-state-reg-weight", type=float, default=1e-5)
    parser.add_argument("--learn-pde-coefficients", action="store_true")
    parser.add_argument("--pde-coefficient-reg-weight", type=float, default=1e-5)
    parser.add_argument("--diffusion-max-log-offset", type=float, default=2.0)
    parser.add_argument("--reaction-rate-max-log-offset", type=float, default=2.0)
    parser.add_argument("--skip-ode-eval", action="store_true")
    parser.add_argument("--output-tag", type=str, default="")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--experiment-focus-observables", type=str, default="pSTAT5A_rel,pSTAT5B_rel")
    parser.add_argument("--experiment-focus-multiplier", type=float, default=3.0)
    parser.add_argument("--experiment-peak-weight", type=float, default=2.0)
    parser.add_argument("--experiment-peak-window-weight", type=float, default=1.0)
    parser.add_argument("--experiment-trend-weight", type=float, default=0.0)
    parser.add_argument("--experiment-early-time-end", type=float, default=20.0)
    parser.add_argument("--experiment-early-time-multiplier", type=float, default=1.0)
    parser.add_argument("--experiment-late-time-start", type=float, default=30.0)
    parser.add_argument("--experiment-late-time-multiplier", type=float, default=1.0)
    parser.add_argument("--experiment-decay-weight", type=float, default=0.0)
    args = parser.parse_args()
    return Config(
        pinn_backbone=args.pinn_backbone,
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
        time_batch_strategy=args.time_batch_strategy,
        lr=args.lr,
        ode_dt=args.ode_dt,
        pde_weight=args.pde_weight,
        ic_weight=args.ic_weight,
        boehm_weight=args.boehm_weight,
        experiment_weight=args.experiment_weight,
        experiment_data_csv=args.experiment_data_csv,
        experiment_observable_csv=args.experiment_observable_csv,
        experiment_absolute_data_csv=args.experiment_absolute_data_csv,
        experiment_absolute_observable_csv=args.experiment_absolute_observable_csv,
        experiment_absolute_multiplier=args.experiment_absolute_multiplier,
        learn_initial_state=args.learn_initial_state,
        initial_state_max_log_offset=args.initial_state_max_log_offset,
        initial_state_reg_weight=args.initial_state_reg_weight,
        learn_pde_coefficients=args.learn_pde_coefficients,
        pde_coefficient_reg_weight=args.pde_coefficient_reg_weight,
        diffusion_max_log_offset=args.diffusion_max_log_offset,
        reaction_rate_max_log_offset=args.reaction_rate_max_log_offset,
        skip_ode_eval=args.skip_ode_eval,
        output_tag=args.output_tag,
        device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        experiment_focus_observables=parse_observable_list(args.experiment_focus_observables),
        experiment_focus_multiplier=args.experiment_focus_multiplier,
        experiment_peak_weight=args.experiment_peak_weight,
        experiment_peak_window_weight=args.experiment_peak_window_weight,
        experiment_trend_weight=args.experiment_trend_weight,
        experiment_early_time_end=args.experiment_early_time_end,
        experiment_early_time_multiplier=args.experiment_early_time_multiplier,
        experiment_late_time_start=args.experiment_late_time_start,
        experiment_late_time_multiplier=args.experiment_late_time_multiplier,
        experiment_decay_weight=args.experiment_decay_weight,
    )


def main() -> None:
    torch.manual_seed(42)
    cfg = parse_args()
    experiment = load_experiment_dataset(cfg)
    finalize_time_configuration(cfg, experiment)
    print("Strict 8-species 3D STAT5 reaction-diffusion PINN")
    print("No RJ_active or SOCS hidden states are used.")
    print(f"Using device: {cfg.device}")
    model, physical_parameter_model, history, coords, initial_state, ode_traj = train_pinn(cfg, experiment)
    field, mean_traj = evaluate_pinn(cfg, model, *coords, initial_state)
    results = save_outputs(cfg, physical_parameter_model, history, field, mean_traj, ode_traj, experiment)
    print(f"Report saved to: {results[3]}")
    if results[5] is not None:
        print(f"Experiment fit CSV saved to: {results[5]}")
        print(f"Experiment fit plot saved to: {results[6]}")


if __name__ == "__main__":
    main()
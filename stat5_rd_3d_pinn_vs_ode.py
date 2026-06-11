import argparse
import ast
import csv
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from scipy.integrate import solve_ivp
except ImportError:
    solve_ivp = None

from insulin_glucose_rd_lfno import LFNO3d, build_model_input, make_grid, spectral_laplacian


OBSERVABLE_SPECIES = [
    "nucpApA",
    "pApA",
    "STAT5A",
    "pApB",
    "nucpApB",
    "STAT5B",
    "nucpBpB",
    "pBpB",
]

HIDDEN_SPECIES = [
    "RJ_active",
    "SOCS",
]

SPECIES = OBSERVABLE_SPECIES + HIDDEN_SPECIES
NUM_OBSERVABLE_SPECIES = len(OBSERVABLE_SPECIES)


@dataclass
class Config:
    nx: int = 30
    ny: int = 30
    nz: int = 30
    pinn_backbone: str = "lfno"
    modes_x: int = 10
    modes_y: int = 10
    modes_z: int = 10
    width: int = 64
    depth: int = 4

    steps: int = 400
    lr: float = 2e-4
    pde_weight: float = 1.0
    ic_weight: float = 1.0
    boehm_weight: float = 5.0
    boehm_weight_nucpApA: float = 1.0
    boehm_weight_pApA: float = 1.0
    boehm_weight_STAT5A: float = 1.0
    boehm_weight_pApB: float = 1.0
    boehm_weight_nucpApB: float = 1.0
    boehm_weight_STAT5B: float = 1.0
    boehm_weight_nucpBpB: float = 1.0
    boehm_weight_pBpB: float = 1.0
    boehm_weight_RJ_active: float = 1.0
    boehm_weight_SOCS: float = 1.0
    boehm_loss_mode: str = "amplitude"
    boehm_relative_floor_scale: float = 0.05
    boehm_relative_epsilon: float = 1e-12
    boehm_supervision_species_count: int = len(SPECIES)
    ic_supervision_species_count: int = len(SPECIES)
    reaction_reg_weight: float = 1e-4
    reaction_residual_scale: float = 0.10
    reaction_import_residual_scale: float = 0.06
    reaction_export_residual_scale: float = 0.10
    reaction_homodimer_residual_scale: float = 0.08
    reaction_heterodimer_residual_scale: float = 0.12
    reaction_zero_residual_scale: float = 0.05
    reaction_ab_branch_multiplier: float = 1.0
    reaction_b_branch_multiplier: float = 1.0
    reaction_init_phos_aa_scale: float = 1.0
    reaction_init_phos_ab_scale: float = 1.0
    reaction_init_phos_bb_scale: float = 1.0
    reaction_init_imp_aa_scale: float = 1.0
    reaction_init_imp_ab_scale: float = 1.0
    reaction_init_imp_bb_scale: float = 1.0
    reaction_init_exp_aa_scale: float = 1.0
    reaction_init_exp_ab_scale: float = 1.0
    reaction_init_exp_bb_scale: float = 1.0
    reaction_init_epo_decay_scale: float = 1.0
    reaction_init_dephos_aa_scale: float = 1.0
    reaction_init_dephos_ab_scale: float = 1.0
    reaction_init_dephos_bb_scale: float = 1.0
    reaction_init_nuc_dephos_aa_scale: float = 1.0
    reaction_init_nuc_dephos_ab_scale: float = 1.0
    reaction_init_nuc_dephos_bb_scale: float = 1.0
    reaction_init_jak_activation_scale: float = 1.0
    reaction_init_jak_deactivation_scale: float = 1.0
    reaction_init_socs_induction_scale: float = 1.0
    reaction_init_socs_decay_scale: float = 1.0
    reaction_init_socs_inhibition_scale: float = 1.0
    reaction_anchor_weight: float = 0.0
    initial_state_anchor_weight: float = 0.0
    trajectory_anchor_weight: float = 0.0
    trajectory_anchor_csv: str = ""
    trajectory_anchor_all_species: bool = False
    trajectory_anchor_nucpApA_init: float = 0.0
    trajectory_anchor_pApA_init: float = 0.0
    trajectory_anchor_STAT5A_init: float = 1.0
    trajectory_anchor_pApB_init: float = 0.0
    trajectory_anchor_nucpApB_init: float = 0.0
    trajectory_anchor_STAT5B_init: float = 1.0
    trajectory_anchor_nucpBpB_init: float = 0.0
    trajectory_anchor_pBpB_init: float = 0.0
    initial_rj_active: float = 1.0
    initial_socs: float = 0.02
    time_batch: int = 4
    time_batch_strategy: str = "sequential"
    pde_huber_beta: float = 1.0
    pde_soft_cap: float = 25.0
    pde_warmup_steps: int = 120
    grad_clip: float = 0.5
    weight_decay: float = 1e-6
    max_log_deviation: float = 1.10
    state_density_parameterization: str = "log_perturbation"
    state_time_gate: str = "linear"
    state_time_gate_power: float = 1.0
    state_time_gate_beta: float = 1.0
    state_absolute_scale_floor: float = 1.0
    residual_floor: float = 0.05
    reaction_scale_floor: float = 1e-3
    learn_pde_coefficients: bool = False
    pde_coefficient_reg_weight: float = 1e-5
    diffusion_max_log_offset: float = 2.0
    reaction_rate_max_log_offset: float = 2.0
    ode_dt: float = 1e-3
    max_adaptive_dt: float = 1e-2
    max_relative_step: float = 0.02
    forward_state_floor: float = 1e-8
    forward_rhs_limit: float = 1e5
    forward_log_rate_cap: float = 50.0
    forward_mass_projection_clip: float = 4.0
    forward_min_substeps: int = 128
    forward_use_bdf_segments: bool = False
    forward_socs_cap_multiplier: float = 2.0
    forward_socs_min_cap_multiplier: float = 4.0
    forward_socs_cap_buffer: float = 1.25
    forward_socs_cap_relaxation: float = 0.5
    forward_weak_state_projection_strength: float = 0.0
    forward_weak_state_projection_buffer: float = 1.05
    enforce_observable_total_source_terms_only: bool = False

    eval_times: tuple[float, ...] = (0.0, 0.33, 0.67, 1.0)
    time_horizon: float = 1.0
    output_tag: str = ""
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    experiment_weight: float = 0.0
    experiment_data_csv: str = ""
    experiment_observable_csv: str = ""
    experiment_observable_cap: float = 100.0
    experiment_absolute_data_csv: str = ""
    experiment_absolute_observable_csv: str = ""
    experiment_absolute_observable_cap: float = 1e6
    experiment_absolute_multiplier: float = 1.0
    experiment_huber_beta: float = 5.0
    experiment_state_eps: float = 1e-4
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
    learn_initial_state: bool = False
    initial_state_max_log_offset: float = 12.0
    initial_state_reg_weight: float = 1e-4
    time_sampling_strategy: str = "hybrid"
    observation_time_fraction: float = 0.5
    early_observation_fraction: float = 0.0
    observation_time_jitter: float = 0.01
    early_time_fraction: float = 0.25
    early_time_horizon_fraction: float = 0.125
    skip_ode_eval: bool = False

    d_nucpApA: float = 0.001
    d_pApA: float = 0.010
    d_STAT5A: float = 0.030
    d_pApB: float = 0.012
    d_nucpApB: float = 0.001
    d_STAT5B: float = 0.028
    d_nucpBpB: float = 0.001
    d_pBpB: float = 0.010
    d_rj_active: float = 0.002
    d_socs: float = 0.002

    epo_degradation_baf3: float = 0.0269765368088175
    k_exp_hetero: float = 1.00097114635938e-5
    k_exp_homo: float = 0.0061723799618614
    k_imp_hetero: float = 0.0163701561812467
    k_imp_homo: float = 9.68076817909446e4
    k_phos: float = 1.57676469913504e4
    k_dephos_homo: float = 0.08
    k_dephos_hetero: float = 0.06
    k_nuc_dephos_homo: float = 0.12
    k_nuc_dephos_hetero: float = 0.10
    k_jak_activation: float = 1.50
    k_jak_deactivation: float = 0.20
    k_socs_induction: float = 2.00
    k_socs_decay: float = 0.08
    k_socs_inhibition: float = 0.80
    phos_prefactor: float = 1.25e-7
    total_stat5: float = 207.6
    ratio: float = 0.693
    phospho_papa_init_boost: float = 1.0
    phospho_papb_init_boost: float = 1.0
    phospho_pbpb_init_boost: float = 1.0
    phospho_bias_decay: float = 12.0
    phospho_bias_papa: float = 0.0
    phospho_bias_papb: float = 0.0
    phospho_bias_pbpb: float = 0.0

    residual_w_nucpApA: float = 1.0
    residual_w_pApA: float = 1.0
    residual_w_STAT5A: float = 1.0
    residual_w_pApB: float = 1.0
    residual_w_nucpApB: float = 1.0
    residual_w_STAT5B: float = 1.0
    residual_w_nucpBpB: float = 1.0
    residual_w_pBpB: float = 1.0
    residual_w_RJ_active: float = 1.0
    residual_w_SOCS: float = 1.0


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


def hidden_state_defaults(cfg: Config) -> dict[str, float]:
    return {
        "RJ_active": cfg.initial_rj_active,
        "SOCS": cfg.initial_socs,
    }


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
            "phos_aa",
            "phos_ab",
            "phos_bb",
            "imp_aa",
            "imp_ab",
            "imp_bb",
            "exp_aa",
            "exp_ab",
            "exp_bb",
            "epo_decay",
            "dephos_aa",
            "dephos_ab",
            "dephos_bb",
            "nuc_dephos_aa",
            "nuc_dephos_ab",
            "nuc_dephos_bb",
            "jak_activation",
            "jak_deactivation",
            "socs_induction",
            "socs_decay",
            "socs_inhibition",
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
                    cfg.d_rj_active,
                    cfg.d_socs,
                ],
                dtype=torch.float32,
            ).clamp_min(1e-8),
        )
        self.register_buffer(
            "rate_reference",
            torch.tensor(
                [
                    cfg.reaction_init_phos_aa_scale,
                    cfg.reaction_init_phos_ab_scale,
                    cfg.reaction_init_phos_bb_scale,
                    cfg.reaction_init_imp_aa_scale,
                    cfg.reaction_init_imp_ab_scale,
                    cfg.reaction_init_imp_bb_scale,
                    cfg.reaction_init_exp_aa_scale,
                    cfg.reaction_init_exp_ab_scale,
                    cfg.reaction_init_exp_bb_scale,
                    cfg.reaction_init_epo_decay_scale,
                    cfg.reaction_init_dephos_aa_scale,
                    cfg.reaction_init_dephos_ab_scale,
                    cfg.reaction_init_dephos_bb_scale,
                    cfg.reaction_init_nuc_dephos_aa_scale,
                    cfg.reaction_init_nuc_dephos_ab_scale,
                    cfg.reaction_init_nuc_dephos_bb_scale,
                    cfg.reaction_init_jak_activation_scale,
                    cfg.reaction_init_jak_deactivation_scale,
                    cfg.reaction_init_socs_induction_scale,
                    cfg.reaction_init_socs_decay_scale,
                    cfg.reaction_init_socs_inhibition_scale,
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

    def current_rate_scales(self) -> torch.Tensor:
        return self.rate_reference * self._offset_to_scale(self.rate_offsets, self.reaction_rate_max_log_offset)

    def regularization(self) -> torch.Tensor:
        return 0.5 * (
            torch.mean(torch.tanh(self.diffusion_offsets).square())
            + torch.mean(torch.tanh(self.rate_offsets).square())
        )

    def diffusion_dict(self) -> dict[str, float]:
        values = self.current_diffusion().detach().cpu().tolist()
        return {name: float(value) for name, value in zip(self.diffusion_names, values)}

    def rate_scale_dict(self) -> dict[str, float]:
        values = self.current_rate_scales().detach().cpu().tolist()
        return {name: float(value) for name, value in zip(self.rate_names, values)}


def build_pinn_model(cfg: Config, device: str) -> nn.Module:
    if cfg.pinn_backbone == "mlp":
        return PointwiseMLP3d(
            in_channels=4,
            out_channels=len(SPECIES),
            width=cfg.width,
            depth=cfg.depth,
        ).to(device)
    if cfg.pinn_backbone == "lfno":
        return LFNO3d(
            in_channels=4,
            out_channels=len(SPECIES),
            width=cfg.width,
            depth=cfg.depth,
            modes_x=cfg.modes_x,
            modes_y=cfg.modes_y,
            modes_z=cfg.modes_z,
        ).to(device)
    raise ValueError(f"Unsupported PINN backbone: {cfg.pinn_backbone}")


def phosphorylation_bias_tensor(cfg: Config, raw_out: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    normalized_t = normalized_time_tensor(cfg, t_grid)
    decay = max(cfg.phospho_bias_decay, 1e-6)
    gate = math.e * decay * normalized_t * torch.exp(-decay * normalized_t)
    gate = gate.unsqueeze(0).unsqueeze(0)
    bias = torch.zeros((1, len(SPECIES), 1, 1, 1), dtype=raw_out.dtype, device=raw_out.device)
    bias[:, 1] = cfg.phospho_bias_papa
    bias[:, 3] = cfg.phospho_bias_papb
    bias[:, 7] = cfg.phospho_bias_pbpb
    return bias * gate


class UnifiedReactionModel(nn.Module):
    def __init__(self, cfg: Config, initial_state: torch.Tensor, physical_parameter_model: LearnablePDECoefficients | None = None):
        super().__init__()
        self.cfg = cfg
        self.physical_parameter_model = physical_parameter_model
        self.residual_scale = cfg.reaction_residual_scale
        self.time_horizon = max(cfg.time_horizon, 1e-8)
        self.num_species = len(SPECIES)
        self.quadratic_pairs = [(i, j) for i in range(self.num_species) for j in range(i, self.num_species)]
        self.custom_feature_names = (
            "phos_aa",
            "phos_ab",
            "phos_bb",
            "dephos_aa",
            "dephos_ab",
            "dephos_bb",
            "nuc_dephos_aa",
            "nuc_dephos_ab",
            "nuc_dephos_bb",
            "jak_activation",
            "jak_deactivation",
            "socs_induction",
            "socs_decay",
            "socs_inhibition",
        )
        self.num_features = 3 + self.num_species + len(self.quadratic_pairs) + len(self.custom_feature_names)
        self._setup_normalization(cfg, initial_state)
        self.coefficient_residuals = nn.Parameter(torch.zeros(self.num_species, self.num_features))
        source_feature_mask = torch.zeros(self.num_features, dtype=torch.bool, device=self.feature_scale.device)
        source_feature_mask[:3] = True
        self.register_buffer("observable_total_source_feature_mask", source_feature_mask)
        self._initialize_from_boehm(cfg)

    def current_rate_scales(self) -> torch.Tensor:
        if self.physical_parameter_model is None:
            return torch.tensor(
                [
                    self.cfg.reaction_init_phos_aa_scale,
                    self.cfg.reaction_init_phos_ab_scale,
                    self.cfg.reaction_init_phos_bb_scale,
                    self.cfg.reaction_init_imp_aa_scale,
                    self.cfg.reaction_init_imp_ab_scale,
                    self.cfg.reaction_init_imp_bb_scale,
                    self.cfg.reaction_init_exp_aa_scale,
                    self.cfg.reaction_init_exp_ab_scale,
                    self.cfg.reaction_init_exp_bb_scale,
                    self.cfg.reaction_init_epo_decay_scale,
                    self.cfg.reaction_init_dephos_aa_scale,
                    self.cfg.reaction_init_dephos_ab_scale,
                    self.cfg.reaction_init_dephos_bb_scale,
                    self.cfg.reaction_init_nuc_dephos_aa_scale,
                    self.cfg.reaction_init_nuc_dephos_ab_scale,
                    self.cfg.reaction_init_nuc_dephos_bb_scale,
                    self.cfg.reaction_init_jak_activation_scale,
                    self.cfg.reaction_init_jak_deactivation_scale,
                    self.cfg.reaction_init_socs_induction_scale,
                    self.cfg.reaction_init_socs_decay_scale,
                    self.cfg.reaction_init_socs_inhibition_scale,
                ],
                dtype=torch.float32,
                device=self.feature_scale.device,
            )
        return self.physical_parameter_model.current_rate_scales().to(device=self.feature_scale.device, dtype=torch.float32)

    def current_epo_decay(self) -> torch.Tensor:
        return self.cfg.epo_degradation_baf3 * self.current_rate_scales()[9]

    def mechanistic_physical_coefficients(self) -> torch.Tensor:
        linear_offset = 3
        quadratic_offset = linear_offset + self.num_species
        (
            phos_aa_scale,
            phos_ab_scale,
            phos_bb_scale,
            imp_aa_scale,
            imp_ab_scale,
            imp_bb_scale,
            exp_aa_scale,
            exp_ab_scale,
            exp_bb_scale,
            _epo_decay_scale,
            dephos_aa_scale,
            dephos_ab_scale,
            dephos_bb_scale,
            nuc_dephos_aa_scale,
            nuc_dephos_ab_scale,
            nuc_dephos_bb_scale,
            jak_activation_scale,
            jak_deactivation_scale,
            socs_induction_scale,
            socs_decay_scale,
            socs_inhibition_scale,
        ) = self.current_rate_scales()
        phos_rate = self.cfg.phos_prefactor * self.cfg.k_phos
        phos_aa_rate = phos_rate * phos_aa_scale
        phos_ab_rate = phos_rate * phos_ab_scale
        phos_bb_rate = phos_rate * phos_bb_scale
        imp_aa_rate = self.cfg.k_imp_homo * imp_aa_scale
        imp_ab_rate = self.cfg.k_imp_hetero * imp_ab_scale
        imp_bb_rate = self.cfg.k_imp_homo * imp_bb_scale
        exp_aa_rate = self.cfg.k_exp_homo * exp_aa_scale
        exp_ab_rate = self.cfg.k_exp_hetero * exp_ab_scale
        exp_bb_rate = self.cfg.k_exp_homo * exp_bb_scale
        dephos_aa_rate = self.cfg.k_dephos_homo * dephos_aa_scale
        dephos_ab_rate = self.cfg.k_dephos_hetero * dephos_ab_scale
        dephos_bb_rate = self.cfg.k_dephos_homo * dephos_bb_scale
        nuc_dephos_aa_rate = self.cfg.k_nuc_dephos_homo * nuc_dephos_aa_scale
        nuc_dephos_ab_rate = self.cfg.k_nuc_dephos_hetero * nuc_dephos_ab_scale
        nuc_dephos_bb_rate = self.cfg.k_nuc_dephos_homo * nuc_dephos_bb_scale
        jak_activation_rate = self.cfg.k_jak_activation * jak_activation_scale
        jak_deactivation_rate = self.cfg.k_jak_deactivation * jak_deactivation_scale
        socs_induction_rate = self.cfg.k_socs_induction * socs_induction_scale
        socs_decay_rate = self.cfg.k_socs_decay * socs_decay_scale
        socs_inhibition_rate = self.cfg.k_socs_inhibition * socs_inhibition_scale

        custom_offset = quadratic_offset + len(self.quadratic_pairs)
        custom_index = {name: custom_offset + idx for idx, name in enumerate(self.custom_feature_names)}

        physical_coefficients = torch.zeros(
            self.num_species,
            self.num_features,
            dtype=torch.float32,
            device=self.feature_scale.device,
        )

        physical_coefficients[0, linear_offset + 1] = imp_aa_rate
        physical_coefficients[0, linear_offset + 0] = -exp_aa_rate
        physical_coefficients[0, custom_index["nuc_dephos_aa"]] = -nuc_dephos_aa_rate

        physical_coefficients[1, linear_offset + 1] = -imp_aa_rate
        physical_coefficients[1, custom_index["phos_aa"]] = phos_aa_rate * self.cfg.phospho_papa_init_boost
        physical_coefficients[1, custom_index["dephos_aa"]] = -dephos_aa_rate

        physical_coefficients[2, linear_offset + 0] = 2.0 * exp_aa_rate
        physical_coefficients[2, linear_offset + 4] = exp_ab_rate
        physical_coefficients[2, custom_index["phos_aa"]] = -2.0 * phos_aa_rate * self.cfg.phospho_papa_init_boost
        physical_coefficients[2, custom_index["phos_ab"]] = -phos_ab_rate * self.cfg.phospho_papb_init_boost
        physical_coefficients[2, custom_index["dephos_aa"]] = 2.0 * dephos_aa_rate
        physical_coefficients[2, custom_index["dephos_ab"]] = dephos_ab_rate
        physical_coefficients[2, custom_index["nuc_dephos_aa"]] = 2.0 * nuc_dephos_aa_rate
        physical_coefficients[2, custom_index["nuc_dephos_ab"]] = nuc_dephos_ab_rate

        physical_coefficients[3, linear_offset + 3] = -imp_ab_rate
        physical_coefficients[3, custom_index["phos_ab"]] = phos_ab_rate * self.cfg.phospho_papb_init_boost
        physical_coefficients[3, custom_index["dephos_ab"]] = -dephos_ab_rate

        physical_coefficients[4, linear_offset + 3] = imp_ab_rate
        physical_coefficients[4, linear_offset + 4] = -exp_ab_rate
        physical_coefficients[4, custom_index["nuc_dephos_ab"]] = -nuc_dephos_ab_rate

        physical_coefficients[5, linear_offset + 4] = exp_ab_rate
        physical_coefficients[5, linear_offset + 6] = 2.0 * exp_bb_rate
        physical_coefficients[5, custom_index["phos_ab"]] = -phos_ab_rate * self.cfg.phospho_papb_init_boost
        physical_coefficients[5, custom_index["phos_bb"]] = -2.0 * phos_bb_rate * self.cfg.phospho_pbpb_init_boost
        physical_coefficients[5, custom_index["dephos_ab"]] = dephos_ab_rate
        physical_coefficients[5, custom_index["dephos_bb"]] = 2.0 * dephos_bb_rate
        physical_coefficients[5, custom_index["nuc_dephos_ab"]] = nuc_dephos_ab_rate
        physical_coefficients[5, custom_index["nuc_dephos_bb"]] = 2.0 * nuc_dephos_bb_rate

        physical_coefficients[6, linear_offset + 7] = imp_bb_rate
        physical_coefficients[6, linear_offset + 6] = -exp_bb_rate
        physical_coefficients[6, custom_index["nuc_dephos_bb"]] = -nuc_dephos_bb_rate

        physical_coefficients[7, linear_offset + 7] = -imp_bb_rate
        physical_coefficients[7, custom_index["phos_bb"]] = phos_bb_rate * self.cfg.phospho_pbpb_init_boost
        physical_coefficients[7, custom_index["dephos_bb"]] = -dephos_bb_rate

        physical_coefficients[8, custom_index["jak_activation"]] = jak_activation_rate
        physical_coefficients[8, custom_index["jak_deactivation"]] = -jak_deactivation_rate
        physical_coefficients[8, custom_index["socs_inhibition"]] = -socs_inhibition_rate

        physical_coefficients[9, custom_index["socs_induction"]] = socs_induction_rate
        physical_coefficients[9, custom_index["socs_decay"]] = -socs_decay_rate
        return physical_coefficients

    def _setup_normalization(self, cfg: Config, initial_state: torch.Tensor) -> None:
        species_scale = initial_state.mean(dim=(-1, -2, -3)).squeeze(0).detach().to(dtype=torch.float32)
        species_scale = species_scale.clamp_min(cfg.residual_floor)

        mean_state = species_scale.view(1, self.num_species, 1, 1, 1)
        initial_reaction = boehm2014_reaction_terms(cfg, mean_state, 0.0).view(self.num_species).detach().abs()
        reaction_scale = torch.maximum(initial_reaction, species_scale).clamp_min(cfg.reaction_scale_floor)

        feature_scale = [1.0, 1.0, 1.0]
        feature_scale.extend(species_scale.tolist())
        feature_scale.extend((species_scale[i] * species_scale[j]).item() for i, j in self.quadratic_pairs)
        nucp_ap_a = species_scale[0]
        p_ap_a = species_scale[1]
        stat5a = species_scale[2]
        p_ap_b = species_scale[3]
        nucp_ap_b = species_scale[4]
        stat5b = species_scale[5]
        nucp_bp_b = species_scale[6]
        p_bp_b = species_scale[7]
        rj_active = species_scale[8]
        socs = species_scale[9]
        total_stat5_scale = max(cfg.total_stat5, 1e-6)
        custom_feature_scale = [
            max((rj_active * stat5a.square()).item(), cfg.residual_floor),
            max((rj_active * stat5a * stat5b).item(), cfg.residual_floor),
            max((rj_active * stat5b.square()).item(), cfg.residual_floor),
            max(p_ap_a.item(), cfg.residual_floor),
            max(p_ap_b.item(), cfg.residual_floor),
            max(p_bp_b.item(), cfg.residual_floor),
            max(nucp_ap_a.item(), cfg.residual_floor),
            max(nucp_ap_b.item(), cfg.residual_floor),
            max(nucp_bp_b.item(), cfg.residual_floor),
            max(abs(1.0 - rj_active.item()), cfg.residual_floor),
            max(rj_active.item(), cfg.residual_floor),
            max(((nucp_ap_a + nucp_ap_b + nucp_bp_b) / total_stat5_scale).item(), cfg.residual_floor),
            max(socs.item(), cfg.residual_floor),
            max((rj_active * socs).item(), cfg.residual_floor),
        ]
        feature_scale.extend(custom_feature_scale)

        self.register_buffer("species_scale", species_scale)
        self.register_buffer("reaction_scale", reaction_scale)
        self.register_buffer(
            "feature_scale",
            torch.tensor(feature_scale, dtype=torch.float32, device=species_scale.device),
        )

    def _pair_offset(self, first: int, second: int) -> int:
        return self.quadratic_pairs.index((first, second))

    def _custom_feature_index(self, name: str) -> int:
        return 3 + self.num_species + len(self.quadratic_pairs) + self.custom_feature_names.index(name)

    def _initialize_from_boehm(self, cfg: Config) -> None:
        with torch.no_grad():
            physical_coefficients = self.mechanistic_physical_coefficients().detach().clone()
            self.coefficient_residuals.zero_()
            self.register_buffer("anchor_reference_physical_coefficients", physical_coefficients.clone())
            self.register_buffer("anchor_physical_scale", physical_coefficients.abs().clamp_min(cfg.reaction_scale_floor))
            self._set_group_scales(cfg, physical_coefficients)

    def _set_group_scales(self, cfg: Config, physical_coefficients: torch.Tensor) -> None:
        linear_offset = 3
        quadratic_offset = linear_offset + self.num_species
        import_species = {1, 3, 7}
        export_species = {0, 4, 6}
        device = physical_coefficients.device

        import_feature_mask = torch.zeros(self.num_features, dtype=torch.bool, device=device)
        export_feature_mask = torch.zeros(self.num_features, dtype=torch.bool, device=device)
        homodimer_feature_mask = torch.zeros(self.num_features, dtype=torch.bool, device=device)
        heterodimer_feature_mask = torch.zeros(self.num_features, dtype=torch.bool, device=device)

        for species_idx in import_species:
            import_feature_mask[linear_offset + species_idx] = True
        for species_idx in export_species:
            export_feature_mask[linear_offset + species_idx] = True
        for pair_idx, (left, right) in enumerate(self.quadratic_pairs):
            feature_idx = quadratic_offset + pair_idx
            if left == right:
                homodimer_feature_mask[feature_idx] = True
            else:
                heterodimer_feature_mask[feature_idx] = True

        for name in ("phos_aa", "phos_bb", "dephos_aa", "dephos_bb", "nuc_dephos_aa", "nuc_dephos_bb"):
            homodimer_feature_mask[self._custom_feature_index(name)] = True
        for name in ("phos_ab", "dephos_ab", "nuc_dephos_ab"):
            heterodimer_feature_mask[self._custom_feature_index(name)] = True

        import_mask = import_feature_mask.unsqueeze(0).expand_as(physical_coefficients)
        export_mask = export_feature_mask.unsqueeze(0).expand_as(physical_coefficients)
        homodimer_mask = homodimer_feature_mask.unsqueeze(0).expand_as(physical_coefficients)
        heterodimer_mask = heterodimer_feature_mask.unsqueeze(0).expand_as(physical_coefficients)
        nonzero_mask = physical_coefficients.abs() > 0.0

        import_active_mask = torch.logical_and(import_mask, nonzero_mask)
        export_active_mask = torch.logical_and(export_mask, nonzero_mask)
        homodimer_active_mask = torch.logical_and(homodimer_mask, nonzero_mask)
        heterodimer_active_mask = torch.logical_and(heterodimer_mask, nonzero_mask)
        grouped_nonzero_mask = nonzero_mask
        zero_mask = torch.logical_not(grouped_nonzero_mask)

        group_scale = torch.full_like(physical_coefficients, cfg.reaction_zero_residual_scale)
        group_scale = torch.where(
            import_active_mask,
            torch.full_like(group_scale, cfg.reaction_import_residual_scale),
            group_scale,
        )
        group_scale = torch.where(
            export_active_mask,
            torch.full_like(group_scale, cfg.reaction_export_residual_scale),
            group_scale,
        )
        group_scale = torch.where(
            homodimer_active_mask,
            torch.full_like(group_scale, cfg.reaction_homodimer_residual_scale),
            group_scale,
        )
        group_scale = torch.where(
            heterodimer_active_mask,
            torch.full_like(group_scale, cfg.reaction_heterodimer_residual_scale),
            group_scale,
        )

        ab_branch_rows = torch.zeros((self.num_species, 1), dtype=torch.float32, device=device)
        b_branch_rows = torch.zeros((self.num_species, 1), dtype=torch.float32, device=device)
        ab_branch_rows[3:5, 0] = 1.0
        b_branch_rows[5:8, 0] = 1.0
        branch_multiplier = torch.ones_like(group_scale)
        branch_multiplier = branch_multiplier + (cfg.reaction_ab_branch_multiplier - 1.0) * ab_branch_rows
        branch_multiplier = branch_multiplier + (cfg.reaction_b_branch_multiplier - 1.0) * b_branch_rows
        branch_multiplier = torch.where(zero_mask, torch.ones_like(branch_multiplier), branch_multiplier)
        group_scale = group_scale * branch_multiplier

        self.register_buffer("import_active_mask", import_active_mask)
        self.register_buffer("export_active_mask", export_active_mask)
        self.register_buffer("homodimer_active_mask", homodimer_active_mask)
        self.register_buffer("heterodimer_active_mask", heterodimer_active_mask)
        self.register_buffer("zero_mask", zero_mask)
        self.register_buffer("anchor_active_mask", grouped_nonzero_mask)
        self.register_buffer("ab_branch_row_mask", ab_branch_rows > 0.0)
        self.register_buffer("b_branch_row_mask", b_branch_rows > 0.0)
        self.register_buffer("residual_group_scale", group_scale)

    def effective_coefficients(self) -> torch.Tensor:
        base_physical = self.mechanistic_physical_coefficients()
        base_coefficients = base_physical * self.feature_scale.unsqueeze(0) / self.reaction_scale.unsqueeze(1)
        grouped_residual = self.grouped_residuals()
        effective = base_coefficients + self.residual_scale * grouped_residual
        return self.project_observable_total_coefficients(effective)

    def project_observable_total_coefficients(
        self,
        coefficients: torch.Tensor,
    ) -> torch.Tensor:
        if not self.cfg.enforce_observable_total_source_terms_only:
            return coefficients

        physical_coefficients = coefficients * self.reaction_scale.unsqueeze(1) / self.feature_scale.unsqueeze(0)
        projected_physical = physical_coefficients.clone()
        observable_total = projected_physical[:NUM_OBSERVABLE_SPECIES].sum(dim=0)
        delta = observable_total
        delta = torch.where(self.observable_total_source_feature_mask, torch.zeros_like(delta), delta)
        projected_physical[:NUM_OBSERVABLE_SPECIES] = projected_physical[:NUM_OBSERVABLE_SPECIES] - delta.unsqueeze(0) / float(NUM_OBSERVABLE_SPECIES)
        return projected_physical * self.feature_scale.unsqueeze(0) / self.reaction_scale.unsqueeze(1)

    def grouped_residuals(self) -> torch.Tensor:
        return self.residual_group_scale * self.coefficient_residuals

    def feature_tensor(self, state: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        t_tensor = torch.as_tensor(t, dtype=state.dtype, device=state.device)
        while t_tensor.ndim < state.ndim:
            t_tensor = t_tensor.unsqueeze(0)

        ones = torch.ones_like(state[:, :1])
        normalized_t = (t_tensor / self.time_horizon).expand_as(ones)
        exp_decay = torch.exp(-self.current_epo_decay().to(device=state.device, dtype=state.dtype) * t_tensor).expand_as(ones)

        nucp_ap_a = state[:, 0:1]
        p_ap_a = state[:, 1:2]
        stat5a = state[:, 2:3]
        p_ap_b = state[:, 3:4]
        nucp_ap_b = state[:, 4:5]
        stat5b = state[:, 5:6]
        nucp_bp_b = state[:, 6:7]
        p_bp_b = state[:, 7:8]
        rj_active = state[:, 8:9]
        socs = state[:, 9:10]

        features = [ones, normalized_t, exp_decay]
        features.extend(state[:, idx : idx + 1] for idx in range(self.num_species))
        features.extend(state[:, i : i + 1] * state[:, j : j + 1] for i, j in self.quadratic_pairs)
        features.extend(
            [
                exp_decay * rj_active * stat5a.square(),
                exp_decay * rj_active * stat5a * stat5b,
                exp_decay * rj_active * stat5b.square(),
                p_ap_a,
                p_ap_b,
                p_bp_b,
                nucp_ap_a,
                nucp_ap_b,
                nucp_bp_b,
                exp_decay * torch.clamp_min(1.0 - rj_active, 0.0),
                rj_active,
                (nucp_ap_a + nucp_ap_b + nucp_bp_b) / max(self.cfg.total_stat5, 1e-6),
                socs,
                rj_active * socs,
            ]
        )
        feature_tensor = torch.cat(features, dim=1)
        return feature_tensor / self.feature_scale.to(device=state.device, dtype=state.dtype).view(1, self.num_features, 1, 1, 1)

    def forward(self, state: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        features = self.feature_tensor(state, t)
        coeffs = self.effective_coefficients().to(dtype=state.dtype)
        normalized_reaction = torch.einsum("cf,bfxyz->bcxyz", coeffs, features)
        return normalized_reaction * self.reaction_scale.to(device=state.device, dtype=state.dtype).view(1, self.num_species, 1, 1, 1)

    def regularization(self) -> torch.Tensor:
        return torch.mean(self.grouped_residuals().square())

    def anchor_regularization(self) -> torch.Tensor:
        current_physical = self.physical_coefficients()
        normalized_delta = (current_physical - self.anchor_reference_physical_coefficients) / self.anchor_physical_scale
        active_delta = normalized_delta[self.anchor_active_mask]
        if active_delta.numel() == 0:
            return normalized_delta.new_zeros(())
        return torch.mean(active_delta.square())

    def residual_magnitude(self) -> torch.Tensor:
        return torch.mean((self.residual_scale * self.grouped_residuals()).square())

    def physical_coefficients(self) -> torch.Tensor:
        return self.effective_coefficients() * self.reaction_scale.unsqueeze(1) / self.feature_scale.unsqueeze(0)

    def observable_total_feature_sums(self) -> torch.Tensor:
        return self.physical_coefficients()[:NUM_OBSERVABLE_SPECIES].sum(dim=0)

    def observable_total_source_summary(self) -> dict[str, float]:
        feature_sums = self.observable_total_feature_sums().detach().cpu()
        return {
            "constant": float(feature_sums[0].item()),
            "time_linear": float(feature_sums[1].item()),
            "time_exp": float(feature_sums[2].item()),
        }

    def observable_total_top_non_source_features(self, top_k: int = 8) -> list[tuple[int, float]]:
        feature_sums = self.observable_total_feature_sums().detach().cpu()
        candidates = []
        for feature_idx in range(3, feature_sums.numel()):
            value = float(feature_sums[feature_idx].item())
            if abs(value) > 1e-8:
                candidates.append((feature_idx, value))
        candidates.sort(key=lambda item: abs(item[1]), reverse=True)
        return candidates[:top_k]

    def feature_name(self, feature_idx: int) -> str:
        if feature_idx == 0:
            return "const"
        if feature_idx == 1:
            return "time_linear"
        if feature_idx == 2:
            return "time_exp"
        linear_offset = 3
        if feature_idx < linear_offset + self.num_species:
            return SPECIES[feature_idx - linear_offset]
        quadratic_offset = linear_offset + self.num_species
        if feature_idx < quadratic_offset + len(self.quadratic_pairs):
            left, right = self.quadratic_pairs[feature_idx - quadratic_offset]
            return f"q_{SPECIES[left]}_{SPECIES[right]}"
        custom_offset = quadratic_offset + len(self.quadratic_pairs)
        return self.custom_feature_names[feature_idx - custom_offset]

    def group_counts(self) -> tuple[int, int, int, int, int]:
        return (
            int(self.import_active_mask.sum().item()),
            int(self.export_active_mask.sum().item()),
            int(self.homodimer_active_mask.sum().item()),
            int(self.heterodimer_active_mask.sum().item()),
            int(self.zero_mask.sum().item()),
        )

    def mechanistic_scale_dict(self) -> dict[str, float]:
        values = self.current_rate_scales().detach().cpu().tolist()
        return {
            "phos_aa": float(values[0]),
            "phos_ab": float(values[1]),
            "phos_bb": float(values[2]),
            "imp_aa": float(values[3]),
            "imp_ab": float(values[4]),
            "imp_bb": float(values[5]),
            "exp_aa": float(values[6]),
            "exp_ab": float(values[7]),
            "exp_bb": float(values[8]),
            "epo_decay": float(values[9]),
            "dephos_aa": float(values[10]),
            "dephos_ab": float(values[11]),
            "dephos_bb": float(values[12]),
            "nuc_dephos_aa": float(values[13]),
            "nuc_dephos_ab": float(values[14]),
            "nuc_dephos_bb": float(values[15]),
            "jak_activation": float(values[16]),
            "jak_deactivation": float(values[17]),
            "socs_induction": float(values[18]),
            "socs_decay": float(values[19]),
            "socs_inhibition": float(values[20]),
        }

def diffusion_tensor(cfg: Config, device: str, physical_parameter_model: LearnablePDECoefficients | None = None) -> torch.Tensor:
    if physical_parameter_model is None:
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
                    cfg.d_rj_active,
                    cfg.d_socs,
            ],
            device=device,
            dtype=torch.float32,
        )
    else:
        values = physical_parameter_model.current_diffusion().to(device=device, dtype=torch.float32)
    return values.view(1, len(SPECIES), 1, 1, 1)


def format_model_equations() -> str:
    return """
3D reaction-diffusion PDE system:
du_i/dt = D_i * Laplacian(u_i) + R_theta,i(u, t),   (x, y, z) in [0, 1]^3, t in [0, T]

State decoder used by the PINN output:
Either
u_theta(x, t) = exp(log(u0(x)) + alpha(t) * Delta_theta(x, t))
or
u_theta(x, t) = (1 - alpha(t)) * u0(x) + alpha(t) * u_abs(x, t)
with u_abs(x, t) > 0 and alpha(0) = 0, alpha(T) = 1.

Unified reaction template:
R_theta,i(u, t) = c_i0 + c_i1 * t + c_i2 * exp(-lambda * t)
                  + sum_j a_ij * u_j + sum_{j<=k} b_i,jk * u_j * u_k

Mechanistic channels explicitly seeded in the initialization now include:
- phosphorylation gated by an explicit receptor/JAK activation state
- cytosolic and nuclear dephosphorylation channels for AA, AB, and BB phospho-dimers
- a delayed SOCS-like negative-feedback state that is induced by nuclear phospho-species and inhibits receptor/JAK activity

Normalization used for stable training:
- reaction features are divided by characteristic feature scales
- reaction outputs are divided by characteristic Boehm-scale reaction magnitudes
- trainable coefficients are therefore dimensionless and typically O(1)

Residual coefficient parameterization:
theta = theta_init + alpha * delta_theta
where theta_init is the normalized Boehm-based initialization and only delta_theta is trained.

Grouped residual step control:
- import channels: active linear import features use one residual step scale
- export channels: active linear export or release features use another residual step scale
- homodimer channels: active same-species quadratic features use another residual step scale
- heterodimer channels: active mixed-species quadratic features use another residual step scale
- zero channels: coefficients absent in the Boehm initialization, separate residual step

Branch-aware residual amplification:
- AB-branch output equations can be amplified by a dedicated multiplier
- B-branch output equations can be amplified by a dedicated multiplier

Boehm 2014 is used as the trajectory target after spatial integration:
U_i(t) = integral_[0,1]^3 u_i(x, y, z, t) dxdydz

Target ODE:
dY/dt = f^Boehm(Y, t)

Trajectory fitting loss uses per-species amplitude normalization so low-abundance species are not dominated by large STAT5 channels.

Experimental observables can also be fitted directly after spatial integration:
z_k(t) = h_k(U(t))

This 3D implementation uses a spectral Laplacian, so the spatial boundary condition is periodic.
The PDE form is unchanged. Only the reaction term parameterization and training target change.
""".strip()


def residual_weight_tensor(cfg: Config, device: str) -> torch.Tensor:
    return torch.tensor(
        [
            cfg.residual_w_nucpApA,
            cfg.residual_w_pApA,
            cfg.residual_w_STAT5A,
            cfg.residual_w_pApB,
            cfg.residual_w_nucpApB,
            cfg.residual_w_STAT5B,
            cfg.residual_w_nucpBpB,
            cfg.residual_w_pBpB,
            cfg.residual_w_RJ_active,
            cfg.residual_w_SOCS,
        ],
        device=device,
        dtype=torch.float32,
    ).view(1, len(SPECIES), 1, 1, 1)


def initial_conditions(cfg: Config, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    if cfg.experiment_weight > 0.0:
        phase = 2.0 * math.pi * (x + y + z) / 3.0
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
            cfg.experiment_state_eps,
        )
        stat5b_free_base = max(
            stat5b_base - (2.0 * nucp_bp_b_base + 2.0 * p_bp_b_base + nucp_ap_b_base + p_ap_b_base),
            cfg.experiment_state_eps,
        )

        nucp_ap_a = nucp_ap_a_base * (1.0 + 0.05 * torch.cos(phase))
        p_ap_a = p_ap_a_base * (1.0 + 0.05 * torch.sin(phase + 0.2))
        stat5a = stat5a_free_base * (1.0 + 0.01 * torch.cos(phase))
        p_ap_b = p_ap_b_base * (1.0 + 0.05 * torch.sin(phase + 0.4))
        nucp_ap_b = nucp_ap_b_base * (1.0 + 0.05 * torch.cos(phase + 0.6))
        stat5b = stat5b_free_base * (1.0 + 0.01 * torch.cos(phase + 0.5))
        nucp_bp_b = nucp_bp_b_base * (1.0 + 0.05 * torch.sin(phase + 0.3))
        p_bp_b = p_bp_b_base * (1.0 + 0.05 * torch.cos(phase + 0.1))
        rj_active = cfg.initial_rj_active * (1.0 + 0.01 * torch.cos(phase + 0.8))
        socs = cfg.initial_socs * (1.0 + 0.05 * torch.sin(phase + 0.9))
    else:
        phase = 2.0 * math.pi * (x + y + z) / 3.0
        nucp_ap_a = 0.03 + 0.01 * torch.cos(phase)
        p_ap_a = 0.05 + 0.01 * torch.sin(phase + 0.2)
        stat5a = 1.20 + 0.10 * torch.cos(phase) + 0.08 * torch.exp(-((x - 0.25) ** 2 + (y - 0.25) ** 2 + (z - 0.25) ** 2) / 0.03)
        p_ap_b = 0.04 + 0.01 * torch.sin(phase + 0.4)
        nucp_ap_b = 0.03 + 0.01 * torch.cos(phase + 0.6)
        stat5b = 0.95 + 0.08 * torch.cos(phase + 0.5) + 0.06 * torch.exp(-((x - 0.70) ** 2 + (y - 0.65) ** 2 + (z - 0.70) ** 2) / 0.04)
        nucp_bp_b = 0.02 + 0.01 * torch.sin(phase + 0.3)
        p_bp_b = 0.04 + 0.01 * torch.cos(phase + 0.1)
        rj_active = cfg.initial_rj_active * (1.0 + 0.02 * torch.cos(phase + 0.8))
        socs = cfg.initial_socs * (1.0 + 0.05 * torch.sin(phase + 0.9))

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
            rj_active,
            socs,
        ],
        dim=0,
    )
    return state.clamp_min(1e-5).unsqueeze(0)


def mechanistic_feedback_reaction_terms(
    cfg: Config,
    state: torch.Tensor,
    t: torch.Tensor | float,
    *,
    scaled: bool,
) -> torch.Tensor:
    nucp_ap_a = state[:, 0:1]
    p_ap_a = state[:, 1:2]
    stat5a = state[:, 2:3]
    p_ap_b = state[:, 3:4]
    nucp_ap_b = state[:, 4:5]
    stat5b = state[:, 5:6]
    nucp_bp_b = state[:, 6:7]
    p_bp_b = state[:, 7:8]
    rj_active = state[:, 8:9]
    socs = state[:, 9:10]

    t_tensor = torch.as_tensor(t, dtype=state.dtype, device=state.device)
    while t_tensor.ndim < state.ndim:
        t_tensor = t_tensor.unsqueeze(0)

    if scaled:
        phos_aa_scale = cfg.reaction_init_phos_aa_scale
        phos_ab_scale = cfg.reaction_init_phos_ab_scale
        phos_bb_scale = cfg.reaction_init_phos_bb_scale
        imp_aa_scale = cfg.reaction_init_imp_aa_scale
        imp_ab_scale = cfg.reaction_init_imp_ab_scale
        imp_bb_scale = cfg.reaction_init_imp_bb_scale
        exp_aa_scale = cfg.reaction_init_exp_aa_scale
        exp_ab_scale = cfg.reaction_init_exp_ab_scale
        exp_bb_scale = cfg.reaction_init_exp_bb_scale
        epo_decay_scale = cfg.reaction_init_epo_decay_scale
        dephos_aa_scale = cfg.reaction_init_dephos_aa_scale
        dephos_ab_scale = cfg.reaction_init_dephos_ab_scale
        dephos_bb_scale = cfg.reaction_init_dephos_bb_scale
        nuc_dephos_aa_scale = cfg.reaction_init_nuc_dephos_aa_scale
        nuc_dephos_ab_scale = cfg.reaction_init_nuc_dephos_ab_scale
        nuc_dephos_bb_scale = cfg.reaction_init_nuc_dephos_bb_scale
        jak_activation_scale = cfg.reaction_init_jak_activation_scale
        jak_deactivation_scale = cfg.reaction_init_jak_deactivation_scale
        socs_induction_scale = cfg.reaction_init_socs_induction_scale
        socs_decay_scale = cfg.reaction_init_socs_decay_scale
        socs_inhibition_scale = cfg.reaction_init_socs_inhibition_scale
    else:
        phos_aa_scale = 1.0
        phos_ab_scale = 1.0
        phos_bb_scale = 1.0
        imp_aa_scale = 1.0
        imp_ab_scale = 1.0
        imp_bb_scale = 1.0
        exp_aa_scale = 1.0
        exp_ab_scale = 1.0
        exp_bb_scale = 1.0
        epo_decay_scale = 1.0
        dephos_aa_scale = 1.0
        dephos_ab_scale = 1.0
        dephos_bb_scale = 1.0
        nuc_dephos_aa_scale = 1.0
        nuc_dephos_ab_scale = 1.0
        nuc_dephos_bb_scale = 1.0
        jak_activation_scale = 1.0
        jak_deactivation_scale = 1.0
        socs_induction_scale = 1.0
        socs_decay_scale = 1.0
        socs_inhibition_scale = 1.0

    epo_drive = torch.exp(-(cfg.epo_degradation_baf3 * epo_decay_scale) * t_tensor)
    phos_rate = cfg.phos_prefactor * cfg.k_phos * epo_drive * rj_active

    r1 = phos_aa_scale * phos_rate * stat5a.square()
    r2 = phos_ab_scale * phos_rate * stat5a * stat5b
    r3 = phos_bb_scale * phos_rate * stat5b.square()
    r4 = imp_aa_scale * cfg.k_imp_homo * p_ap_a
    r5 = imp_ab_scale * cfg.k_imp_hetero * p_ap_b
    r6 = imp_bb_scale * cfg.k_imp_homo * p_bp_b
    r7 = exp_aa_scale * cfg.k_exp_homo * nucp_ap_a
    r8 = exp_ab_scale * cfg.k_exp_hetero * nucp_ap_b
    r9 = exp_bb_scale * cfg.k_exp_homo * nucp_bp_b
    d1 = dephos_aa_scale * cfg.k_dephos_homo * p_ap_a
    d2 = dephos_ab_scale * cfg.k_dephos_hetero * p_ap_b
    d3 = dephos_bb_scale * cfg.k_dephos_homo * p_bp_b
    nd1 = nuc_dephos_aa_scale * cfg.k_nuc_dephos_homo * nucp_ap_a
    nd2 = nuc_dephos_ab_scale * cfg.k_nuc_dephos_hetero * nucp_ap_b
    nd3 = nuc_dephos_bb_scale * cfg.k_nuc_dephos_homo * nucp_bp_b
    jak_activation = jak_activation_scale * cfg.k_jak_activation * epo_drive * torch.clamp_min(1.0 - rj_active, 0.0)
    jak_deactivation = jak_deactivation_scale * cfg.k_jak_deactivation * rj_active
    socs_induction = (
        socs_induction_scale
        * cfg.k_socs_induction
        * (nucp_ap_a + nucp_ap_b + nucp_bp_b)
        / max(cfg.total_stat5, 1e-6)
    )
    socs_decay = socs_decay_scale * cfg.k_socs_decay * socs
    socs_inhibition = socs_inhibition_scale * cfg.k_socs_inhibition * rj_active * socs

    return torch.cat(
        [
            r4 - r7 - nd1,
            r1 - r4 - d1,
            -2.0 * r1 - r2 + 2.0 * r7 + r8 + 2.0 * d1 + d2 + 2.0 * nd1 + nd2,
            r2 - r5 - d2,
            r5 - r8 - nd2,
            -r2 - 2.0 * r3 + r8 + 2.0 * r9 + d2 + 2.0 * d3 + nd2 + 2.0 * nd3,
            r6 - r9 - nd3,
            r3 - r6 - d3,
            jak_activation - jak_deactivation - socs_inhibition,
            socs_induction - socs_decay,
        ],
        dim=1,
    )


def boehm2014_reaction_terms(cfg: Config, state: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
    return mechanistic_feedback_reaction_terms(cfg, state, t, scaled=False)


def scaled_mechanistic_reaction_terms(cfg: Config, state: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
    return mechanistic_feedback_reaction_terms(cfg, state, t, scaled=True)


def trajectory_anchor_initial_state(cfg: Config, device: str) -> torch.Tensor:
    return torch.tensor(
        [
            cfg.trajectory_anchor_nucpApA_init,
            cfg.trajectory_anchor_pApA_init,
            cfg.trajectory_anchor_STAT5A_init,
            cfg.trajectory_anchor_pApB_init,
            cfg.trajectory_anchor_nucpApB_init,
            cfg.trajectory_anchor_STAT5B_init,
            cfg.trajectory_anchor_nucpBpB_init,
            cfg.trajectory_anchor_pBpB_init,
            cfg.initial_rj_active,
            cfg.initial_socs,
        ],
        device=device,
        dtype=torch.float32,
    ).view(1, len(SPECIES), 1, 1, 1)


def load_trajectory_anchor_from_csv(cfg: Config, device: str) -> torch.Tensor | None:
    if not cfg.trajectory_anchor_csv:
        return None
    csv_path = Path(cfg.trajectory_anchor_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Trajectory anchor CSV not found: {csv_path}")
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Trajectory anchor CSV is empty: {csv_path}")

    row_by_time = {round(float(row["t"]), 6): row for row in rows}
    states = []
    hidden_defaults = hidden_state_defaults(cfg)
    for target_t in cfg.eval_times:
        key = round(float(target_t), 6)
        if key not in row_by_time:
            raise KeyError(f"Trajectory anchor CSV missing t={target_t}")
        row = row_by_time[key]
        state_row = []
        for species_name in SPECIES:
            field_name = f"{species_name}_state"
            if field_name in row and row[field_name] != "":
                state_row.append(float(row[field_name]))
            elif species_name in hidden_defaults:
                state_row.append(hidden_defaults[species_name])
            else:
                raise KeyError(f"Trajectory anchor CSV missing field {field_name}")
        states.append(state_row)
    return torch.tensor(states, device=device, dtype=torch.float32)


def characteristic_scale(cfg: Config, initial_state: torch.Tensor) -> torch.Tensor:
    return initial_state.mean(dim=(-1, -2, -3), keepdim=True).clamp_min(cfg.residual_floor)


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
        bounded_delta = cfg.max_log_deviation * torch.tanh(raw_out + phosphorylation_bias_tensor(cfg, raw_out, t_grid))
        return torch.exp(log_initial + time_factor * bounded_delta)
    if cfg.state_density_parameterization == "absolute_softplus":
        reference_scale = initial_state.mean(dim=(-1, -2, -3), keepdim=True).clamp_min(cfg.state_absolute_scale_floor)
        absolute_candidate = reference_scale * F.softplus(raw_out)
        return (1.0 - time_factor) * initial_state + time_factor * absolute_candidate
    raise ValueError(f"Unsupported state_density_parameterization: {cfg.state_density_parameterization}")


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


def load_experiment_component(
    data_path: Path,
    observable_path: Path,
    observable_group: str,
    observable_cap: float,
) -> ExperimentalComponent:
    if not data_path.exists():
        raise FileNotFoundError(f"Experiment data CSV not found: {data_path}")
    if not observable_path.exists():
        raise FileNotFoundError(f"Experiment observable CSV not found: {observable_path}")

    with data_path.open() as f:
        data_rows = list(csv.DictReader(f))
    if not data_rows:
        raise ValueError(f"Experiment data CSV is empty: {data_path}")

    observable_ids = [
        key for key in data_rows[0].keys() if key not in {"time_minutes", "time_normalized"} and not key.endswith("_sigma")
    ]
    times = torch.tensor([float(row["time_minutes"]) for row in data_rows], dtype=torch.float32)
    measurements = torch.tensor(
        [[float(row[obs_id]) for obs_id in observable_ids] for row in data_rows],
        dtype=torch.float32,
    )
    sigmas = torch.tensor(
        [[float(row[f"{obs_id}_sigma"]) for obs_id in observable_ids] for row in data_rows],
        dtype=torch.float32,
    )

    with observable_path.open() as f:
        observable_rows = list(csv.DictReader(f))
    if not observable_rows:
        raise ValueError(f"Experiment observable CSV is empty: {observable_path}")

    formula_strings = {row["observable_id"]: row["observable_formula"] for row in observable_rows}
    formula_trees = {
        observable_id: ast.parse(formula, mode="eval")
        for observable_id, formula in formula_strings.items()
    }
    fixed_parameters = {
        key: float(observable_rows[0][key])
        for key in observable_rows[0].keys()
        if key not in {
            "observable_id",
            "observable_formula",
            "noise_parameter",
            "observable_transformation",
            "noise_distribution",
        }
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
    if not components:
        raise ValueError("Expected at least one experiment component to merge.")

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
        load_experiment_component(
            Path(cfg.experiment_data_csv),
            Path(cfg.experiment_observable_csv),
            observable_group="relative",
            observable_cap=cfg.experiment_observable_cap,
        )
    ]
    if cfg.experiment_absolute_data_csv or cfg.experiment_absolute_observable_csv:
        if not cfg.experiment_absolute_data_csv or not cfg.experiment_absolute_observable_csv:
            raise ValueError("Absolute abundance experiment support requires both --experiment-absolute-data-csv and --experiment-absolute-observable-csv.")
        components.append(
            load_experiment_component(
                Path(cfg.experiment_absolute_data_csv),
                Path(cfg.experiment_absolute_observable_csv),
                observable_group="absolute",
                observable_cap=cfg.experiment_absolute_observable_cap,
            )
        )

    return merge_experiment_components(components)


def finalize_time_configuration(cfg: Config, experiment: ExperimentalDataset | None) -> None:
    if experiment is not None:
        cfg.eval_times = tuple(float(item) for item in experiment.times.tolist())
    cfg.time_horizon = max(max(cfg.eval_times), 1.0)


def predict_mean_trajectory(
    cfg: Config,
    model: nn.Module,
    initial_state: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    times: list[float] | tuple[float, ...],
) -> torch.Tensor:
    means = []
    for t_eval in times:
        t_grid = torch.full_like(x, float(t_eval))
        raw_out = model(build_pinn_input(cfg, x, y, z, t_grid))
        state = decode_state(raw_out, cfg, initial_state, t_grid)
        means.append(state.mean(dim=(-1, -2, -3)).squeeze(0))
    return torch.stack(means, dim=0)


def evaluate_experimental_observables(cfg: Config, mean_traj: torch.Tensor, experiment: ExperimentalDataset) -> torch.Tensor:
    env = {name: mean_traj[:, idx] for idx, name in enumerate(SPECIES)}
    reference = mean_traj[:, 0]
    for key, value in experiment.fixed_parameters.items():
        env[key] = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)

    predictions = []
    for observable_id in experiment.observable_ids:
        prediction = safe_formula_eval(experiment.formula_trees[observable_id], env, reference)
        predictions.append(prediction)
    prediction_tensor = torch.stack(predictions, dim=1)
    cap_tensor = torch.tensor(experiment.observable_caps, device=prediction_tensor.device, dtype=prediction_tensor.dtype).view(1, -1)
    return torch.minimum(prediction_tensor.clamp_min(0.0), cap_tensor)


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
        early_observation_count = min(
            observation_count,
            int(round(observation_count * max(cfg.early_observation_fraction, 0.0))),
        )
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


def observable_weight_vector(
    cfg: Config,
    experiment: ExperimentalDataset,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    focus_ids = set(cfg.experiment_focus_observables)
    weights = []
    for observable_id, observable_group in zip(experiment.observable_ids, experiment.observable_groups):
        weight = cfg.experiment_absolute_multiplier if observable_group == "absolute" else 1.0
        if observable_id in focus_ids:
            weight *= cfg.experiment_focus_multiplier
        weights.append(weight)
    return torch.tensor(weights, device=device, dtype=dtype).view(1, -1)


def experiment_time_weight_vector(
    cfg: Config,
    times: torch.Tensor,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    weights = torch.ones_like(times, device=device, dtype=dtype)
    aligned_times = times.to(device=device, dtype=dtype)
    if cfg.experiment_early_time_multiplier > 1.0:
        early_mask = aligned_times <= float(cfg.experiment_early_time_end)
        early_weights = torch.full_like(weights, float(cfg.experiment_early_time_multiplier), device=device, dtype=dtype)
        weights = torch.where(early_mask, weights * early_weights, weights)
    if cfg.experiment_late_time_multiplier > 1.0:
        late_mask = aligned_times >= float(cfg.experiment_late_time_start)
        late_weights = torch.full_like(weights, float(cfg.experiment_late_time_multiplier), device=device, dtype=dtype)
        weights = torch.where(late_mask, weights * late_weights, weights)
    return weights.view(-1, 1)


def weighted_smooth_l1_zero(
    residual: torch.Tensor,
    weights: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    per_entry_loss = F.smooth_l1_loss(
        residual,
        torch.zeros_like(residual),
        beta=beta,
        reduction="none",
    )
    weighted_loss = per_entry_loss * weights
    return weighted_loss.sum() / weights.sum().clamp_min(1e-6)


def focused_peak_losses(
    cfg: Config,
    predicted_observables: torch.Tensor,
    measurements: torch.Tensor,
    sigmas: torch.Tensor,
    experiment: ExperimentalDataset,
) -> tuple[torch.Tensor, torch.Tensor]:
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
        if target_series.numel() < 1:
            continue

        peak_idx = int(torch.argmax(target_series).item())
        peak_sigma = sigma_series[peak_idx].clamp_min(1e-6)

        anchor_residual = (pred_series[peak_idx] - target_series[peak_idx]) / peak_sigma
        peak_terms.append(
            F.smooth_l1_loss(
                anchor_residual.view(1),
                torch.zeros(1, device=predicted_observables.device, dtype=predicted_observables.dtype),
                beta=cfg.experiment_huber_beta,
                reduction="mean",
            )
        )
        peak_weights.append(observable_weight)

        pred_peak_value = pred_series.max()
        target_peak_value = target_series[peak_idx]
        peak_height_residual = (pred_peak_value - target_peak_value) / peak_sigma
        peak_terms.append(
            F.smooth_l1_loss(
                peak_height_residual.view(1),
                torch.zeros(1, device=predicted_observables.device, dtype=predicted_observables.dtype),
                beta=cfg.experiment_huber_beta,
                reduction="mean",
            )
        )
        peak_weights.append(observable_weight)

        window_start = max(0, peak_idx - cfg.experiment_peak_window_radius)
        window_end = min(target_series.shape[0], peak_idx + cfg.experiment_peak_window_radius + 1)
        window_residual = (pred_series[window_start:window_end] - target_series[window_start:window_end]) / sigma_series[window_start:window_end]
        window_terms.append(
            F.smooth_l1_loss(
                window_residual,
                torch.zeros_like(window_residual),
                beta=cfg.experiment_huber_beta,
                reduction="mean",
            )
        )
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


def experiment_peak_diagnostics(
    cfg: Config,
    predictions: torch.Tensor,
    measurements: torch.Tensor,
    times: torch.Tensor,
    experiment: ExperimentalDataset,
    observable_ids: list[str],
) -> list[tuple[str, float, float, float, float]]:
    diagnostics = []
    focus_ids = set(cfg.experiment_focus_observables)
    for observable_idx, observable_id in enumerate(observable_ids):
        if observable_id not in focus_ids:
            continue
        observed_mask = experiment.observed_mask[:, observable_idx]
        if int(observed_mask.sum().item()) < 1:
            continue
        pred_series = predictions[observed_mask, observable_idx]
        data_series = measurements[observed_mask, observable_idx]
        observed_times = times[observed_mask]
        pred_peak_idx = int(torch.argmax(pred_series).item())
        data_peak_idx = int(torch.argmax(data_series).item())
        diagnostics.append(
            (
                observable_id,
                float(pred_series[pred_peak_idx].item()),
                float(data_series[data_peak_idx].item()),
                float(observed_times[pred_peak_idx].item()),
                float(observed_times[data_peak_idx].item()),
            )
        )
    return diagnostics


def experimental_trend_loss(
    cfg: Config,
    predicted_observables: torch.Tensor,
    measurements: torch.Tensor,
    sigmas: torch.Tensor,
    experiment: ExperimentalDataset,
) -> torch.Tensor:
    if predicted_observables.shape[0] < 2 or cfg.experiment_trend_weight <= 0.0:
        return predicted_observables.new_zeros(())

    residual_blocks = []
    weight_blocks = []
    time_axis = experiment.times.to(device=predicted_observables.device, dtype=predicted_observables.dtype)

    for observable_idx, observable_id in enumerate(experiment.observable_ids):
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
        interval_weights = experiment_time_weight_vector(
            cfg,
            interval_times,
            predicted_observables.device,
            predicted_observables.dtype,
        )
        observable_weight = observable_weight_vector(
            cfg,
            experiment,
            predicted_observables.device,
            predicted_observables.dtype,
        )[:, observable_idx : observable_idx + 1]
        weight_blocks.append(interval_weights * observable_weight)

    if not residual_blocks:
        return predicted_observables.new_zeros(())

    return weighted_smooth_l1_zero(
        torch.cat(residual_blocks, dim=0),
        torch.cat(weight_blocks, dim=0),
        cfg.experiment_huber_beta,
    )


def experimental_decay_loss(
    cfg: Config,
    predicted_observables: torch.Tensor,
    measurements: torch.Tensor,
    sigmas: torch.Tensor,
    experiment: ExperimentalDataset,
) -> torch.Tensor:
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
        time_weights = experiment_time_weight_vector(
            cfg,
            interval_times,
            predicted_observables.device,
            predicted_observables.dtype,
        )
        observable_weight = observable_weight_vector(
            cfg,
            experiment,
            predicted_observables.device,
            predicted_observables.dtype,
        )[:, observable_idx : observable_idx + 1]
        weight_blocks.append(combined_mask * time_weights * observable_weight)

    if not residual_blocks:
        return predicted_observables.new_zeros(())

    return weighted_smooth_l1_zero(
        torch.cat(residual_blocks, dim=0),
        torch.cat(weight_blocks, dim=0),
        cfg.experiment_huber_beta,
    )


def smooth_cap(value: torch.Tensor, cap: float) -> torch.Tensor:
    if cap <= 0.0:
        return value
    return cap * torch.log1p(value / cap)


def state_time_derivative(state: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    derivatives = []
    for idx in range(state.shape[1]):
        du_dt = torch.autograd.grad(
            state[:, idx : idx + 1],
            t_grid,
            grad_outputs=torch.ones_like(state[:, idx : idx + 1]),
            create_graph=True,
        )[0]
        derivatives.append(du_dt.unsqueeze(0).unsqueeze(0))
    return torch.cat(derivatives, dim=1)


def residual_loss(
    cfg: Config,
    model: nn.Module,
    reaction_model: UnifiedReactionModel,
    physical_parameter_model: LearnablePDECoefficients | None,
    initial_state: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    t_val: float,
) -> torch.Tensor:
    t_grid = torch.full_like(x, t_val, requires_grad=True)
    raw_out = model(build_pinn_input(cfg, x, y, z, t_grid))
    state = decode_state(raw_out, cfg, initial_state, t_grid)

    du_dt = state_time_derivative(state, t_grid)
    lap = spectral_laplacian(state)
    reaction = reaction_model(state, t_grid)
    residual = du_dt - (diffusion_tensor(cfg, state.device, physical_parameter_model) * lap + reaction)
    residual = residual / characteristic_scale(cfg, initial_state)
    channel_loss = F.smooth_l1_loss(
        residual,
        torch.zeros_like(residual),
        beta=cfg.pde_huber_beta,
        reduction="none",
    )
    weighted_loss = channel_loss * residual_weight_tensor(cfg, state.device)
    base_loss = weighted_loss.mean()
    return smooth_cap(base_loss, cfg.pde_soft_cap)


def trajectory_loss_scale(target: torch.Tensor, floor: float) -> torch.Tensor:
    return target.abs().amax(dim=0, keepdim=True).clamp_min(floor)


def trajectory_relative_loss_scale(target: torch.Tensor, floor: float, relative_floor_scale: float) -> torch.Tensor:
    amplitude_scale = trajectory_loss_scale(target, floor)
    relative_floor = amplitude_scale * relative_floor_scale
    return torch.maximum(target.abs(), relative_floor).clamp_min(floor)


def supervised_species_count(cfg: Config, prediction_dim: int, target_dim: int | None = None) -> int:
    available = prediction_dim if target_dim is None else min(prediction_dim, target_dim)
    return max(0, min(int(cfg.boehm_supervision_species_count), available))


def supervised_ic_species_count(cfg: Config, prediction_dim: int, target_dim: int) -> int:
    return max(0, min(int(cfg.ic_supervision_species_count), prediction_dim, target_dim))


def boehm_species_weight_vector(cfg: Config, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(
        [
            cfg.boehm_weight_nucpApA,
            cfg.boehm_weight_pApA,
            cfg.boehm_weight_STAT5A,
            cfg.boehm_weight_pApB,
            cfg.boehm_weight_nucpApB,
            cfg.boehm_weight_STAT5B,
            cfg.boehm_weight_nucpBpB,
            cfg.boehm_weight_pBpB,
            cfg.boehm_weight_RJ_active,
            cfg.boehm_weight_SOCS,
        ],
        device=device,
        dtype=dtype,
    ).view(1, len(SPECIES))


def boehm_trajectory_loss(
    cfg: Config,
    model: nn.Module,
    initial_state: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    boehm_target: torch.Tensor,
) -> torch.Tensor:
    integral_traj = predict_mean_trajectory(cfg, model, initial_state, x, y, z, cfg.eval_times)
    target = boehm_target.to(device=integral_traj.device, dtype=integral_traj.dtype)
    species_count = supervised_species_count(cfg, integral_traj.shape[1], target.shape[1])
    if species_count <= 0:
        return integral_traj.new_zeros(())
    integral_traj = integral_traj[:, :species_count]
    target = target[:, :species_count]
    if cfg.boehm_loss_mode == "relative":
        scale = trajectory_relative_loss_scale(target, cfg.residual_floor, cfg.boehm_relative_floor_scale)
    elif cfg.boehm_loss_mode == "strict_relative_l2":
        denominator = target.square().clamp_min(cfg.boehm_relative_epsilon)
        relative_square = (integral_traj - target).square() / denominator
        weights = boehm_species_weight_vector(cfg, relative_square.device, relative_square.dtype)[:, :species_count]
        return (relative_square * weights).sum() / weights.sum().clamp_min(1e-12)
    else:
        scale = trajectory_loss_scale(target, cfg.residual_floor)
    normalized_residual = (integral_traj - target) / scale
    channel_loss = F.smooth_l1_loss(
        normalized_residual,
        torch.zeros_like(normalized_residual),
        beta=1.0,
        reduction="none",
    )
    weights = boehm_species_weight_vector(cfg, channel_loss.device, channel_loss.dtype)[:, :species_count]
    return (channel_loss * weights).sum() / weights.sum().clamp_min(1e-12)


def imported_trajectory_anchor_loss(
    cfg: Config,
    mean_traj: torch.Tensor,
    anchor_target: torch.Tensor,
) -> torch.Tensor:
    if cfg.trajectory_anchor_all_species:
        target = anchor_target.to(device=mean_traj.device, dtype=mean_traj.dtype)
    else:
        target = anchor_target[:, :NUM_OBSERVABLE_SPECIES].to(device=mean_traj.device, dtype=mean_traj.dtype)
        mean_traj = mean_traj[:, :NUM_OBSERVABLE_SPECIES]
    scale = target.abs().amax(dim=0, keepdim=True).clamp_min(cfg.residual_floor)
    normalized_residual = (mean_traj - target) / scale
    return F.smooth_l1_loss(normalized_residual, torch.zeros_like(normalized_residual), beta=1.0)


def experimental_data_loss(
    cfg: Config,
    model: nn.Module,
    initial_state: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    experiment: ExperimentalDataset,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean_traj = predict_mean_trajectory(cfg, model, initial_state, x, y, z, tuple(float(t) for t in experiment.times.tolist()))
    predicted_observables = evaluate_experimental_observables(cfg, mean_traj, experiment)
    measurements = experiment.measurements.to(device=predicted_observables.device, dtype=predicted_observables.dtype)
    sigmas = experiment.sigmas.to(device=predicted_observables.device, dtype=predicted_observables.dtype)
    observed_mask = experiment.observed_mask.to(device=predicted_observables.device, dtype=predicted_observables.dtype)
    normalized_residual = torch.where(
        observed_mask > 0.0,
        (predicted_observables - measurements) / sigmas,
        torch.zeros_like(predicted_observables),
    )
    observable_weights = observable_weight_vector(cfg, experiment, predicted_observables.device, predicted_observables.dtype)
    time_weights = experiment_time_weight_vector(
        cfg,
        experiment.times,
        predicted_observables.device,
        predicted_observables.dtype,
    )
    pointwise_loss = weighted_smooth_l1_zero(
        normalized_residual,
        time_weights * observable_weights * observed_mask,
        cfg.experiment_huber_beta,
    )
    peak_loss, peak_window_loss = focused_peak_losses(cfg, predicted_observables, measurements, sigmas, experiment)
    trend_loss = experimental_trend_loss(cfg, predicted_observables, measurements, sigmas, experiment)
    decay_loss = experimental_decay_loss(cfg, predicted_observables, measurements, sigmas, experiment)
    total_loss = (
        pointwise_loss
        + cfg.experiment_peak_weight * peak_loss
        + cfg.experiment_peak_window_weight * peak_window_loss
        + cfg.experiment_trend_weight * trend_loss
        + cfg.experiment_decay_weight * decay_loss
    )
    return total_loss, pointwise_loss, peak_loss, peak_window_loss, trend_loss, decay_loss, mean_traj


def module_trainable_parameters(module: nn.Module | None) -> list[nn.Parameter]:
    if module is None:
        return []
    return [parameter for parameter in module.parameters() if parameter.requires_grad]


def unique_parameters(parameters: list[nn.Parameter]) -> list[nn.Parameter]:
    unique = []
    seen = set()
    for parameter in parameters:
        parameter_id = id(parameter)
        if parameter_id in seen:
            continue
        seen.add(parameter_id)
        unique.append(parameter)
    return unique


def train_pinn(
    cfg: Config,
    experiment: ExperimentalDataset | None = None,
    *,
    model_override: nn.Module | None = None,
    reaction_model_override: UnifiedReactionModel | None = None,
    physical_parameter_model_override: LearnablePDECoefficients | None = None,
    reference_initial_state_override: torch.Tensor | None = None,
    boehm_target_override: torch.Tensor | None = None,
    trajectory_anchor_target_override: torch.Tensor | None = None,
    freeze_reaction_model: bool = False,
    freeze_physical_parameter_model: bool = False,
):
    device = cfg.device
    x, y, z = make_grid(cfg, device)
    if cfg.learn_initial_state and reference_initial_state_override is not None:
        raise ValueError("learn_initial_state cannot be combined with reference_initial_state_override.")

    if reference_initial_state_override is None:
        reference_initial_state = initial_conditions(cfg, x, y, z)
    else:
        reference_initial_state = reference_initial_state_override.to(device=device, dtype=torch.float32)

    if cfg.learn_initial_state and cfg.boehm_weight > 0.0:
        raise ValueError("learn_initial_state requires boehm_weight = 0.0 so the ODE target is not frozen to stale initial conditions.")

    initial_state_model = LearnableInitialState(cfg, reference_initial_state).to(device) if cfg.learn_initial_state else None
    initial_state = initial_state_model() if initial_state_model is not None else reference_initial_state
    boehm_target = None
    if boehm_target_override is not None:
        boehm_target = boehm_target_override.to(device=device, dtype=torch.float32)
    elif cfg.boehm_weight > 0.0:
        boehm_target = solve_ode(cfg, initial_state).to(device)

    trajectory_anchor_target = None
    if trajectory_anchor_target_override is not None:
        trajectory_anchor_target = trajectory_anchor_target_override.to(device=device, dtype=torch.float32)
    elif cfg.trajectory_anchor_weight > 0.0:
        trajectory_anchor_target = load_trajectory_anchor_from_csv(cfg, device)
        if trajectory_anchor_target is None:
            trajectory_anchor_target = solve_imported_anchor_ode(cfg, device).to(device)

    if physical_parameter_model_override is not None:
        physical_parameter_model = physical_parameter_model_override.to(device)
    else:
        physical_parameter_model = LearnablePDECoefficients(cfg).to(device) if cfg.learn_pde_coefficients else None

    if model_override is not None:
        model = model_override.to(device)
    else:
        model = build_pinn_model(cfg, device)
    if reaction_model_override is not None:
        reaction_model = reaction_model_override.to(device)
    else:
        reaction_model = UnifiedReactionModel(cfg, initial_state, physical_parameter_model).to(device)

    if freeze_physical_parameter_model and physical_parameter_model is not None:
        physical_parameter_model.requires_grad_(False)
    if freeze_reaction_model:
        reaction_model.requires_grad_(False)

    params = list(model.parameters())
    if not freeze_reaction_model:
        params += module_trainable_parameters(reaction_model)
    if not freeze_physical_parameter_model:
        params += module_trainable_parameters(physical_parameter_model)
    if initial_state_model is not None:
        params += list(initial_state_model.parameters())
    params = unique_parameters(params)
    if not params:
        raise ValueError("No trainable parameters available for optimization.")

    optimizer = torch.optim.AdamW(
        params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    history = []
    for step in range(cfg.steps):
        optimizer.zero_grad()

        t_samples = sample_training_times(cfg, experiment, device)
        pde_loss = torch.zeros((), device=device)
        pde_weight = cfg.pde_weight
        if cfg.pde_warmup_steps > 0:
            pde_weight = cfg.pde_weight * min(1.0, float(step + 1) / float(cfg.pde_warmup_steps))

        if cfg.time_batch_strategy == "sequential":
            for t_sample in t_samples:
                sample_initial_state = initial_state_model() if initial_state_model is not None else reference_initial_state
                sample_loss = residual_loss(cfg, model, reaction_model, physical_parameter_model, sample_initial_state, x, y, z, t_sample.item())
                pde_loss = pde_loss + sample_loss.detach()
                scaled_sample = pde_weight * sample_loss / cfg.time_batch
                if torch.isfinite(scaled_sample):
                    scaled_sample.backward()
            pde_loss = pde_loss / cfg.time_batch
        else:
            current_initial_state = initial_state_model() if initial_state_model is not None else reference_initial_state
            for t_sample in t_samples:
                sample_loss = residual_loss(cfg, model, reaction_model, physical_parameter_model, current_initial_state, x, y, z, t_sample.item())
                pde_loss = pde_loss + sample_loss
            pde_loss = pde_loss / cfg.time_batch

        current_initial_state = initial_state_model() if initial_state_model is not None else reference_initial_state
        t0 = torch.zeros_like(x)
        pred0 = decode_state(model(build_pinn_input(cfg, x, y, z, t0)), cfg, current_initial_state, t0)
        ic_species_count = supervised_ic_species_count(cfg, pred0.shape[1], current_initial_state.shape[1])
        if ic_species_count > 0:
            ic_loss = F.mse_loss(pred0[:, :ic_species_count], current_initial_state[:, :ic_species_count])
        else:
            ic_loss = torch.zeros((), device=device)
        ode_loss = (
            boehm_trajectory_loss(cfg, model, current_initial_state, x, y, z, boehm_target)
            if boehm_target is not None
            else torch.zeros((), device=device)
        )
        if experiment is not None:
            data_loss, data_pointwise_loss, data_peak_loss, data_peak_window_loss, data_trend_loss, data_decay_loss, experiment_mean_traj = experimental_data_loss(
                cfg,
                model,
                current_initial_state,
                x,
                y,
                z,
                experiment,
            )
        else:
            data_loss = torch.zeros((), device=device)
            data_pointwise_loss = torch.zeros((), device=device)
            data_peak_loss = torch.zeros((), device=device)
            data_peak_window_loss = torch.zeros((), device=device)
            data_trend_loss = torch.zeros((), device=device)
            data_decay_loss = torch.zeros((), device=device)
            experiment_mean_traj = None
        reaction_reg = (
            reaction_model.regularization()
            if cfg.reaction_reg_weight > 0.0
            else torch.zeros((), device=device)
        )
        reaction_anchor_reg = reaction_model.anchor_regularization()
        initial_state_reg = (
            initial_state_model.regularization() if initial_state_model is not None else torch.zeros((), device=device)
        )
        pde_coefficient_reg = (
            physical_parameter_model.regularization()
            if physical_parameter_model is not None and cfg.pde_coefficient_reg_weight > 0.0
            else torch.zeros((), device=device)
        )
        if trajectory_anchor_target is not None:
            anchor_mean_traj = experiment_mean_traj
            if anchor_mean_traj is None:
                anchor_mean_traj = predict_mean_trajectory(cfg, model, current_initial_state, x, y, z, cfg.eval_times)
            trajectory_anchor_loss = imported_trajectory_anchor_loss(cfg, anchor_mean_traj, trajectory_anchor_target)
        else:
            trajectory_anchor_loss = torch.zeros((), device=device)

        auxiliary_loss = cfg.ic_weight * ic_loss
        if cfg.boehm_weight > 0.0:
            auxiliary_loss = auxiliary_loss + cfg.boehm_weight * ode_loss
        if cfg.trajectory_anchor_weight > 0.0:
            auxiliary_loss = auxiliary_loss + cfg.trajectory_anchor_weight * trajectory_anchor_loss
        if cfg.experiment_weight > 0.0:
            auxiliary_loss = auxiliary_loss + cfg.experiment_weight * data_loss
        if cfg.reaction_reg_weight > 0.0:
            auxiliary_loss = auxiliary_loss + cfg.reaction_reg_weight * reaction_reg
        if cfg.reaction_anchor_weight > 0.0:
            auxiliary_loss = auxiliary_loss + cfg.reaction_anchor_weight * reaction_anchor_reg
        if cfg.initial_state_reg_weight > 0.0:
            auxiliary_loss = auxiliary_loss + cfg.initial_state_reg_weight * initial_state_reg
        if cfg.pde_coefficient_reg_weight > 0.0:
            auxiliary_loss = auxiliary_loss + cfg.pde_coefficient_reg_weight * pde_coefficient_reg
        if cfg.initial_state_anchor_weight > 0.0:
            auxiliary_loss = auxiliary_loss + cfg.initial_state_anchor_weight * initial_state_reg
        loss = pde_weight * pde_loss + auxiliary_loss
        if not torch.isfinite(loss):
            print(f"step={step:04d} non-finite loss, skip")
            continue

        if cfg.time_batch_strategy == "sequential":
            auxiliary_loss.backward()
        else:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=cfg.grad_clip)
        optimizer.step()

        history.append(
            (
                step,
                loss.item(),
                pde_loss.item(),
                ic_loss.item(),
                ode_loss.item(),
                data_loss.item(),
                data_pointwise_loss.item(),
                data_peak_loss.item(),
                data_peak_window_loss.item(),
                data_trend_loss.item(),
                data_decay_loss.item(),
                reaction_reg.item(),
                pde_coefficient_reg.item(),
                initial_state_reg.item(),
                pde_weight,
            )
        )
        if step % 20 == 0 or step == cfg.steps - 1:
            print(
                f"step={step:04d} loss={loss.item():.6f} "
                f"pde={pde_loss.item():.6f} ic={ic_loss.item():.6f} "
                f"ode={ode_loss.item():.6f} traj_anchor={trajectory_anchor_loss.item():.6f} data={data_loss.item():.6f} "
                f"data_pt={data_pointwise_loss.item():.6f} data_peak={data_peak_loss.item():.6f} "
                f"data_win={data_peak_window_loss.item():.6f} data_trend={data_trend_loss.item():.6f} data_decay={data_decay_loss.item():.6f} "
                f"reg={reaction_reg.item():.6f} coeff_reg={pde_coefficient_reg.item():.6f} init_reg={initial_state_reg.item():.6f} pde_w={pde_weight:.4f}"
            )

    final_initial_state = (initial_state_model() if initial_state_model is not None else reference_initial_state).detach()
    return model, reaction_model, physical_parameter_model, history, (x, y, z), final_initial_state, boehm_target


def evaluate_pinn(
    cfg: Config,
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    initial_state: torch.Tensor | None = None,
):
    if initial_state is None:
        initial_state = initial_conditions(cfg, x, y, z)
    fields = []
    with torch.no_grad():
        for t_eval in cfg.eval_times:
            t_grid = torch.full_like(x, t_eval)
            state = decode_state(model(build_pinn_input(cfg, x, y, z, t_grid)), cfg, initial_state, t_grid).cpu()
            fields.append(state)
    field = torch.stack(fields, dim=0)
    mean_traj = field.mean(dim=(-1, -2, -3)).squeeze(1)
    return field, mean_traj


def rk4_step(cfg: Config, state: torch.Tensor, current_t: float, dt: float) -> torch.Tensor:
    def rhs(cur_state: torch.Tensor, t_val: float):
        return boehm2014_reaction_terms(cfg, cur_state.view(1, len(SPECIES), 1, 1, 1), t_val).view(len(SPECIES))

    k1 = rhs(state, current_t)
    k2 = rhs(state + 0.5 * dt * k1, current_t + 0.5 * dt)
    k3 = rhs(state + 0.5 * dt * k2, current_t + 0.5 * dt)
    k4 = rhs(state + dt * k3, current_t + dt)
    next_state = state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return next_state.clamp_min(0.0)


def solve_ode(cfg: Config, initial_state: torch.Tensor) -> torch.Tensor:
    initial_mean = initial_state.mean(dim=(-1, -2, -3)).squeeze(0).detach().to(dtype=torch.float64, device="cpu")
    t_eval = np.asarray(cfg.eval_times, dtype=float)

    if solve_ivp is not None and len(t_eval) > 0:
        max_step = max(cfg.max_adaptive_dt, cfg.time_horizon / 200.0)

        def rhs_numpy(t_val: float, state_vec: np.ndarray) -> np.ndarray:
            torch_state = torch.from_numpy(state_vec).to(dtype=torch.float64).view(1, len(SPECIES), 1, 1, 1)
            rhs_val = boehm2014_reaction_terms(cfg, torch_state, float(t_val)).view(len(SPECIES))
            return rhs_val.detach().cpu().numpy()

        for method in ("BDF", "Radau"):
            solution = solve_ivp(
                rhs_numpy,
                (float(t_eval[0]), float(t_eval[-1])),
                initial_mean.numpy(),
                method=method,
                t_eval=t_eval,
                max_step=max_step,
                rtol=1e-5,
                atol=1e-8,
            )
            if solution.success and np.isfinite(solution.y).all():
                return torch.from_numpy(np.maximum(solution.y.T, 0.0)).to(dtype=torch.float32)

    state = initial_mean.to(device=cfg.device)
    traj = []
    current_t = 0.0
    base_step_cap = max(cfg.ode_dt, cfg.time_horizon / 2000.0)
    adaptive_step_cap = max(cfg.max_adaptive_dt, cfg.time_horizon / 200.0)
    for target_t in cfg.eval_times:
        while current_t + 1e-12 < target_t:
            rhs_now = boehm2014_reaction_terms(
                cfg,
                state.view(1, len(SPECIES), 1, 1, 1),
                current_t,
            ).view(len(SPECIES))
            state_scale = torch.max(state.abs(), torch.full_like(state, 1e-8))
            rel_rate = torch.max(rhs_now.abs() / state_scale).item()
            if rel_rate > 0.0:
                adaptive_dt = min(adaptive_step_cap, cfg.max_relative_step / rel_rate)
            else:
                adaptive_dt = adaptive_step_cap

            step = min(base_step_cap, adaptive_dt, target_t - current_t)
            state = rk4_step(cfg, state, current_t, step)
            if not torch.isfinite(state).all():
                raise RuntimeError(f"Non-finite ODE state encountered near t={current_t:.6f}")
            current_t += step
        traj.append(state.detach().cpu().unsqueeze(0))
    return torch.cat(traj, dim=0).to(dtype=torch.float32)


def solve_imported_anchor_ode(cfg: Config, device: str) -> torch.Tensor:
    state = trajectory_anchor_initial_state(cfg, device).mean(dim=(-1, -2, -3)).squeeze(0).to(dtype=torch.float64, device=device)
    traj = []
    current_t = 0.0
    base_step_cap = max(cfg.ode_dt, cfg.time_horizon / 2000.0)
    adaptive_step_cap = max(cfg.max_adaptive_dt, cfg.time_horizon / 200.0)

    def rhs(cur_state: torch.Tensor, t_val: float) -> torch.Tensor:
        return scaled_mechanistic_reaction_terms(cfg, cur_state.view(1, len(SPECIES), 1, 1, 1), t_val).view(len(SPECIES))

    for target_t in cfg.eval_times:
        while current_t + 1e-12 < target_t:
            rhs_now = rhs(state, current_t)
            state_scale = torch.max(state.abs(), torch.full_like(state, 1e-8))
            rel_rate = torch.max(rhs_now.abs() / state_scale).item()
            if rel_rate > 0.0:
                adaptive_dt = min(adaptive_step_cap, cfg.max_relative_step / rel_rate)
            else:
                adaptive_dt = adaptive_step_cap

            step = min(base_step_cap, adaptive_dt, target_t - current_t)
            k1 = rhs(state, current_t)
            k2 = rhs(state + 0.5 * step * k1, current_t + 0.5 * step)
            k3 = rhs(state + 0.5 * step * k2, current_t + 0.5 * step)
            k4 = rhs(state + step * k3, current_t + step)
            state = (state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0).clamp_min(0.0)
            current_t += step
        traj.append(state.detach().cpu().unsqueeze(0))
    return torch.cat(traj, dim=0).to(dtype=torch.float32)


def solve_learned_reaction_ode(
    cfg: Config,
    reaction_model: UnifiedReactionModel,
    initial_state: torch.Tensor,
    times: list[float] | tuple[float, ...] | None = None,
) -> torch.Tensor:
    from scipy.integrate import solve_ivp

    eval_times = tuple(cfg.eval_times if times is None else times)
    first_param = next(iter(reaction_model.parameters()), None)
    original_device = first_param.device if first_param is not None else torch.device("cpu")
    solver_device = original_device if not cfg.forward_use_bdf_segments else torch.device("cpu")
    solver_dtype = torch.float64 if cfg.forward_use_bdf_segments else torch.float32
    state0 = initial_state.mean(dim=(-1, -2, -3)).squeeze(0).detach().to(device=solver_device, dtype=solver_dtype)
    conserved_blocks = torch.tensor(
        [
            [2.0, 2.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0],
        ],
        dtype=solver_dtype,
        device=solver_device,
    )
    conserved_gram = conserved_blocks @ conserved_blocks.T
    socs_min_cap = max(cfg.forward_socs_min_cap_multiplier * max(cfg.initial_socs, cfg.forward_state_floor), cfg.forward_state_floor)
    observable_mass_targets = conserved_blocks @ state0[:NUM_OBSERVABLE_SPECIES]

    reaction_model = reaction_model.to(solver_device)
    reaction_model.eval()

    learned_rate_scales = reaction_model.current_rate_scales().detach().to(device=solver_device, dtype=solver_dtype)
    socs_induction_rate = float(cfg.k_socs_induction * learned_rate_scales[18].item())
    socs_decay_rate = max(float(cfg.k_socs_decay * learned_rate_scales[19].item()), 1e-8)

    def current_socs_cap(cur_state: torch.Tensor) -> float:
        nuclear_signal = (
            cur_state[0].item() + cur_state[4].item() + cur_state[6].item()
        ) / max(cfg.total_stat5, 1e-6)
        quasi_steady_cap = cfg.forward_socs_cap_multiplier * socs_induction_rate * max(nuclear_signal, 0.0) / socs_decay_rate
        return max(socs_min_cap, quasi_steady_cap)

    def sanitize_state(cur_state: torch.Tensor) -> torch.Tensor:
        safe_state = torch.nan_to_num(
            cur_state,
            nan=cfg.forward_state_floor,
            posinf=cfg.forward_rhs_limit,
            neginf=cfg.forward_state_floor,
        ).to(dtype=solver_dtype)
        safe_state = safe_state.clamp_min(cfg.forward_state_floor)
        safe_state[NUM_OBSERVABLE_SPECIES] = safe_state[NUM_OBSERVABLE_SPECIES].clamp(cfg.forward_state_floor, 1.0)
        return safe_state

    def project_observable_derivative(observable_state: torch.Tensor, observable_deriv: torch.Tensor) -> torch.Tensor:
        active_mask = observable_state > cfg.forward_state_floor * 10.0
        if active_mask.any():
            masked_blocks = conserved_blocks * active_mask.to(dtype=solver_dtype).unsqueeze(0)
            gram = masked_blocks @ masked_blocks.T
            if torch.linalg.det(gram).abs().item() > 1e-12:
                lagrange = torch.linalg.solve(gram, (masked_blocks @ observable_deriv).unsqueeze(1)).squeeze(1)
                return observable_deriv - masked_blocks.T @ lagrange
        lagrange = torch.linalg.solve(conserved_gram, (conserved_blocks @ observable_deriv).unsqueeze(1)).squeeze(1)
        return observable_deriv - conserved_blocks.T @ lagrange

    def weak_project_selected_state(observable_state: torch.Tensor) -> torch.Tensor:
        if cfg.forward_weak_state_projection_strength <= 0.0:
            return observable_state

        projected = observable_state.clone()
        relaxed_targets = observable_mass_targets * float(cfg.forward_weak_state_projection_buffer)

        a_other = 2.0 * projected[0] + projected[2] + projected[3] + projected[4]
        a_cap = ((relaxed_targets[0] - a_other) / 2.0).clamp_min(cfg.forward_state_floor)
        if projected[1] > a_cap:
            projected[1] = torch.lerp(projected[1], a_cap, float(cfg.forward_weak_state_projection_strength))

        b_other = projected[3] + projected[4] + projected[5] + 2.0 * projected[6]
        b_cap = ((relaxed_targets[1] - b_other) / 2.0).clamp_min(cfg.forward_state_floor)
        if projected[7] > b_cap:
            projected[7] = torch.lerp(projected[7], b_cap, float(cfg.forward_weak_state_projection_strength))

        return projected

    def project_state(cur_state: torch.Tensor) -> torch.Tensor:
        projected = sanitize_state(cur_state)
        projected[:NUM_OBSERVABLE_SPECIES] = weak_project_selected_state(projected[:NUM_OBSERVABLE_SPECIES])
        projected[NUM_OBSERVABLE_SPECIES] = projected[NUM_OBSERVABLE_SPECIES].clamp(cfg.forward_state_floor, 1.0)
        return projected

    def rhs_tensor(cur_state: torch.Tensor, t_val: float) -> torch.Tensor:
        cur_state = sanitize_state(cur_state)
        socs_cap = current_socs_cap(cur_state)
        with torch.no_grad():
            deriv = reaction_model(cur_state.view(1, len(SPECIES), 1, 1, 1), float(t_val)).view(len(SPECIES)).to(dtype=solver_dtype)
        deriv = torch.nan_to_num(
            deriv,
            nan=0.0,
            posinf=cfg.forward_rhs_limit,
            neginf=-cfg.forward_rhs_limit,
        ).clamp(-cfg.forward_rhs_limit, cfg.forward_rhs_limit)
        deriv[:NUM_OBSERVABLE_SPECIES] = project_observable_derivative(cur_state[:NUM_OBSERVABLE_SPECIES], deriv[:NUM_OBSERVABLE_SPECIES])
        if cur_state[NUM_OBSERVABLE_SPECIES] <= cfg.forward_state_floor and deriv[NUM_OBSERVABLE_SPECIES] < 0.0:
            deriv[NUM_OBSERVABLE_SPECIES] = 0.0
        if cur_state[NUM_OBSERVABLE_SPECIES] >= 1.0 and deriv[NUM_OBSERVABLE_SPECIES] > 0.0:
            deriv[NUM_OBSERVABLE_SPECIES] = 0.0
        if cur_state[NUM_OBSERVABLE_SPECIES + 1] <= cfg.forward_state_floor and deriv[NUM_OBSERVABLE_SPECIES + 1] < 0.0:
            deriv[NUM_OBSERVABLE_SPECIES + 1] = 0.0
        socs_buffered_cap = max(cfg.forward_socs_cap_buffer * socs_cap, socs_min_cap)
        if cur_state[NUM_OBSERVABLE_SPECIES + 1] > socs_buffered_cap:
            excess = cur_state[NUM_OBSERVABLE_SPECIES + 1] - socs_buffered_cap
            relaxation_tau = max(cfg.forward_socs_cap_relaxation / socs_decay_rate, cfg.ode_dt)
            deriv[NUM_OBSERVABLE_SPECIES + 1] = torch.minimum(
                deriv[NUM_OBSERVABLE_SPECIES + 1],
                -excess / relaxation_tau,
            )
        if not torch.isfinite(deriv).all():
            raise RuntimeError(f"learned-reaction RHS became non-finite near t={t_val:.6f}")
        return deriv

    def log_rhs_tensor(log_state: torch.Tensor, t_val: float) -> torch.Tensor:
        state = torch.exp(log_state)
        deriv = rhs_tensor(state, t_val)
        log_deriv = deriv / state.clamp_min(cfg.forward_state_floor)
        return torch.nan_to_num(
            log_deriv,
            nan=0.0,
            posinf=cfg.forward_log_rate_cap,
            neginf=-cfg.forward_log_rate_cap,
        ).clamp(-cfg.forward_log_rate_cap, cfg.forward_log_rate_cap)

    def rhs(t_val: float, cur_state_np) -> list[float]:
        cur_state = torch.tensor(cur_state_np, dtype=solver_dtype, device=solver_device)
        return rhs_tensor(cur_state, t_val).detach().cpu().numpy()

    current_state = project_state(state0.clone())
    current_t = 0.0
    trajectory = []
    for target_t in eval_times:
        target_t = float(target_t)
        if target_t <= current_t + 1e-12:
            trajectory.append(current_state.clone().unsqueeze(0))
            continue

        solution = None
        if cfg.forward_use_bdf_segments:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    solution = solve_ivp(
                        rhs,
                        (current_t, target_t),
                        current_state.numpy(),
                        method="BDF",
                        t_eval=[target_t],
                        atol=1e-6,
                        rtol=1e-4,
                        max_step=min(cfg.max_adaptive_dt, target_t - current_t),
                    )
            except RuntimeWarning:
                solution = None

        if solution is not None and solution.success and solution.y.shape[1] == 1:
            current_state = project_state(torch.from_numpy(solution.y[:, -1]).to(device=solver_device, dtype=solver_dtype))
        else:
            remaining = target_t - current_t
            local_t = current_t
            initial_log_state = torch.log(sanitize_state(current_state))
            initial_log_rate = log_rhs_tensor(initial_log_state, local_t)
            rate_scale = max(initial_log_rate.abs().max().item(), 1e-8)
            estimated_substeps = int(math.ceil(remaining * rate_scale / max(cfg.max_relative_step, 1e-8)))
            substeps = min(max(cfg.forward_min_substeps, 256), max(cfg.forward_min_substeps, estimated_substeps))
            dt = remaining / float(substeps)
            if dt <= 0.0:
                raise RuntimeError(f"learned-reaction forward fallback produced non-positive step near t={local_t:.6f}")
            for _ in range(substeps):
                log_state = torch.log(sanitize_state(current_state))
                k1 = log_rhs_tensor(log_state, local_t)
                k2 = log_rhs_tensor(log_state + 0.5 * dt * k1, local_t + 0.5 * dt)
                k3 = log_rhs_tensor(log_state + 0.5 * dt * k2, local_t + 0.5 * dt)
                k4 = log_rhs_tensor(log_state + dt * k3, local_t + dt)
                next_log_state = log_state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
                current_state = project_state(torch.exp(next_log_state))
                local_t += dt
                if not torch.isfinite(current_state).all():
                    raise RuntimeError(f"learned-reaction forward fallback became non-finite near t={local_t:.6f}")

        current_t = target_t
        trajectory.append(current_state.clone().unsqueeze(0))

    reaction_model = reaction_model.to(original_device)
    return torch.cat(trajectory, dim=0).to(dtype=torch.float32)


def save_inferred_parameter_bundle(
    cfg: Config,
    reaction_model: UnifiedReactionModel,
    physical_parameter_model: LearnablePDECoefficients | None,
    initial_state: torch.Tensor,
    output_tag: str,
) -> Path:
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{output_tag}" if output_tag else ""
    bundle_path = out_dir / f"stat5_inferred_parameter_bundle{suffix}.json"

    payload = {
        "species": SPECIES,
        "observable_species": OBSERVABLE_SPECIES,
        "hidden_species": HIDDEN_SPECIES,
        "eval_times": [float(value) for value in cfg.eval_times],
        "time_horizon": float(cfg.time_horizon),
        "initial_state_mean": {
            name: float(value)
            for name, value in zip(SPECIES, initial_state.mean(dim=(-1, -2, -3)).squeeze(0).detach().cpu().tolist())
        },
        "reaction_scales": reaction_model.mechanistic_scale_dict(),
        "physical_coefficients": reaction_model.physical_coefficients().detach().cpu().tolist(),
    }
    if physical_parameter_model is not None:
        payload["diffusion"] = physical_parameter_model.diffusion_dict()
        payload["learned_rate_scales"] = physical_parameter_model.rate_scale_dict()
    else:
        payload["diffusion"] = {
            name: float(value)
            for name, value in zip(
                SPECIES,
                diffusion_tensor(cfg, cfg.device).view(len(SPECIES)).detach().cpu().tolist(),
            )
        }
        payload["learned_rate_scales"] = reaction_model.mechanistic_scale_dict()

    with bundle_path.open("w") as f:
        json.dump(payload, f, indent=2)
    return bundle_path


def rmse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((a - b) ** 2, dim=0))


def save_outputs(
    cfg: Config,
    reaction_model: UnifiedReactionModel,
    physical_parameter_model: LearnablePDECoefficients | None,
    history,
    field: torch.Tensor,
    mean_traj: torch.Tensor,
    ode_traj: torch.Tensor | None,
    experiment: ExperimentalDataset | None = None,
):
    if ode_traj is not None:
        ode_traj = ode_traj.detach().cpu()
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_{cfg.output_tag}" if cfg.output_tag else ""

    csv_path = out_dir / f"stat5_rd_3d_pinn_vs_ode{suffix}.csv"
    fig_path = out_dir / f"stat5_rd_3d_pinn_vs_ode{suffix}.png"
    slice_path = out_dir / f"stat5_rd_3d_pinn_slices{suffix}.png"
    report_path = out_dir / f"stat5_rd_3d_pinn_report{suffix}.txt"
    loss_path = out_dir / f"stat5_rd_3d_pinn_loss{suffix}.csv"
    experiment_csv_path = out_dir / f"stat5_rd_3d_pinn_experiment_fit{suffix}.csv"
    experiment_fig_path = out_dir / f"stat5_rd_3d_pinn_experiment_fit{suffix}.png"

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

    with loss_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "pde", "ic", "ode", "data", "data_pointwise", "data_peak", "data_peak_window", "data_trend", "data_decay", "reaction_reg", "pde_coefficient_reg", "initial_state_reg", "pde_weight"])
        for item in history:
            writer.writerow(item)

    if ode_traj is not None:
        ncols = 2
        nrows = math.ceil(len(SPECIES) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.2 * nrows), sharex=True)
        axes = axes.ravel()
        time_axis = list(cfg.eval_times)
        for idx, name in enumerate(SPECIES):
            axes[idx].plot(time_axis, mean_traj[:, idx].numpy(), linewidth=2.0, label="PINN spatial integral")
            axes[idx].plot(time_axis, ode_traj[:, idx].numpy(), "--", linewidth=1.8, label="Boehm 2014 ODE")
            axes[idx].set_title(name)
            axes[idx].grid(True, alpha=0.3)
            if idx >= len(SPECIES) - ncols:
                axes[idx].set_xlabel("t")
        for ax in axes[len(SPECIES) :]:
            ax.axis("off")
        axes[0].legend()
        fig.suptitle("3D STAT5 reaction-diffusion PINN vs Boehm 2014 ODE target")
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
        ax.set_xlabel("y index")
        ax.set_ylabel("x index")
        fig.colorbar(image, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(slice_path, dpi=160)
    plt.close(fig)

    per_species_rmse = rmse(mean_traj, ode_traj) if ode_traj is not None else None
    global_rmse = torch.sqrt(torch.mean((mean_traj - ode_traj) ** 2)).item() if ode_traj is not None else None
    experiment_rmse = None
    if experiment is not None:
        experiment_predictions = evaluate_experimental_observables(cfg, mean_traj, experiment).detach().cpu()
        experiment_measurements = experiment.measurements.detach().cpu()
        experiment_sigmas = experiment.sigmas.detach().cpu()
        experiment_mask = experiment.observed_mask.detach().cpu().to(dtype=experiment_predictions.dtype)
        experiment_rmse = torch.sqrt(
            ((experiment_predictions - experiment_measurements).square() * experiment_mask).sum(dim=0)
            / experiment_mask.sum(dim=0).clamp_min(1.0)
        )
        peak_diagnostics = experiment_peak_diagnostics(
            cfg,
            experiment_predictions,
            experiment_measurements,
            experiment.times.detach().cpu(),
            experiment,
            experiment.observable_ids,
        )

        with experiment_csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            header = ["t"]
            for observable_id in experiment.observable_ids:
                header.extend(
                    [
                        f"{observable_id}_pred",
                        f"{observable_id}_data",
                        f"{observable_id}_sigma",
                        f"{observable_id}_diff",
                    ]
                )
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
            axes[idx].errorbar(
                [time_axis[time_idx] for time_idx, is_observed in enumerate(observed_mask) if is_observed],
                experiment_measurements[observed_mask, idx].numpy(),
                yerr=experiment_sigmas[observed_mask, idx].numpy(),
                fmt="o",
                capsize=3,
                label="measurement",
            )
            axes[idx].set_title(observable_id)
            axes[idx].grid(True, alpha=0.3)
        axes[0].legend()
        axes[-1].set_xlabel("t")
        fig.tight_layout()
        fig.savefig(experiment_fig_path, dpi=160)
        plt.close(fig)

    normalized_coeff_mse = reaction_model.regularization().detach().cpu().item()
    anchor_coeff_mse = reaction_model.anchor_regularization().detach().cpu().item()
    residual_coeff_mse = reaction_model.residual_magnitude().detach().cpu().item()
    physical_coeff_mse = torch.mean(reaction_model.physical_coefficients().detach().cpu().square()).item()
    observable_total_source_summary = reaction_model.observable_total_source_summary()
    observable_total_top_features = reaction_model.observable_total_top_non_source_features()
    with report_path.open("w") as f:
        f.write("3D STAT5 reaction-diffusion PINN with unified reaction template vs Boehm 2014 ODE\n\n")
        f.write(format_model_equations())
        f.write("\n\n")
        f.write(f"device = {cfg.device}\n")
        f.write(f"pinn_backbone = {cfg.pinn_backbone}\n")
        f.write(f"grid = ({cfg.nx}, {cfg.ny}, {cfg.nz})\n")
        f.write(f"modes = ({cfg.modes_x}, {cfg.modes_y}, {cfg.modes_z})\n")
        f.write(f"time_batch = {cfg.time_batch}\n")
        f.write(f"time_batch_strategy = {cfg.time_batch_strategy}\n")
        f.write(f"time_horizon = {cfg.time_horizon}\n")
        f.write(f"steps = {cfg.steps}\n")
        f.write(f"lr = {cfg.lr}\n")
        f.write(f"pde_weight = {cfg.pde_weight}\n")
        f.write(f"ic_weight = {cfg.ic_weight}\n")
        f.write(f"boehm_weight = {cfg.boehm_weight}\n")
        f.write(f"experiment_weight = {cfg.experiment_weight}\n")
        f.write(f"experiment_absolute_multiplier = {cfg.experiment_absolute_multiplier}\n")
        f.write(f"experiment_early_time_end = {cfg.experiment_early_time_end}\n")
        f.write(f"experiment_early_time_multiplier = {cfg.experiment_early_time_multiplier}\n")
        f.write(f"experiment_late_time_start = {cfg.experiment_late_time_start}\n")
        f.write(f"experiment_late_time_multiplier = {cfg.experiment_late_time_multiplier}\n")
        f.write(f"experiment_decay_weight = {cfg.experiment_decay_weight}\n")
        if cfg.experiment_absolute_data_csv:
            f.write(f"experiment_absolute_data_csv = {cfg.experiment_absolute_data_csv}\n")
        if cfg.experiment_absolute_observable_csv:
            f.write(f"experiment_absolute_observable_csv = {cfg.experiment_absolute_observable_csv}\n")
        f.write(f"forward_weak_state_projection_strength = {cfg.forward_weak_state_projection_strength}\n")
        f.write(f"forward_weak_state_projection_buffer = {cfg.forward_weak_state_projection_buffer}\n")
        f.write(f"enforce_observable_total_source_terms_only = {cfg.enforce_observable_total_source_terms_only}\n")
        f.write(f"learn_initial_state = {cfg.learn_initial_state}\n")
        f.write(f"initial_state_max_log_offset = {cfg.initial_state_max_log_offset}\n")
        f.write(f"initial_state_reg_weight = {cfg.initial_state_reg_weight}\n")
        f.write(f"reaction_reg_weight = {cfg.reaction_reg_weight}\n")
        f.write(f"reaction_residual_scale = {cfg.reaction_residual_scale}\n")
        f.write(f"reaction_import_residual_scale = {cfg.reaction_import_residual_scale}\n")
        f.write(f"reaction_export_residual_scale = {cfg.reaction_export_residual_scale}\n")
        f.write(f"reaction_homodimer_residual_scale = {cfg.reaction_homodimer_residual_scale}\n")
        f.write(f"reaction_heterodimer_residual_scale = {cfg.reaction_heterodimer_residual_scale}\n")
        f.write(f"reaction_zero_residual_scale = {cfg.reaction_zero_residual_scale}\n")
        f.write(f"reaction_ab_branch_multiplier = {cfg.reaction_ab_branch_multiplier}\n")
        f.write(f"reaction_b_branch_multiplier = {cfg.reaction_b_branch_multiplier}\n")
        f.write(f"reaction_init_phos_aa_scale = {cfg.reaction_init_phos_aa_scale}\n")
        f.write(f"reaction_init_phos_ab_scale = {cfg.reaction_init_phos_ab_scale}\n")
        f.write(f"reaction_init_phos_bb_scale = {cfg.reaction_init_phos_bb_scale}\n")
        f.write(f"reaction_init_imp_aa_scale = {cfg.reaction_init_imp_aa_scale}\n")
        f.write(f"reaction_init_imp_ab_scale = {cfg.reaction_init_imp_ab_scale}\n")
        f.write(f"reaction_init_imp_bb_scale = {cfg.reaction_init_imp_bb_scale}\n")
        f.write(f"reaction_init_exp_aa_scale = {cfg.reaction_init_exp_aa_scale}\n")
        f.write(f"reaction_init_exp_ab_scale = {cfg.reaction_init_exp_ab_scale}\n")
        f.write(f"reaction_init_exp_bb_scale = {cfg.reaction_init_exp_bb_scale}\n")
        f.write(f"reaction_init_epo_decay_scale = {cfg.reaction_init_epo_decay_scale}\n")
        f.write(f"reaction_anchor_weight = {cfg.reaction_anchor_weight}\n")
        f.write(f"initial_state_anchor_weight = {cfg.initial_state_anchor_weight}\n")
        f.write(f"trajectory_anchor_weight = {cfg.trajectory_anchor_weight}\n")
        f.write(f"trajectory_anchor_csv = {cfg.trajectory_anchor_csv}\n")
        f.write(
            "trajectory_anchor_initial_state = "
            f"[{cfg.trajectory_anchor_nucpApA_init}, {cfg.trajectory_anchor_pApA_init}, {cfg.trajectory_anchor_STAT5A_init}, "
            f"{cfg.trajectory_anchor_pApB_init}, {cfg.trajectory_anchor_nucpApB_init}, {cfg.trajectory_anchor_STAT5B_init}, "
            f"{cfg.trajectory_anchor_nucpBpB_init}, {cfg.trajectory_anchor_pBpB_init}]\n"
        )
        f.write(f"reaction_scale_floor = {cfg.reaction_scale_floor}\n")
        f.write(f"learn_pde_coefficients = {cfg.learn_pde_coefficients}\n")
        f.write(f"pde_coefficient_reg_weight = {cfg.pde_coefficient_reg_weight}\n")
        f.write(f"diffusion_max_log_offset = {cfg.diffusion_max_log_offset}\n")
        f.write(f"reaction_rate_max_log_offset = {cfg.reaction_rate_max_log_offset}\n")
        f.write(f"time_sampling_strategy = {cfg.time_sampling_strategy}\n")
        f.write(f"observation_time_fraction = {cfg.observation_time_fraction}\n")
        f.write(f"early_observation_fraction = {cfg.early_observation_fraction}\n")
        f.write(f"observation_time_jitter = {cfg.observation_time_jitter}\n")
        f.write(f"early_time_fraction = {cfg.early_time_fraction}\n")
        f.write(f"early_time_horizon_fraction = {cfg.early_time_horizon_fraction}\n")
        f.write(f"phospho_papa_init_boost = {cfg.phospho_papa_init_boost}\n")
        f.write(f"phospho_papb_init_boost = {cfg.phospho_papb_init_boost}\n")
        f.write(f"phospho_pbpb_init_boost = {cfg.phospho_pbpb_init_boost}\n")
        f.write(f"phospho_bias_decay = {cfg.phospho_bias_decay}\n")
        f.write(f"phospho_bias_papa = {cfg.phospho_bias_papa}\n")
        f.write(f"phospho_bias_papb = {cfg.phospho_bias_papb}\n")
        f.write(f"phospho_bias_pbpb = {cfg.phospho_bias_pbpb}\n")
        f.write(f"experiment_trend_weight = {cfg.experiment_trend_weight}\n")
        f.write(f"pde_warmup_steps = {cfg.pde_warmup_steps}\n")
        f.write(f"max_log_deviation = {cfg.max_log_deviation}\n")
        f.write(f"state_density_parameterization = {cfg.state_density_parameterization}\n")
        f.write(f"state_time_gate = {cfg.state_time_gate}\n")
        f.write(f"state_time_gate_power = {cfg.state_time_gate_power}\n")
        f.write(f"state_time_gate_beta = {cfg.state_time_gate_beta}\n")
        f.write(f"state_absolute_scale_floor = {cfg.state_absolute_scale_floor}\n")
        f.write(f"normalized_reaction_residual_mse = {normalized_coeff_mse:.8f}\n")
        f.write(f"anchored_reaction_relative_mse = {anchor_coeff_mse:.8f}\n")
        f.write(f"scaled_reaction_residual_mse = {residual_coeff_mse:.8f}\n")
        f.write(f"physical_reaction_coeff_mse = {physical_coeff_mse:.8f}\n")
        f.write(
            "observable_total_source_feature_sums = "
            f"const:{observable_total_source_summary['constant']:.8f}, "
            f"time_linear:{observable_total_source_summary['time_linear']:.8f}, "
            f"time_exp:{observable_total_source_summary['time_exp']:.8f}\n"
        )
        for feature_idx, feature_value in observable_total_top_features:
            f.write(f"observable_total_top_feature({reaction_model.feature_name(feature_idx)}) = {feature_value:.8f}\n")
        import_count, export_count, homodimer_count, heterodimer_count, zero_count = reaction_model.group_counts()
        f.write(
            "reaction_group_counts = "
            f"import:{import_count}, export:{export_count}, "
            f"homodimer:{homodimer_count}, heterodimer:{heterodimer_count}, zero:{zero_count}\n"
        )
        f.write(
            "residual_weights = "
            f"[{cfg.residual_w_nucpApA}, {cfg.residual_w_pApA}, {cfg.residual_w_STAT5A}, "
            f"{cfg.residual_w_pApB}, {cfg.residual_w_nucpApB}, {cfg.residual_w_STAT5B}, "
            f"{cfg.residual_w_nucpBpB}, {cfg.residual_w_pBpB}, {cfg.residual_w_RJ_active}, {cfg.residual_w_SOCS}]\n"
        )
        if physical_parameter_model is not None:
            for name, value in physical_parameter_model.diffusion_dict().items():
                f.write(f"learned_diffusion({name}) = {value:.8f}\n")
            for name, value in physical_parameter_model.rate_scale_dict().items():
                f.write(f"learned_rate_scale({name}) = {value:.8f}\n")
        if global_rmse is not None and per_species_rmse is not None:
            f.write(f"global_rmse = {global_rmse:.8f}\n")
            for idx, name in enumerate(SPECIES):
                f.write(f"RMSE({name}) = {per_species_rmse[idx].item():.8f}\n")
        else:
            f.write("global_rmse = skipped\n")
        if experiment is not None and experiment_rmse is not None:
            for idx, observable_id in enumerate(experiment.observable_ids):
                f.write(f"RMSE_obs({observable_id}) = {experiment_rmse[idx].item():.8f}\n")
            for observable_id, pred_peak, data_peak, pred_peak_t, data_peak_t in peak_diagnostics:
                f.write(
                    f"peak_obs({observable_id}) = pred_peak:{pred_peak:.8f}, data_peak:{data_peak:.8f}, "
                    f"pred_t:{pred_peak_t:.8f}, data_t:{data_peak_t:.8f}\n"
                )

    return (
        csv_path,
        fig_path,
        slice_path,
        report_path,
        loss_path,
        experiment_csv_path if experiment is not None else None,
        experiment_fig_path if experiment is not None else None,
        global_rmse,
        per_species_rmse,
        experiment_rmse,
    )


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="3D STAT5 reaction-diffusion PINN with unified reaction template trained against the Boehm 2014 ODE.")
    default_experiment_dir = Path(__file__).resolve().parent / "external_data" / "petab_boehm2014"
    parser.add_argument("--pinn-backbone", type=str, choices=["lfno", "mlp"], default="lfno")
    parser.add_argument("--nx", type=int, default=30)
    parser.add_argument("--ny", type=int, default=30)
    parser.add_argument("--nz", type=int, default=30)
    parser.add_argument("--modes-x", type=int, default=10)
    parser.add_argument("--modes-y", type=int, default=10)
    parser.add_argument("--modes-z", type=int, default=10)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--time-batch", type=int, default=4)
    parser.add_argument("--time-batch-strategy", type=str, choices=["full", "sequential"], default="sequential")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--pde-weight", type=float, default=1.0)
    parser.add_argument("--ic-weight", type=float, default=1.0)
    parser.add_argument("--boehm-weight", type=float, default=5.0)
    parser.add_argument("--boehm-loss-mode", type=str, choices=["amplitude", "relative"], default="amplitude")
    parser.add_argument("--boehm-relative-floor-scale", type=float, default=0.05)
    parser.add_argument("--reaction-reg-weight", type=float, default=1e-4)
    parser.add_argument("--reaction-residual-scale", type=float, default=0.10)
    parser.add_argument("--reaction-import-residual-scale", type=float, default=0.06)
    parser.add_argument("--reaction-export-residual-scale", type=float, default=0.10)
    parser.add_argument("--reaction-homodimer-residual-scale", type=float, default=0.08)
    parser.add_argument("--reaction-heterodimer-residual-scale", type=float, default=0.12)
    parser.add_argument("--reaction-zero-residual-scale", type=float, default=0.10)
    parser.add_argument("--reaction-ab-branch-multiplier", type=float, default=1.0)
    parser.add_argument("--reaction-b-branch-multiplier", type=float, default=1.0)
    parser.add_argument("--reaction-init-phos-aa-scale", type=float, default=1.0)
    parser.add_argument("--reaction-init-phos-ab-scale", type=float, default=1.0)
    parser.add_argument("--reaction-init-phos-bb-scale", type=float, default=1.0)
    parser.add_argument("--reaction-init-imp-aa-scale", type=float, default=1.0)
    parser.add_argument("--reaction-init-imp-ab-scale", type=float, default=1.0)
    parser.add_argument("--reaction-init-imp-bb-scale", type=float, default=1.0)
    parser.add_argument("--reaction-init-exp-aa-scale", type=float, default=1.0)
    parser.add_argument("--reaction-init-exp-ab-scale", type=float, default=1.0)
    parser.add_argument("--reaction-init-exp-bb-scale", type=float, default=1.0)
    parser.add_argument("--reaction-init-epo-decay-scale", type=float, default=1.0)
    parser.add_argument("--reaction-anchor-weight", type=float, default=0.0)
    parser.add_argument("--initial-state-anchor-weight", type=float, default=0.0)
    parser.add_argument("--trajectory-anchor-weight", type=float, default=0.0)
    parser.add_argument("--trajectory-anchor-csv", type=str, default="")
    parser.add_argument("--trajectory-anchor-nucpapa-init", type=float, default=0.0)
    parser.add_argument("--trajectory-anchor-papa-init", type=float, default=0.0)
    parser.add_argument("--trajectory-anchor-stat5a-init", type=float, default=1.0)
    parser.add_argument("--trajectory-anchor-papb-init", type=float, default=0.0)
    parser.add_argument("--trajectory-anchor-nucpapb-init", type=float, default=0.0)
    parser.add_argument("--trajectory-anchor-stat5b-init", type=float, default=1.0)
    parser.add_argument("--trajectory-anchor-nucpbpb-init", type=float, default=0.0)
    parser.add_argument("--trajectory-anchor-pbpb-init", type=float, default=0.0)
    parser.add_argument("--pde-warmup-steps", type=int, default=120)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--max-log-deviation", type=float, default=1.10)
    parser.add_argument("--state-density-parameterization", type=str, choices=["log_perturbation", "absolute_softplus"], default="log_perturbation")
    parser.add_argument("--state-time-gate", type=str, choices=["linear", "power", "exp"], default="linear")
    parser.add_argument("--state-time-gate-power", type=float, default=1.0)
    parser.add_argument("--state-time-gate-beta", type=float, default=1.0)
    parser.add_argument("--state-absolute-scale-floor", type=float, default=1.0)
    parser.add_argument("--reaction-scale-floor", type=float, default=1e-3)
    parser.add_argument("--learn-pde-coefficients", action="store_true")
    parser.add_argument("--pde-coefficient-reg-weight", type=float, default=1e-5)
    parser.add_argument("--diffusion-max-log-offset", type=float, default=2.0)
    parser.add_argument("--reaction-rate-max-log-offset", type=float, default=2.0)
    parser.add_argument("--phospho-papa-init-boost", type=float, default=1.0)
    parser.add_argument("--phospho-papb-init-boost", type=float, default=1.0)
    parser.add_argument("--phospho-pbpb-init-boost", type=float, default=1.0)
    parser.add_argument("--phospho-bias-decay", type=float, default=12.0)
    parser.add_argument("--phospho-bias-papa", type=float, default=0.0)
    parser.add_argument("--phospho-bias-papb", type=float, default=0.0)
    parser.add_argument("--phospho-bias-pbpb", type=float, default=0.0)
    parser.add_argument("--ode-dt", type=float, default=1e-3)
    parser.add_argument("--max-adaptive-dt", type=float, default=1e-2)
    parser.add_argument("--max-relative-step", type=float, default=0.02)
    parser.add_argument("--forward-state-floor", type=float, default=1e-8)
    parser.add_argument("--forward-rhs-limit", type=float, default=1e5)
    parser.add_argument("--forward-log-rate-cap", type=float, default=50.0)
    parser.add_argument("--forward-mass-projection-clip", type=float, default=4.0)
    parser.add_argument("--forward-min-substeps", type=int, default=128)
    parser.add_argument("--forward-use-bdf-segments", action="store_true")
    parser.add_argument("--forward-socs-cap-multiplier", type=float, default=2.0)
    parser.add_argument("--forward-socs-min-cap-multiplier", type=float, default=4.0)
    parser.add_argument("--forward-socs-cap-buffer", type=float, default=1.25)
    parser.add_argument("--forward-socs-cap-relaxation", type=float, default=0.5)
    parser.add_argument("--forward-weak-state-projection-strength", type=float, default=0.0)
    parser.add_argument("--forward-weak-state-projection-buffer", type=float, default=1.05)
    parser.add_argument("--enforce-observable-total-source-terms-only", action="store_true")
    parser.add_argument("--output-tag", type=str, default="")
    parser.add_argument("--experiment-weight", type=float, default=0.0)
    parser.add_argument("--experiment-data-csv", type=str, default=str(default_experiment_dir / "boehm2014_experiment_observations.csv"))
    parser.add_argument("--experiment-observable-csv", type=str, default=str(default_experiment_dir / "boehm2014_observable_definitions.csv"))
    parser.add_argument("--experiment-absolute-data-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-observable-csv", type=str, default="")
    parser.add_argument("--experiment-absolute-observable-cap", type=float, default=1e6)
    parser.add_argument("--experiment-absolute-multiplier", type=float, default=1.0)
    parser.add_argument("--experiment-focus-observables", type=str, default="pSTAT5A_rel,pSTAT5B_rel")
    parser.add_argument("--experiment-focus-multiplier", type=float, default=3.0)
    parser.add_argument("--experiment-peak-weight", type=float, default=2.0)
    parser.add_argument("--experiment-peak-window-weight", type=float, default=1.0)
    parser.add_argument("--experiment-peak-window-radius", type=int, default=1)
    parser.add_argument("--experiment-trend-weight", type=float, default=0.0)
    parser.add_argument("--experiment-early-time-end", type=float, default=20.0)
    parser.add_argument("--experiment-early-time-multiplier", type=float, default=1.0)
    parser.add_argument("--experiment-late-time-start", type=float, default=30.0)
    parser.add_argument("--experiment-late-time-multiplier", type=float, default=1.0)
    parser.add_argument("--experiment-decay-weight", type=float, default=0.0)
    parser.add_argument("--learn-initial-state", action="store_true")
    parser.add_argument("--initial-state-max-log-offset", type=float, default=12.0)
    parser.add_argument("--initial-state-reg-weight", type=float, default=1e-4)
    parser.add_argument("--time-sampling-strategy", type=str, choices=["uniform", "observation", "early", "hybrid"], default="hybrid")
    parser.add_argument("--observation-time-fraction", type=float, default=0.5)
    parser.add_argument("--early-observation-fraction", type=float, default=0.0)
    parser.add_argument("--observation-time-jitter", type=float, default=0.01)
    parser.add_argument("--early-time-fraction", type=float, default=0.25)
    parser.add_argument("--early-time-horizon-fraction", type=float, default=0.125)
    parser.add_argument("--skip-ode-eval", action="store_true")
    parser.add_argument("--residual-weight-stat5b", type=float, default=1.0)
    parser.add_argument("--residual-weight-nucpbpb", type=float, default=1.0)
    parser.add_argument("--residual-weight-pbpb", type=float, default=1.0)
    parser.add_argument("--residual-weight-papb", type=float, default=1.0)
    parser.add_argument("--residual-weight-nucpapb", type=float, default=1.0)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = Config(
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        pinn_backbone=args.pinn_backbone,
        modes_x=args.modes_x,
        modes_y=args.modes_y,
        modes_z=args.modes_z,
        width=args.width,
        depth=args.depth,
        steps=args.steps,
        time_batch=args.time_batch,
        time_batch_strategy=args.time_batch_strategy,
        lr=args.lr,
        pde_weight=args.pde_weight,
        ic_weight=args.ic_weight,
        boehm_weight=args.boehm_weight,
        boehm_loss_mode=args.boehm_loss_mode,
        boehm_relative_floor_scale=args.boehm_relative_floor_scale,
        reaction_reg_weight=args.reaction_reg_weight,
        reaction_residual_scale=args.reaction_residual_scale,
        reaction_import_residual_scale=args.reaction_import_residual_scale,
        reaction_export_residual_scale=args.reaction_export_residual_scale,
        reaction_homodimer_residual_scale=args.reaction_homodimer_residual_scale,
        reaction_heterodimer_residual_scale=args.reaction_heterodimer_residual_scale,
        reaction_zero_residual_scale=args.reaction_zero_residual_scale,
        reaction_ab_branch_multiplier=args.reaction_ab_branch_multiplier,
        reaction_b_branch_multiplier=args.reaction_b_branch_multiplier,
        reaction_init_phos_aa_scale=args.reaction_init_phos_aa_scale,
        reaction_init_phos_ab_scale=args.reaction_init_phos_ab_scale,
        reaction_init_phos_bb_scale=args.reaction_init_phos_bb_scale,
        reaction_init_imp_aa_scale=args.reaction_init_imp_aa_scale,
        reaction_init_imp_ab_scale=args.reaction_init_imp_ab_scale,
        reaction_init_imp_bb_scale=args.reaction_init_imp_bb_scale,
        reaction_init_exp_aa_scale=args.reaction_init_exp_aa_scale,
        reaction_init_exp_ab_scale=args.reaction_init_exp_ab_scale,
        reaction_init_exp_bb_scale=args.reaction_init_exp_bb_scale,
        reaction_init_epo_decay_scale=args.reaction_init_epo_decay_scale,
        reaction_anchor_weight=args.reaction_anchor_weight,
        initial_state_anchor_weight=args.initial_state_anchor_weight,
        trajectory_anchor_weight=args.trajectory_anchor_weight,
        trajectory_anchor_csv=args.trajectory_anchor_csv,
        trajectory_anchor_nucpApA_init=args.trajectory_anchor_nucpapa_init,
        trajectory_anchor_pApA_init=args.trajectory_anchor_papa_init,
        trajectory_anchor_STAT5A_init=args.trajectory_anchor_stat5a_init,
        trajectory_anchor_pApB_init=args.trajectory_anchor_papb_init,
        trajectory_anchor_nucpApB_init=args.trajectory_anchor_nucpapb_init,
        trajectory_anchor_STAT5B_init=args.trajectory_anchor_stat5b_init,
        trajectory_anchor_nucpBpB_init=args.trajectory_anchor_nucpbpb_init,
        trajectory_anchor_pBpB_init=args.trajectory_anchor_pbpb_init,
        pde_warmup_steps=args.pde_warmup_steps,
        grad_clip=args.grad_clip,
        max_log_deviation=args.max_log_deviation,
        state_density_parameterization=args.state_density_parameterization,
        state_time_gate=args.state_time_gate,
        state_time_gate_power=args.state_time_gate_power,
        state_time_gate_beta=args.state_time_gate_beta,
        state_absolute_scale_floor=args.state_absolute_scale_floor,
        reaction_scale_floor=args.reaction_scale_floor,
        learn_pde_coefficients=args.learn_pde_coefficients,
        pde_coefficient_reg_weight=args.pde_coefficient_reg_weight,
        diffusion_max_log_offset=args.diffusion_max_log_offset,
        reaction_rate_max_log_offset=args.reaction_rate_max_log_offset,
        phospho_papa_init_boost=args.phospho_papa_init_boost,
        phospho_papb_init_boost=args.phospho_papb_init_boost,
        phospho_pbpb_init_boost=args.phospho_pbpb_init_boost,
        phospho_bias_decay=args.phospho_bias_decay,
        phospho_bias_papa=args.phospho_bias_papa,
        phospho_bias_papb=args.phospho_bias_papb,
        phospho_bias_pbpb=args.phospho_bias_pbpb,
        ode_dt=args.ode_dt,
        max_adaptive_dt=args.max_adaptive_dt,
        max_relative_step=args.max_relative_step,
        forward_state_floor=args.forward_state_floor,
        forward_rhs_limit=args.forward_rhs_limit,
        forward_log_rate_cap=args.forward_log_rate_cap,
        forward_mass_projection_clip=args.forward_mass_projection_clip,
        forward_min_substeps=args.forward_min_substeps,
        forward_use_bdf_segments=args.forward_use_bdf_segments,
        forward_socs_cap_multiplier=args.forward_socs_cap_multiplier,
        forward_socs_min_cap_multiplier=args.forward_socs_min_cap_multiplier,
        forward_socs_cap_buffer=args.forward_socs_cap_buffer,
        forward_socs_cap_relaxation=args.forward_socs_cap_relaxation,
        forward_weak_state_projection_strength=args.forward_weak_state_projection_strength,
        forward_weak_state_projection_buffer=args.forward_weak_state_projection_buffer,
        enforce_observable_total_source_terms_only=args.enforce_observable_total_source_terms_only,
        output_tag=args.output_tag,
        experiment_weight=args.experiment_weight,
        experiment_data_csv=args.experiment_data_csv,
        experiment_observable_csv=args.experiment_observable_csv,
        experiment_absolute_data_csv=args.experiment_absolute_data_csv,
        experiment_absolute_observable_csv=args.experiment_absolute_observable_csv,
        experiment_absolute_observable_cap=args.experiment_absolute_observable_cap,
        experiment_absolute_multiplier=args.experiment_absolute_multiplier,
        experiment_focus_observables=parse_observable_list(args.experiment_focus_observables),
        experiment_focus_multiplier=args.experiment_focus_multiplier,
        experiment_peak_weight=args.experiment_peak_weight,
        experiment_peak_window_weight=args.experiment_peak_window_weight,
        experiment_peak_window_radius=args.experiment_peak_window_radius,
        experiment_trend_weight=args.experiment_trend_weight,
        experiment_early_time_end=args.experiment_early_time_end,
        experiment_early_time_multiplier=args.experiment_early_time_multiplier,
        experiment_late_time_start=args.experiment_late_time_start,
        experiment_late_time_multiplier=args.experiment_late_time_multiplier,
        experiment_decay_weight=args.experiment_decay_weight,
        learn_initial_state=args.learn_initial_state,
        initial_state_max_log_offset=args.initial_state_max_log_offset,
        initial_state_reg_weight=args.initial_state_reg_weight,
        time_sampling_strategy=args.time_sampling_strategy,
        observation_time_fraction=args.observation_time_fraction,
        early_observation_fraction=args.early_observation_fraction,
        observation_time_jitter=args.observation_time_jitter,
        early_time_fraction=args.early_time_fraction,
        early_time_horizon_fraction=args.early_time_horizon_fraction,
        skip_ode_eval=args.skip_ode_eval,
        residual_w_pApB=args.residual_weight_papb,
        residual_w_nucpApB=args.residual_weight_nucpapb,
        residual_w_STAT5B=args.residual_weight_stat5b,
        residual_w_nucpBpB=args.residual_weight_nucpbpb,
        residual_w_pBpB=args.residual_weight_pbpb,
    )
    if args.device:
        cfg.device = args.device
    return cfg


def main():
    torch.manual_seed(42)
    cfg = parse_args()
    experiment = load_experiment_dataset(cfg)
    finalize_time_configuration(cfg, experiment)

    print("Note: the provided species define a STAT5A/STAT5B signaling model, not a classical glycolysis metabolite network.")
    print("The 3D PINN keeps a unified learnable reaction term.")
    print("Boehm 2014 is imposed only through spatially integrated trajectory matching.")
    if experiment is not None:
        print("Experimental PEtab measurements are also fitted directly through observable-space supervision.")
    print("Reaction features and outputs are scale-normalized for stable long-horizon training.")
    print("Reaction coefficients use residual parameterization around the Boehm-based initialization.")
    print("Residual steps are grouped by import, export, homodimer, heterodimer, and zero-initialized channels.")
    print("AB and B branch output equations can receive additional residual amplification.")
    print(format_model_equations())
    print(f"\nUsing device: {cfg.device}")

    model, reaction_model, physical_parameter_model, history, coords, initial_state, ode_traj = train_pinn(cfg, experiment)
    if ode_traj is None and not cfg.skip_ode_eval:
        ode_traj = solve_ode(cfg, initial_state)
    if cfg.skip_ode_eval:
        ode_traj = None
    field, mean_traj = evaluate_pinn(cfg, model, *coords, initial_state)
    (
        csv_path,
        fig_path,
        slice_path,
        report_path,
        loss_path,
        experiment_csv_path,
        experiment_fig_path,
        global_rmse,
        per_species_rmse,
        experiment_rmse,
    ) = save_outputs(
        cfg,
        reaction_model,
        physical_parameter_model,
        history,
        field,
        mean_traj,
        ode_traj,
        experiment,
    )

    print("\n=== 3D PINN spatial integral vs Boehm 2014 ODE ===")
    if global_rmse is not None:
        print(f"global RMSE = {global_rmse:.8f}")
    else:
        print("global RMSE = skipped")
    print(f"normalized reaction residual mean-square = {reaction_model.regularization().detach().cpu().item():.8f}")
    print(f"scaled reaction residual mean-square = {reaction_model.residual_magnitude().detach().cpu().item():.8f}")
    import_count, export_count, homodimer_count, heterodimer_count, zero_count = reaction_model.group_counts()
    print(
        "reaction group counts: "
        f"import={import_count}, export={export_count}, "
        f"homodimer={homodimer_count}, heterodimer={heterodimer_count}, zero={zero_count}"
    )
    if per_species_rmse is not None:
        for idx, name in enumerate(SPECIES):
            print(f"RMSE({name}) = {per_species_rmse[idx].item():.8f}")
    if experiment is not None and experiment_rmse is not None:
        for idx, observable_id in enumerate(experiment.observable_ids):
            print(f"RMSE_obs({observable_id}) = {experiment_rmse[idx].item():.8f}")

    if ode_traj is not None:
        print(f"CSV saved to: {csv_path}")
        print(f"Trajectory plot saved to: {fig_path}")
    print(f"Slice plot saved to: {slice_path}")
    print(f"Loss history saved to: {loss_path}")
    print(f"Report saved to: {report_path}")
    if experiment_csv_path is not None and experiment_fig_path is not None:
        print(f"Experiment fit CSV saved to: {experiment_csv_path}")
        print(f"Experiment fit plot saved to: {experiment_fig_path}")


if __name__ == "__main__":
    main()
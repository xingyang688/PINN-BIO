import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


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

OBSERVABLE_IDS = [
    "pSTAT5A_rel",
    "pSTAT5B_rel",
    "rSTAT5A_rel",
]


@dataclass
class Config:
    x_min: float = 0.0
    x_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0

    hidden_width: int = 128
    hidden_depth: int = 5

    epochs: int = 1500
    n_interior: int = 1024
    n_initial: int = 256
    n_boundary: int = 256
    lr: float = 1e-3

    pde_weight: float = 1.0
    ic_weight: float = 40.0
    bc_weight: float = 5.0
    experiment_weight: float = 0.0
    rate_reg_weight: float = 1e-4
    initial_state_reg_weight: float = 1e-4
    reaction_rate_max_log_scale: float = 2.0
    initial_state_max_log_scale: float = 2.0
    n_obs_x: int = 64
    experiment_early_time_multiplier: float = 4.0
    experiment_early_time_cutoff: float = 20.0 / 240.0
    output_tag: str = ""

    eval_nx: int = 101
    eval_nt: int = 151
    ode_dt: float = 1e-3

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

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

    scale_nucpApA: float = 0.8
    scale_pApA: float = 0.8
    scale_STAT5A: float = 2.5
    scale_pApB: float = 0.8
    scale_nucpApB: float = 0.8
    scale_STAT5B: float = 2.2
    scale_nucpBpB: float = 0.8
    scale_pBpB: float = 0.8

    experiment_data_csv: str = ""
    experiment_observable_csv: str = ""


@dataclass
class ExperimentDataset:
    times: torch.Tensor
    measurements: torch.Tensor
    sigmas: torch.Tensor
    observable_ids: list[str]
    specC17: float


def diffusion_tensor(cfg: Config, device: str) -> torch.Tensor:
    return torch.tensor(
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


def scale_tensor(cfg: Config, device: str) -> torch.Tensor:
    return torch.tensor(
        [
            cfg.scale_nucpApA,
            cfg.scale_pApA,
            cfg.scale_STAT5A,
            cfg.scale_pApB,
            cfg.scale_nucpApB,
            cfg.scale_STAT5B,
            cfg.scale_nucpBpB,
            cfg.scale_pBpB,
        ],
        device=device,
        dtype=torch.float32,
    )


def format_model_equations() -> str:
    return """
Chemical reactions (mass action):
R1: 2 STAT5A -> pApA, rate = k_aa_dim * STAT5A^2
R2: STAT5A + STAT5B -> pApB, rate = k_ab_dim * STAT5A * STAT5B
R3: 2 STAT5B -> pBpB, rate = k_bb_dim * STAT5B^2
R4: pApA -> nucpApA, rate = k_aa_imp * pApA
R5: pApB -> nucpApB, rate = k_ab_imp * pApB
R6: pBpB -> nucpBpB, rate = k_bb_imp * pBpB
R7: nucpApA -> 2 STAT5A, rate = k_aa_rel * nucpApA
R8: nucpApB -> STAT5A + STAT5B, rate = k_ab_rel * nucpApB
R9: nucpBpB -> 2 STAT5B, rate = k_bb_rel * nucpBpB

Reaction-diffusion PDE system:
du_i/dt = D_i * d2u_i/dx2 + R_i(u),   x in [0, 1], t in [0, 1]
with zero-flux boundary conditions du_i/dx = 0 at x = 0 and x = 1.

Species order:
[nucpApA, pApA, STAT5A, pApB, nucpApB, STAT5B, nucpBpB, pBpB]
""".strip()


def reference_initial_profiles(x: torch.Tensor) -> torch.Tensor:
    two_pi_x = 2.0 * math.pi * x
    nucp_ap_a = 0.03 + 0.01 * torch.cos(two_pi_x)
    p_ap_a = 0.05 + 0.01 * torch.sin(two_pi_x)
    stat5a = 1.20 + 0.15 * torch.cos(two_pi_x)
    p_ap_b = 0.04 + 0.01 * torch.sin(two_pi_x + 0.4)
    nucp_ap_b = 0.03 + 0.01 * torch.cos(two_pi_x + 0.2)
    stat5b = 0.95 + 0.10 * torch.cos(two_pi_x + 0.5)
    nucp_bp_b = 0.02 + 0.01 * torch.sin(two_pi_x + 0.3)
    p_bp_b = 0.04 + 0.01 * torch.cos(two_pi_x + 0.1)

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
        dim=1,
    )
    return state.clamp_min(1e-5)


class LearnableInitialProfiles(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.max_log_scale = max(cfg.initial_state_max_log_scale, 0.0)
        self.log_scale_offsets = nn.Parameter(torch.zeros(len(SPECIES), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reference = reference_initial_profiles(x)
        if self.max_log_scale <= 0.0:
            return reference
        scales = torch.exp(self.max_log_scale * torch.tanh(self.log_scale_offsets)).to(device=x.device, dtype=x.dtype)
        return (reference * scales.view(1, -1)).clamp_min(1e-6)

    def regularization(self) -> torch.Tensor:
        return torch.mean(torch.tanh(self.log_scale_offsets).square())

    def scale_dict(self) -> dict[str, float]:
        if self.max_log_scale <= 0.0:
            scales = torch.ones(len(SPECIES), dtype=torch.float32)
        else:
            scales = torch.exp(self.max_log_scale * torch.tanh(self.log_scale_offsets.detach().cpu()))
        return {name: float(value) for name, value in zip(SPECIES, scales.tolist())}


def reaction_terms_from_state(cfg: Config, state: torch.Tensor) -> torch.Tensor:
    return reaction_terms_from_state_with_rates(
        cfg,
        state,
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
            device=state.device,
            dtype=state.dtype,
        ),
    )


def reaction_terms_from_state_with_rates(cfg: Config, state: torch.Tensor, rates: torch.Tensor) -> torch.Tensor:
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

    dnucp_ap_a = r4 - r7
    dp_ap_a = r1 - r4
    dstat5a = -2.0 * r1 - r2 + 2.0 * r7 + r8
    dp_ap_b = r2 - r5
    dnucp_ap_b = r5 - r8
    dstat5b = -r2 - 2.0 * r3 + r8 + 2.0 * r9
    dnucp_bp_b = r6 - r9
    dp_bp_b = r3 - r6

    return torch.cat(
        [
            dnucp_ap_a,
            dp_ap_a,
            dstat5a,
            dp_ap_b,
            dnucp_ap_b,
            dstat5b,
            dnucp_bp_b,
            dp_bp_b,
        ],
        dim=1,
    )


class PINN(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        layers = [nn.Linear(2, cfg.hidden_width), nn.Tanh()]
        for _ in range(cfg.hidden_depth - 1):
            layers.append(nn.Linear(cfg.hidden_width, cfg.hidden_width))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(cfg.hidden_width, len(SPECIES)))
        self.net = nn.Sequential(*layers)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)


class LearnableReactionRates(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.max_log_scale = max(cfg.reaction_rate_max_log_scale, 0.0)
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
            "reference_rates",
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
            ),
        )
        self.rate_offsets = nn.Parameter(torch.zeros_like(self.reference_rates))

    def current_rates(self) -> torch.Tensor:
        if self.max_log_scale <= 0.0:
            return self.reference_rates
        return self.reference_rates * torch.exp(self.max_log_scale * torch.tanh(self.rate_offsets))

    def regularization(self) -> torch.Tensor:
        return torch.mean(torch.tanh(self.rate_offsets).square())

    def as_dict(self) -> dict[str, float]:
        return {
            name: float(value)
            for name, value in zip(self.rate_names, self.current_rates().detach().cpu().tolist())
        }


def decode_state(cfg: Config, raw: torch.Tensor) -> torch.Tensor:
    scales = scale_tensor(cfg, raw.device)
    return F.softplus(raw) * scales.unsqueeze(0) + 1e-6


def normalize_inputs(cfg: Config, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    x_norm = 2.0 * (x - cfg.x_min) / (cfg.x_max - cfg.x_min) - 1.0
    t_norm = 2.0 * (t - cfg.t_min) / (cfg.t_max - cfg.t_min) - 1.0
    return torch.cat([x_norm, t_norm], dim=1)


def sample_interior(cfg: Config, device: str):
    x = torch.rand(cfg.n_interior, 1, device=device)
    t = torch.rand(cfg.n_interior, 1, device=device)
    return x, t


def sample_initial(cfg: Config, device: str):
    x = torch.rand(cfg.n_initial, 1, device=device)
    t = torch.zeros_like(x)
    return x, t


def sample_boundary(cfg: Config, device: str):
    t = torch.rand(cfg.n_boundary, 1, device=device)
    x_left = torch.zeros_like(t)
    x_right = torch.ones_like(t)
    return x_left, x_right, t


def gradients(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


def pde_residual_loss(model: PINN, rate_model: LearnableReactionRates, cfg: Config, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    x_req = x.requires_grad_(True)
    t_req = t.requires_grad_(True)
    state = decode_state(cfg, model(normalize_inputs(cfg, x_req, t_req)))

    diffusion = diffusion_tensor(cfg, x.device)
    reaction = reaction_terms_from_state_with_rates(cfg, state, rate_model.current_rates().to(device=state.device, dtype=state.dtype))

    residuals = []
    for idx in range(len(SPECIES)):
        u = state[:, idx : idx + 1]
        du_dt = gradients(u, t_req)
        du_dx = gradients(u, x_req)
        d2u_dx2 = gradients(du_dx, x_req)
        res = du_dt - diffusion[idx] * d2u_dx2 - reaction[:, idx : idx + 1]
        residuals.append(res)

    residual = torch.cat(residuals, dim=1)
    return torch.mean(residual.square())


def initial_condition_loss(model: PINN, initial_profile_model: LearnableInitialProfiles, cfg: Config, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    pred = decode_state(cfg, model(normalize_inputs(cfg, x, t)))
    target = initial_profile_model(x.squeeze(1))
    return F.mse_loss(pred, target)


def boundary_condition_loss(model: PINN, cfg: Config, x_left: torch.Tensor, x_right: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    losses = []
    for x in [x_left, x_right]:
        x_req = x.requires_grad_(True)
        t_req = t.clone().requires_grad_(True)
        state = decode_state(cfg, model(normalize_inputs(cfg, x_req, t_req)))
        bc_loss = 0.0
        for idx in range(len(SPECIES)):
            du_dx = gradients(state[:, idx : idx + 1], x_req)
            bc_loss = bc_loss + torch.mean(du_dx.square())
        losses.append(bc_loss / len(SPECIES))
    return 0.5 * (losses[0] + losses[1])


def load_experiment_dataset(cfg: Config) -> ExperimentDataset | None:
    if cfg.experiment_weight <= 0.0:
        return None

    data_path = Path(cfg.experiment_data_csv)
    observable_path = Path(cfg.experiment_observable_csv)
    with data_path.open() as f:
        rows = list(csv.DictReader(f))
    with observable_path.open() as f:
        observable_rows = list(csv.DictReader(f))

    spec_c17 = float(observable_rows[0]["specC17"])
    times = torch.tensor([float(row["time_normalized"]) for row in rows], dtype=torch.float32)
    measurements = torch.tensor(
        [[float(row[observable_id]) for observable_id in OBSERVABLE_IDS] for row in rows],
        dtype=torch.float32,
    )
    sigmas = torch.tensor(
        [[float(row[f"{observable_id}_sigma"]) for observable_id in OBSERVABLE_IDS] for row in rows],
        dtype=torch.float32,
    ).clamp_min(1e-6)
    return ExperimentDataset(
        times=times,
        measurements=measurements,
        sigmas=sigmas,
        observable_ids=list(OBSERVABLE_IDS),
        specC17=spec_c17,
    )


def evaluate_observables_from_mean(mean_traj: torch.Tensor, spec_c17: float) -> torch.Tensor:
    def safe_signed_denominator(value: torch.Tensor) -> torch.Tensor:
        sign = torch.where(value < 0.0, -torch.ones_like(value), torch.ones_like(value))
        return sign * value.abs().clamp_min(1e-6)

    nucp_ap_a = mean_traj[:, 0]
    p_ap_a = mean_traj[:, 1]
    stat5a = mean_traj[:, 2]
    p_ap_b = mean_traj[:, 3]
    stat5b = mean_traj[:, 5]
    p_bp_b = mean_traj[:, 7]

    spec_term = spec_c17 - 1.0
    pstat5a_rel = (100.0 * p_ap_b + 200.0 * p_ap_a * spec_c17) / safe_signed_denominator(p_ap_b + stat5a * spec_c17 + 2.0 * p_ap_a * spec_c17)
    pstat5b_rel = -(100.0 * p_ap_b - 200.0 * p_bp_b * spec_term) / safe_signed_denominator((stat5b * spec_term - p_ap_b) + 2.0 * p_bp_b * spec_term)
    rstat5a_rel = (100.0 * p_ap_b + 100.0 * stat5a * spec_c17 + 200.0 * p_ap_a * spec_c17) / (
        safe_signed_denominator(2.0 * p_ap_b + stat5a * spec_c17 + 2.0 * p_ap_a * spec_c17 - stat5b * spec_term - 2.0 * p_bp_b * spec_term)
    )
    return torch.stack([pstat5a_rel, pstat5b_rel, rstat5a_rel], dim=1)


def predict_mean_at_times(model: PINN, cfg: Config, times: torch.Tensor) -> torch.Tensor:
    x = torch.linspace(cfg.x_min, cfg.x_max, cfg.n_obs_x, device=cfg.device).unsqueeze(1)
    means = []
    for t_val in times.to(cfg.device):
        t_batch = torch.full_like(x, float(t_val.item()))
        state = decode_state(cfg, model(normalize_inputs(cfg, x, t_batch)))
        means.append(state.mean(dim=0, keepdim=True))
    return torch.cat(means, dim=0)


def experiment_loss(model: PINN, cfg: Config, experiment: ExperimentDataset) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean_traj = predict_mean_at_times(model, cfg, experiment.times)
    predictions = evaluate_observables_from_mean(mean_traj, experiment.specC17)
    measurements = experiment.measurements.to(device=predictions.device, dtype=predictions.dtype)
    sigmas = experiment.sigmas.to(device=predictions.device, dtype=predictions.dtype)
    residual = (predictions - measurements) / sigmas
    time_weights = torch.ones((predictions.shape[0], 1), device=predictions.device, dtype=predictions.dtype)
    early_mask = experiment.times.to(device=predictions.device, dtype=predictions.dtype).unsqueeze(1) <= float(cfg.experiment_early_time_cutoff)
    time_weights = torch.where(early_mask, time_weights * float(cfg.experiment_early_time_multiplier), time_weights)
    loss = torch.mean(time_weights * residual.square())
    return loss, predictions, mean_traj


def train_pinn(cfg: Config, experiment: ExperimentDataset | None):
    device = cfg.device
    model = PINN(cfg).to(device)
    rate_model = LearnableReactionRates(cfg).to(device)
    initial_profile_model = LearnableInitialProfiles(cfg).to(device)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(rate_model.parameters()) + list(initial_profile_model.parameters()),
        lr=cfg.lr,
    )

    history = []
    for epoch in range(1, cfg.epochs + 1):
        optimizer.zero_grad()

        x_int, t_int = sample_interior(cfg, device)
        x_ini, t_ini = sample_initial(cfg, device)
        x_left, x_right, t_bc = sample_boundary(cfg, device)

        loss_pde = pde_residual_loss(model, rate_model, cfg, x_int, t_int)
        loss_ic = initial_condition_loss(model, initial_profile_model, cfg, x_ini, t_ini)
        loss_bc = boundary_condition_loss(model, cfg, x_left, x_right, t_bc)
        if experiment is not None:
            loss_exp, _, _ = experiment_loss(model, cfg, experiment)
        else:
            loss_exp = torch.zeros((), device=device)
        loss_reg = rate_model.regularization() + initial_profile_model.regularization() * (cfg.initial_state_reg_weight / max(cfg.rate_reg_weight, 1e-12))

        loss = (
            cfg.pde_weight * loss_pde
            + cfg.ic_weight * loss_ic
            + cfg.bc_weight * loss_bc
            + cfg.experiment_weight * loss_exp
            + cfg.rate_reg_weight * loss_reg
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(rate_model.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(initial_profile_model.parameters(), max_norm=1.0)
        optimizer.step()

        history.append((epoch, loss.item(), loss_pde.item(), loss_ic.item(), loss_bc.item(), loss_exp.item(), loss_reg.item()))
        if epoch == 1 or epoch % 100 == 0 or epoch == cfg.epochs:
            print(
                f"epoch={epoch:05d} loss={loss.item():.6e} "
                f"pde={loss_pde.item():.6e} ic={loss_ic.item():.6e} bc={loss_bc.item():.6e} "
                f"exp={loss_exp.item():.6e} reg={loss_reg.item():.6e}"
            )

    return model, rate_model, initial_profile_model, history


def evaluate_pinn(model: PINN, cfg: Config):
    device = cfg.device
    x = torch.linspace(cfg.x_min, cfg.x_max, cfg.eval_nx, device=device).unsqueeze(1)
    t = torch.linspace(cfg.t_min, cfg.t_max, cfg.eval_nt, device=device)

    snapshots = []
    with torch.no_grad():
        for t_val in t:
            t_batch = torch.full_like(x, t_val.item())
            state = decode_state(cfg, model(normalize_inputs(cfg, x, t_batch)))
            snapshots.append(state.unsqueeze(0))

    field = torch.cat(snapshots, dim=0)
    mean_traj = field.mean(dim=1)
    return x.squeeze(1).cpu(), t.cpu(), field.cpu(), mean_traj.cpu()


def rk4_step(cfg: Config, rates: torch.Tensor, state: torch.Tensor, dt: float) -> torch.Tensor:
    def rhs(cur_state: torch.Tensor):
        return reaction_terms_from_state_with_rates(cfg, cur_state.unsqueeze(0), rates).squeeze(0)

    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    next_state = state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return next_state.clamp_min(1e-6)


def solve_ode(cfg: Config, rate_model: LearnableReactionRates, initial_profile_model: LearnableInitialProfiles, times: torch.Tensor) -> torch.Tensor:
    x_ref = torch.linspace(cfg.x_min, cfg.x_max, 2048, device=cfg.device)
    initial_mean = initial_profile_model(x_ref).mean(dim=0)
    rates = rate_model.current_rates().detach().to(device=cfg.device, dtype=initial_mean.dtype)

    traj = []
    state = initial_mean.clone()
    current_t = cfg.t_min
    dt = cfg.ode_dt

    for target_t in times.to(cfg.device):
        target_t_val = target_t.item()
        while current_t + 1e-12 < target_t_val:
            step = min(dt, target_t_val - current_t)
            state = rk4_step(cfg, rates, state, step)
            current_t += step
        traj.append(state.unsqueeze(0))

    return torch.cat(traj, dim=0).cpu()


def rmse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((a - b) ** 2, dim=0))


def save_outputs(
    cfg: Config,
    history,
    times: torch.Tensor,
    pinn_mean: torch.Tensor,
    ode_traj: torch.Tensor,
    field: torch.Tensor,
    rate_model: LearnableReactionRates,
    initial_profile_model: LearnableInitialProfiles,
    experiment: ExperimentDataset | None,
):
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_{cfg.output_tag}" if cfg.output_tag else ""
    csv_path = out_dir / f"stat5_rd_pinn_vs_ode{suffix}.csv"
    fig_path = out_dir / f"stat5_rd_pinn_vs_ode{suffix}.png"
    heatmap_path = out_dir / f"stat5_rd_pinn_heatmaps{suffix}.png"
    report_path = out_dir / f"stat5_rd_pinn_report{suffix}.txt"
    loss_path = out_dir / f"stat5_rd_pinn_loss{suffix}.csv"
    experiment_csv_path = out_dir / f"stat5_rd_pinn_experiment_fit{suffix}.csv"
    experiment_fig_path = out_dir / f"stat5_rd_pinn_experiment_fit{suffix}.png"

    times_cpu = times.detach().cpu()
    pinn_mean_cpu = pinn_mean.detach().cpu()
    ode_traj_cpu = ode_traj.detach().cpu()
    field_cpu = field.detach().cpu()

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        header = ["t"]
        for name in SPECIES:
            header.append(f"{name}_pinn_mean")
            header.append(f"{name}_ode")
            header.append(f"{name}_diff")
        writer.writerow(header)
        for idx, t_val in enumerate(times_cpu.tolist()):
            row = [f"{t_val:.6f}"]
            for sp_idx in range(len(SPECIES)):
                pinn_val = pinn_mean_cpu[idx, sp_idx].item()
                ode_val = ode_traj_cpu[idx, sp_idx].item()
                row.extend([f"{pinn_val:.10f}", f"{ode_val:.10f}", f"{(pinn_val - ode_val):.10f}"])
            writer.writerow(row)

    with loss_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "pde", "ic", "bc", "exp", "rate_reg"])
        for item in history:
            writer.writerow(item)

    fig, axes = plt.subplots(4, 2, figsize=(12, 14), sharex=True)
    axes = axes.ravel()
    for idx, name in enumerate(SPECIES):
        axes[idx].plot(times_cpu.numpy(), pinn_mean_cpu[:, idx].numpy(), linewidth=2.0, label="PINN mean")
        axes[idx].plot(times_cpu.numpy(), ode_traj_cpu[:, idx].numpy(), "--", linewidth=1.8, label="ODE")
        axes[idx].set_title(name)
        axes[idx].grid(True, alpha=0.3)
        if idx >= 6:
            axes[idx].set_xlabel("t")
    axes[0].legend()
    fig.suptitle("STAT5 reaction-diffusion PINN vs well-mixed ODE")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    field_np = field_cpu.numpy()
    x_axis = torch.linspace(cfg.x_min, cfg.x_max, cfg.eval_nx).numpy()
    t_axis = times_cpu.numpy()
    extent = [x_axis.min(), x_axis.max(), t_axis.max(), t_axis.min()]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    heatmap_species = [2, 5, 1, 7]
    for ax, sp_idx in zip(axes.ravel(), heatmap_species):
        ax.imshow(field_np[:, :, sp_idx], aspect="auto", extent=extent, cmap="viridis")
        ax.set_title(f"PINN field: {SPECIES[sp_idx]}")
        ax.set_xlabel("x")
        ax.set_ylabel("t")
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=160)
    plt.close(fig)

    per_species_rmse = rmse(pinn_mean, ode_traj)
    global_rmse = torch.sqrt(torch.mean((pinn_mean - ode_traj) ** 2)).item()
    with report_path.open("w") as f:
        f.write("STAT5 reaction-diffusion PINN vs ODE\n")
        f.write("\n")
        f.write(format_model_equations())
        f.write("\n\n")
        f.write(f"device = {cfg.device}\n")
        f.write(f"epochs = {cfg.epochs}\n")
        f.write(f"global_rmse = {global_rmse:.8f}\n")
        f.write("learned_rates = \n")
        for key, value in rate_model.as_dict().items():
            f.write(f"  {key} = {value:.8f}\n")
        f.write("learned_initial_profile_scales = \n")
        for key, value in initial_profile_model.scale_dict().items():
            f.write(f"  {key} = {value:.8f}\n")
        for idx, name in enumerate(SPECIES):
            f.write(f"RMSE({name}) = {per_species_rmse[idx].item():.8f}\n")

    experiment_rmse_values = None
    if experiment is not None:
        exp_mean = predict_mean_at_times_cached(cfg, pinn_mean, times, experiment.times)
        exp_pred = evaluate_observables_from_mean(exp_mean, experiment.specC17)
        exp_meas = experiment.measurements
        experiment_rmse_values = rmse(exp_pred, exp_meas)
        experiment_times_cpu = experiment.times.detach().cpu()
        exp_pred_cpu = exp_pred.detach().cpu()
        exp_meas_cpu = exp_meas.detach().cpu()
        exp_sigmas_cpu = experiment.sigmas.detach().cpu()
        with experiment_csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t", *[f"{obs}_pred" for obs in OBSERVABLE_IDS], *[f"{obs}_data" for obs in OBSERVABLE_IDS]])
            for idx, t_val in enumerate(experiment_times_cpu.tolist()):
                writer.writerow([
                    f"{t_val:.6f}",
                    *[f"{exp_pred_cpu[idx, j].item():.10f}" for j in range(len(OBSERVABLE_IDS))],
                    *[f"{exp_meas_cpu[idx, j].item():.10f}" for j in range(len(OBSERVABLE_IDS))],
                ])

        fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
        for idx, obs_id in enumerate(OBSERVABLE_IDS):
            axes[idx].plot(experiment_times_cpu.numpy(), exp_pred_cpu[:, idx].numpy(), linewidth=2.0, label="PINN prediction")
            axes[idx].plot(experiment_times_cpu.numpy(), exp_meas_cpu[:, idx].numpy(), "o", markersize=4, label="Experiment")
            axes[idx].fill_between(
                experiment_times_cpu.numpy(),
                (exp_meas_cpu[:, idx] - exp_sigmas_cpu[:, idx]).numpy(),
                (exp_meas_cpu[:, idx] + exp_sigmas_cpu[:, idx]).numpy(),
                alpha=0.2,
            )
            axes[idx].set_title(obs_id)
            axes[idx].grid(True, alpha=0.3)
        axes[0].legend()
        axes[-1].set_xlabel("normalized time")
        fig.tight_layout()
        fig.savefig(experiment_fig_path, dpi=160)
        plt.close(fig)

        with report_path.open("a") as f:
            f.write("\nexperiment_observable_rmse = \n")
            for idx, obs_id in enumerate(OBSERVABLE_IDS):
                f.write(f"  RMSE({obs_id}) = {experiment_rmse_values[idx].item():.8f}\n")

    return csv_path, fig_path, heatmap_path, report_path, loss_path, experiment_csv_path, experiment_fig_path, global_rmse, per_species_rmse, experiment_rmse_values


def predict_mean_at_times_cached(cfg: Config, full_mean: torch.Tensor, full_times: torch.Tensor, query_times: torch.Tensor) -> torch.Tensor:
    query = query_times.to(dtype=full_times.dtype)
    gathered = []
    for t_val in query.tolist():
        idx = int(torch.argmin(torch.abs(full_times - t_val)).item())
        gathered.append(full_mean[idx : idx + 1])
    return torch.cat(gathered, dim=0)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="STAT5 reaction-diffusion PINN compared with a well-mixed ODE model.")
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--n-interior", type=int, default=1024)
    parser.add_argument("--n-initial", type=int, default=256)
    parser.add_argument("--n-boundary", type=int, default=256)
    parser.add_argument("--eval-nx", type=int, default=101)
    parser.add_argument("--eval-nt", type=int, default=151)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--experiment-weight", type=float, default=0.0)
    parser.add_argument("--rate-reg-weight", type=float, default=1e-4)
    parser.add_argument("--initial-state-reg-weight", type=float, default=1e-4)
    parser.add_argument("--reaction-rate-max-log-scale", type=float, default=2.0)
    parser.add_argument("--initial-state-max-log-scale", type=float, default=2.0)
    parser.add_argument("--n-obs-x", type=int, default=64)
    parser.add_argument("--pde-weight", type=float, default=1.0)
    parser.add_argument("--ic-weight", type=float, default=40.0)
    parser.add_argument("--bc-weight", type=float, default=5.0)
    parser.add_argument("--experiment-data-csv", type=str, default="")
    parser.add_argument("--experiment-observable-csv", type=str, default="")
    parser.add_argument("--output-tag", type=str, default="")
    args = parser.parse_args()

    default_experiment_dir = Path(__file__).resolve().parent / "external_data" / "petab_boehm2014"

    cfg = Config(
        epochs=args.epochs,
        n_interior=args.n_interior,
        n_initial=args.n_initial,
        n_boundary=args.n_boundary,
        eval_nx=args.eval_nx,
        eval_nt=args.eval_nt,
        lr=args.lr,
        pde_weight=args.pde_weight,
        ic_weight=args.ic_weight,
        bc_weight=args.bc_weight,
        experiment_weight=args.experiment_weight,
        rate_reg_weight=args.rate_reg_weight,
        initial_state_reg_weight=args.initial_state_reg_weight,
        reaction_rate_max_log_scale=args.reaction_rate_max_log_scale,
        initial_state_max_log_scale=args.initial_state_max_log_scale,
        n_obs_x=args.n_obs_x,
        experiment_data_csv=args.experiment_data_csv or str(default_experiment_dir / "boehm2014_experiment_observations.csv"),
        experiment_observable_csv=args.experiment_observable_csv or str(default_experiment_dir / "boehm2014_observable_definitions.csv"),
        output_tag=args.output_tag,
    )
    if args.device:
        cfg.device = args.device
    return cfg


def main():
    torch.manual_seed(42)
    cfg = parse_args()
    experiment = load_experiment_dataset(cfg)

    print("Note: the provided species define a STAT5A/STAT5B signaling model, not a classical glycolysis metabolite network.")
    print(format_model_equations())
    print(f"\nUsing device: {cfg.device}")
    if experiment is not None:
        print(f"Using experiment supervision from: {cfg.experiment_data_csv}")

    model, rate_model, initial_profile_model, history = train_pinn(cfg, experiment)
    _, times, field, pinn_mean = evaluate_pinn(model, cfg)
    ode_traj = solve_ode(cfg, rate_model, initial_profile_model, times)
    csv_path, fig_path, heatmap_path, report_path, loss_path, experiment_csv_path, experiment_fig_path, global_rmse, per_species_rmse, experiment_rmse_values = save_outputs(
        cfg=cfg,
        history=history,
        times=times,
        pinn_mean=pinn_mean,
        ode_traj=ode_traj,
        field=field,
        rate_model=rate_model,
        initial_profile_model=initial_profile_model,
        experiment=experiment,
    )

    print("\n=== PINN mean vs ODE comparison ===")
    print(f"global RMSE = {global_rmse:.8f}")
    for idx, name in enumerate(SPECIES):
        print(f"RMSE({name}) = {per_species_rmse[idx].item():.8f}")

    print(f"CSV saved to: {csv_path}")
    print(f"Trajectory plot saved to: {fig_path}")
    print(f"Heatmaps saved to: {heatmap_path}")
    print(f"Loss history saved to: {loss_path}")
    if experiment_rmse_values is not None:
        print("\n=== PINN observable vs experiment comparison ===")
        for idx, obs_id in enumerate(OBSERVABLE_IDS):
            print(f"RMSE({obs_id}) = {experiment_rmse_values[idx].item():.8f}")
        print(f"Experiment fit CSV saved to: {experiment_csv_path}")
        print(f"Experiment fit plot saved to: {experiment_fig_path}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
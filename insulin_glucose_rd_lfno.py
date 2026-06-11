import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    nx: int = 16
    ny: int = 16
    nz: int = 16
    modes_x: int = 8
    modes_y: int = 8
    modes_z: int = 8
    width: int = 32
    depth: int = 4

    steps: int = 300
    lr: float = 3e-4
    pde_weight: float = 0.2
    ic_weight: float = 10.0
    time_batch: int = 8
    pde_huber_beta: float = 2.0
    pde_sample_clip: float = 150.0

    D_g: float = 0.01
    D_i: float = 0.005

    G_basal: float = 5.0
    I_basal: float = 0.5

    hgp0: float = 1.0
    alpha_i: float = 1.2
    u_b: float = 0.15
    s_i: float = 0.2
    sigma_max: float = 1.0
    K_g: float = 5.0
    hill_n: float = 3.0
    k_i_clear: float = 0.5
    k_g_clear: float = 0.05

    meal_amp: float = 1.5
    meal_t0: float = 0.3
    meal_tau: float = 0.08

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def make_grid(cfg: Config, device: str):
    x = torch.linspace(0.0, 1.0, cfg.nx, device=device)
    y = torch.linspace(0.0, 1.0, cfg.ny, device=device)
    z = torch.linspace(0.0, 1.0, cfg.nz, device=device)
    xx, yy, zz = torch.meshgrid(x, y, z, indexing="ij")
    return xx, yy, zz


def build_model_input(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, t_grid: torch.Tensor):
    return torch.stack([x, y, z, t_grid], dim=0).unsqueeze(0)


def spectral_laplacian(u: torch.Tensor):
    nx, ny, nz = u.shape[-3:]
    kx = 2.0 * math.pi * torch.fft.fftfreq(nx, d=1.0 / nx, device=u.device)
    ky = 2.0 * math.pi * torch.fft.fftfreq(ny, d=1.0 / ny, device=u.device)
    kz = 2.0 * math.pi * torch.fft.rfftfreq(nz, d=1.0 / nz, device=u.device)
    kx, ky, kz = torch.meshgrid(kx, ky, kz, indexing="ij")
    k2 = kx**2 + ky**2 + kz**2

    u_ft = torch.fft.rfftn(u, dim=(-3, -2, -1))
    lap_ft = -k2 * u_ft
    return torch.fft.irfftn(lap_ft, s=(nx, ny, nz), dim=(-3, -2, -1)).real


class SpectralConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, modes_x, modes_y, modes_z):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x = modes_x
        self.modes_y = modes_y
        self.modes_z = modes_z

        scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(
            scale
            * torch.randn(
                in_channels,
                out_channels,
                modes_x,
                modes_y,
                modes_z,
                2,
            )
        )

    def compl_mul3d(self, input_ft, weights):
        weights_c = torch.view_as_complex(weights)
        return torch.einsum("bixyz,ioxyz->boxyz", input_ft, weights_c)

    def forward(self, x):
        batch, _, nx, ny, nz = x.shape
        x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))

        out_ft = torch.zeros(
            batch,
            self.out_channels,
            nx,
            ny,
            nz // 2 + 1,
            device=x.device,
            dtype=torch.cfloat,
        )

        mx = min(self.modes_x, nx)
        my = min(self.modes_y, ny)
        mz = min(self.modes_z, nz // 2 + 1)
        out_ft[:, :, :mx, :my, :mz] = self.compl_mul3d(
            x_ft[:, :, :mx, :my, :mz], self.weight[:, :, :mx, :my, :mz]
        )

        return torch.fft.irfftn(out_ft, s=(nx, ny, nz), dim=(-3, -2, -1)).real


class LFNOBlock(nn.Module):
    def __init__(self, in_channels, out_channels, modes_x, modes_y, modes_z):
        super().__init__()
        self.spectral = SpectralConv3d(in_channels, out_channels, modes_x, modes_y, modes_z)
        self.laplace_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.pointwise = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.laplace_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        spectral_out = self.spectral(x)
        lap_out = self.laplace_conv(spectral_laplacian(x)) * self.laplace_scale
        point = self.pointwise(x)
        return spectral_out + lap_out + point


class LFNO3d(nn.Module):
    def __init__(self, in_channels, out_channels, width, depth, modes_x, modes_y, modes_z):
        super().__init__()
        self.fc0 = nn.Conv3d(in_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [LFNOBlock(width, width, modes_x, modes_y, modes_z) for _ in range(depth)]
        )
        self.fc1 = nn.Conv3d(width, width, kernel_size=1)
        self.fc2 = nn.Conv3d(width, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.fc0(x)
        for block in self.blocks:
            x = F.gelu(block(x))
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        return x


def decode_state(raw_out: torch.Tensor, cfg: Config):
    g_raw = raw_out[:, 0:1]
    i_raw = raw_out[:, 1:2]
    g = cfg.G_basal * (1.0 + 0.6 * torch.tanh(g_raw))
    i = cfg.I_basal * (1.0 + 0.8 * torch.tanh(i_raw))
    return g.clamp_min(1e-4), i.clamp_min(1e-4)


def initial_conditions(cfg: Config, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
    g0 = (
        cfg.G_basal
        + 0.4 * torch.exp(-((x - 0.25) ** 2 + (y - 0.25) ** 2 + (z - 0.25) ** 2) / 0.03)
        - 0.2 * torch.exp(-((x - 0.70) ** 2 + (y - 0.60) ** 2 + (z - 0.70) ** 2) / 0.02)
    )
    i0 = cfg.I_basal + 0.1 * torch.exp(-((x - 0.6) ** 2 + (y - 0.5) ** 2 + (z - 0.6) ** 2) / 0.04)
    return g0.clamp_min(0.05), i0.clamp_min(0.02)


def meal_input(cfg: Config, t_grid: torch.Tensor):
    return cfg.meal_amp * torch.exp(-((t_grid - cfg.meal_t0) / cfg.meal_tau) ** 2)


def glucose_insulin_residual(
    cfg: Config,
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    t_val: float,
):
    t_grid = torch.full_like(x, t_val, requires_grad=True)
    inp = build_model_input(x, y, z, t_grid)
    raw_out = model(inp)
    g, i = decode_state(raw_out, cfg)

    dg_dt = torch.autograd.grad(g, t_grid, torch.ones_like(g), create_graph=True)[0]
    di_dt = torch.autograd.grad(i, t_grid, torch.ones_like(i), create_graph=True)[0]

    lap_g = spectral_laplacian(g)
    lap_i = spectral_laplacian(i)

    secretion = cfg.sigma_max * (g**cfg.hill_n) / (cfg.K_g**cfg.hill_n + g**cfg.hill_n + 1e-6)
    uptake = (cfg.u_b + cfg.s_i * i) * g
    hgp = cfg.hgp0 / (1.0 + cfg.alpha_i * i)
    meal = meal_input(cfg, t_grid)

    res_g = dg_dt - (cfg.D_g * lap_g + hgp + meal - uptake - cfg.k_g_clear * (g - cfg.G_basal))
    res_i = di_dt - (cfg.D_i * lap_i + secretion - cfg.k_i_clear * i)

    zero_g = torch.zeros_like(res_g)
    zero_i = torch.zeros_like(res_i)
    return (
        F.smooth_l1_loss(res_g, zero_g, beta=cfg.pde_huber_beta)
        + F.smooth_l1_loss(res_i, zero_i, beta=cfg.pde_huber_beta)
    )


def train_and_simulate(cfg: Config):
    device = cfg.device
    x, y, z = make_grid(cfg, device)

    g0, i0 = initial_conditions(cfg, x, y, z)
    g0 = g0.unsqueeze(0).unsqueeze(0)
    i0 = i0.unsqueeze(0).unsqueeze(0)

    model = LFNO3d(
        in_channels=4,
        out_channels=2,
        width=cfg.width,
        depth=cfg.depth,
        modes_x=cfg.modes_x,
        modes_y=cfg.modes_y,
        modes_z=cfg.modes_z,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    for step in range(cfg.steps):
        optimizer.zero_grad()

        t_samples = torch.rand(cfg.time_batch, device=device)
        pde_loss = 0.0
        for t_sample in t_samples:
            pde_t = glucose_insulin_residual(cfg, model, x, y, z, t_sample.item())
            pde_t = torch.clamp(pde_t, max=cfg.pde_sample_clip)
            pde_loss = pde_loss + pde_t
        pde_loss = pde_loss / cfg.time_batch

        t0 = torch.zeros_like(x)
        raw0 = model(build_model_input(x, y, z, t0))
        g_pred0, i_pred0 = decode_state(raw0, cfg)
        ic_loss = F.mse_loss(g_pred0, g0) + F.mse_loss(i_pred0, i0)

        loss = cfg.pde_weight * pde_loss + cfg.ic_weight * ic_loss
        if not torch.isfinite(loss):
            print(f"step={step:04d} non-finite loss, skip")
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % 20 == 0:
            print(
                f"step={step:04d} loss={loss.item():.6f} "
                f"pde={pde_loss.item():.6f} ic={ic_loss.item():.6f}"
            )

    with torch.no_grad():
        for t_eval in [0.0, 0.3, 0.6, 1.0]:
            t_grid = torch.full_like(x, t_eval)
            raw_pred = model(build_model_input(x, y, z, t_grid))
            g_pred, i_pred = decode_state(raw_pred, cfg)
            g_pred = g_pred.cpu().squeeze(1)
            i_pred = i_pred.cpu().squeeze(1)
            print(
                f"t={t_eval:.2f} G(mean/min/max)=({g_pred.mean().item():.4f}/"
                f"{g_pred.min().item():.4f}/{g_pred.max().item():.4f}) "
                f"I(mean/min/max)=({i_pred.mean().item():.4f}/"
                f"{i_pred.min().item():.4f}/{i_pred.max().item():.4f})"
            )

    return model


if __name__ == "__main__":
    torch.manual_seed(42)
    cfg = Config()
    print(f"Using device: {cfg.device}")
    train_and_simulate(cfg)

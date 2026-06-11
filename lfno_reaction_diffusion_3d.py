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
    steps: int = 200
    lr: float = 3e-4
    pde_weight: float = 0.1
    ic_weight: float = 10.0
    time_batch: int = 8
    pde_huber_beta: float = 5.0
    pde_sample_clip: float = 200.0
    # Shared diffusion coefficient in D * Laplacian(a/b/c/d)
    D: float = 0.01
    # Reaction rate
    k: float = 1.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def make_grid(cfg: Config, device: str):
    x = torch.linspace(0.0, 1.0, cfg.nx, device=device)
    y = torch.linspace(0.0, 1.0, cfg.ny, device=device)
    z = torch.linspace(0.0, 1.0, cfg.nz, device=device)
    xx, yy, zz = torch.meshgrid(x, y, z, indexing="ij")
    grid = torch.stack([xx, yy, zz], dim=0)  # (3, nx, ny, nz)
    return grid


def build_model_input(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, t_grid: torch.Tensor):
    # Assemble network input channels as [x, y, z, t]
    return torch.stack([x, y, z, t_grid], dim=0).unsqueeze(0)


def spectral_laplacian(u: torch.Tensor):
    # u: (batch, channels, nx, ny, nz), periodic BC
    nx, ny, nz = u.shape[-3:]
    kx = 2.0 * math.pi * torch.fft.fftfreq(nx, d=1.0 / nx, device=u.device)
    ky = 2.0 * math.pi * torch.fft.fftfreq(ny, d=1.0 / ny, device=u.device)
    kz = 2.0 * math.pi * torch.fft.rfftfreq(nz, d=1.0 / nz, device=u.device)
    kx, ky, kz = torch.meshgrid(kx, ky, kz, indexing="ij")
    k2 = kx**2 + ky**2 + kz**2
    u_ft = torch.fft.rfftn(u, dim=(-3, -2, -1))
    lap_ft = -k2 * u_ft
    lap = torch.fft.irfftn(lap_ft, s=(nx, ny, nz), dim=(-3, -2, -1)).real
    return lap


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
        # input_ft: (batch, in_c, mx, my, mz)
        # weights: (in_c, out_c, mx, my, mz, 2)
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

        x = torch.fft.irfftn(out_ft, s=(nx, ny, nz), dim=(-3, -2, -1)).real
        return x


class LFNOBlock(nn.Module):
    def __init__(self, in_channels, out_channels, modes_x, modes_y, modes_z):
        super().__init__()
        self.spectral = SpectralConv3d(in_channels, out_channels, modes_x, modes_y, modes_z)
        self.laplace_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.pointwise = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.laplace_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        spectral_out = self.spectral(x)
        lap = spectral_laplacian(x)
        lap_out = self.laplace_conv(lap) * self.laplace_scale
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
        # 限制输出范围，避免训练初期数值发散导致 loss=inf
        return torch.tanh(x)


def initial_conditions(grid: torch.Tensor):
    # grid: (3, nx, ny, nz)
    x, y, z = grid[0], grid[1], grid[2]
    a0 = torch.exp(-((x - 0.3) ** 2 + (y - 0.3) ** 2 + (z - 0.3) ** 2) / 0.02) + 0.1
    b0 = torch.exp(-((x - 0.7) ** 2 + (y - 0.7) ** 2 + (z - 0.7) ** 2) / 0.02) + 0.1
    c0 = torch.zeros_like(a0)
    d0 = torch.zeros_like(a0)
    return a0, b0, c0, d0


def reaction_residual(cfg: Config, model: nn.Module, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, t_val: float):
    # Build input with explicit (x, y, z) coordinates and learnable t-grid for d/dt
    t_grid = torch.full_like(x, t_val, requires_grad=True)
    inp = build_model_input(x, y, z, t_grid)
    out = model(inp)
    a, b, c, d = out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4]

    da_dt = torch.autograd.grad(a, t_grid, torch.ones_like(a), create_graph=True)[0]
    db_dt = torch.autograd.grad(b, t_grid, torch.ones_like(b), create_graph=True)[0]
    dc_dt = torch.autograd.grad(c, t_grid, torch.ones_like(c), create_graph=True)[0]
    dd_dt = torch.autograd.grad(d, t_grid, torch.ones_like(d), create_graph=True)[0]

    lap_a = spectral_laplacian(a)
    lap_b = spectral_laplacian(b)
    lap_c = spectral_laplacian(c)
    lap_d = spectral_laplacian(d)

    rate = cfg.k * a * b**2

    res_a = da_dt - cfg.D * lap_a + rate
    res_b = db_dt - cfg.D * lap_b + 2.0 * rate
    res_c = dc_dt - cfg.D * lap_c - 2.0 * rate
    res_d = dd_dt - cfg.D * lap_d - rate

    zero_a = torch.zeros_like(res_a)
    zero_b = torch.zeros_like(res_b)
    zero_c = torch.zeros_like(res_c)
    zero_d = torch.zeros_like(res_d)
    pde_loss = (
        F.smooth_l1_loss(res_a, zero_a, beta=cfg.pde_huber_beta)
        + F.smooth_l1_loss(res_b, zero_b, beta=cfg.pde_huber_beta)
        + F.smooth_l1_loss(res_c, zero_c, beta=cfg.pde_huber_beta)
        + F.smooth_l1_loss(res_d, zero_d, beta=cfg.pde_huber_beta)
    )
    return pde_loss


def train():
    cfg = Config()
    device = cfg.device

    grid = make_grid(cfg, device)
    x, y, z = grid[0], grid[1], grid[2]
    a0, b0, c0, d0 = initial_conditions(grid)
    a0 = a0.unsqueeze(0).unsqueeze(0)
    b0 = b0.unsqueeze(0).unsqueeze(0)
    c0 = c0.unsqueeze(0).unsqueeze(0)
    d0 = d0.unsqueeze(0).unsqueeze(0)

    model = LFNO3d(
        in_channels=4,
        out_channels=4,
        width=cfg.width,
        depth=cfg.depth,
        modes_x=cfg.modes_x,
        modes_y=cfg.modes_y,
        modes_z=cfg.modes_z,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    for step in range(cfg.steps):
        optimizer.zero_grad()

        t_samples = torch.rand(cfg.time_batch)
        pde_loss = 0.0
        for t_sample in t_samples:
            pde_t = reaction_residual(cfg, model, x, y, z, t_sample.item())
            pde_t = torch.clamp(pde_t, max=cfg.pde_sample_clip)
            pde_loss = pde_loss + pde_t
        pde_loss = pde_loss / cfg.time_batch

        t0 = torch.full_like(x, 0.0)
        inp0 = build_model_input(x, y, z, t0)
        out0 = model(inp0)
        ic_loss = (
            F.mse_loss(out0[:, 0:1], a0)
            + F.mse_loss(out0[:, 1:2], b0)
            + F.mse_loss(out0[:, 2:3], c0)
            + F.mse_loss(out0[:, 3:4], d0)
        )

        loss = cfg.pde_weight * pde_loss + cfg.ic_weight * ic_loss
        if not torch.isfinite(loss):
            print(f"step={step:04d} non-finite loss, skip update")
            continue
        loss.backward()
        # 梯度裁剪以稳定训练，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % 20 == 0:
            print(
                f"step={step:04d} loss={loss.item():.6f} "
                f"pde={pde_loss.item():.6f} ic={ic_loss.item():.6f}"
            )

    # Example inference at t=1.0
    t1 = torch.full_like(x, 1.0)
    inp1 = build_model_input(x, y, z, t1)
    out1 = model(inp1).detach().cpu()
    print("Inference done at t=1.0, output shape:", out1.shape)


if __name__ == "__main__":
    train()

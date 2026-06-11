#!/usr/bin/env python3
"""
uem0/sum0.py  –  Ultradian Endocrine Model: Glucose-Insulin Diffusion-Reaction PINN

Sturis et al. (1991) 6-ODE ultradian endocrine model solved as a 3-D
reaction-diffusion PDE system with Physics-Informed Neural Networks.

Species:  Ip (plasma insulin), Ii (interstitial insulin), G (plasma glucose),
          h1, h2, h3 (hepatic glucose-production delay chain).

Pipeline (3 arms):
    Arm A:  Inverse → Anchored Forward → LBFGS tail → AdamW tail
    Arm B:  PDE-only forward (no ODE supervision)
    Arm C:  ODE with learned rate scales for comparison
"""

from __future__ import annotations

import argparse, csv, json, math, sys, time, warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ═══════════════════════════ constants ═══════════════════════════

SPECIES = ("Ip", "Ii", "G", "h1", "h2", "h3")
NS = len(SPECIES)

STURIS = dict(
    Vp=3., Vi=11., Vg=10., tp=6., ti=100., td=36., E=0.21, Gin=216.,
    Rm=209., C1=300., a1=6.6, Ub=72., C2=144., U0=4., Um=94.,
    beta=1.772, alpha=7.76, Rg=180., kappa=0.29, C5=7.5,
)

# Initial conditions (Sturis 1991)
IC0 = dict(Ip=90., Ii=180., G=13000., h1=70., h2=70., h3=70.)


# ═══════════════════════════ Sturis reaction functions ═══════════════════════════

def f1(G, p):
    return p["Rm"] / (1. + torch.exp(-G / (p["Vg"] * p["C1"]) + p["a1"]))

def f2(G, p):
    return p["Ub"] * (1. - torch.exp(-G / (p["C2"] * p["Vg"])))

def f3(G, p):
    return G / (p["Vg"] * 100.)

def f4(Ii, p):
    kIi = (1. / p["Vi"] + 1. / (p["E"] * p["ti"])) * Ii
    kIi = torch.clamp(kIi, min=1e-12)
    return p["U0"] + (p["Um"] - p["U0"]) / (
        1. + torch.exp(-p["beta"] * torch.log(kIi) + p["alpha"]))

def f5(h3, p):
    return p["Rg"] / (1. + torch.exp(p["kappa"] * h3 / p["Vp"] - p["C5"]))


def sturis_rhs(state, p, rs=None):
    """RHS of the 6-ODE.  state: (...,6)  rs: optional (6,) rate scales."""
    Ip, Ii, G, h1, h2, h3 = [state[..., i:i+1] for i in range(6)]
    if rs is None:
        rs = torch.ones(6, device=state.device, dtype=state.dtype)
    ex = p["E"] * (Ip / p["Vp"] - Ii / p["Vi"])
    dIp = rs[0]*f1(G, p) - ex - Ip/p["tp"]
    dIi = ex - rs[1]*Ii/p["ti"]
    dG  = rs[2]*f5(h3, p) + p["Gin"] - f2(G, p) - f3(G, p)*rs[3]*f4(Ii, p)
    dh1 = 3./p["td"] * (rs[4]*Ip - h1)
    dh2 = 3./p["td"] * (h1 - h2)
    dh3 = 3./p["td"] * (h2 - h3)
    return torch.cat([dIp, dIi, dG, dh1, dh2, dh3], dim=-1)


# ═══════════════════════════ ODE solver ═══════════════════════════

def solve_sturis_ode(eval_times, p=None, rate_scales=None, ic=None):
    """Return (n_times, 6) tensor from scipy ODE solver."""
    from scipy.integrate import solve_ivp
    if p is None: p = STURIS
    if ic is None: ic = IC0
    y0 = np.array([ic[s] for s in SPECIES], dtype=np.float64)
    tev = np.array(eval_times, dtype=np.float64)
    rs_np = rate_scales.detach().cpu().numpy() if rate_scales is not None else None

    def rhs(t, y):
        yt = torch.tensor(y, dtype=torch.float64).unsqueeze(0)
        r = torch.tensor(rs_np, dtype=torch.float64) if rs_np is not None else None
        return sturis_rhs(yt, p, r).squeeze(0).numpy()

    sol = solve_ivp(rhs, (tev[0], tev[-1]), y0, method="BDF",
                    t_eval=tev, rtol=1e-10, atol=1e-12, max_step=0.5)
    if sol.status != 0:
        sol = solve_ivp(rhs, (tev[0], tev[-1]), y0, method="Radau",
                        t_eval=tev, rtol=1e-8, atol=1e-10, max_step=0.5)
    return torch.tensor(np.clip(sol.y.T, 0, None), dtype=torch.float32)


# ═══════════════════════════ Normalisation ═══════════════════════════

class SpeciesNorm:
    """Per-species affine normalisation fitted from ODE trajectory."""
    def __init__(self, ode_traj: torch.Tensor):
        # ode_traj: (T, 6)
        mn = ode_traj.min(dim=0).values
        mx = ode_traj.max(dim=0).values
        self.offset = mn.clone()                          # (6,)
        self.scale = (mx - mn).clamp(min=1e-4).clone()    # (6,)
    def to(self, dev):
        self.offset = self.offset.to(dev)
        self.scale = self.scale.to(dev)
        return self
    def normalise(self, x):
        """x: (...,6) → [...,0-1]"""
        return (x - self.offset) / self.scale
    def denormalise(self, x):
        return x * self.scale + self.offset
    def norm_field(self, u):
        """u: (B,6,nx,ny,nz) → normed"""
        o = self.offset.view(1, NS, 1, 1, 1)
        s = self.scale.view(1, NS, 1, 1, 1)
        return (u - o) / s
    def denorm_field(self, u):
        o = self.offset.view(1, NS, 1, 1, 1)
        s = self.scale.view(1, NS, 1, 1, 1)
        return u * s + o


# ═══════════════════════════ spectral Laplacian ═══════════════════════════

def spectral_laplacian(u):
    """Periodic Laplacian via FFT.  u: (B,C,nx,ny,nz)."""
    nx, ny, nz = u.shape[-3:]
    kx = 2*math.pi * torch.fft.fftfreq(nx, d=1./nx, device=u.device)
    ky = 2*math.pi * torch.fft.fftfreq(ny, d=1./ny, device=u.device)
    kz = 2*math.pi * torch.fft.rfftfreq(nz, d=1./nz, device=u.device)
    kx, ky, kz = torch.meshgrid(kx, ky, kz, indexing="ij")
    u_ft = torch.fft.rfftn(u, dim=(-3,-2,-1))
    return torch.fft.irfftn(-(kx**2+ky**2+kz**2)*u_ft, s=(nx,ny,nz), dim=(-3,-2,-1))


# ═══════════════════════════ MLP backbone ═══════════════════════════

class PINN_MLP(nn.Module):
    """Point-wise MLP with Fourier time encoding and residual connections.
    (B,4,nx,ny,nz) → (B,6,nx,ny,nz) in normalised space.
    Fourier features sin/cos(2πk·t/T) for k=1..n_harmonics overcome spectral
    bias and let the network represent oscillatory dynamics directly."""
    def __init__(self, width: int, depth: int, bias_init: torch.Tensor = None,
                 n_harmonics: int = 16, T: float = 720.0):
        super().__init__()
        self.n_harmonics = n_harmonics
        self.T = T

        # Fourier time encoding
        if n_harmonics > 0:
            freqs = 2 * math.pi * torch.arange(1, n_harmonics + 1).float() / T
            self.register_buffer("freqs", freqs)
            d_in = 4 + 2 * n_harmonics  # (x,y,z,t_norm) + sin/cos features
        else:
            d_in = 4

        # Input projection
        self.input_proj = nn.Linear(d_in, width)

        # Residual hidden layers with pre-norm LayerNorm
        self.hidden = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(max(depth - 1, 0)):
            self.hidden.append(nn.Linear(width, width))
            self.norms.append(nn.LayerNorm(width))

        self.out = nn.Linear(width, NS)
        if bias_init is not None:
            with torch.no_grad():
                self.out.bias.copy_(bias_init)
                self.out.weight.mul_(0.01)

    def forward(self, x):
        B, C, nx, ny, nz = x.shape
        h = x.permute(0,2,3,4,1).reshape(-1, C)  # (N, 4)

        # Append Fourier time features
        if self.n_harmonics > 0:
            t_phys = h[:, 3:4] * self.T           # normalised → physical time
            phases = t_phys * self.freqs           # (N, n_harmonics)
            t_enc = torch.cat([torch.sin(phases), torch.cos(phases)], dim=-1)
            h = torch.cat([h, t_enc], dim=-1)     # (N, 4 + 2*n_harmonics)

        h = F.gelu(self.input_proj(h))
        for layer, norm in zip(self.hidden, self.norms):
            h = h + F.gelu(layer(norm(h)))         # pre-norm residual
        h = self.out(h)
        return h.view(B, nx, ny, nz, NS).permute(0,4,1,2,3).contiguous()


# ═══════════════════════════ Learnable PDE coefficients ═══════════════════════════

REF_DIFF = torch.tensor([0.010, 0.005, 0.020, 0.002, 0.002, 0.002])

class LearnablePDE(nn.Module):
    def __init__(self, max_log: float = 2.0):
        super().__init__()
        self.max_log = max_log
        self.register_buffer("diff_ref", REF_DIFF.clone())
        self.diff_off = nn.Parameter(torch.zeros(NS))
        self.rate_off = nn.Parameter(torch.zeros(NS))

    def _s(self, off):
        return torch.exp(self.max_log * torch.tanh(off))

    def diffusion(self):
        return self.diff_ref * self._s(self.diff_off)

    def rate_scales(self):
        return self._s(self.rate_off)

    def reg(self):
        return .5*(torch.mean(torch.tanh(self.diff_off)**2)
                 + torch.mean(torch.tanh(self.rate_off)**2))


# ═══════════════════════════ Reaction model (physical space) ═══════════════════════════

class SturisReaction(nn.Module):
    """R(u) on a 3-D field.  u in PHYSICAL units (B,6,nx,ny,nz)."""
    def __init__(self, p=None):
        super().__init__()
        self.p = dict(STURIS) if p is None else dict(p)
    def forward(self, u, rs):
        Ip,Ii,G,h1,h2,h3 = [u[:,i:i+1] for i in range(6)]
        p = self.p
        ex = p["E"]*(Ip/p["Vp"] - Ii/p["Vi"])
        dIp = rs[0]*f1(G,p) - ex - Ip/p["tp"]
        dIi = ex - rs[1]*Ii/p["ti"]
        dG  = rs[2]*f5(h3,p)+p["Gin"]-f2(G,p)-f3(G,p)*rs[3]*f4(Ii,p)
        dh1 = 3./p["td"]*(rs[4]*Ip - h1)
        dh2 = 3./p["td"]*(h1 - h2)
        dh3 = 3./p["td"]*(h2 - h3)
        return torch.cat([dIp,dIi,dG,dh1,dh2,dh3], dim=1)


# ═══════════════════════════ Config ═══════════════════════════

@dataclass
class Cfg:
    nx: int = 30; ny: int = 30; nz: int = 30
    width: int = 128; depth: int = 6; n_harmonics: int = 16
    inv_steps: int = 400; fwd_steps: int = 400
    lbfgs_steps: int = 200; tail_steps: int = 120
    lr: float = 2e-4; lbfgs_lr: float = 5e-5; tail_lr: float = 1e-5
    grad_clip: float = 0.5
    pde_w: float = 0.15; ic_w: float = 1.0; ode_w: float = 2.0
    fwd_ode_w: float = 0.5; anchor_w: float = 10.0; reg_w: float = 1e-5
    pde_warmup: int = 80; pde_cap: float = 25.0
    T: float = 720.0; n_t: int = 16; tbatch: int = 2
    device: str = "cuda"; tag: str = "uem0_default"; outdir: str = "uem0"

    @property
    def times(self):
        return tuple(i*self.T/(self.n_t-1) for i in range(self.n_t))


# ═══════════════════════════ helpers ═══════════════════════════

def make_grid(cfg, dev):
    x = torch.linspace(0,1,cfg.nx,device=dev)
    y = torch.linspace(0,1,cfg.ny,device=dev)
    z = torch.linspace(0,1,cfg.nz,device=dev)
    return torch.meshgrid(x, y, z, indexing="ij")

def eval_model(model, sn, cfg, dev):
    """Evaluate model at all time points → (n_t, 6) physical-unit trajectory."""
    xx, yy, zz = make_grid(cfg, dev)
    trajs = []
    with torch.no_grad():
        for t in cfg.times:
            tn = t / max(cfg.T, 1e-8)
            inp = torch.stack([xx,yy,zz,torch.full_like(xx,tn)], dim=0).unsqueeze(0)
            raw = model(inp)
            phys = sn.denorm_field(raw)
            trajs.append(phys.mean(dim=(2,3,4)).squeeze(0).cpu())
    return torch.stack(trajs, dim=0)

def compute_rmse(pred, target):
    s = target.abs().max(dim=0).values.clamp(min=1.)
    return float(torch.sqrt(((pred-target)/s).pow(2).mean()).item())

def per_species_rmse(pred, target):
    s = target.abs().max(dim=0).values.clamp(min=1.)
    return {sp: float(torch.sqrt(((pred[:,i]-target[:,i])/s[i]).pow(2).mean()).item())
            for i, sp in enumerate(SPECIES)}


# ═══════════════════════════ Core training ═══════════════════════════

def train_pinn(cfg, ode_traj, sn, *,
               model=None, pde=None, rxn=None,
               freeze_pde=False,
               pde_w=None, ode_w=None, ic_w=None,
               anchor=None, anchor_w=None,
               steps=None, lr=None, tag="inv"):
    """
    Train PINN.  All internal work in normalised space.
    ode_traj: (n_t, 6) physical.  Returns (model, pde, rxn, history, phys_traj).
    """
    dev = cfg.device
    N = steps or cfg.inv_steps
    LR = lr or cfg.lr
    pw = pde_w if pde_w is not None else cfg.pde_w
    ow = ode_w if ode_w is not None else cfg.ode_w
    iw = ic_w  if ic_w  is not None else cfg.ic_w
    aw = anchor_w if anchor_w is not None else 0.

    # Normalised ODE target
    ode_n = sn.normalise(ode_traj.to(dev))  # (n_t, 6)  in [0,1]

    # Models
    if model is None:
        # Bias = normalised IC → model starts outputting ~ IC
        ic_n = sn.normalise(torch.tensor([IC0[s] for s in SPECIES]).to(dev))
        model = PINN_MLP(cfg.width, cfg.depth, bias_init=ic_n,
                         n_harmonics=cfg.n_harmonics, T=cfg.T).to(dev)
    if pde is None:
        pde = LearnablePDE().to(dev)
    if rxn is None:
        rxn = SturisReaction().to(dev)

    # IC field in normalised space
    ic_n = ode_n[0].view(1,NS,1,1,1).expand(1,NS,cfg.nx,cfg.ny,cfg.nz)

    # Norm anchor (detach to prevent graph issues across stages)
    anch_n = sn.normalise(anchor.detach().to(dev)) if anchor is not None else None

    xx, yy, zz = make_grid(cfg, dev)
    times = cfg.times

    # Scale for denorm of Laplacian etc.
    scale5d = sn.scale.to(dev).view(1,NS,1,1,1)
    offset5d = sn.offset.to(dev).view(1,NS,1,1,1)

    params = list(model.parameters())
    if not freeze_pde:
        params += list(pde.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N)

    history = []
    for step in range(N):
        opt.zero_grad()

        # Time batch
        if cfg.tbatch < len(times):
            idx = torch.randperm(len(times)-1)[:cfg.tbatch] + 1
            idx = torch.cat([torch.zeros(1,dtype=torch.long), idx]).sort().values
        else:
            idx = torch.arange(len(times))

        pde_loss = torch.tensor(0., device=dev)
        ode_loss = torch.tensor(0., device=dev)
        ic_loss  = torch.tensor(0., device=dev)
        anch_loss = torch.tensor(0., device=dev)
        preds = []

        for ti in idx:
            tn = times[ti] / max(cfg.T, 1e-8)
            inp = torch.stack([xx,yy,zz,torch.full_like(xx,tn)], 0).unsqueeze(0)
            raw = model(inp)  # (1,6,nx,ny,nz) normalised

            mean_n = raw.mean(dim=(2,3,4)).squeeze(0)  # (6,) normalised
            preds.append((ti.item(), mean_n))

            # IC loss (normalised space → comparable across species)
            if ti == 0:
                ic_loss = F.mse_loss(raw, ic_n)

            # PDE residual (work in physical units for reaction, then normalise)
            if ti > 0:
                eps = 1e-3
                tn2 = (times[ti] + eps) / max(cfg.T, 1e-8)
                inp2 = torch.stack([xx,yy,zz,torch.full_like(xx,tn2)], 0).unsqueeze(0)
                raw2 = model(inp2)

                # ∂u_phys/∂t = scale * ∂u_norm/∂t
                dun_dt = (raw2 - raw) / eps  # normed time derivative
                du_dt = scale5d * dun_dt     # physical ∂u/∂t

                # Physical state for reaction
                u_phys = raw * scale5d + offset5d
                u_phys = torch.clamp(u_phys, min=0.)

                # Spectral Laplacian of physical field
                lap = spectral_laplacian(u_phys)

                D = pde.diffusion().view(1,NS,1,1,1)
                rs = pde.rate_scales()
                R = rxn(u_phys, rs)

                # Residual in physical units, then normalise by char scale
                char = sn.scale.to(dev).view(1,NS,1,1,1) + 1e-4
                residual = (du_dt - D*lap - R) / char
                pde_i = residual.pow(2).mean()
                pde_loss = pde_loss + torch.clamp(pde_i, max=cfg.pde_cap)

        # ODE loss in normalised space
        for ti, pred_n in preds:
            tgt_n = ode_n[ti]
            ode_loss = ode_loss + F.mse_loss(pred_n, tgt_n)

        # anchor loss
        if anch_n is not None and aw > 0:
            for ti, pred_n in preds:
                anch_loss = anch_loss + F.mse_loss(pred_n, anch_n[ti])

        n_pde = max(len(idx)-1, 1)
        n_ode = max(len(preds), 1)
        pw_eff = pw * min(1., step / max(cfg.pde_warmup, 1))

        loss = (pw_eff * pde_loss/n_pde
                + ow * ode_loss/n_ode
                + iw * ic_loss
                + aw * anch_loss/n_ode
                + cfg.reg_w * pde.reg())

        loss.backward()
        nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step(); sched.step()

        lv = loss.item()
        pv = (pde_loss/n_pde).item()
        ov = (ode_loss/n_ode).item()
        iv = ic_loss.item()
        av = (anch_loss/n_ode).item() if aw > 0 else 0.
        history.append((step, lv, pv, ov, iv, av))

        if step % 40 == 0 or step == N-1:
            print(f"  [{tag}] {step:04d} L={lv:.5f} pde={pv:.5f} "
                  f"ode={ov:.5f} ic={iv:.5f} a={av:.5f}")

    model.eval()
    traj = eval_model(model, sn, cfg, dev)
    model.train()
    return model, pde, rxn, history, traj


# ═══════════════════════════ LBFGS refinement ═══════════════════════════

def train_lbfgs(cfg, ode_traj, sn, model, pde, rxn, *,
                steps=None, lr=None, tag="lbfgs"):
    dev = cfg.device
    N = steps or cfg.lbfgs_steps
    LR = lr or cfg.lbfgs_lr

    ode_n = sn.normalise(ode_traj.to(dev))
    ic_n = ode_n[0].view(1,NS,1,1,1).expand(1,NS,cfg.nx,cfg.ny,cfg.nz)
    xx, yy, zz = make_grid(cfg, dev)
    times = cfg.times
    scale5d = sn.scale.to(dev).view(1,NS,1,1,1)
    offset5d = sn.offset.to(dev).view(1,NS,1,1,1)
    char = (sn.scale.to(dev).view(1,NS,1,1,1) + 1e-4)

    all_p = list(model.parameters()) + list(pde.parameters())
    opt = torch.optim.LBFGS(all_p, lr=LR, max_iter=5,
                            history_size=20, line_search_fn="strong_wolfe")

    history = []
    for step in range(N):
        def closure():
            opt.zero_grad()
            pde_l = torch.tensor(0., device=dev)
            ode_l = torch.tensor(0., device=dev)
            ic_l  = torch.tensor(0., device=dev)
            for ti in range(len(times)):
                tn = times[ti]/max(cfg.T, 1e-8)
                inp = torch.stack([xx,yy,zz,torch.full_like(xx,tn)],0).unsqueeze(0)
                raw = model(inp)
                mean_n = raw.mean(dim=(2,3,4)).squeeze(0)
                ode_l = ode_l + F.mse_loss(mean_n, ode_n[ti])
                if ti == 0:
                    ic_l = F.mse_loss(raw, ic_n)
                if ti > 0:
                    eps = 1e-3
                    tn2 = (times[ti]+eps)/max(cfg.T,1e-8)
                    inp2 = torch.stack([xx,yy,zz,torch.full_like(xx,tn2)],0).unsqueeze(0)
                    raw2 = model(inp2)
                    du_dt = scale5d * (raw2-raw)/eps
                    u_phys = torch.clamp(raw*scale5d+offset5d, min=0.)
                    lap = spectral_laplacian(u_phys)
                    D = pde.diffusion().view(1,NS,1,1,1)
                    R = rxn(u_phys, pde.rate_scales())
                    res = (du_dt - D*lap - R) / char
                    pde_l = pde_l + torch.clamp(res.pow(2).mean(), max=cfg.pde_cap)
            nt = max(len(times), 1)
            loss = (cfg.pde_w * pde_l/nt
                    + cfg.ode_w * ode_l/nt
                    + cfg.ic_w * ic_l
                    + cfg.reg_w * pde.reg())
            if torch.isfinite(loss):
                loss.backward()
                nn.utils.clip_grad_norm_(all_p, cfg.grad_clip)
            return loss

        loss = opt.step(closure)
        lv = loss.item() if isinstance(loss, torch.Tensor) else loss
        if not math.isfinite(lv):
            print(f"  [{tag}] {step:04d} NaN — stopping LBFGS early")
            break
        history.append((step, lv))
        if step % 40 == 0 or step == N-1:
            print(f"  [{tag}] {step:04d} L={lv:.5f}")

    model.eval()
    traj = eval_model(model, sn, cfg, dev)
    model.train()
    return history, traj


def train_tail(cfg, ode_traj, sn, model, pde, rxn, *,
               anchor=None, steps=None, lr=None, tag="tail"):
    s = steps or cfg.tail_steps
    l = lr or cfg.tail_lr
    _, _, _, h, t = train_pinn(
        cfg, ode_traj, sn, model=model, pde=pde, rxn=rxn,
        pde_w=cfg.pde_w*.5, ode_w=cfg.ode_w*.8,
        anchor=anchor, anchor_w=cfg.anchor_w if anchor is not None else 0.,
        steps=s, lr=l, tag=tag)
    return h, t


# ═══════════════════════════ I/O ═══════════════════════════

def save_json(p, d):
    with open(p, "w") as f: json.dump(d, f, indent=2, default=str)

def save_csv(p, hdr, rows):
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)

def save_loss(hist, p):
    if not hist: return
    nc = len(hist[0])
    h = (["step","loss","pde","ode","ic","anchor"] if nc == 6
         else ["step","loss"] if nc == 2 else [f"c{i}" for i in range(nc)])
    save_csv(p, h, hist)

def save_traj(p, times, pred, tgt):
    hdr = ["time"] + [f"{s}_pred" for s in SPECIES] + [f"{s}_ode" for s in SPECIES]
    rows = [[f"{times[i]:.1f}"]+[f"{pred[i,j]:.4f}" for j in range(NS)]
            +[f"{tgt[i,j]:.4f}" for j in range(NS)] for i in range(len(times))]
    save_csv(p, hdr, rows)

def save_params(p, pde):
    D = pde.diffusion().detach().cpu()
    rs = pde.rate_scales().detach().cpu()
    names = ["insul_secr","insul_deg","hepatic_glu","insul_dep_uptake",
             "delay_input","delay_spare"]
    with open(p, "w") as f:
        f.write("Learned PDE Parameters\n" + "="*50 + "\n\nDiffusion:\n")
        for i, s in enumerate(SPECIES):
            f.write(f"  D({s}) = {D[i]:.8f}  (ref={REF_DIFF[i]:.6f})\n")
        f.write("\nRate scales:\n")
        for i, n in enumerate(names):
            f.write(f"  {n:22s} = {rs[i]:.6f}  "
                    f"(dev={abs(rs[i]-1)*100:.2f}%)\n")
        f.write(f"\nReg = {pde.reg().item():.6f}\n")


# ═══════════════════════════ Plotting ═══════════════════════════

def _get_plt():
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None

def plot_traj(path, times, pred, tgt, title=""):
    plt = _get_plt()
    if plt is None: return
    fig, ax = plt.subplots(2,3,figsize=(15,8)); ax = ax.flat
    for i, s in enumerate(SPECIES):
        ax[i].plot(times, tgt[:,i].numpy(), "k-o", ms=3, label="ODE")
        ax[i].plot(times, pred[:,i].numpy(), "r--s", ms=3, label="PDE (PINN)")
        ax[i].set_title(s); ax[i].set_xlabel("t (min)")
        ax[i].legend(fontsize=8); ax[i].grid(True, alpha=.3)
    fig.suptitle(title, fontsize=13); fig.tight_layout()
    fig.savefig(str(path), dpi=150); plt.close(fig)

def plot_params(path, pde):
    plt = _get_plt()
    if plt is None: return
    rs = pde.rate_scales().detach().cpu().numpy()
    names = ["ins.sec","ins.deg","hep.glu","ins.upt","delay.in","delay.sp"]
    fig, ax = plt.subplots(figsize=(8,4))
    ax.bar(range(len(names)), rs, color="darkorange", alpha=.8)
    ax.axhline(1, color="k", ls="--"); ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9); ax.set_ylabel("Rate scale")
    ax.set_title("Learned rate scales"); ax.grid(True, alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(str(path), dpi=150); plt.close(fig)


# ═══════════════════════════ Arms ═══════════════════════════

def run_arm_a(cfg, ode_traj, sn, odir):
    print("\n" + "="*60 + "\nARM A: Full PINN\n" + "="*60)

    print(f"\n[A.1] Inverse — {cfg.inv_steps} steps")
    model, pde, rxn, h1, t1 = train_pinn(
        cfg, ode_traj, sn, steps=cfg.inv_steps, lr=cfg.lr, tag="A.1-inv")
    r1 = compute_rmse(t1, ode_traj.cpu())
    print(f"  RMSE = {r1:.8f}")

    print(f"\n[A.2] Forward — {cfg.fwd_steps} steps")
    model, pde, rxn, h2, t2 = train_pinn(
        cfg, ode_traj, sn, model=model, pde=pde, rxn=rxn,
        freeze_pde=True, pde_w=cfg.pde_w*.5, ode_w=cfg.fwd_ode_w,
        anchor=t1, anchor_w=cfg.anchor_w,
        steps=cfg.fwd_steps, tag="A.2-fwd")
    r2 = compute_rmse(t2, ode_traj.cpu())
    print(f"  RMSE = {r2:.8f}")

    print(f"\n[A.3] LBFGS — {cfg.lbfgs_steps} steps")
    h3, t3 = train_lbfgs(cfg, ode_traj, sn, model, pde, rxn,
                          steps=cfg.lbfgs_steps, lr=cfg.lbfgs_lr, tag="A.3-lbfgs")
    r3 = compute_rmse(t3, ode_traj.cpu())
    print(f"  RMSE = {r3:.8f}")

    print(f"\n[A.4] AdamW tail — {cfg.tail_steps} steps")
    h4, t4 = train_tail(cfg, ode_traj, sn, model, pde, rxn,
                         anchor=t3, steps=cfg.tail_steps, lr=cfg.tail_lr, tag="A.4-tail")
    r4 = compute_rmse(t4, ode_traj.cpu())
    print(f"  RMSE = {r4:.8f}")

    results = [("inv",r1,t1),("fwd",r2,t2),("lbfgs",r3,t3),("tail",r4,t4)]
    bn, br, bt = min(results, key=lambda x: x[1])

    save_loss(h1, odir/f"arm_a_inv_{cfg.tag}.csv")
    save_loss(h2, odir/f"arm_a_fwd_{cfg.tag}.csv")
    save_loss(h3, odir/f"arm_a_lbfgs_{cfg.tag}.csv")
    save_loss(h4, odir/f"arm_a_tail_{cfg.tag}.csv")
    save_traj(odir/f"arm_a_traj_{cfg.tag}.csv", cfg.times, bt, ode_traj.cpu())
    plot_traj(odir/f"arm_a_traj_{cfg.tag}.png", list(cfg.times), bt, ode_traj.cpu(),
              f"Arm A ({bn}): RMSE={br:.6f}")
    save_params(odir/f"learned_params_{cfg.tag}.txt", pde)
    plot_params(odir/f"arm_a_params_{cfg.tag}.png", pde)

    ps = per_species_rmse(bt, ode_traj.cpu())
    print(f"\n[A] Best={br:.8f} ({bn})  stages: inv={r1:.6f} fwd={r2:.6f} "
          f"lbfgs={r3:.6f} tail={r4:.6f}")
    return dict(rmse=br, ps=ps, traj=bt, stage=bn, model=model, pde=pde, rxn=rxn,
                stages=dict(inv=r1, fwd=r2, lbfgs=r3, tail=r4))


def run_arm_b(cfg, ode_traj, sn, pde, rxn, odir):
    print("\n" + "="*60 + "\nARM B: PDE-only\n" + "="*60)
    model, _, _, h, t = train_pinn(
        cfg, ode_traj, sn, pde=pde, rxn=rxn, freeze_pde=True,
        pde_w=cfg.pde_w*2, ode_w=0., ic_w=cfg.ic_w*5,
        steps=max(cfg.fwd_steps, 400), tag="B-pde")
    r = compute_rmse(t, ode_traj.cpu())
    ps = per_species_rmse(t, ode_traj.cpu())
    save_loss(h, odir/f"arm_b_{cfg.tag}.csv")
    save_traj(odir/f"arm_b_traj_{cfg.tag}.csv", cfg.times, t, ode_traj.cpu())
    plot_traj(odir/f"arm_b_traj_{cfg.tag}.png", list(cfg.times), t, ode_traj.cpu(),
              f"Arm B (PDE-only): RMSE={r:.6f}")
    print(f"\n[B] RMSE = {r:.8f}")
    return dict(rmse=r, ps=ps, traj=t)


def run_arm_c(cfg, ode_traj, sn, pde, odir):
    print("\n" + "="*60 + "\nARM C: ODE with learned rates\n" + "="*60)
    rs = pde.rate_scales().detach().cpu()
    print(f"  rates = {[f'{v:.4f}' for v in rs.tolist()]}")
    t = solve_sturis_ode(cfg.times, rate_scales=rs)
    r = compute_rmse(t, ode_traj.cpu())
    ps = per_species_rmse(t, ode_traj.cpu())
    save_traj(odir/f"arm_c_traj_{cfg.tag}.csv", cfg.times, t, ode_traj.cpu())
    plot_traj(odir/f"arm_c_traj_{cfg.tag}.png", list(cfg.times), t, ode_traj.cpu(),
              f"Arm C (ODE learned): RMSE={r:.6f}")
    print(f"\n[C] RMSE = {r:.8f}")
    return dict(rmse=r, ps=ps, traj=t)


# ═══════════════════════════ Main ═══════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="UEM PINN")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--nx", type=int, default=30)
    p.add_argument("--ny", type=int, default=30)
    p.add_argument("--nz", type=int, default=30)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--n-harmonics", type=int, default=16)
    p.add_argument("--inv-steps", type=int, default=400)
    p.add_argument("--fwd-steps", type=int, default=400)
    p.add_argument("--lbfgs-steps", type=int, default=200)
    p.add_argument("--tail-steps", type=int, default=120)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lbfgs-lr", type=float, default=5e-5)
    p.add_argument("--tail-lr", type=float, default=1e-5)
    p.add_argument("--pde-w", type=float, default=0.15)
    p.add_argument("--ode-w", type=float, default=2.0)
    p.add_argument("--ic-w", type=float, default=1.0)
    p.add_argument("--fwd-ode-w", type=float, default=0.5)
    p.add_argument("--anchor-w", type=float, default=10.0)
    p.add_argument("--T", type=float, default=720.0)
    p.add_argument("--n-t", type=int, default=16)
    p.add_argument("--tbatch", type=int, default=2)
    p.add_argument("--pde-warmup", type=int, default=80)
    p.add_argument("--tag", default="uem0_default")
    p.add_argument("--outdir", default=None)
    p.add_argument("--skip-b", action="store_true")
    p.add_argument("--skip-c", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    odir = Path(a.outdir) if a.outdir else Path("uem0")
    odir.mkdir(parents=True, exist_ok=True)

    cfg = Cfg(
        nx=a.nx, ny=a.ny, nz=a.nz, width=a.width, depth=a.depth,
        n_harmonics=a.n_harmonics,
        inv_steps=a.inv_steps, fwd_steps=a.fwd_steps,
        lbfgs_steps=a.lbfgs_steps, tail_steps=a.tail_steps,
        lr=a.lr, lbfgs_lr=a.lbfgs_lr, tail_lr=a.tail_lr,
        pde_w=a.pde_w, ode_w=a.ode_w, ic_w=a.ic_w,
        fwd_ode_w=a.fwd_ode_w, anchor_w=a.anchor_w,
        T=a.T, n_t=a.n_t, tbatch=a.tbatch, pde_warmup=a.pde_warmup,
        device=a.device, tag=a.tag, outdir=str(odir),
    )

    print("="*60)
    print("Ultradian Endocrine Model — PINN Experiment")
    print("="*60)
    print(f"Device: {cfg.device}  Grid: {cfg.nx}³  MLP: w{cfg.width} d{cfg.depth} fourier={cfg.n_harmonics}")
    print(f"T={cfg.T} min  n_t={cfg.n_t}  tag={cfg.tag}")

    # ── ODE reference ──
    print("\n>>> Solving Sturis 1991 ODE ...")
    t0 = time.time()
    ode_traj = solve_sturis_ode(cfg.times)
    print(f"  Done in {time.time()-t0:.2f}s  shape={ode_traj.shape}")
    for i, s in enumerate(SPECIES):
        v = ode_traj[:,i]
        print(f"  {s:4s}: {v.min():.1f} – {v.max():.1f}  "
              f"ic={v[0]:.1f}  end={v[-1]:.1f}")

    sn = SpeciesNorm(ode_traj).to(cfg.device)
    save_traj(odir/f"ode_ref_{cfg.tag}.csv", cfg.times, ode_traj, ode_traj)
    plot_traj(odir/f"ode_ref_{cfg.tag}.png", list(cfg.times), ode_traj, ode_traj,
              "Sturis 1991 ODE Reference")

    # ── Arms ──
    results = {}
    t_start = time.time()

    ra = run_arm_a(cfg, ode_traj, sn, odir)
    results["A_pinn"] = ra

    if not a.skip_b:
        rb = run_arm_b(cfg, ode_traj, sn, ra["pde"], ra["rxn"], odir)
        results["B_pde_only"] = rb

    if not a.skip_c:
        rc = run_arm_c(cfg, ode_traj, sn, ra["pde"], odir)
        results["C_ode_learned"] = rc

    elapsed = time.time() - t_start

    # ── Summary ──
    print("\n" + "="*60)
    print("FINAL COMPARISON")
    print("="*60)
    for arm, r in results.items():
        print(f"  {arm}: RMSE = {r['rmse']:.8f}")
        for s, v in r["ps"].items():
            print(f"    {s}: {v:.8f}")
    print(f"Total time: {elapsed:.1f}s")

    # Comparison CSV
    hdr = ["arm","global_rmse"] + [f"rmse_{s}" for s in SPECIES]
    rows = [[arm, f"{r['rmse']:.8f}"] + [f"{r['ps'].get(s,0):.8f}" for s in SPECIES]
            for arm, r in results.items()]
    save_csv(odir/f"comparison_{cfg.tag}.csv", hdr, rows)

    # All-arm overlay plot
    plt = _get_plt()
    if plt:
        fig, ax = plt.subplots(2,3,figsize=(15,8)); ax = ax.flat
        t = list(cfg.times)
        for i, s in enumerate(SPECIES):
            ax[i].plot(t, ode_traj[:,i].numpy(), "k-o", ms=3, lw=2, label="ODE")
            for arm, r in results.items():
                ax[i].plot(t, r["traj"][:,i].numpy(), "--", ms=2,
                           label=arm.replace("_"," "))
            ax[i].set_title(s); ax[i].set_xlabel("t (min)")
            ax[i].legend(fontsize=7); ax[i].grid(True, alpha=.3)
        fig.suptitle("All Arms vs ODE", fontsize=13); fig.tight_layout()
        fig.savefig(str(odir/f"all_arms_{cfg.tag}.png"), dpi=150); plt.close(fig)

    save_json(odir/f"metadata_{cfg.tag}.json", dict(
        tag=cfg.tag, model="Sturis_1991", species=list(SPECIES),
        T=cfg.T, grid=f"{cfg.nx}³", mlp=f"w{cfg.width}_d{cfg.depth}",
        arms={k: dict(rmse=v["rmse"]) for k,v in results.items()},
        elapsed_s=elapsed,
    ))
    print(f"\nAll outputs → {odir}/")


if __name__ == "__main__":
    main()

"""Latent projection and camera-action dynamics for the PE2 LeWorldModel."""

from __future__ import annotations

import torch
from torch import nn


def _init_linear(linear: nn.Linear) -> None:
    nn.init.xavier_uniform_(linear.weight)
    nn.init.zeros_(linear.bias)


class LatentProjector(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 2):
        super().__init__()
        if num_layers not in (1, 2):
            raise ValueError("LatentProjector num_layers must be 1 or 2")
        layers: list[nn.Module] = [nn.LayerNorm(in_dim, eps=1e-6)]
        first = nn.Linear(in_dim, out_dim if num_layers == 1 else hidden_dim)
        _init_linear(first)
        layers.append(first)
        if num_layers == 2:
            layers.append(nn.GELU())
            last = nn.Linear(hidden_dim, out_dim)
            _init_linear(last)
            layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AdaLNResidualBlock(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))
        _init_linear(self.mlp[0])
        _init_linear(self.mlp[2])
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaLN_modulation(cond).chunk(3, dim=-1)
        h = self.norm(z) * (1.0 + scale) + shift
        return z + gate * self.mlp(h)


class CameraActionPredictor(nn.Module):
    def __init__(self, dim: int, action_dim: int = 3, depth: int = 2, mlp_ratio: float = 4.0):
        super().__init__()
        if depth < 1:
            raise ValueError("CameraActionPredictor depth must be >= 1")
        self.action_embed = nn.Sequential(nn.Linear(action_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        _init_linear(self.action_embed[0])
        _init_linear(self.action_embed[2])
        self.blocks = nn.ModuleList([AdaLNResidualBlock(dim, mlp_ratio=mlp_ratio) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim, eps=1e-6)
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            z_f32 = z.float()
            cond = self.action_embed(action.float())
            h = z_f32
            for block in self.blocks:
                h = block(h, cond)
            return z_f32 + self.out_proj(self.out_norm(h))


"""Predict signed reconstruction gains from observable state only.

The forward result is normalized by a training-only pilot RMS. Multiplication
by the saved gain_scale restores full-image MSE units for action decisions.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .gmae import Transformer
from .spatial_reader import fourier_encode


class ReconstructionGainPredictor(nn.Module):
    def __init__(self, dim=384, intensity_grid=(8, 8), max_gaussians=1024,
                 fourier_bands=4, heads=8, gain_scale=1.0):
        super().__init__()
        if not isinstance(dim, int) or not isinstance(heads, int) or dim < 1 or heads < 1 or dim % heads:
            raise ValueError("dim must be positive and divisible by positive heads")
        if len(intensity_grid) != 2 or any(isinstance(v, bool) or int(v) != v or v < 1 for v in intensity_grid):
            raise ValueError("intensity_grid must contain two positive integers")
        if isinstance(max_gaussians, bool) or int(max_gaussians) != max_gaussians or max_gaussians < 0:
            raise ValueError("max_gaussians must be a nonnegative integer")
        if not isinstance(fourier_bands, int) or fourier_bands < 0:
            raise ValueError("fourier_bands must be a nonnegative integer")
        if not math.isfinite(gain_scale) or gain_scale <= 0:
            raise ValueError("gain_scale must be finite and positive")
        self.dim, self.heads = dim, heads
        self.intensity_grid = tuple(int(v) for v in intensity_grid)
        self.max_gaussians = int(max_gaussians)
        self.fourier_bands = fourier_bands
        self.register_buffer("gain_scale", torch.tensor(float(gain_scale), dtype=torch.float32))
        gh, gw = self.intensity_grid
        yy, xx = torch.meshgrid((torch.arange(gh) + .5) / gh,
                                (torch.arange(gw) + .5) / gw, indexing="ij")
        self.register_buffer("cell_centers", torch.stack((xx, yy), -1).reshape(-1, 2), persistent=False)
        self.image_branch = nn.Sequential(nn.Conv2d(10, 32, 3, stride=2, padding=1), nn.GELU(),
                                          nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU())
        self.input_dim = 2 * dim + 2 + 4 * fourier_bands + 64 + 2
        self.input_projection = nn.Linear(self.input_dim, dim)
        self.state_attention = Transformer(dim, depth=1, heads=heads, dim_head=dim // heads,
                                           mlp_dim=4 * dim, dropout=0.)
        self.output_head = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 1))

    def configuration(self):
        return dict(dim=self.dim, heads=self.heads, intensity_grid=list(self.intensity_grid),
                    max_gaussians=self.max_gaussians, fourier_bands=self.fourier_bands,
                    image_channels=10, input_dim=self.input_dim, state_depth=1,
                    state_ffn_ratio=4, dropout=0.0, output="normalized_signed_gain")

    @staticmethod
    def image_inputs(context, reconstruction):
        if (reconstruction.ndim != 4 or reconstruction.shape[1] != 3 or
                context.visible_rgb.shape != reconstruction.shape or
                context.visible_pixel_mask.shape != (len(reconstruction), 1, *reconstruction.shape[-2:]) or
                context.visible_pixel_mask.dtype != torch.bool):
            raise ValueError("gain image state requires RGB reconstruction/visible RGB and a bool [B,1,H,W] mask")
        visible = context.visible_rgb.detach().masked_fill(~context.visible_pixel_mask, 0)
        current = reconstruction.detach()
        visible_residual = (visible - current).masked_fill(~context.visible_pixel_mask, 0)
        return torch.cat((current, visible, context.visible_pixel_mask.to(current), visible_residual), dim=1)

    def forward(self, context, reconstruction, placement, cell_features=None):
        if cell_features is None:
            raise ValueError("cell_features from the frozen S2 intensity reader are required")
        batch = len(reconstruction)
        cells = math.prod(self.intensity_grid)
        if cell_features.shape != (batch, cells, self.dim) or context.global_feature.shape != (batch, self.dim):
            raise ValueError("cell/global features do not match gain predictor dimensions")
        if placement.cell_counts.shape != (batch, cells) or placement.totals.shape != (batch,):
            raise ValueError("placement counts do not match gain predictor grid")
        if (placement.cell_counts < 0).any() or not torch.equal(placement.cell_counts.sum(-1), placement.totals):
            raise ValueError("placement cell counts must be nonnegative and sum to totals")
        state = self.image_branch(self.image_inputs(context, reconstruction))
        centers = self.cell_centers.float()[None].expand(batch, -1, -1)
        with torch.autocast(device_type=state.device.type, enabled=False):
            sampled = F.grid_sample(state.float(), (2 * centers - 1)[:, None],
                mode="bilinear", padding_mode="border", align_corners=False)
        state_features = sampled.squeeze(2).transpose(1, 2).to(state.dtype)
        denominator = max(math.log1p(self.max_gaussians), 1.0e-8)
        normalized_counts = placement.cell_counts.float().log1p() / denominator
        normalized_total = placement.totals.float() / max(self.max_gaussians, 1)
        local = cell_features.detach().to(state_features)
        features = torch.cat((local,
            context.global_feature.detach()[:, None].expand(-1, cells, -1).to(local),
            fourier_encode(centers, self.fourier_bands).to(local), state_features,
            normalized_counts[..., None].to(local),
            normalized_total[:, None, None].expand(-1, cells, -1).to(local)), dim=-1)
        hidden = self.state_attention(self.input_projection(features))
        return self.output_head(hidden).squeeze(-1).float()

    def predicted_gain(self, context, reconstruction, placement, cell_features=None):
        return self.forward(context, reconstruction, placement, cell_features) * self.gain_scale.float()

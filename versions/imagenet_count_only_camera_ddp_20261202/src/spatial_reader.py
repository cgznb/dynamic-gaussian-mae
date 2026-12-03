"""Position-conditioned visible-token reading, with FP32 attention arithmetic.

Coordinates are always normalized (x, y). Query chunks share one set of K/V
projections; they never attend to each other. No state survives a forward call.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def fourier_encode(positions: torch.Tensor, bands: int = 4) -> torch.Tensor:
    """Encode (..., 2) normalized coordinates as FP32 [..., 2 + 4*bands]."""
    if isinstance(bands, bool) or not isinstance(bands, int) or bands < 0:
        raise ValueError("bands must be a nonnegative integer")
    if positions.ndim < 1 or positions.shape[-1] != 2:
        raise ValueError("positions must have final dimension 2 (x, y)")
    with torch.autocast(device_type=positions.device.type, enabled=False):
        positions = positions.float()
        if not bands:
            return positions
        frequencies = 2.0 ** torch.arange(bands, device=positions.device, dtype=torch.float32)
        phase = positions[..., None] * frequencies * (2 * math.pi)
        return torch.cat((positions, phase.sin().flatten(-2), phase.cos().flatten(-2)), dim=-1)


def patch_positions(indices: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
    """Convert int64 patch indices to FP32 patch-center (x, y) coordinates."""
    if (len(grid_hw) != 2 or any(isinstance(x, bool) or int(x) != x or x <= 0 for x in grid_hw)):
        raise ValueError("grid_hw must contain two positive integers (height, width)")
    if indices.dtype != torch.long:
        raise ValueError("patch indices must have dtype int64")
    height, width = (int(x) for x in grid_hw)
    if torch.any(indices < 0) or torch.any(indices >= height * width):
        raise ValueError("patch index is outside the image patch grid")
    with torch.autocast(device_type=indices.device.type, enabled=False):
        x = (indices.remainder(width).float() + .5) / width
        y = (indices.div(width, rounding_mode="floor").float() + .5) / height
        return torch.stack((x, y), dim=-1)


class SpatialCrossAttentionReader(nn.Module):
    """Read visible features at arbitrary coordinates.

    ``return_attention=True`` returns ``(features, diagnostics)``. Diagnostics
    contain detached weights for at most the first eight queries, their indices,
    and local-head bandwidths. Normal forwards retain no attention diagnostics.
    ``query_chunk_size=None`` disables chunking. Only depth=1 is implemented.
    """

    def __init__(self, dim=384, heads=8, depth=1, ffn_ratio=4, dropout=0.,
                 query_chunk_size=128, fourier_bands=4):
        super().__init__()
        for name, value in (("dim", dim), ("heads", heads), ("depth", depth)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if depth != 1:
            raise ValueError("SpatialCrossAttentionReader currently supports only depth=1")
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        if not math.isfinite(ffn_ratio) or ffn_ratio <= 0 or int(dim * ffn_ratio) != dim * ffn_ratio:
            raise ValueError("ffn_ratio must produce a positive integral hidden dimension")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if query_chunk_size is not None and (isinstance(query_chunk_size, bool)
                or not isinstance(query_chunk_size, int) or query_chunk_size <= 0):
            raise ValueError("query_chunk_size must be a positive integer or None")
        if isinstance(fourier_bands, bool) or not isinstance(fourier_bands, int) or fourier_bands < 0:
            raise ValueError("fourier_bands must be a nonnegative integer")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.fourier_bands = fourier_bands
        self.query_chunk_size = query_chunk_size
        self.depth = depth
        self.ffn_ratio = ffn_ratio
        self.dropout_probability = float(dropout)
        positional_dim = 2 + 4 * fourier_bands
        self.seed = nn.Sequential(nn.Linear(positional_dim + dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.visible_norm = nn.LayerNorm(dim)
        self.query_norm = nn.LayerNorm(dim)
        self.pos_key_proj = nn.Linear(positional_dim, dim)
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Linear(dim, dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, int(dim * ffn_ratio)), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(int(dim * ffn_ratio), dim),
                                 nn.Dropout(dropout))
        self.output_norm = nn.LayerNorm(dim)
        probability = (.25 - .02) / .98
        self.raw_sigma = nn.Parameter(torch.full((heads - 1,), math.log(probability / (1 - probability))))

    @property
    def sigma(self):
        return .02 + .98 * self.raw_sigma.float().sigmoid()

    def _validate(self, query_positions, visible_features, visible_positions,
                  global_feature, query_valid_mask, visible_valid_mask):
        if visible_features.ndim != 3 or visible_features.shape[-1] != self.dim:
            raise ValueError("visible_features must have shape [B, Nv, dim]")
        batch, visible_count, _ = visible_features.shape
        if query_positions.ndim != 3 or query_positions.shape[0] != batch or query_positions.shape[2] != 2:
            raise ValueError("query_positions must have shape [B, Q, 2]")
        if visible_positions.shape != (batch, visible_count, 2):
            raise ValueError("visible_positions must have shape [B, Nv, 2]")
        if global_feature.shape != (batch, self.dim):
            raise ValueError("global_feature must have shape [B, dim]")
        device = visible_features.device
        tensors = (query_positions, visible_positions, global_feature)
        if any(tensor.device != device for tensor in tensors):
            raise ValueError("all reader inputs must be on the same device")
        if not all(tensor.is_floating_point() for tensor in (visible_features, *tensors)):
            raise ValueError("reader features and coordinates must be floating point tensors")
        masks = []
        for name, mask, shape in (("query_valid_mask", query_valid_mask, query_positions.shape[:2]),
                                  ("visible_valid_mask", visible_valid_mask, visible_features.shape[:2])):
            if mask is None:
                mask = torch.ones(shape, device=device, dtype=torch.bool)
            elif mask.dtype != torch.bool or mask.shape != shape or mask.device != device:
                raise ValueError(f"{name} must be a bool tensor with shape {tuple(shape)} on the input device")
            masks.append(mask)
        query_mask, visible_mask = masks
        if not visible_mask.any(dim=1).all():
            raise ValueError("each image needs at least one valid visible key")
        for name, coordinates, mask in (("query_positions", query_positions, query_mask),
                                         ("visible_positions", visible_positions, visible_mask)):
            selected = coordinates[mask]
            if not torch.isfinite(selected).all() or torch.any(selected < 0) or torch.any(selected > 1):
                raise ValueError(f"valid {name} must be finite normalized (x, y) coordinates in [0, 1]")
        if not torch.isfinite(visible_features[visible_mask]).all() or not torch.isfinite(global_feature).all():
            raise ValueError("valid reader features must be finite")
        return query_mask, visible_mask

    def forward(self, query_positions, visible_features, visible_positions, global_feature,
                query_valid_mask=None, visible_valid_mask=None, return_attention=False):
        query_mask, visible_mask = self._validate(query_positions, visible_features, visible_positions,
                                                 global_feature, query_valid_mask, visible_valid_mask)
        batch, queries, _ = query_positions.shape
        if queries == 0:
            output = visible_features.new_empty(batch, 0, self.dim)
            if return_attention:
                return output, dict(query_indices=torch.empty(0, device=output.device, dtype=torch.long),
                    weights=output.new_empty(batch, self.heads, 0, visible_features.shape[1], dtype=torch.float32),
                    sigma=self.sigma.detach())
            return output
        # Neutralize padding before any learned operation, including LayerNorm:
        # an invalid key may contain arbitrary nonfinite sentinel values.
        visible_features = visible_features.masked_fill(~visible_mask[..., None], 0)
        visible_positions = visible_positions.masked_fill(~visible_mask[..., None], 0)
        query_positions = query_positions.masked_fill(~query_mask[..., None], 0)
        normalized = self.visible_norm(visible_features)
        key_input = normalized + self.pos_key_proj(fourier_encode(visible_positions, self.fourier_bands).to(normalized))
        key = self.to_k(key_input).reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        value = self.to_v(normalized).reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        outputs, diagnostic_weights = [], []
        chunk_size = self.query_chunk_size or queries
        for start in range(0, queries, chunk_size):
            positions = query_positions[:, start:start + chunk_size]
            count = positions.shape[1]
            seed_input = torch.cat((fourier_encode(positions, self.fourier_bands).to(global_feature),
                                     global_feature[:, None].expand(-1, count, -1)), dim=-1)
            seed = self.seed(seed_input)
            query = self.to_q(self.query_norm(seed)).reshape(batch, count, self.heads, self.head_dim).transpose(1, 2)
            with torch.autocast(device_type=visible_features.device.type, enabled=False):
                logits = torch.matmul(query.float(), key.float().transpose(-1, -2)) / math.sqrt(self.head_dim)
                distance = (positions.float()[:, :, None] - visible_positions.float()[:, None]).square().sum(-1)
                local_bias = -distance[:, None] / (2 * self.sigma[None, :, None, None].square())
                bias = torch.cat((local_bias, distance.new_zeros(batch, 1, count, visible_positions.shape[1])), dim=1)
                logits = (logits + bias).masked_fill(~visible_mask[:, None, None, :], -torch.inf)
                weights = torch.softmax(logits, dim=-1)
                weighted = torch.matmul(self.attention_dropout(weights), value.float())
            combined = weighted.transpose(1, 2).reshape(batch, count, self.dim).to(seed.dtype)
            residual = seed + self.to_out(combined)
            output = self.output_norm(residual + self.ffn(self.ffn_norm(residual)))
            outputs.append(output.masked_fill(~query_mask[:, start:start + count, None], 0))
            if return_attention and start < 8:
                diagnostic_weights.append(weights[:, :, :min(count, 8 - start)].detach())
        output = torch.cat(outputs, dim=1)
        if return_attention:
            weights = torch.cat(diagnostic_weights, dim=2)
            weights = weights.masked_fill(~query_mask[:, None, :weights.shape[2], None], 0)
            return output, dict(query_indices=torch.arange(weights.shape[2], device=output.device),
                                weights=weights, sigma=self.sigma.detach())
        return output

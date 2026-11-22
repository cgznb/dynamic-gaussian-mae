"""Frozen GMAE encoder readout, independent of the Gaussian renderer.

The parameter names and operations mirror src/gmae.py. Hidden patches never
enter attention. Spatial outputs restore original patch order and divide each
adaptive pooling region by its visible-patch count; empty regions are zero.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange


MASK_PROTOCOL = "sha256(seed,N,filename)-first128bits-PCG64-permutation-v1"
FEATURE_PROTOCOL = "gmae-visible-patch-mean-cls-mean_then_cls-spatial4x4-v2"


def feature_dimensions(dim):
    return {"global": dim, "cls": dim, "mean_cls": 2 * dim, "spatial": 16 * dim}


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim),
                                 nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
                       if not (heads == 1 and dim_head == dim) else nn.Identity())

    def forward(self, x):
        qkv = self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv)
        attn = self.dropout(self.attend(torch.matmul(q, k.transpose(-1, -2)) * self.scale))
        out = rearrange(torch.matmul(attn, v), "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([Attention(dim, heads, dim_head, dropout),
                           FeedForward(dim, mlp_dim, dropout)]) for _ in range(depth)])

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


def _pair(value):
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError("Image and patch sizes must have two dimensions")
        return tuple(int(v) for v in value)
    return int(value), int(value)


def _canonical_key(key):
    prefixes = ("module.", "model.", "backbone.")
    while any(key.startswith(prefix) for prefix in prefixes):
        key = next(key[len(prefix):] for prefix in prefixes if key.startswith(prefix))
    return key


def encoder_state(state):
    """Select only encoder tensors; ambiguous prefixed duplicates are rejected."""
    selected = {}
    for original, value in state.items():
        key = _canonical_key(original)
        if key in {"pos_embedding", "cls_token"} or key.startswith(("patch_to_emb.", "encoder.")):
            if key in selected:
                raise ValueError(f"Duplicate encoder tensor after prefix normalization: {key}")
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"Encoder state is not a tensor: {original}")
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite encoder tensor: {original}")
            selected[key] = value
    return selected


def make_visible_mask(names, condition, mask_seed, num_patches, device="cpu"):
    """Filename-addressed masks: independent of batch order, workers and device.

    All corruption levels use the same filename permutation. Their visible sets
    are nested clean >= mask25 >= mask50 >= mask75 >= mask90; existing conditions
    retain exactly their previous masks. True means a visible patch. The mask
    never depends on downstream epoch: cached training masks are fixed.
    """
    ratios = {"clean": 0., "mask25": .25, "mask50": .5, "mask75": .75, "mask90": .9}
    if condition not in ratios:
        raise ValueError(f"Unknown condition: {condition}")
    if num_patches <= 0:
        raise ValueError("num_patches must be positive")
    hidden_count = int(ratios[condition] * num_patches)
    result = np.ones((len(names), num_patches), dtype=np.bool_)
    if hidden_count:
        for row, name in enumerate(names):
            token = f"{int(mask_seed)}\0{int(num_patches)}\0{name}".encode("utf-8")
            seed = int.from_bytes(hashlib.sha256(token).digest()[:16], "big")
            permutation = np.random.Generator(np.random.PCG64(seed)).permutation(num_patches)
            result[row, permutation[:hidden_count]] = False
    return torch.as_tensor(result, device=device)


class FrozenEncoder(nn.Module):
    """Load a strict encoder subset from baseline, spatial or joint checkpoints."""
    def __init__(self, model_config, state):
        super().__init__()
        self.model_config = dict(model_config)
        self.image_size = _pair(model_config["image_size"])
        self.patch_size = _pair(model_config["patch_size"])
        self.channels = int(model_config.get("channels", 3))
        self.dim = int(model_config["encoder_dim"])
        self.pool = model_config.get("pool", "cls")
        if self.pool not in {"cls", "mean"}:
            raise ValueError("Unsupported encoder pool")
        if any(i <= 0 or p <= 0 or i % p for i, p in zip(self.image_size, self.patch_size)):
            raise ValueError("Image dimensions must be positive multiples of patch dimensions")
        self.grid_size = tuple(i // p for i, p in zip(self.image_size, self.patch_size))
        self.num_patches = int(np.prod(self.grid_size))
        patch_dim = self.channels * int(np.prod(self.patch_size))
        self.patch_to_emb = nn.Sequential(nn.LayerNorm(patch_dim), nn.Linear(patch_dim, self.dim),
                                          nn.LayerNorm(self.dim))
        self.pos_embedding = nn.Parameter(torch.empty(1, self.num_patches + 1, self.dim))
        self.cls_token = nn.Parameter(torch.empty(1, 1, self.dim))
        self.dropout = nn.Dropout(float(model_config.get("emb_dropout", 0.)))
        self.encoder = Transformer(self.dim, int(model_config["encoder_depth"]),
                                   int(model_config["encoder_heads"]),
                                   int(model_config.get("encoder_dim_head", 64)), self.dim * 4,
                                   float(model_config.get("dropout", 0.)))
        self.load_state_dict(encoder_state(state), strict=True)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Downstream probes must never enable encoder dropout or train its weights.
        return super().train(False)

    @classmethod
    def load(cls, path):
        # Only use trusted local training/export files; training payloads include
        # optimizer/RNG objects and cannot always use torch's weights_only mode.
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        config = payload.get("model_config")
        if config is None:
            config = payload.get("config", {}).get("model")
        if config is None:
            raise ValueError("Checkpoint has no model_config or config.model")
        state = payload.get("state_dict", payload.get("model"))
        if state is None:
            raise ValueError("Checkpoint has no state_dict or model tensors")
        return cls(config, state)

    @torch.no_grad()
    def forward(self, images, visible_mask=None):
        if images.ndim != 4 or tuple(images.shape[1:]) != (self.channels, *self.image_size):
            raise ValueError(f"Expected images [B,{self.channels},{self.image_size[0]},{self.image_size[1]}]")
        batch = len(images)
        if visible_mask is None:
            visible_mask = torch.ones(batch, self.num_patches, device=images.device, dtype=torch.bool)
        if visible_mask.shape != (batch, self.num_patches) or visible_mask.dtype != torch.bool:
            raise ValueError("visible_mask must be bool [batch,num_patches]")
        if visible_mask.device != images.device:
            raise ValueError("Images and visible_mask must be on the same device")
        counts = visible_mask.sum(1)
        if not bool((counts > 0).all()) or not bool((counts == counts[0]).all()):
            raise ValueError("Each batch image must have the same positive visible-patch count")
        patches = rearrange(images, "b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
                            p1=self.patch_size[0], p2=self.patch_size[1])
        tokens = self.patch_to_emb(patches) + self.pos_embedding[:, 1:]
        visible_tokens = tokens[visible_mask].reshape(batch, int(counts[0]), self.dim)
        if self.pool == "cls":
            cls = self.cls_token.expand(batch, -1, -1) + self.pos_embedding[:, :1]
            visible_tokens = torch.cat((cls, visible_tokens), 1)
        encoded = self.encoder(self.dropout(visible_tokens))
        cls_features = encoded[:, 0] if self.pool == "cls" else None
        observed = encoded[:, 1:] if self.pool == "cls" else encoded
        spatial_tokens = observed.new_zeros(batch, self.num_patches, self.dim)
        spatial_tokens[visible_mask] = observed.reshape(-1, self.dim)
        global_features = observed.mean(1)
        grid = spatial_tokens.transpose(1, 2).reshape(batch, self.dim, *self.grid_size)
        occupancy = visible_mask.reshape(batch, 1, *self.grid_size).to(grid.dtype)
        denominator = F.adaptive_avg_pool2d(occupancy, (4, 4))
        pooled = F.adaptive_avg_pool2d(grid, (4, 4)) / denominator.clamp_min(torch.finfo(grid.dtype).eps)
        pooled = pooled.masked_fill(denominator == 0, 0)
        # Row-major spatial cells, with each cell's D features contiguous.
        spatial_features = pooled.permute(0, 2, 3, 1).reshape(batch, 16 * self.dim)
        combined = torch.cat((global_features, cls_features), dim=1) if cls_features is not None else None
        return {"patch_features": spatial_tokens, "cls_features": cls_features,
                "cls": cls_features, "mean_cls": combined,
                "visible_mask": visible_mask, "global": global_features, "spatial": spatial_features}

#!/usr/bin/env python3
"""Paper-Exact v2 ViT-Base Gaussian MAE with Differentiable Pinhole Camera (Fixed / Head / Token).

Aligns all 9 audited items to GMAE (arXiv:2501.03229v1) & Meta FAIR MAE (He et al., 2022):
1. Standard MAE Conv2d PatchEmbed + ImageNet mean/std input normalization (zero per-patch
   LayerNorm stripping), while keeping [0, 1] RGB as the unnormalized pixel MSE target.
2. Fixed non-learnable 2D sin-cos positional embeddings for both Encoder and Decoder.
3. Decoder retains the projected Encoder CLS token alongside visible patch tokens so all
   3 camera variants receive direct reconstruction gradients into CLS.
4. Exact MAE weight initialization (xavier_uniform_ on Linear/PatchEmbed, normal_(0.02)
   on cls_token & gaussian_tokens) and LayerNorm(eps=1e-6) throughout.
5. Differentiable perspective pinhole projection (default camera_model="pinhole",
   z=5.0, base_focal=560.0 -> exact [-1, 1] <-> [0, 224] coverage at z=0, 1.5x depth
   foreshortening between z=-1 and z=+1, white background [1, 1, 1]).
   Uses exact covariance-transformed pinhole equivalence (1e-6 float32 match to native
   Ks(focal) + viewmat(tx, ty, z)) so gsplat 1.5.3 produces exact analytical gradients for
   focal, tx, and ty while guaranteeing bit-identical step-0 outputs across all 3 variants.
6. Paper Sec 4.1 quaternion activation: F.normalize(torch.sigmoid(quats), dim=-1) by
   default (with --quat-activation raw option for ablations).
7. Supports all 3 camera variants cleanly: "fixed", "camera_head", and "camera_token".
"""
from __future__ import annotations

import math
from typing import Callable

from einops import rearrange
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

try:
    from torch.compiler import disable as compiler_disable
except ImportError:
    from torch._dynamo import disable as compiler_disable

if __package__:
    from .sigreg import sigreg_loss
    from .world_model import CameraActionPredictor, LatentProjector
else:  # pragma: no cover - file loaded without a parent package
    import importlib.util as _ilu
    import sys as _sys
    from pathlib import Path as _Path

    def _load_sibling(stem: str):
        name = f"_pe2_lewm_3d_{stem}"
        if name not in _sys.modules:
            spec = _ilu.spec_from_file_location(name, _Path(__file__).with_name(stem + ".py"))
            module = _ilu.module_from_spec(spec)
            _sys.modules[name] = module
            spec.loader.exec_module(module)
        return _sys.modules[name]

    sigreg_loss = _load_sibling("sigreg").sigreg_loss
    _wm = _load_sibling("world_model")
    CameraActionPredictor, LatentProjector = _wm.CameraActionPredictor, _wm.LatentProjector

WM_FEAT_MODES = ("cls", "mean", "mean_cls")


CAMERA_VARIANTS = ("fixed", "camera_head", "camera_token")
LOSS_TARGETS = ("masked", "all")
CAMERA_MODELS = ("pinhole", "ortho")
QUAT_ACTIVATIONS = ("sigmoid", "raw")
CAMERA_SHIFT_MODES = ("world_xy", "principal_point")
CAMERA_Z_MODES = ("fixed", "dolly_zoom")
CANONICAL_MODES = ("none", "soft", "hard")
CANONICAL_WEIGHT_MODES = ("opacity", "uniform")
CANONICAL_HARD_SCALE_MODES = ("independent_s0", "coupled_with_rxy")


def compute_camera_supervision_loss(
    effective_cam_params, cam_targets, cam_valid_mask, cam_conf,
    channel_weights=(1.0, 0.5, 0.5), huber_beta=0.1,
    sparse_scale_by_valid_frac=True,
):
    """Masked FP32 Huber loss. Empty labels retain the complete camera graph."""
    pred = effective_cam_params.float()
    valid = cam_valid_mask.to(pred)
    target = cam_targets.to(pred)
    valid = valid * torch.isfinite(target).to(valid.dtype)
    target = torch.where(valid > 0, target, torch.zeros_like(target))
    conf = torch.nan_to_num(cam_conf.to(pred), nan=0.0).clamp(0, 1)
    cw = pred.new_tensor(channel_weights).reshape(1, 3)
    w = valid * conf.unsqueeze(-1) * cw
    per_elem = F.smooth_l1_loss(pred, target, reduction="none", beta=huber_beta)
    denom = w.sum()
    loss = (w * per_elem).sum() / denom.clamp_min(1e-8)
    valid_frac = (valid.sum(-1) > 0).float().mean()
    if sparse_scale_by_valid_frac:
        loss = loss * valid_frac.clamp_min(0.05)
    return loss, {"valid_fraction": valid_frac.detach(), "weight_sum": denom.detach()}


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _pair(value: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"Expected int or length-2 pair, got {value!r}")


def _default_gsplat_rasterizer():
    from gsplat import rasterization

    return rasterization


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    if embed_dim % 2 != 0:
        raise ValueError(f"embed_dim must be even, got {embed_dim}")
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000.0**omega)
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(
    embed_dim: int, grid_h: int, grid_w: int, *, cls_token: bool = True
) -> np.ndarray:
    """Exact MAE 2D sin-cos positional embedding supporting rectangular or square grids."""
    if embed_dim % 4 != 0:
        raise ValueError(f"2D sin-cos embed_dim must be divisible by 4, got {embed_dim}")
    grid_y = np.arange(grid_h, dtype=np.float32)
    grid_x = np.arange(grid_w, dtype=np.float32)
    grid = np.meshgrid(grid_x, grid_y)  # x first, matching official MAE
    grid = np.stack(grid, axis=0).reshape(2, 1, grid_h, grid_w)
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    pos_embed = np.concatenate([emb_h, emb_w], axis=1)
    if cls_token:
        pos_embed = np.concatenate([np.zeros((1, embed_dim), dtype=np.float64), pos_embed], axis=0)
    return pos_embed.astype(np.float32)


def quat_to_rotmat(quats: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternions (w, x, y, z) to 3x3 rotation matrices matching gsplat."""
    w, x, y, z = quats.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ),
        dim=-1,
    ).reshape(*quats.shape[:-1], 3, 3)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim, eps=1e-6),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 12,
        dim_head: int = 64,
        dropout: float = 0.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.dim_head = dim_head
        self.dropout_p = float(dropout)

        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=qkv_bias)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (
            rearrange(tensor, "b n (h d) -> b h n d", h=self.heads)
            for tensor in qkv
        )
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        Attention(
                            dim,
                            heads=heads,
                            dim_head=dim_head,
                            dropout=dropout,
                            qkv_bias=qkv_bias,
                        ),
                        FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float):
        super().__init__()
        if init_values <= 0:
            raise ValueError("init_values must be positive")
        self.gamma = nn.Parameter(torch.full((dim,), float(init_values)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class CameraTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 0.01,
        dropout: float = 0.0,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"camera dimension {dim} must be divisible by heads {heads}")
        self.heads = int(heads)
        self.head_dim = dim // self.heads
        self.dropout_p = float(dropout)

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(dropout)
        self.layer_scale1 = LayerScale(dim, layer_scale_init)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        self.layer_scale2 = LayerScale(dim, layer_scale_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(x)
        q, k, v = self.qkv(normalized).chunk(3, dim=-1)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p if self.training else 0.0
        )
        attended = self.proj_drop(self.proj(rearrange(attended, "b h n d -> b n (h d)")))
        x = x + self.layer_scale1(attended)
        x = x + self.layer_scale2(self.mlp(self.norm2(x)))
        return x


class CameraCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 0.01,
        dropout: float = 0.0,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"camera dimension {dim} must be divisible by heads {heads}")
        self.heads = int(heads)
        self.head_dim = dim // self.heads
        self.dropout_p = float(dropout)

        self.query_norm = nn.LayerNorm(dim, eps=1e-6)
        self.context_norm = nn.LayerNorm(dim, eps=1e-6)
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_kv = nn.Linear(dim, dim * 2, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(dropout)
        self.layer_scale1 = LayerScale(dim, layer_scale_init)

        self.ffn_norm = nn.LayerNorm(dim, eps=1e-6)
        hidden_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        self.layer_scale2 = LayerScale(dim, layer_scale_init)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.to_q(self.query_norm(query))
        k, v = self.to_kv(self.context_norm(context)).chunk(2, dim=-1)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p if self.training else 0.0
        )
        attended = self.proj_drop(self.proj(rearrange(attended, "b h n d -> b n (h d)")))
        query = query + self.layer_scale1(attended)
        query = query + self.layer_scale2(self.ffn(self.ffn_norm(query)))
        return query


class CameraPoseRefinementHead(nn.Module):
    """VGGT-style iterative camera pose refinement head with zero-init output."""

    def __init__(
        self,
        dim: int = 384,
        heads: int = 6,
        depth: int = 4,
        iterations: int = 4,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 0.01,
        dropout: float = 0.0,
        num_params: int = 3,
    ):
        super().__init__()
        self.dim = int(dim)
        self.iterations = int(iterations)
        self.num_params = int(num_params)
        if self.iterations < 1:
            raise ValueError("camera iterations must be at least 1")

        self.token_norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.trunk_norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.trunk = nn.Sequential(
            *[
                CameraTransformerBlock(
                    dim=self.dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    layer_scale_init=layer_scale_init,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.empty_camera_tokens = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.embed_camera = nn.Linear(self.num_params, self.dim)
        self.poseLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.dim, 3 * self.dim, bias=True),
        )
        self.adaln_norm = nn.LayerNorm(self.dim, elementwise_affine=False, eps=1e-6)
        self.pose_branch = nn.Sequential(
            nn.Linear(self.dim, self.dim // 2),
            nn.GELU(),
            nn.Linear(self.dim // 2, self.num_params),
        )
        self.reset_zero_delta_init()

    def reset_zero_delta_init(self) -> None:
        nn.init.zeros_(self.pose_branch[-1].weight)
        nn.init.zeros_(self.pose_branch[-1].bias)

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale) + shift

    def forward(self, camera_tokens: torch.Tensor) -> torch.Tensor:
        if camera_tokens.ndim == 2:
            camera_tokens = camera_tokens.unsqueeze(1)
        tokens = self.token_norm(camera_tokens)
        pred_pose: torch.Tensor | None = None
        for _ in range(self.iterations):
            if pred_pose is None:
                module_input = self.empty_camera_tokens.expand(tokens.shape[0], 1, -1).to(
                    device=tokens.device, dtype=tokens.dtype
                )
            else:
                module_input = self.embed_camera(pred_pose.detach()).to(dtype=tokens.dtype)
            shift, scale, gate = self.poseLN_modulation(module_input).chunk(3, dim=-1)
            modulated = gate * self.trunk(self._modulate(self.adaln_norm(tokens), shift, scale))
            delta = self.pose_branch(self.trunk_norm(modulated + tokens)).float()
            pred_pose = delta if pred_pose is None else (pred_pose + delta)
        assert pred_pose is not None
        if self.iterations == 1:
            # The refinement embedding is otherwise reached only on iteration 2.
            # Keep the allowed one-iteration ablation safe with DDP unused=False.
            pred_pose = pred_pose + 0.0 * (self.embed_camera.weight.sum() + self.embed_camera.bias.sum())
        return pred_pose.squeeze(1)


class PaperExactGMAEBase(nn.Module):
    """Paper-Exact v2 ViT-Base GMAE with standard MAE PatchEmbed, sin-cos pos, CLS in decoder, and pinhole rendering."""

    camera_variant: str = "base"

    def __init__(
        self,
        image_size: int | tuple[int, int] = 224,
        patch_size: int | tuple[int, int] = 16,
        encoder_dim: int = 768,
        encoder_depth: int = 12,
        encoder_heads: int = 12,
        encoder_dim_head: int = 64,
        pool: str = "cls",
        channels: int = 3,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        decoder_dim: int = 512,
        masking_ratio: float = 0.75,
        decoder_depth: int = 8,
        decoder_heads: int = 16,
        decoder_dim_head: int = 32,
        num_gaussians: int = 512,
        add_gauss_pos: bool = False,
        qkv_bias: bool = True,
        camera_model: str = "pinhole",
        camera_z: float = 5.0,
        quat_activation: str = "sigmoid",
        normalize_encoder_input: bool = True,
        rasterizer_fn: Callable | None = None,
        camera_shift_mode: str = "world_xy",
        camera_z_mode: str = "fixed",
        camera_max_log_focal_delta: float = 0.0,
        camera_max_shift: float = 0.0,
        xy_bound: float = 1.0,
        canonical_mode: str = "none",
        canonical_weight_mode: str = "opacity",
        canonical_hard_scale_mode: str = "independent_s0",
        canonical_r0: float = 0.70,
        canonical_s0: float = 0.08,
        canonical_s_delta_max: float = 0.8,
        batched_rasterize: bool = False,
        detach_camera_backbone_for_sup: bool = False,
        wm_enabled: bool = False,
        wm_predictor_enabled: bool = False,
        wm_feat_mode: str = "mean_cls",
        wm_dim: int = 256,
        wm_projector_hidden_dim: int = 512,
        wm_predictor_depth: int = 2,
    ):
        super().__init__()
        if not 0.0 <= masking_ratio < 1.0:
            raise ValueError("masking_ratio must be in [0.0, 1.0)")
        if pool != "cls":
            raise ValueError("PaperExactGMAEBase requires pool='cls' (MAE standard)")
        if camera_model not in CAMERA_MODELS:
            raise ValueError(f"camera_model must be one of {CAMERA_MODELS}, got {camera_model!r}")
        if quat_activation not in QUAT_ACTIVATIONS:
            raise ValueError(f"quat_activation must be one of {QUAT_ACTIVATIONS}, got {quat_activation!r}")
        if camera_z <= 1.0:
            raise ValueError(f"camera_z must be > 1.0 so tanh(z)+camera_z > 0, got {camera_z}")

        self.image_size = _pair(image_size)
        self.patch_size = _pair(patch_size)
        self.channels = int(channels)
        self.masking_ratio = float(masking_ratio)
        self.pool = pool
        self.encoder_dim = int(encoder_dim)
        self.decoder_dim = int(decoder_dim)
        self.num_gaussians = int(num_gaussians)
        self.add_gauss_pos = bool(add_gauss_pos)
        self.camera_model = str(camera_model)
        self.camera_z = float(camera_z)
        self.quat_activation = str(quat_activation)
        self.normalize_encoder_input = bool(normalize_encoder_input)
        self._custom_rasterizer_fn = rasterizer_fn
        for value, choices, name in (
            (camera_shift_mode, CAMERA_SHIFT_MODES, "camera_shift_mode"),
            (camera_z_mode, CAMERA_Z_MODES, "camera_z_mode"),
            (canonical_mode, CANONICAL_MODES, "canonical_mode"),
            (canonical_weight_mode, CANONICAL_WEIGHT_MODES, "canonical_weight_mode"),
            (canonical_hard_scale_mode, CANONICAL_HARD_SCALE_MODES, "canonical_hard_scale_mode"),
        ):
            if value not in choices:
                raise ValueError(f"{name} must be one of {choices}")
        if min(xy_bound, canonical_r0, canonical_s0, canonical_s_delta_max) <= 0:
            raise ValueError("xy_bound and canonical constants must be positive")
        if min(camera_max_log_focal_delta, camera_max_shift) < 0:
            raise ValueError("camera bounds must be nonnegative (zero means unbounded)")
        if canonical_mode == "hard" and camera_z <= 2.5:
            raise ValueError("canonical hard requires camera_z > 2.5")
        if canonical_mode == "hard" and num_gaussians < 2:
            raise ValueError("canonical hard radius requires at least two Gaussians")
        if camera_model != "pinhole" and (camera_shift_mode != "world_xy" or camera_z_mode != "fixed"):
            raise ValueError("principal_point and dolly_zoom require a pinhole camera")
        self.camera_shift_mode = camera_shift_mode
        self.camera_z_mode = camera_z_mode
        self.camera_max_log_focal_delta = float(camera_max_log_focal_delta)
        self.camera_max_shift = float(camera_max_shift)
        self.xy_bound = float(xy_bound)
        self.canonical_mode = canonical_mode
        self.canonical_weight_mode = canonical_weight_mode
        self.canonical_hard_scale_mode = canonical_hard_scale_mode
        self.canonical_r0 = float(canonical_r0)
        self.canonical_s0 = float(canonical_s0)
        self.canonical_s_delta_max = float(canonical_s_delta_max)
        self.batched_rasterize = bool(batched_rasterize)
        self.detach_camera_backbone_for_sup = bool(detach_camera_backbone_for_sup)

        image_h, image_w = self.image_size
        patch_h, patch_w = self.patch_size
        if image_h % patch_h != 0 or image_w % patch_w != 0:
            raise ValueError(
                f"image_size {self.image_size} must be divisible by patch_size {self.patch_size}"
            )
        self.grid_size = (image_h // patch_h, image_w // patch_w)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.patch_dim = self.channels * patch_h * patch_w

        # Registered ImageNet normalization buffers for Encoder input
        self.register_buffer(
            "img_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "img_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        # Standard MAE Conv2d PatchEmbed (NO per-patch input LayerNorm!)
        self.patch_embed = nn.Conv2d(
            self.channels,
            self.encoder_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=True,
        )

        # Fixed non-learnable 2D sin-cos positional embeddings (Encoder & Decoder)
        enc_sincos = get_2d_sincos_pos_embed(
            self.encoder_dim, self.grid_size[0], self.grid_size[1], cls_token=True
        )
        self.register_buffer(
            "pos_embed", torch.from_numpy(enc_sincos).unsqueeze(0), persistent=True
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.encoder_dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.encoder = Transformer(
            dim=self.encoder_dim,
            depth=encoder_depth,
            heads=encoder_heads,
            dim_head=encoder_dim_head,
            mlp_dim=self.encoder_dim * 4,
            dropout=dropout,
            qkv_bias=qkv_bias,
        )

        self.enc_to_dec = (
            nn.Linear(self.encoder_dim, self.decoder_dim)
            if self.encoder_dim != self.decoder_dim
            else nn.Identity()
        )
        dec_sincos = get_2d_sincos_pos_embed(
            self.decoder_dim, self.grid_size[0], self.grid_size[1], cls_token=True
        )
        self.register_buffer(
            "decoder_pos_embed", torch.from_numpy(dec_sincos).unsqueeze(0), persistent=True
        )
        self.gaussian_tokens = nn.Parameter(torch.zeros(self.num_gaussians, self.decoder_dim))
        if self.add_gauss_pos:
            self.gaussian_pos_emb = nn.Parameter(torch.zeros(self.num_gaussians, self.decoder_dim))
        else:
            self.register_parameter("gaussian_pos_emb", None)

        self.decoder = Transformer(
            dim=self.decoder_dim,
            depth=decoder_depth,
            heads=decoder_heads,
            dim_head=decoder_dim_head,
            mlp_dim=self.decoder_dim * 4,
            dropout=dropout,
            qkv_bias=qkv_bias,
        )
        self.to_gaussians = nn.Linear(self.decoder_dim, 14)

        self._init_mae_weights()

        # LeWorldModel (route III) modules. They are created after the MAE trunk
        # with the CPU RNG state saved and restored, so the trunk and every camera
        # branch initialised by subclasses afterwards receive exactly the same
        # weights whether or not the world model is enabled. With wm_enabled=False
        # nothing is created and no RNG is consumed (bit-identical legacy path).
        if wm_feat_mode not in WM_FEAT_MODES:
            raise ValueError(f"wm_feat_mode must be one of {WM_FEAT_MODES}, got {wm_feat_mode!r}")
        if min(int(wm_dim), int(wm_projector_hidden_dim), int(wm_predictor_depth)) <= 0:
            raise ValueError("wm_dim, wm_projector_hidden_dim and wm_predictor_depth must be positive")
        if wm_predictor_enabled and not wm_enabled:
            raise ValueError("wm_predictor_enabled requires wm_enabled")
        self.wm_enabled = bool(wm_enabled)
        self.wm_predictor_enabled = bool(wm_predictor_enabled)
        self.wm_feat_mode = str(wm_feat_mode)
        self.wm_dim = int(wm_dim)
        self.wm_projector_hidden_dim = int(wm_projector_hidden_dim)
        self.wm_predictor_depth = int(wm_predictor_depth)
        if self.wm_enabled:
            rng_state = torch.random.get_rng_state()
            try:
                wm_in = self.encoder_dim * (2 if self.wm_feat_mode == "mean_cls" else 1)
                self.wm_projector = LatentProjector(wm_in, self.wm_projector_hidden_dim, self.wm_dim)
                self.wm_predictor = (
                    CameraActionPredictor(self.wm_dim, action_dim=3, depth=self.wm_predictor_depth)
                    if self.wm_predictor_enabled else None
                )
            finally:
                torch.random.set_rng_state(rng_state)
        else:
            self.wm_projector = None
            self.wm_predictor = None

    def _init_mae_weights(self) -> None:
        # Official facebookresearch/mae initialization
        w = self.patch_embed.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)

        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.gaussian_tokens, std=0.02)
        if self.gaussian_pos_emb is not None:
            nn.init.normal_(self.gaussian_pos_emb, std=0.02)

        for module in (self.encoder, self.enc_to_dec, self.decoder, self.to_gaussians):
            self._init_mae_module_tree(module)

    @staticmethod
    def _init_mae_module_tree(root: nn.Module) -> None:
        for module in root.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def patchify(self, img: torch.Tensor) -> torch.Tensor:
        p1, p2 = self.patch_size
        return rearrange(img, "b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=p1, p2=p2)

    def _normalize_for_encoder(self, img_rgb01: torch.Tensor) -> torch.Tensor:
        if not self.normalize_encoder_input:
            return img_rgb01
        return (img_rgb01 - self.img_mean.to(dtype=img_rgb01.dtype)) / self.img_std.to(
            dtype=img_rgb01.dtype
        )

    def encode_visible(
        self,
        img_rgb01: torch.Tensor,
        *,
        masking_ratio: float | None = None,
        rand_perm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode visible patches from [0, 1] RGB (internally applies ImageNet norm for encoder)."""
        device = img_rgb01.device
        gt_patches = self.patchify(img_rgb01)

        enc_input = self._normalize_for_encoder(img_rgb01)
        patch_tokens = self.patch_embed(enc_input).flatten(2).transpose(1, 2)  # [B, N, D]
        batch, num_patches, _ = patch_tokens.shape
        if num_patches != self.num_patches:
            raise ValueError(
                f"Expected {self.num_patches} patches for image_size={self.image_size}, got {num_patches}"
            )

        pos = self.pos_embed.to(device=device, dtype=patch_tokens.dtype)
        patch_tokens = patch_tokens + pos[:, 1:, :]
        cls_tok = (self.cls_token + pos[:, :1, :]).expand(batch, -1, -1)

        active_ratio = self.masking_ratio if masking_ratio is None else float(masking_ratio)
        if not 0.0 <= active_ratio < 1.0:
            raise ValueError(f"masking_ratio must be in [0.0, 1.0), got {active_ratio}")
        num_to_mask = int(active_ratio * num_patches)

        if num_to_mask == 0:
            unmasked_indices = (
                torch.arange(num_patches, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch, -1)
            )
            masked_indices = torch.empty((batch, 0), device=device, dtype=torch.long)
            unmasked_tokens = patch_tokens
        else:
            if rand_perm is not None:
                if rand_perm.shape != (batch, num_patches):
                    raise ValueError(
                        f"rand_perm must have shape {(batch, num_patches)}, got {tuple(rand_perm.shape)}"
                    )
                rand_indices = rand_perm.to(device=device, dtype=torch.long)
            else:
                rand_indices = torch.rand(batch, num_patches, device=device).argsort(dim=-1)
            masked_indices = rand_indices[:, :num_to_mask]
            unmasked_indices = rand_indices[:, num_to_mask:]
            batch_range = torch.arange(batch, device=device)[:, None]
            unmasked_tokens = patch_tokens[batch_range, unmasked_indices]

        tokens_for_encoder = self.dropout(torch.cat((cls_tok, unmasked_tokens), dim=1))
        encoded_tokens = self.encoder(tokens_for_encoder)
        return encoded_tokens, gt_patches, masked_indices, unmasked_indices

    def _canonical_weights(self, opacities):
        if self.canonical_weight_mode == "uniform":
            return torch.full_like(opacities, 1.0 / opacities.shape[-1])
        weights = opacities + 1e-4
        return weights / weights.sum(dim=-1, keepdim=True)

    def _compute_canonical_stats(self, means, scales, weights):
        means, scales, weights = means.float(), scales.float(), weights.float()
        centroid = (weights.unsqueeze(-1) * means).sum(-2)
        centered = means[..., :2] - centroid[..., None, :2]
        r_xy = ((weights * centered.square().sum(-1)).sum(-1) + 1e-6).sqrt()
        log_s = (scales + 1e-6).log()
        log_s_mean = (weights * log_s.mean(-1)).sum(-1)
        log_s_var = (weights * (log_s - log_s_mean[..., None, None]).square().mean(-1)).sum(-1)
        return {
            "centroid_xy_norm": centroid[..., :2].norm(dim=-1),
            "centroid_z_abs": centroid[..., 2].abs(),
            "centroid": centroid,
            "r_xy": r_xy,
            "log_s_mean": log_s_mean,
            "log_s_var": log_s_var,
            "gscale": log_s_mean.exp(),
        }

    def decode_gaussian_params(self, gaussian_params, scale_factor=1.0, *, return_stats=False):
        # Decoding remains IEEE FP32 even under a bf16 encoder/decoder autocast.
        with torch.autocast(device_type=gaussian_params.device.type, enabled=False):
            raw_means, raw_quats, raw_scales, raw_opacities, raw_colors = torch.split(
                gaussian_params.float(), [3, 4, 3, 1, 3], dim=-1
            )
            # Preserve the original single tanh kernel when the expansion is disabled.
            means = torch.tanh(raw_means)
            if self.xy_bound != 1.0:
                xy = self.xy_bound * torch.tanh(raw_means[..., :2] / self.xy_bound)
                means = torch.cat((xy, means[..., 2:3]), dim=-1)
            quats = torch.sigmoid(raw_quats) if self.quat_activation == "sigmoid" else raw_quats
            quats = quats / (torch.norm(quats, dim=-1, keepdim=True) + 1e-8)
            scales = float(scale_factor) * torch.sigmoid(raw_scales)
            opacities = torch.sigmoid(raw_opacities).squeeze(-1)
            colors = torch.sigmoid(raw_colors)
            w = self._canonical_weights(opacities)
            if self.canonical_mode == "hard":
                centroid = (w.unsqueeze(-1) * means).sum(-2, keepdim=True)
                centered = means - centroid
                xy_centered = centered[..., :2]
                radius_sq = (w * xy_centered.square().sum(-1)).sum(-1, keepdim=True)
                # The quotient has no direction for an exactly collapsed cloud.
                # Choose a deterministic ring chart only at that singularity;
                # ordinary clouds retain their predicted positions and gradients.
                angles = torch.arange(means.shape[-2], device=means.device, dtype=torch.float32)
                angles = angles * (2.0 * math.pi / means.shape[-2])
                ring = torch.stack((angles.cos(), angles.sin()), -1)
                ring = ring - (w.unsqueeze(-1) * ring).sum(-2, keepdim=True)
                xy_centered = torch.where(radius_sq.unsqueeze(-1) > 1e-20, xy_centered, ring)
                radius_sq = (w * xy_centered.square().sum(-1)).sum(-1, keepdim=True)
                # Do not clamp the radius to 0.1: that breaks the promised hard invariant.
                # Only protect a truly degenerate cloud from division by zero.
                radius_scale = self.canonical_r0 / radius_sq.clamp_min(1e-20).sqrt()
                means = torch.cat((xy_centered * radius_scale.unsqueeze(-1), centered[..., 2:3]), -1)
                if self.canonical_hard_scale_mode == "independent_s0":
                    dmax = self.canonical_s_delta_max
                    relative = dmax * torch.tanh(raw_scales / max(dmax, 1e-3))
                    mean_log = (w.unsqueeze(-1) * relative).sum(-2, keepdim=True).mean(-1, keepdim=True)
                    scales = self.canonical_s0 * torch.exp(relative - mean_log)
                else:
                    scales = scales * radius_scale.unsqueeze(-1)
            result = (means, quats, scales, opacities, colors)
            if return_stats:
                return (*result, self._compute_canonical_stats(means, scales, w))
            return result

    def compute_canonical_prior_loss(self, stats, *, center_w=0.05, spread_w=0.05,
                                     scale_w=0.05, svar_w=0.005):
        center = stats["centroid"].square().sum(-1).mean()
        spread = (stats["r_xy"] / self.canonical_r0).log().square().mean()
        scale = (stats["log_s_mean"] - math.log(self.canonical_s0)).square().mean()
        svar = stats["log_s_var"].mean()
        loss = center_w * center + spread_w * spread + scale_w * scale + svar_w * svar
        return loss, {"center": center.detach(), "spread": spread.detach(),
                      "scale": scale.detach(), "svar": svar.detach()}

    def _predict_camera_parameters(self, encoded_tokens, decoded_tokens, visible_count_with_cls):
        raise NotImplementedError

    def _effective_camera_parameters(self, camera_parameters):
        if camera_parameters.ndim != 2 or camera_parameters.shape[-1] != 3:
            raise ValueError(f"Expected camera parameters (B, 3), got {tuple(camera_parameters.shape)}")
        log_f, s1, s2 = camera_parameters.float().unbind(-1)
        if self.camera_max_log_focal_delta > 0:
            b = self.camera_max_log_focal_delta
            log_f = b * torch.tanh(log_f / b)
        if self.camera_max_shift > 0:
            b = self.camera_max_shift
            s1, s2 = b * torch.tanh(s1 / b), b * torch.tanh(s2 / b)
        return torch.stack((log_f, s1, s2), -1)

    def _camera_from_parameters(self, camera_parameters, base_focal_length):
        effective = self._effective_camera_parameters(camera_parameters)
        log_f, s1, s2 = effective.unbind(-1)
        return torch.stack((float(base_focal_length) * log_f.exp(), s1, s2), -1)

    @compiler_disable(recursive=True)
    def rasterize(self, means, quats, scales, opacities, colors, focal_length=560.0,
                  camera=None, dtype=torch.float32):
        """Analytically fold camera into means/covariance; gsplat cameras are constants.

        Supports [N, ...] and [B,N, ...]. Every 3x3 operation uses scalar products
        and reductions, never a TF32-eligible matrix multiplication.
        """
        device, input_dtype = means.device, means.dtype
        image_height, image_width = self.image_size
        batched = means.ndim == 3
        batch_shape = means.shape[:-2]
        with torch.autocast(device_type=device.type, enabled=False):
            means_f, quats_f, scales_f, opacities_f, colors_f = (
                x.float() for x in (means, quats, scales, opacities, colors)
            )
            base_focal = means_f.new_tensor(float(focal_length))
            zero, one = base_focal.new_zeros(()), base_focal.new_ones(())
            cx, cy = base_focal.new_tensor(image_width / 2), base_focal.new_tensor(image_height / 2)
            if camera is None:
                focal = base_focal.expand(batch_shape)
                shift_x = zero.expand(batch_shape)
                shift_y = zero.expand(batch_shape)
            else:
                focal, shift_x, shift_y = camera.float().unbind(-1)
            zoom = focal / base_focal
            K = torch.stack((torch.stack((base_focal, zero, cx)),
                             torch.stack((zero, base_focal, cy)),
                             torch.stack((zero, zero, one))))
            Ks = K.expand(*batch_shape, 1, 3, 3).contiguous()
            viewmat = torch.eye(4, device=device, dtype=torch.float32).expand(*batch_shape, 1, 4, 4).clone()
            backgrounds = torch.ones((*batch_shape, 1, 3), device=device, dtype=torch.float32)
            rasterizer = self._custom_rasterizer_fn or _default_gsplat_rasterizer()
            if self.camera_model == "pinhole":
                inv_zoom = one / zoom
                if self.camera_z_mode == "dolly_zoom":
                    # Centered hard z spans (-2,2), so the original 1.5 lower bound
                    # is unsafe for the orthogonal hard+dolly combination.
                    min_z = 2.5 if self.canonical_mode == "hard" else 1.5
                    cam_z = (focal / cx).clamp_min(min_z)
                else:
                    cam_z = focal.new_full(focal.shape, self.camera_z)
                z_cam = means_f[..., 2] + cam_z.unsqueeze(-1)
                if self.camera_shift_mode == "principal_point":
                    sx, sy = cx * shift_x / focal, cy * shift_y / focal
                    px = means_f[..., 0] + sx.unsqueeze(-1) * z_cam
                    py = means_f[..., 1] + sy.unsqueeze(-1) * z_cam
                else:
                    sx, sy = torch.zeros_like(focal), torch.zeros_like(focal)
                    px = means_f[..., 0] + shift_x.unsqueeze(-1)
                    py = means_f[..., 1] + shift_y.unsqueeze(-1)
                p_cam = torch.stack((px, py, z_cam * inv_zoom.unsqueeze(-1)), -1)
                rs = quat_to_rotmat(quats_f) * scales_f.unsqueeze(-2)
                if self.camera_shift_mode == "principal_point":
                    row_x = rs[..., 0, :] + sx[..., None, None] * rs[..., 2, :]
                    row_y = rs[..., 1, :] + sy[..., None, None] * rs[..., 2, :]
                else:
                    row_x, row_y = rs[..., 0, :], rs[..., 1, :]
                mrs = torch.stack((row_x, row_y, rs[..., 2, :] * inv_zoom[..., None, None]), -2)
                left, right = mrs.unsqueeze(-2), mrs.unsqueeze(-3)
                if device.type == "cuda":
                    # IEEE FP32 scalar FMA in the same accumulation order as the
                    # v2 CUDA 3x3 kernel. No matmul is used (and no TF32 dispatch
                    # is possible). A plain multiply+sum rounds intermediate
                    # products separately and changes baseline pixels by ~1e-7.
                    covars = torch.addcmul(
                        torch.addcmul(left[..., 0] * right[..., 0], left[..., 1], right[..., 1]),
                        left[..., 2], right[..., 2],
                    )
                else:
                    covars = (left * right).sum(-1)
                assert not viewmat.requires_grad and not Ks.requires_grad
                rgb, alpha, metadata = rasterizer(
                    p_cam, None, None, opacities_f, colors_f, viewmat, Ks,
                    image_width, image_height, covars=covars, camera_model="pinhole",
                    rasterize_mode="classic", packed=False, backgrounds=backgrounds,
                )
            else:
                shifts = torch.stack((shift_x, shift_y), -1).unsqueeze(-2)
                means_xy = zoom[..., None, None] * (means_f[..., :2] + shifts)
                means_o = torch.cat((means_xy, means_f[..., 2:3]), -1)
                scales_o = zoom[..., None, None] * scales_f
                viewmat[..., 2, 3] = self.camera_z
                rgb, alpha, metadata = rasterizer(
                    means_o, quats_f, scales_o, opacities_f, colors_f, viewmat, Ks,
                    image_width, image_height, camera_model="ortho", rasterize_mode="classic",
                    packed=False, backgrounds=backgrounds,
                )
        return rgb.to(input_dtype), alpha.to(input_dtype), metadata

    def render_view_batch(self, means, quats, scales, opacities, colors, *, focal_length=560.0, cameras=None):
        means, quats, scales, opacities, colors = (
            x.float() for x in (means, quats, scales, opacities, colors)
        )
        if self.batched_rasterize:
            rgb, _, _ = self.rasterize(means, quats, scales, opacities, colors,
                                       focal_length=focal_length, camera=cameras)
            return rgb[:, 0].permute(0, 3, 1, 2).float()
        images = []
        for i in range(means.shape[0]):
            rgb, _, _ = self.rasterize(means[i], quats[i], scales[i], opacities[i], colors[i],
                                       focal_length=focal_length, camera=None if cameras is None else cameras[i])
            images.append(rgb[0].permute(2, 0, 1).float())
        return torch.stack(images)

    # Name retained for callers using the implementation term in section 2.1.
    render_gaussians_batch = render_view_batch

    def extract_wm_latent(self, encoded_tokens: torch.Tensor) -> torch.Tensor:
        """Project encoder tokens [B, 1+N_vis, D] to the world-model state z [B, wm_dim]."""
        if self.wm_projector is None:
            raise RuntimeError("extract_wm_latent requires wm_enabled=True")
        cls_tok = encoded_tokens[:, 0]
        mean_tok = encoded_tokens[:, 1:].mean(dim=1)
        if self.wm_feat_mode == "cls":
            feat = cls_tok
        elif self.wm_feat_mode == "mean":
            feat = mean_tok
        else:
            feat = torch.cat((mean_tok, cls_tok), dim=-1)
        return self.wm_projector(feat)

    def predict_view_state(self, img, *, focal_length=560.0, scale_factor=1.0,
                           masking_ratio=None, rand_perm=None, detach_camera_backbone_for_sup=False,
                           detach_camera_backbone_for_equiv=False):
        device, batch = img.device, img.shape[0]
        batch_range = torch.arange(batch, device=device)[:, None]
        encoded_tokens, gt_patches, masked_indices, unmasked_indices = self.encode_visible(
            img, masking_ratio=masking_ratio, rand_perm=rand_perm
        )
        decoder_tokens = self.enc_to_dec(encoded_tokens)
        dec_pos = self.decoder_pos_embed.to(device=device, dtype=decoder_tokens.dtype)
        dec_cls = decoder_tokens[:, :1, :] + dec_pos[:, :1, :]
        vis_pos = dec_pos[:, 1:, :].expand(batch, -1, -1)[batch_range, unmasked_indices]
        dec_vis = decoder_tokens[:, 1:, :] + vis_pos
        visible_dec_with_cls = torch.cat((dec_cls, dec_vis), 1)
        gaussian_tokens = self.gaussian_tokens
        if self.gaussian_pos_emb is not None:
            gaussian_tokens = gaussian_tokens + self.gaussian_pos_emb
        gaussian_tokens = gaussian_tokens.unsqueeze(0).expand(batch, -1, -1).to(
            device=device, dtype=decoder_tokens.dtype)
        decoded_tokens = self.decoder(torch.cat((visible_dec_with_cls, gaussian_tokens), 1))
        visible_count_with_cls = visible_dec_with_cls.shape[1]
        camera_parameters = self._predict_camera_parameters(encoded_tokens, decoded_tokens, visible_count_with_cls)
        if camera_parameters is None:
            camera_parameters = img.new_zeros((batch, 3), dtype=torch.float32)
        cameras = self._camera_from_parameters(camera_parameters, focal_length)
        effective = self._effective_camera_parameters(camera_parameters)
        params_for_sup = effective
        if detach_camera_backbone_for_sup and self.camera_variant != "fixed":
            # Recompute only the existing camera branch with detached trunk features.
            # The main camera path still propagates all reconstruction gradients.
            params_for_sup = self._effective_camera_parameters(self._predict_camera_parameters(
                encoded_tokens.detach(), decoded_tokens.detach(), visible_count_with_cls))
        params_for_equiv = effective
        if detach_camera_backbone_for_equiv and self.camera_variant != "fixed":
            # Same recomputation for the equivariance / camera-SIGReg path: only the
            # camera branch receives those gradients; the ViT trunk is cut off.
            params_for_equiv = self._effective_camera_parameters(self._predict_camera_parameters(
                encoded_tokens.detach(), decoded_tokens.detach(), visible_count_with_cls))
        wm_latent = self.extract_wm_latent(encoded_tokens) if self.wm_projector is not None else None
        gaussian_params = self.to_gaussians(decoded_tokens[:, visible_count_with_cls:])
        means, quats, scales, opacities, colors, stats = self.decode_gaussian_params(
            gaussian_params.float(), scale_factor, return_stats=True)
        return dict(gt_patches=gt_patches, masked_indices=masked_indices, unmasked_indices=unmasked_indices,
                    means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
                    gaussian_stats=stats, camera_parameters=camera_parameters, cameras=cameras,
                    effective_camera_parameters=effective, camera_parameters_for_sup=params_for_sup,
                    camera_parameters_for_equiv=params_for_equiv, wm_latent=wm_latent)

    def compute_patch_mse_metrics(self, pred_imgs_f32, gt_patches_f32, masked_indices,
                                  unmasked_indices, loss_target="masked", loss_reduction="mean"):
        if loss_target not in LOSS_TARGETS or loss_reduction not in ("mean", "sum"):
            raise ValueError("invalid reconstruction loss target/reduction")
        patch_sq_err = (self.patchify(pred_imgs_f32.float()) - gt_patches_f32.float()).square().mean(-1)
        batch_range = torch.arange(pred_imgs_f32.shape[0], device=pred_imgs_f32.device)[:, None]
        full = patch_sq_err.mean(-1)
        masked = patch_sq_err[batch_range, masked_indices].mean(-1) if masked_indices.shape[1] else full
        visible = patch_sq_err[batch_range, unmasked_indices].mean(-1) if unmasked_indices.shape[1] else full
        active = masked if loss_target == "masked" else full
        return dict(loss=active.mean() if loss_reduction == "mean" else active.sum(),
                    masked_mse_per_img=masked, full_mse_per_img=full, visible_mse_per_img=visible)

    def _render_state(self, state, focal_length, cameras=None, detach=False):
        gs = [state[k] for k in ("means", "quats", "scales", "opacities", "colors")]
        if detach:
            gs = [x.detach() for x in gs]
        return self.render_view_batch(*gs, focal_length=focal_length,
                                      cameras=state["cameras"] if cameras is None else cameras)

    def _state_losses(self, state, cam_sup_targets, cam_sup_valid, cam_sup_conf, cam_sup_cfg, canonical_loss_cfg):
        zero = state["means"].sum() * 0.0
        canonical_loss, sup_loss = zero, zero
        if self.canonical_mode == "soft":
            cfg = dict(canonical_loss_cfg or {})
            weight = cfg.pop("weight", 1.0)
            canonical_loss, _ = self.compute_canonical_prior_loss(state["gaussian_stats"], **cfg)
            canonical_loss = canonical_loss * weight
        if cam_sup_targets is not None and self.camera_variant != "fixed":
            cfg = dict(cam_sup_cfg or {})
            sup_loss, _ = compute_camera_supervision_loss(
                state["camera_parameters_for_sup"], cam_sup_targets, cam_sup_valid, cam_sup_conf,
                channel_weights=(cfg.get("focal_weight", 1.0), cfg.get("shift_weight", 0.5), cfg.get("shift_weight", 0.5)),
                huber_beta=cfg.get("huber_beta", 0.1),
                sparse_scale_by_valid_frac=cfg.get("sparse_scale_by_valid_frac", True))
        return canonical_loss, sup_loss

    @staticmethod
    def _aux_from_state(state, metrics):
        return {
            "reconstruction_mse": metrics["loss"].detach(),
            "masked_mse": metrics["masked_mse_per_img"].mean().detach(),
            "full_image_mse": metrics["full_mse_per_img"].mean().detach(),
            "visible_mse": metrics["visible_mse_per_img"].mean().detach(),
            "camera_output_energy": state["camera_parameters"].detach().float().square().mean(),
            "camera_parameters": state["camera_parameters"].detach().float(),
            "effective_camera_parameters": state["effective_camera_parameters"].detach().float(),
            "camera": state["cameras"].detach().float(),
            "gaussian_stats": {k: v.detach() for k, v in state["gaussian_stats"].items()},
        }

    def _cam_sigreg_from_params(self, cam_params, wcfg):
        """Position 1: SIGReg(c / sigma) over the batch of effective camera parameters."""
        sigma = cam_params.new_tensor([
            float(wcfg.get("cam_sigreg_focal_std", 0.20)),
            float(wcfg.get("cam_sigreg_shift_std", 0.15)),
            float(wcfg.get("cam_sigreg_shift_std", 0.15)),
        ], dtype=torch.float32)
        return sigreg_loss(
            cam_params.float() / sigma,
            num_slices=int(wcfg.get("cam_sigreg_slices", 64)),
            num_knots=int(wcfg.get("sigreg_knots", 17)),
            t_max=float(wcfg.get("sigreg_tmax", 3.0)),
            sync_ddp=bool(wcfg.get("sync_ddp", True)),
        )

    def _wm_sigreg_from_latent(self, z_all, wcfg):
        """Position 3: SIGReg(z) over the batch of world-model latent states."""
        return sigreg_loss(
            z_all.float(),
            num_slices=int(wcfg.get("wm_sigreg_slices", 256)),
            num_knots=int(wcfg.get("sigreg_knots", 17)),
            t_max=float(wcfg.get("sigreg_tmax", 3.0)),
            sync_ddp=bool(wcfg.get("sync_ddp", True)),
        )

    def _cam_sigreg_requested(self, wcfg):
        return self.camera_variant != "fixed" and (
            float(wcfg.get("cam_sigreg_weight", 0.0)) > 0.0 or bool(wcfg.get("cam_sigreg_active", False)))

    def forward(self, img, focal_length=560.0, scale_factor=1.0, loss_target="masked",
                loss_reduction="mean", masking_ratio=None, rand_perm=None, return_imgs=False,
                return_mask=False, return_aux=False, cam_sup_targets=None, cam_sup_valid=None,
                cam_sup_conf=None, cam_sup_cfg=None, canonical_loss_cfg=None,
                img_b=None, crop_meta=None, dual_cfg=None, wm_cfg=None):
        if img_b is not None:
            return self.forward_dual_crop(
                img, img_b, crop_meta, focal_length=focal_length, scale_factor=scale_factor,
                loss_target=loss_target, loss_reduction=loss_reduction, masking_ratio=masking_ratio,
                rand_perm=rand_perm, dual_cfg=dual_cfg, canonical_loss_cfg=canonical_loss_cfg,
                cam_sup_targets=cam_sup_targets, cam_sup_valid=cam_sup_valid,
                cam_sup_conf=cam_sup_conf, cam_sup_cfg=cam_sup_cfg, wm_cfg=wm_cfg)
        cfg = cam_sup_cfg or {}
        wcfg = dict(wm_cfg or {})
        state = self.predict_view_state(
            img, focal_length=focal_length, scale_factor=scale_factor, masking_ratio=masking_ratio,
            rand_perm=rand_perm, detach_camera_backbone_for_sup=cam_sup_targets is not None and
            cfg.get("detach_encoder", self.detach_camera_backbone_for_sup),
            detach_camera_backbone_for_equiv=bool(wcfg.get("cam_equiv_detach_encoder", False)))
        pred = self._render_state(state, focal_length)
        metrics = self.compute_patch_mse_metrics(pred, state["gt_patches"], state["masked_indices"],
                                                 state["unmasked_indices"], loss_target, loss_reduction)
        canonical_loss, sup_loss = self._state_losses(state, cam_sup_targets, cam_sup_valid,
                                                     cam_sup_conf, cfg, canonical_loss_cfg)
        loss = metrics["loss"]
        # Avoid even a +0 operation on the legacy bit-identical reconstruction path.
        if self.canonical_mode == "soft":
            loss = loss + canonical_loss
        if cam_sup_targets is not None and self.camera_variant != "fixed":
            loss = loss + cfg.get("weight", 0.05) * sup_loss
        # Single-view LeWM ablations. Only entered when explicitly requested so the
        # legacy reconstruction path keeps its exact floating-point graph.
        zero = pred.new_zeros(())
        wm_sigreg, cam_sigreg = zero, zero
        if self.wm_projector is not None and wm_cfg is not None:
            # Always executed when the projector exists (DDP find_unused_parameters=False).
            wm_sigreg = self._wm_sigreg_from_latent(state["wm_latent"], wcfg)
            loss = loss + float(wcfg.get("wm_sigreg_weight", 0.0)) * wm_sigreg
        if self._cam_sigreg_requested(wcfg):
            cam_sigreg = self._cam_sigreg_from_params(state["camera_parameters_for_equiv"], wcfg)
            loss = loss + float(wcfg.get("cam_sigreg_weight", 0.0)) * cam_sigreg
        aux = self._aux_from_state(state, metrics)
        aux.update(loss_target=loss_target, canonical_loss=canonical_loss.detach(),
                   cam_sup_loss=sup_loss.detach(), xview_mse=pred.new_zeros(()),
                   equiv_loss=pred.new_zeros(()), anchor_loss=pred.new_zeros(()),
                   wm_pred_loss=zero, wm_sigreg_loss=wm_sigreg.detach(),
                   cam_sigreg_loss=cam_sigreg.detach())
        if return_imgs:
            result = (loss, pred.to(img.dtype), state["means"], state["colors"])
            if return_mask:
                patch_mask = torch.zeros(img.shape[0], self.num_patches, device=img.device, dtype=torch.bool)
                if state["masked_indices"].shape[1]:
                    patch_mask.scatter_(1, state["masked_indices"], True)
                mask = patch_mask.reshape(img.shape[0], 1, *self.grid_size)
                mask = mask.repeat_interleave(self.patch_size[0], 2).repeat_interleave(self.patch_size[1], 3)
                result = (*result, mask)
            return (*result, aux) if return_aux else result
        return (loss, aux) if return_aux else loss

    @staticmethod
    def _overlap_mse(pred, target, boxes):
        h, w = pred.shape[-2:]
        yy = torch.arange(h, device=pred.device).reshape(1, h, 1)
        xx = torch.arange(w, device=pred.device).reshape(1, 1, w)
        boxes = boxes.to(pred.device)
        y0, x0, y1, x1 = [v[:, None, None] for v in boxes.unbind(-1)]
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        sqerr = (pred.float() - target.float()).square().sum(1)
        per_img = (sqerr * mask).sum((-1, -2)) / (3 * mask.sum((-1, -2)).clamp_min(1))
        return per_img.mean()

    def forward_dual_crop(self, img_a, img_b, crop_meta, *, focal_length=560.0,
                          scale_factor=1.0, loss_target="masked", dual_cfg=None,
                          canonical_loss_cfg=None, cam_sup_targets=None, cam_sup_valid=None,
                          cam_sup_conf=None, cam_sup_cfg=None, loss_reduction="mean",
                          masking_ratio=None, rand_perm=None, wm_cfg=None):
        if self.camera_shift_mode != "principal_point" or self.camera_model != "pinhole":
            raise ValueError("dual crop requires a principal_point pinhole camera")
        if self.camera_z_mode != "fixed":
            raise ValueError("dual crop assumes a shared optical center and requires camera_z_mode=fixed")
        cfg, sup_cfg, wcfg = dict(dual_cfg or {}), dict(cam_sup_cfg or {}), dict(wm_cfg or {})
        state_kwargs = dict(focal_length=focal_length, scale_factor=scale_factor, masking_ratio=masking_ratio,
                            detach_camera_backbone_for_sup=cam_sup_targets is not None and
                            sup_cfg.get("detach_encoder", self.detach_camera_backbone_for_sup),
                            detach_camera_backbone_for_equiv=bool(wcfg.get("cam_equiv_detach_encoder", False)))
        # A single supplied permutation is deliberately shared for deterministic tests;
        # otherwise the two calls draw independent masks, as required for training.
        pa = rand_perm[0] if isinstance(rand_perm, (tuple, list)) else rand_perm
        pb = rand_perm[1] if isinstance(rand_perm, (tuple, list)) else rand_perm
        a = self.predict_view_state(img_a, rand_perm=pa, **state_kwargs)
        b = self.predict_view_state(img_b, rand_perm=pb, **state_kwargs)
        pred_a, pred_b = self._render_state(a, focal_length), self._render_state(b, focal_length)
        ma = self.compute_patch_mse_metrics(pred_a, a["gt_patches"], a["masked_indices"], a["unmasked_indices"], loss_target, loss_reduction)
        mb = self.compute_patch_mse_metrics(pred_b, b["gt_patches"], b["masked_indices"], b["unmasked_indices"], loss_target, loss_reduction)
        reconstruction = (ma["loss"] + mb["loss"]) * 0.5
        meta = {k: v.to(img_a.device) for k, v in crop_meta.items()}
        ca, cb = a["cameras"], b["cameras"]
        if self.camera_variant == "fixed":
            ca = torch.stack((focal_length * meta["alpha_b2a"], meta["beta_x_b2a"], meta["beta_y_b2a"]), -1)
            cb = torch.stack((focal_length * meta["alpha_a2b"], meta["beta_x_a2b"], meta["beta_y_a2b"]), -1)
        detach = cfg.get("xview_detach_gaussians", False)
        a2b = self._render_state(a, focal_length, cb, detach)
        xview = self._overlap_mse(a2b, img_b, meta["box_in_b"])
        symmetric = cfg.get("dual_crop_symmetric", True)
        if symmetric:
            b2a = self._render_state(b, focal_length, ca, detach)
            xview = (xview + self._overlap_mse(b2a, img_a, meta["box_in_a"])) * 0.5
        ea, eb = a["effective_camera_parameters"], b["effective_camera_parameters"]
        # Equivariance / camera-SIGReg path. Identical tensors to (ea, eb) unless
        # cam_equiv_detach_encoder cuts the ViT trunk out of these gradients.
        ea_eq, eb_eq = a["camera_parameters_for_equiv"], b["camera_parameters_for_equiv"]
        def equiv_terms(src, dst, direction):
            alpha = meta["alpha_" + direction]
            beta = torch.stack((meta["beta_x_" + direction], meta["beta_y_" + direction]), -1)
            rf = dst[:, 0] - src[:, 0] - alpha.log()
            rs = dst[:, 1:] - alpha[:, None] * src[:, 1:] - beta
            lf = F.smooth_l1_loss(rf, torch.zeros_like(rf), beta=0.1)
            ls = F.smooth_l1_loss(rs, torch.zeros_like(rs), beta=0.1)
            return lf + cfg.get("equiv_shift_weight", 1.0) * ls, rf, rs
        equiv, rf, rs = equiv_terms(ea_eq, eb_eq, "a2b")
        if symmetric:
            equiv = (equiv + equiv_terms(eb_eq, ea_eq, "b2a")[0]) * 0.5
        anchor = torch.cat((ea, eb), 0).mean(0).square().sum()
        if self.camera_variant == "fixed":
            equiv, anchor = reconstruction * 0.0, reconstruction * 0.0

        # Position 1: camera state-space SIGReg(c / sigma) over [e_A; e_B].
        cam_sigreg = reconstruction * 0.0
        cam_sigreg_w = float(wcfg.get("cam_sigreg_weight", 0.0))
        if self._cam_sigreg_requested(wcfg):
            cam_sigreg = self._cam_sigreg_from_params(torch.cat((ea_eq, eb_eq), dim=0), wcfg)

        # Positions 3 & 4: encoder latent SIGReg(z) and the camera-action predictor.
        wm_pred = reconstruction * 0.0
        wm_sigreg = reconstruction * 0.0
        if self.wm_projector is not None:
            za = a["wm_latent"].float()
            zb = b["wm_latent"].float()
            wm_sigreg = self._wm_sigreg_from_latent(torch.cat((za, zb), dim=0), wcfg)
            if self.wm_predictor is not None:
                act_a2b = torch.stack(
                    (meta["alpha_a2b"].float().log(), meta["beta_x_a2b"].float(), meta["beta_y_a2b"].float()),
                    dim=-1,
                )
                stopgrad = bool(wcfg.get("wm_stopgrad_target", False))
                tb = zb.detach() if stopgrad else zb
                wm_pred = F.mse_loss(self.wm_predictor(za, act_a2b), tb)
                if symmetric:
                    act_b2a = torch.stack(
                        (meta["alpha_b2a"].float().log(), meta["beta_x_b2a"].float(), meta["beta_y_b2a"].float()),
                        dim=-1,
                    )
                    ta = za.detach() if stopgrad else za
                    wm_pred = 0.5 * (wm_pred + F.mse_loss(self.wm_predictor(zb, act_b2a), ta))
        def at(value, i):
            return None if value is None else value[i]
        canon_a, sup_a = self._state_losses(a, at(cam_sup_targets, 0), at(cam_sup_valid, 0), at(cam_sup_conf, 0), sup_cfg, canonical_loss_cfg)
        canon_b, sup_b = self._state_losses(b, at(cam_sup_targets, 1), at(cam_sup_valid, 1), at(cam_sup_conf, 1), sup_cfg, canonical_loss_cfg)
        canon, sup = (canon_a + canon_b) * 0.5, (sup_a + sup_b) * 0.5
        total = (reconstruction + cfg.get("xview_loss_weight", 0.5) * xview +
                 cfg.get("equiv_loss_weight", 0.1) * equiv + cfg.get("cam_anchor_weight", 1e-3) * anchor)
        if self.canonical_mode == "soft":
            total = total + canon
        if cam_sup_targets is not None and self.camera_variant != "fixed":
            total = total + sup_cfg.get("weight", 0.05) * sup
        if self._cam_sigreg_requested(wcfg):
            total = total + cam_sigreg_w * cam_sigreg
        if self.wm_projector is not None:
            # Added even at weight 0.0 (warmup step 0) so every wm_* parameter is
            # always part of the graph under DDP(find_unused_parameters=False).
            total = total + float(wcfg.get("wm_sigreg_weight", 0.0)) * wm_sigreg
            if self.wm_predictor is not None:
                total = total + float(wcfg.get("wm_pred_weight", 0.0)) * wm_pred
        metrics = {k: (ma[k] + mb[k]) * 0.5 for k in ma}
        aux = self._aux_from_state(a, metrics)
        aux.update(loss_target=loss_target, xview_mse=xview.detach(), equiv_loss=equiv.detach(),
                   anchor_loss=anchor.detach(), canonical_loss=canon.detach(), cam_sup_loss=sup.detach(),
                   wm_pred_loss=wm_pred.detach(), wm_sigreg_loss=wm_sigreg.detach(),
                   cam_sigreg_loss=cam_sigreg.detach(),
                   dual_logf_mae=rf.abs().mean().detach(), dual_shift_mae=rs.abs().mean().detach(),
                   dual_logf_delta=(eb[:, 0] - ea[:, 0]).detach(),
                   dual_logf_target=meta["alpha_a2b"].log().detach(),
                   camera_b=b["cameras"].detach(), effective_camera_parameters_b=eb.detach())
        return total, aux


class FixedCameraPaperExactGMAE(PaperExactGMAEBase):
    """Paper-Exact v2 ViT-Base GMAE with fixed pinhole camera."""

    camera_variant = "fixed"

    def _predict_camera_parameters(self, encoded_tokens, decoded_tokens, visible_count_with_cls):
        return None


class CameraHeadPaperExactGMAE(PaperExactGMAEBase):
    """Paper-Exact v2 ViT-Base GMAE with VGGT-style Camera Head reading encoder CLS."""

    camera_variant = "camera_head"

    def __init__(
        self,
        *args,
        camera_dim: int = 384,
        camera_heads: int = 6,
        camera_trunk_depth: int = 4,
        camera_iterations: int = 4,
        camera_mlp_ratio: float = 4.0,
        camera_layer_scale_init: float = 0.01,
        camera_dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.camera_input_projection = nn.Sequential(
            nn.LayerNorm(self.encoder_dim, eps=1e-6),
            nn.Linear(self.encoder_dim, camera_dim),
        )
        self.camera_pose_head = CameraPoseRefinementHead(
            dim=camera_dim,
            heads=camera_heads,
            depth=camera_trunk_depth,
            iterations=camera_iterations,
            mlp_ratio=camera_mlp_ratio,
            layer_scale_init=camera_layer_scale_init,
            dropout=camera_dropout,
        )
        self._init_mae_module_tree(self.camera_input_projection)
        self._init_mae_module_tree(self.camera_pose_head)
        self.camera_pose_head.reset_zero_delta_init()

    def _predict_camera_parameters(self, encoded_tokens, decoded_tokens, visible_count_with_cls):
        cls_feat = encoded_tokens[:, 0]
        return self.camera_pose_head(self.camera_input_projection(cls_feat))


class CameraTokenPaperExactGMAE(PaperExactGMAEBase):
    """Paper-Exact v2 ViT-Base GMAE with learned Camera Token cross-attending visible decoder tokens."""

    camera_variant = "camera_token"

    def __init__(
        self,
        *args,
        camera_dim: int = 384,
        camera_heads: int = 6,
        camera_reader_depth: int = 1,
        camera_trunk_depth: int = 4,
        camera_iterations: int = 4,
        camera_mlp_ratio: float = 4.0,
        camera_layer_scale_init: float = 0.01,
        camera_dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.camera_context_projection = nn.Sequential(
            nn.LayerNorm(self.decoder_dim, eps=1e-6),
            nn.Linear(self.decoder_dim, camera_dim),
        )
        self.camera_query_token = nn.Parameter(torch.zeros(1, 1, camera_dim))
        self.camera_reader = nn.ModuleList(
            [
                CameraCrossAttentionBlock(
                    dim=camera_dim,
                    heads=camera_heads,
                    mlp_ratio=camera_mlp_ratio,
                    layer_scale_init=camera_layer_scale_init,
                    dropout=camera_dropout,
                )
                for _ in range(camera_reader_depth)
            ]
        )
        self.camera_pose_head = CameraPoseRefinementHead(
            dim=camera_dim,
            heads=camera_heads,
            depth=camera_trunk_depth,
            iterations=camera_iterations,
            mlp_ratio=camera_mlp_ratio,
            layer_scale_init=camera_layer_scale_init,
            dropout=camera_dropout,
        )
        nn.init.normal_(self.camera_query_token, std=0.02)
        self._init_mae_module_tree(self.camera_context_projection)
        self._init_mae_module_tree(self.camera_reader)
        self._init_mae_module_tree(self.camera_pose_head)
        self.camera_pose_head.reset_zero_delta_init()

    def _predict_camera_parameters(self, encoded_tokens, decoded_tokens, visible_count_with_cls):
        visible_context = self.camera_context_projection(decoded_tokens[:, :visible_count_with_cls])
        query = self.camera_query_token.expand(visible_context.shape[0], -1, -1).to(
            device=visible_context.device, dtype=visible_context.dtype
        )
        for block in self.camera_reader:
            query = block(query, visible_context)
        return self.camera_pose_head(query)


def build_paper_exact_gmae_model(
    variant: str,
    model_config: dict,
    camera_config: dict | None = None,
    *,
    init_seed: int | None = None,
    rasterizer_fn: Callable | None = None,
) -> PaperExactGMAEBase:
    if variant not in CAMERA_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected one of {CAMERA_VARIANTS}")
    cam = dict(camera_config or {})
    kwargs = dict(model_config)
    if rasterizer_fn is not None:
        kwargs["rasterizer_fn"] = rasterizer_fn

    if init_seed is not None:
        cpu_state = torch.random.get_rng_state()
        torch.manual_seed(int(init_seed))
    try:
        if variant == "fixed":
            return FixedCameraPaperExactGMAE(**kwargs)
        if variant == "camera_head":
            head_keys = (
                "camera_dim",
                "camera_heads",
                "camera_trunk_depth",
                "camera_iterations",
                "camera_mlp_ratio",
                "camera_layer_scale_init",
                "camera_dropout",
            )
            return CameraHeadPaperExactGMAE(
                **kwargs, **{k: cam[k] for k in head_keys if k in cam}
            )
        token_keys = (
            "camera_dim",
            "camera_heads",
            "camera_reader_depth",
            "camera_trunk_depth",
            "camera_iterations",
            "camera_mlp_ratio",
            "camera_layer_scale_init",
            "camera_dropout",
        )
        return CameraTokenPaperExactGMAE(
            **kwargs, **{k: cam[k] for k in token_keys if k in cam}
        )
    finally:
        if init_seed is not None:
            torch.random.set_rng_state(cpu_state)

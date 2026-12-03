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


CAMERA_VARIANTS = ("fixed", "camera_head", "camera_token")
LOSS_TARGETS = ("masked", "all")
CAMERA_MODELS = ("pinhole", "ortho")
QUAT_ACTIVATIONS = ("sigmoid", "raw")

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

    def decode_gaussian_params(
        self, gaussian_params: torch.Tensor, scale_factor: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        means, quats, scales, opacities, colors = torch.split(
            gaussian_params, [3, 4, 3, 1, 3], dim=-1
        )
        means = torch.tanh(means)
        if self.quat_activation == "sigmoid":
            quats = torch.sigmoid(quats)
        quats = quats / (torch.norm(quats, dim=-1, keepdim=True) + 1e-8)
        scales = float(scale_factor) * torch.sigmoid(scales)
        opacities = torch.sigmoid(opacities).squeeze(-1)
        colors = torch.sigmoid(colors)
        return means, quats, scales, opacities, colors

    def _predict_camera_parameters(
        self,
        encoded_tokens: torch.Tensor,
        decoded_tokens: torch.Tensor,
        visible_count_with_cls: int,
    ) -> torch.Tensor | None:
        raise NotImplementedError

    @staticmethod
    def _camera_from_parameters(
        camera_parameters: torch.Tensor, base_focal_length: float
    ) -> torch.Tensor:
        if camera_parameters.ndim != 2 or camera_parameters.shape[-1] != 3:
            raise ValueError(
                f"Expected camera parameters shape (B, 3), got {tuple(camera_parameters.shape)}"
            )
        base_focal = camera_parameters.new_tensor(float(base_focal_length))
        log_focal_delta, tx, ty = camera_parameters.unbind(dim=-1)
        focal = base_focal * torch.exp(log_focal_delta)
        return torch.stack((focal, tx, ty), dim=-1)

    @compiler_disable(recursive=True)
    def rasterize(
        self,
        means: torch.Tensor,
        quats: torch.Tensor,
        scales: torch.Tensor,
        opacities: torch.Tensor,
        colors: torch.Tensor,
        focal_length: float = 560.0,
        camera: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        device = means.device
        input_dtype = means.dtype
        image_height, image_width = self.image_size

        base_focal = means.new_tensor(float(focal_length), dtype=dtype)
        zero = base_focal.new_zeros(())
        one = base_focal.new_ones(())
        cx = base_focal.new_tensor(image_width / 2.0)
        cy = base_focal.new_tensor(image_height / 2.0)
        cam_z = base_focal.new_tensor(self.camera_z)

        means_f = means.to(dtype)
        quats_f = quats.to(dtype)
        scales_f = scales.to(dtype)
        opacities_f = opacities.to(dtype)
        colors_f = colors.to(dtype)

        if camera is None:
            zoom = one
            tx = zero
            ty = zero
        else:
            camera_f = camera.to(device=device, dtype=dtype)
            focal, tx, ty = camera_f.unbind(dim=-1)
            zoom = focal / base_focal

        Ks = torch.stack(
            (
                torch.stack((base_focal, zero, cx)),
                torch.stack((zero, base_focal, cy)),
                torch.stack((zero, zero, one)),
            )
        ).unsqueeze(0)

        rasterizer = (
            self._custom_rasterizer_fn
            if self._custom_rasterizer_fn is not None
            else _default_gsplat_rasterizer()
        )
        backgrounds = torch.ones((1, 3), device=device, dtype=dtype)

        with torch.autocast(device_type=device.type, enabled=False):
            if self.camera_model == "pinhole":
                # Exact analytical differentiable pinhole equivalence for (focal, tx, ty):
                # p_cam' = (x + tx, y + ty, (z + cam_z) / zoom)
                # covars' = B @ R @ diag(s^2) @ R^T @ B^T, B = diag(1, 1, 1 / zoom)
                # Matches native Ks(focal) + viewmat(tx, ty, cam_z) to float32 machine epsilon (~1e-6)
                # while providing exact CUDA gradients to focal, tx, and ty via gsplat covars.
                inv_zoom = one / zoom
                p_cam = torch.stack(
                    (
                        means_f[:, 0] + tx,
                        means_f[:, 1] + ty,
                        (means_f[:, 2] + cam_z) * inv_zoom,
                    ),
                    dim=-1,
                )
                rot = quat_to_rotmat(quats_f)
                rs = rot * scales_f.unsqueeze(-2)
                b_diag = torch.stack((one, one, inv_zoom)).view(1, 3, 1)
                brs = b_diag * rs
                covars = brs @ brs.transpose(-1, -2)
                viewmat_id = torch.eye(4, device=device, dtype=dtype).unsqueeze(0)
                rgb_image, alpha, metadata = rasterizer(
                    p_cam,
                    None,
                    None,
                    opacities_f,
                    colors_f,
                    viewmat_id,
                    Ks,
                    image_width,
                    image_height,
                    covars=covars,
                    camera_model="pinhole",
                    rasterize_mode="classic",
                    packed=False,
                    backgrounds=backgrounds,
                )
            else:
                # Exact orthographic differentiable camera equivalence
                means_xy = zoom * (means_f[:, :2] + torch.stack((tx, ty), dim=-1))
                means_o = torch.cat((means_xy, means_f[:, 2:3]), dim=-1)
                scales_o = zoom * scales_f
                viewmat = torch.stack(
                    (
                        torch.stack((one, zero, zero, zero)),
                        torch.stack((zero, one, zero, zero)),
                        torch.stack((zero, zero, one, cam_z)),
                        torch.stack((zero, zero, zero, one)),
                    )
                ).unsqueeze(0)
                rgb_image, alpha, metadata = rasterizer(
                    means_o,
                    quats_f,
                    scales_o,
                    opacities_f,
                    colors_f,
                    viewmat,
                    Ks,
                    image_width,
                    image_height,
                    camera_model="ortho",
                    rasterize_mode="classic",
                    packed=False,
                    backgrounds=backgrounds,
                )
        return rgb_image.to(input_dtype), alpha.to(input_dtype), metadata

    def forward(
        self,
        img: torch.Tensor,
        focal_length: float = 560.0,
        scale_factor: float = 1.0,
        loss_target: str = "masked",
        loss_reduction: str = "mean",
        masking_ratio: float | None = None,
        rand_perm: torch.Tensor | None = None,
        return_imgs: bool = False,
        return_mask: bool = False,
        return_aux: bool = False,
    ):
        if loss_target not in LOSS_TARGETS:
            raise ValueError(f"loss_target must be one of {LOSS_TARGETS}, got {loss_target!r}")
        if loss_reduction not in {"sum", "mean"}:
            raise ValueError("loss_reduction must be 'sum' or 'mean'")

        device = img.device
        dtype = img.dtype
        batch = img.shape[0]
        batch_range = torch.arange(batch, device=device)[:, None]

        encoded_tokens, gt_patches, masked_indices, unmasked_indices = self.encode_visible(
            img, masking_ratio=masking_ratio, rand_perm=rand_perm
        )
        decoder_tokens = self.enc_to_dec(encoded_tokens)  # [B, 1 + n_vis, D_dec]

        # Retain CLS token in Decoder with fixed 2D sin-cos decoder_pos_embed (MAE exact!)
        dec_pos = self.decoder_pos_embed.to(device=device, dtype=decoder_tokens.dtype)
        dec_cls = decoder_tokens[:, :1, :] + dec_pos[:, :1, :]
        vis_pos = dec_pos[:, 1:, :].expand(batch, -1, -1)[batch_range, unmasked_indices]
        dec_vis = decoder_tokens[:, 1:, :] + vis_pos
        visible_dec_with_cls = torch.cat((dec_cls, dec_vis), dim=1)

        gaussian_tokens = self.gaussian_tokens
        if self.gaussian_pos_emb is not None:
            gaussian_tokens = gaussian_tokens + self.gaussian_pos_emb
        gaussian_tokens = gaussian_tokens.unsqueeze(0).expand(batch, -1, -1).to(
            device=device, dtype=decoder_tokens.dtype
        )
        all_decoder_tokens = torch.cat((visible_dec_with_cls, gaussian_tokens), dim=1)

        decoded_tokens = self.decoder(all_decoder_tokens)
        visible_count_with_cls = visible_dec_with_cls.shape[1]

        camera_parameters = self._predict_camera_parameters(
            encoded_tokens, decoded_tokens, visible_count_with_cls
        )
        cameras = (
            None
            if camera_parameters is None
            else self._camera_from_parameters(camera_parameters, focal_length)
        )

        gaussian_params = self.to_gaussians(decoded_tokens[:, visible_count_with_cls:])
        rendered_images = []
        pos = []
        cols = []
        for index in range(batch):
            means, quats, scales, opacities, colors = self.decode_gaussian_params(
                gaussian_params[index].float(), scale_factor
            )
            rgb_image, _, _ = self.rasterize(
                means,
                quats,
                scales,
                opacities,
                colors,
                focal_length=focal_length,
                camera=None if cameras is None else cameras[index],
            )
            rgb_chw = rgb_image[0].permute(2, 0, 1).float()
            rendered_images.append(rgb_chw)
            if return_imgs:
                pos.append(means)
                cols.append(colors)

        pred_imgs_f32 = torch.stack(rendered_images, dim=0)
        pred_patches = self.patchify(pred_imgs_f32)
        gt_patches_f32 = gt_patches.float()
        patch_sq_err = (pred_patches - gt_patches_f32).square().mean(dim=-1)

        full_mse_per_img = patch_sq_err.mean(dim=-1)
        if masked_indices.shape[1] > 0:
            masked_mse_per_img = patch_sq_err[batch_range, masked_indices].mean(dim=-1)
        else:
            masked_mse_per_img = full_mse_per_img
        if unmasked_indices.shape[1] > 0:
            visible_mse_per_img = patch_sq_err[batch_range, unmasked_indices].mean(dim=-1)
        else:
            visible_mse_per_img = full_mse_per_img

        active_per_img = masked_mse_per_img if loss_target == "masked" else full_mse_per_img
        loss = active_per_img.mean() if loss_reduction == "mean" else active_per_img.sum()

        if camera_parameters is None:
            zero_vec = pred_imgs_f32.new_zeros((batch, 3))
            fixed_cam = torch.stack(
                (
                    pred_imgs_f32.new_full((batch,), float(focal_length)),
                    pred_imgs_f32.new_zeros((batch,)),
                    pred_imgs_f32.new_zeros((batch,)),
                ),
                dim=-1,
            )
            camera_energy = pred_imgs_f32.new_zeros(())
            cam_params_detached = zero_vec
            cam_detached = fixed_cam
        else:
            camera_energy = camera_parameters.detach().float().square().mean()
            cam_params_detached = camera_parameters.detach().float()
            cam_detached = cameras.detach().float()

        aux = {
            "loss_target": loss_target,
            "reconstruction_mse": loss.detach(),
            "masked_mse": masked_mse_per_img.mean().detach(),
            "full_image_mse": full_mse_per_img.mean().detach(),
            "visible_mse": visible_mse_per_img.mean().detach(),
            "camera_output_energy": camera_energy,
            "camera_parameters": cam_params_detached,
            "camera": cam_detached,
        }

        if return_imgs:
            outputs = (
                loss,
                pred_imgs_f32.to(dtype),
                torch.stack(pos, dim=0),
                torch.stack(cols, dim=0),
            )
            if return_mask:
                patch_mask = torch.zeros(
                    batch, self.num_patches, device=device, dtype=torch.bool
                )
                if masked_indices.shape[1] > 0:
                    patch_mask.scatter_(1, masked_indices, True)
                patch_mask = patch_mask.reshape(
                    batch, 1, self.grid_size[0], self.grid_size[1]
                )
                mask = patch_mask.repeat_interleave(self.patch_size[0], 2).repeat_interleave(
                    self.patch_size[1], 3
                )
                outputs = (*outputs, mask)
            if return_aux:
                outputs = (*outputs, aux)
            return outputs
        if return_aux:
            return loss, aux
        return loss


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

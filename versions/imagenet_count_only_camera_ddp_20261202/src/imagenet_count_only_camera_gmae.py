#!/usr/bin/env python3
"""ImageNet-1K ViT-Base Count-only Dynamic Gaussian MAE with Fixed/Head/Token cameras.

Combines:
1. Paper-aligned ViT-Base ImageNet-1K GMAE backbone (arXiv:2501.03229v1):
   - 224x224 RGB in [0, 1], patch_size=16 (14x14 = 196 patches, 75% masking ->
     49 visible / 147 masked during pretraining, arbitrary masking_ratio in
     [0.0, 1.0) at inference via spatial decoder_pos_embedding).
   - ViT-Base encoder (768d, 12L, 12H, head_dim=64) + lightweight ViT decoder
     (512d, 8L, 16H, head_dim=32).
   - Masked-only RGB MSE (loss_target="masked") + paper-optimal scale_factor=1.0.
   - Orthographic Gaussian-space camera equivalence (fixed viewmat) to eliminate
     gsplat 1.5.3's warp-divergence backward crash when Gaussians clip outside
     the frustum.
2. S1 Count-only Bounded-Poisson Dynamic Gaussian Prefix:
   - 8x8 SpatialCrossAttentionReader over visible decoder-projected tokens +
     global CLS feature predicts positive cell rates whose sum defines a
     bounded Poisson total count K <= max_gaussians (FP32 arithmetic under AMP).
   - Decoder activates the learned prefix gaussian_tokens[:K] per image; batch
     padding beyond K is masked out via SDPA attn_mask so decoded_visible and
     active Gaussians are completely uncontaminated by inactive slots.
   - Per-image reconstruction MSE, count_log_prob, and expected_count are
     returned for REINFORCE (with detached per-image MSE and in-batch LOO
     baseline) + cardinality penalty count_cost * E[K] / reference_budget.
3. Camera variants:
   - "fixed": fixed orthographic projection (focal=base_focal, tx=0, ty=0)
   - "camera_head": encoder CLS/mean -> VGGT-style iterative pose refiner
   - "camera_token": padding-clean decoded_visible -> CameraContextReader ->
     VGGT-style iterative pose refiner
   Both learnable variants zero-initialize their final linear delta layer.
"""
from __future__ import annotations

import math
from typing import Callable

from einops import rearrange
import torch
from torch import nn
import torch.nn.functional as F

try:
    from torch.compiler import disable as compiler_disable
except ImportError:
    from torch._dynamo import disable as compiler_disable

from .spatial_reader import SpatialCrossAttentionReader, fourier_encode, patch_positions


CAMERA_VARIANTS = ("fixed", "camera_head", "camera_token")
LOSS_TARGETS = ("masked", "all")


def _pair(value: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"Expected int or length-2 pair, got {value!r}")


def _default_gsplat_rasterizer():
    from gsplat import rasterization

    return rasterization


def bounded_poisson_statistics(rates: torch.Tensor, maximum: int):
    """Return total-count logits, log partition, and E[K | K <= maximum].

    rates has shape [B, cells]. Common exp(-sum rates) cancels in the bounded
    conditional distribution. Always executed in FP32 for numerical stability.
    """
    if maximum < 0 or rates.ndim != 2:
        raise ValueError("maximum must be nonnegative and rates must be [B, cells]")
    rate = rates.float().clamp_min(1e-8).sum(dim=-1)
    support = torch.arange(maximum + 1, device=rates.device, dtype=torch.float32)
    logits = rate.log()[:, None] * support - torch.lgamma(support + 1)
    log_partition = torch.logsumexp(logits, dim=-1)
    probabilities = torch.softmax(logits, dim=-1)
    expected = (probabilities * support).sum(dim=-1)
    return logits, log_partition, expected


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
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

        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=qkv_bias)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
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
            attn_mask=attn_mask,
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
        self.norm = nn.LayerNorm(dim)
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

    def forward(
        self, x: torch.Tensor, key_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        attn_mask = None
        if key_mask is not None:
            if key_mask.dtype != torch.bool or key_mask.shape != x.shape[:2]:
                raise ValueError(
                    f"key_mask must be bool tensor of shape {tuple(x.shape[:2])}, "
                    f"got {key_mask.dtype} {tuple(key_mask.shape)}"
                )
            if not bool(key_mask.all().item()):
                # In PyTorch SDPA, bool True = attend, False = masked out.
                attn_mask = key_mask[:, None, None, :]
        for attn, ff in self.layers:
            x = attn(x, attn_mask=attn_mask) + x
            x = ff(x) + x
        return self.norm(x)


class LayerScale(nn.Module):
    """Per-channel residual scale used by DINOv2/VGGT-style camera blocks."""

    def __init__(self, dim: int, init_values: float):
        super().__init__()
        if init_values <= 0:
            raise ValueError("init_values must be positive")
        self.gamma = nn.Parameter(torch.full((dim,), float(init_values)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class CameraTransformerBlock(nn.Module):
    """Pre-norm self-attention block with LayerScale residuals."""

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
        if mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")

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
    """Pre-norm cross-attention block for a camera query and visible tokens."""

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
        if mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")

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
        q = rearrange(self.to_q(self.query_norm(query)), "b n (h d) -> b h n d", h=self.heads)
        k, v = self.to_kv(self.context_norm(context)).chunk(2, dim=-1)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p if self.training else 0.0
        )
        attended = self.proj_drop(self.proj(rearrange(attended, "b h n d -> b n (h d)")))
        query = query + self.layer_scale1(attended)
        query = query + self.layer_scale2(self.ffn(self.ffn_norm(query)))
        return query


class CameraContextReader(nn.Module):
    """Read visible decoder features with an independent learned camera token."""

    def __init__(
        self,
        input_dim: int,
        dim: int,
        heads: int,
        depth: int = 1,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 0.01,
        dropout: float = 0.0,
    ):
        super().__init__()
        if depth <= 0:
            raise ValueError("camera reader depth must be positive")
        self.input_projection = (
            nn.Identity() if input_dim == dim else nn.Linear(input_dim, dim)
        )
        self.query_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.query_token, std=0.02)
        self.blocks = nn.ModuleList(
            [
                CameraCrossAttentionBlock(
                    dim=dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    layer_scale_init=layer_scale_init,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.output_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, visible_features: torch.Tensor) -> torch.Tensor:
        if visible_features.ndim != 3:
            raise ValueError("visible_features must have shape [batch, tokens, dim]")
        batch = visible_features.shape[0]
        context = self.input_projection(visible_features)
        query = self.query_token.expand(batch, -1, -1)
        for block in self.blocks:
            query = block(query, context)
        return self.output_norm(query)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class CameraPoseRefinementHead(nn.Module):
    """VGGT-style iterative refiner for [log(focal/base), tx, ty]."""

    target_dim = 3

    def __init__(
        self,
        dim: int = 384,
        heads: int = 6,
        depth: int = 4,
        iterations: int = 4,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 0.01,
        dropout: float = 0.0,
    ):
        super().__init__()
        if depth <= 0:
            raise ValueError("camera trunk depth must be positive")
        if iterations <= 0:
            raise ValueError("camera iterations must be positive")
        if dim % heads != 0:
            raise ValueError(f"camera dimension {dim} must be divisible by heads {heads}")
        if dim < 2:
            raise ValueError("camera dimension must be at least two")

        self.dim = int(dim)
        self.iterations = int(iterations)
        self.trunk = nn.Sequential(
            *[
                CameraTransformerBlock(
                    dim=dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    layer_scale_init=layer_scale_init,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.token_norm = nn.LayerNorm(dim, eps=1e-6)
        self.trunk_norm = nn.LayerNorm(dim, eps=1e-6)

        self.empty_camera_tokens = nn.Parameter(torch.zeros(1, 1, self.target_dim))
        self.embed_camera = nn.Linear(self.target_dim, dim)
        self.camera_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 3 * dim, bias=True),
        )
        self.adaln_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.camera_branch = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, self.target_dim),
        )
        self.reset_zero_output()

    def reset_zero_output(self) -> None:
        nn.init.zeros_(self.camera_branch[-1].weight)
        nn.init.zeros_(self.camera_branch[-1].bias)

    def forward(
        self,
        seed_tokens: torch.Tensor,
        *,
        iterations: int | None = None,
        return_all: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if seed_tokens.ndim == 2:
            seed_tokens = seed_tokens.unsqueeze(1)
        if seed_tokens.ndim != 3 or seed_tokens.shape[-1] != self.dim:
            raise ValueError(f"seed_tokens must have shape [batch, tokens, {self.dim}]")
        num_iterations = self.iterations if iterations is None else int(iterations)
        if num_iterations <= 0:
            raise ValueError("iterations must be positive")

        camera_tokens = self.token_norm(seed_tokens)
        predicted = None
        predictions = []
        for _ in range(num_iterations):
            if predicted is None:
                state = self.embed_camera(
                    self.empty_camera_tokens.expand(
                        seed_tokens.shape[0], seed_tokens.shape[1], -1
                    )
                )
            else:
                state = self.embed_camera(predicted.detach())

            shift, scale, gate = self.camera_modulation(state).chunk(3, dim=-1)
            modulated = camera_tokens + gate * _modulate(
                self.adaln_norm(camera_tokens), shift, scale
            )
            trunk_output = self.trunk(modulated)
            delta = self.camera_branch(self.trunk_norm(trunk_output))
            predicted = delta if predicted is None else predicted + delta
            predictions.append(predicted)

        final_prediction = predicted[:, 0]
        if return_all:
            return final_prediction, [prediction[:, 0] for prediction in predictions]
        return final_prediction


class CountOnlyCameraImageNetGMAEBase(nn.Module):
    """ViT-Base ImageNet-1K GMAE with S1 bounded-Poisson dynamic count & camera."""

    camera_variant = "base"
    model_stage = "count_only"

    def __init__(
        self,
        image_size: int | tuple[int, int] = (224, 224),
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
        max_gaussians: int = 1024,
        initial_expected_count: float = 512.0,
        intensity_grid: tuple[int, int] = (8, 8),
        reader_heads: int = 8,
        fourier_bands: int = 4,
        qkv_bias: bool = True,
        rasterizer_fn: Callable | None = None,
    ):
        super().__init__()
        if not 0.0 <= masking_ratio < 1.0:
            raise ValueError("masking_ratio must be in [0.0, 1.0)")
        if pool not in {"cls", "mean"}:
            raise ValueError("pool must be 'cls' or 'mean'")
        if isinstance(max_gaussians, bool) or not isinstance(max_gaussians, int) or max_gaussians < 1:
            raise ValueError("max_gaussians must be a positive integer")
        if not math.isfinite(initial_expected_count) or initial_expected_count <= 0:
            raise ValueError("initial_expected_count must be positive")
        if len(intensity_grid) != 2 or any(int(x) != x or x <= 0 for x in intensity_grid):
            raise ValueError("intensity_grid must contain two positive integers")

        self.image_size = _pair(image_size)
        self.patch_size = _pair(patch_size)
        self.channels = int(channels)
        self.masking_ratio = float(masking_ratio)
        self.pool = pool
        self.encoder_dim = int(encoder_dim)
        self.decoder_dim = int(decoder_dim)
        self.max_gaussians = int(max_gaussians)
        self.num_gaussians = int(max_gaussians)
        self.initial_expected_count = float(initial_expected_count)
        self.intensity_grid = (int(intensity_grid[0]), int(intensity_grid[1]))
        self.fourier_bands = int(fourier_bands)
        self.reader_heads = int(reader_heads)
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

        # Encoder (exact ViT-Base layout matching PaperCameraGMAEBase)
        self.patch_to_emb = nn.Sequential(
            nn.LayerNorm(self.patch_dim),
            nn.Linear(self.patch_dim, encoder_dim),
            nn.LayerNorm(encoder_dim),
        )
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.num_patches + 1, encoder_dim))
        if self.pool == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        else:
            self.register_parameter("cls_token", None)
        self.dropout = nn.Dropout(emb_dropout)

        self.encoder = Transformer(
            dim=encoder_dim,
            depth=encoder_depth,
            heads=encoder_heads,
            dim_head=encoder_dim_head,
            mlp_dim=encoder_dim * 4,
            dropout=dropout,
            qkv_bias=qkv_bias,
        )

        # Decoder + dynamic prefix query bank
        self.enc_to_dec = (
            nn.Linear(encoder_dim, decoder_dim)
            if encoder_dim != decoder_dim
            else nn.Identity()
        )
        self.decoder_pos_embedding = nn.Parameter(
            torch.zeros(1, self.num_patches, decoder_dim)
        )
        self.decoder = Transformer(
            dim=decoder_dim,
            depth=decoder_depth,
            heads=decoder_heads,
            dim_head=decoder_dim_head,
            mlp_dim=decoder_dim * 4,
            dropout=dropout,
            qkv_bias=qkv_bias,
        )
        self.to_gaussians = nn.Linear(decoder_dim, 14)

        # S1 spatial intensity reader & total-count rate head (decoder_dim)
        positional_dim = 2 + 4 * self.fourier_bands
        self.intensity_reader = SpatialCrossAttentionReader(
            dim=decoder_dim,
            heads=self.reader_heads,
            depth=1,
            ffn_ratio=4,
            dropout=dropout,
            query_chunk_size=None,
            fourier_bands=self.fourier_bands,
        )
        self.intensity_head = nn.Sequential(
            nn.Linear(2 * decoder_dim + positional_dim, decoder_dim),
            nn.GELU(),
            nn.Linear(decoder_dim, 1),
        )
        gh, gw = self.intensity_grid
        yy, xx = torch.meshgrid(
            (torch.arange(gh) + 0.5) / gh,
            (torch.arange(gw) + 0.5) / gw,
            indexing="ij",
        )
        self.register_buffer(
            "intensity_cell_centers",
            torch.stack((xx, yy), dim=-1).reshape(-1, 2),
            persistent=False,
        )

        # Initialize shared trunk before sampling capacity-dependent query bank so
        # max512 and max1024 share identical encoder/decoder/S1 weights and
        # identical prefix gaussian_tokens[:512] under the same init_seed.
        self._init_base_weights()

        query_seed = int(torch.randint(0, 2**31 - 1, ()).item())
        query_gen = torch.Generator(device="cpu").manual_seed(query_seed)
        query_bank = torch.empty(self.max_gaussians, self.decoder_dim)
        nn.init.trunc_normal_(query_bank, std=0.02, generator=query_gen)
        self.gaussian_tokens = nn.Parameter(query_bank)

    def _init_base_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embedding, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        for module in (
            self.patch_to_emb,
            self.encoder,
            self.enc_to_dec,
            self.decoder,
            self.to_gaussians,
            self.intensity_reader,
            self.intensity_head,
        ):
            self._init_module_tree(module)
        # Re-initialize S1 intensity reader raw_sigma & intensity_head output bias
        # so initial expected total rate matches initial_expected_count uniformly.
        probability = (0.25 - 0.02) / 0.98
        nn.init.constant_(
            self.intensity_reader.raw_sigma, math.log(probability / (1.0 - probability))
        )
        cell_rate = self.initial_expected_count / math.prod(self.intensity_grid)
        inverse_softplus = cell_rate + math.log(-math.expm1(-cell_rate))
        nn.init.zeros_(self.intensity_head[-1].weight)
        nn.init.constant_(self.intensity_head[-1].bias, inverse_softplus)

    @staticmethod
    def _init_module_tree(root: nn.Module) -> None:
        for module in root.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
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

    def encode_visible(
        self,
        img: torch.Tensor,
        *,
        masking_ratio: float | None = None,
        rand_perm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode visible patches; supports any masking_ratio in [0, 1) for eval/probing."""
        device = img.device
        patches = self.patchify(img)
        tokens = self.patch_to_emb(patches)
        batch, num_patches, _ = tokens.shape
        if num_patches != self.num_patches:
            raise ValueError(
                f"Expected {self.num_patches} patches for image_size={self.image_size}, got {num_patches}"
            )

        if self.pool == "cls":
            cls_tokens = self.cls_token.expand(batch, -1, -1)
            tokens = torch.cat((cls_tokens, tokens), dim=1)
            tokens = tokens + self.pos_embedding[:, : (num_patches + 1)]
            patch_tokens = tokens[:, 1:]
        else:
            tokens = tokens + self.pos_embedding[:, 1 : (num_patches + 1)]
            patch_tokens = tokens
        patch_tokens = self.dropout(patch_tokens)
        cls_tok = self.dropout(tokens[:, :1]) if self.pool == "cls" else None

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

        if self.pool == "cls":
            tokens_for_encoder = torch.cat((cls_tok, unmasked_tokens), dim=1)
        else:
            tokens_for_encoder = unmasked_tokens

        encoded_tokens = self.encoder(tokens_for_encoder)
        return encoded_tokens, patches, masked_indices, unmasked_indices

    def predict_intensity(
        self,
        visible_features: torch.Tensor,
        visible_indices: torch.Tensor,
        global_feature: torch.Tensor,
    ) -> torch.Tensor:
        """Predict positive 8x8 integrated cell rates [B, 64] in FP32."""
        batch = visible_features.shape[0]
        visible_positions = patch_positions(visible_indices, self.grid_size)
        centers = self.intensity_cell_centers.float()[None].expand(batch, -1, -1)
        cell_features = self.intensity_reader(
            centers,
            visible_features,
            visible_positions,
            global_feature,
        )
        pos_enc = fourier_encode(centers, self.fourier_bands).to(cell_features.dtype)
        inputs = torch.cat(
            (
                cell_features,
                pos_enc,
                global_feature[:, None].expand(-1, centers.shape[1], -1),
            ),
            dim=-1,
        )
        with torch.autocast(device_type=visible_features.device.type, enabled=False):
            logits = self.intensity_head(inputs.float()).squeeze(-1)
            rates = F.softplus(logits).clamp_min(1e-8)
        return rates

    def _validate_counts(
        self, counts: torch.Tensor, batch: int, device: torch.device
    ) -> None:
        if (
            not isinstance(counts, torch.Tensor)
            or counts.dtype != torch.int64
            or counts.shape != (batch,)
            or counts.device != device
            or ((counts < 0) | (counts > self.max_gaussians)).any()
        ):
            raise ValueError(
                f"counts must be int64 [{batch}] in [0, {self.max_gaussians}] on {device}"
            )

    def sample_total(
        self,
        rates: torch.Tensor,
        mode: str,
        *,
        count_generator: torch.Generator | None = None,
        forced_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mode not in {"sample", "deterministic"}:
            raise ValueError(f"Unknown count mode {mode!r}")
        with torch.autocast(device_type=rates.device.type, enabled=False):
            logits, _, expected = bounded_poisson_statistics(rates, self.max_gaussians)
            log_probabilities = torch.log_softmax(logits, dim=-1)
            if forced_counts is not None:
                self._validate_counts(forced_counts, len(rates), rates.device)
                counts = forced_counts.clone()
            elif mode == "sample":
                counts = torch.multinomial(
                    log_probabilities.detach().exp(),
                    1,
                    generator=count_generator,
                ).squeeze(-1)
            else:
                counts = expected.detach().round().long().clamp(0, self.max_gaussians)
            log_probability = log_probabilities.gather(-1, counts[:, None]).squeeze(-1)
        return counts, log_probability, expected

    def decode_gaussian_params(
        self, gaussian_params: torch.Tensor, scale_factor: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        means, quats, scales, opacities, colors = torch.split(
            gaussian_params, [3, 4, 3, 1, 3], dim=-1
        )
        means = torch.tanh(means)
        quats = quats / (torch.norm(quats, dim=-1, keepdim=True) + 1e-8)
        scales = float(scale_factor) * torch.sigmoid(scales)
        opacities = torch.sigmoid(opacities).squeeze(-1)
        colors = torch.sigmoid(colors)
        return means, quats, scales, opacities, colors

    def _predict_camera_parameters(
        self,
        encoded_tokens: torch.Tensor,
        decoded_visible: torch.Tensor,
    ) -> torch.Tensor | None:
        raise NotImplementedError

    @staticmethod
    def _camera_from_parameters(
        camera_parameters: torch.Tensor, base_focal_length: float
    ) -> torch.Tensor:
        camera_parameters = camera_parameters.float()
        if camera_parameters.ndim != 2 or camera_parameters.shape[-1] != 3:
            raise ValueError("camera_parameters must have shape [batch, 3]")
        base_focal = camera_parameters.new_tensor(float(base_focal_length))
        focal = base_focal * torch.exp(camera_parameters[:, 0])
        tx = camera_parameters[:, 1]
        ty = camera_parameters[:, 2]
        return torch.stack((focal, tx, ty), dim=-1)

    @compiler_disable(recursive=True)
    def rasterize(
        self,
        means: torch.Tensor,
        quats: torch.Tensor,
        scales: torch.Tensor,
        opacities: torch.Tensor,
        colors: torch.Tensor,
        focal_length: float = 150.0,
        camera: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        device = means.device
        input_dtype = means.dtype
        image_height, image_width = self.image_size

        base_focal = means.new_tensor(float(focal_length), dtype=dtype)
        zero = base_focal.new_zeros(())
        one = base_focal.new_ones(())
        means_f = means.to(dtype)
        scales_f = scales.to(dtype)
        if camera is not None:
            # Orthographic equivalence: applying (zoom, tx, ty) in Gaussian
            # coordinates yields the exact same 2D projected means and 2x2
            # covariances as scaling viewmat, while keeping viewmat constant
            # (requires_grad=False) to avoid gsplat 1.5.3's CUDA warp-divergence
            # backward crash when any Gaussian in a warp is clipped (radii==0).
            camera_f = camera.to(device=device, dtype=dtype)
            focal, tx, ty = camera_f.unbind(dim=-1)
            zoom = focal / base_focal
            means_xy = zoom * (means_f[:, :2] + torch.stack((tx, ty), dim=-1))
            means_f = torch.cat((means_xy, means_f[:, 2:3]), dim=-1)
            scales_f = zoom * scales_f

        cx = base_focal.new_tensor(image_width / 2.0)
        cy = base_focal.new_tensor(image_height / 2.0)
        depth = base_focal.new_tensor(5.0)

        viewmat = torch.stack(
            (
                torch.stack((one, zero, zero, zero)),
                torch.stack((zero, one, zero, zero)),
                torch.stack((zero, zero, one, depth)),
                torch.stack((zero, zero, zero, one)),
            )
        ).unsqueeze(0)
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
        with torch.autocast(device_type=device.type, enabled=False):
            rgb_image, alpha, metadata = rasterizer(
                means_f,
                quats.to(dtype),
                scales_f,
                opacities.to(dtype),
                colors.to(dtype),
                viewmat,
                Ks,
                image_width,
                image_height,
                camera_model="ortho",
                rasterize_mode="classic",
                packed=False,
                backgrounds=torch.ones((1, 3), device=device, dtype=dtype),
            )
        return rgb_image.to(input_dtype), alpha.to(input_dtype), metadata

    def forward(
        self,
        img: torch.Tensor,
        focal_length: float = 150.0,
        scale_factor: float = 1.0,
        loss_target: str = "masked",
        loss_reduction: str = "mean",
        masking_ratio: float | None = None,
        rand_perm: torch.Tensor | None = None,
        count_mode: str | None = None,
        count_generator: torch.Generator | None = None,
        forced_counts: torch.Tensor | None = None,
        return_imgs: bool = False,
        return_mask: bool = False,
        return_aux: bool = False,
    ):
        if loss_target not in LOSS_TARGETS:
            raise ValueError(f"loss_target must be one of {LOSS_TARGETS}, got {loss_target!r}")
        if loss_reduction not in {"sum", "mean"}:
            raise ValueError("loss_reduction must be 'sum' or 'mean'")
        if not math.isfinite(focal_length) or focal_length <= 0:
            raise ValueError("focal_length must be finite positive")
        if not math.isfinite(scale_factor) or scale_factor <= 0:
            raise ValueError("scale_factor must be finite positive")

        device = img.device
        dtype = img.dtype
        batch = img.shape[0]
        batch_range = torch.arange(batch, device=device)[:, None]

        encoded_tokens, gt_patches, masked_indices, unmasked_indices = self.encode_visible(
            img, masking_ratio=masking_ratio, rand_perm=rand_perm
        )
        decoder_tokens = self.enc_to_dec(encoded_tokens)
        if self.pool == "cls":
            global_feature = decoder_tokens[:, 0]
            unmasked_features = decoder_tokens[:, 1:]
        else:
            global_feature = decoder_tokens.mean(dim=1)
            unmasked_features = decoder_tokens

        # S1 bounded-Poisson dynamic count prediction from visible features only
        rates = self.predict_intensity(unmasked_features, unmasked_indices, global_feature)
        mode = count_mode or ("sample" if self.training else "deterministic")
        counts, count_log_prob, expected_count = self.sample_total(
            rates,
            mode,
            count_generator=count_generator,
            forced_counts=forced_counts,
        )

        # Prefix Gaussian decoding with SDPA key padding mask
        visible_pos = self.decoder_pos_embedding.expand(batch, -1, -1)[
            batch_range, unmasked_indices
        ]
        observed = unmasked_features + visible_pos.to(unmasked_features.dtype)
        visible_count = observed.shape[1]

        slots = int(counts.max().item())
        active = torch.arange(slots, device=device)[None] < counts[:, None]
        if slots > 0:
            queries = (
                self.gaussian_tokens[:slots]
                .to(dtype=observed.dtype, device=device)
                .unsqueeze(0)
                .expand(batch, -1, -1)
            )
            queries = queries.masked_fill(~active[..., None], 0)
            all_decoder_tokens = torch.cat((observed, queries), dim=1)
            key_mask = torch.cat(
                (torch.ones((batch, visible_count), dtype=torch.bool, device=device), active),
                dim=1,
            )
            decoded_tokens = self.decoder(all_decoder_tokens, key_mask=key_mask)
            decoded_visible = decoded_tokens[:, :visible_count]
            decoded_gaussians = decoded_tokens[:, visible_count:]
            gaussian_params = (
                self.to_gaussians(decoded_gaussians)
                .float()
                .masked_fill(~active[..., None], 0)
            )
        else:
            decoded_visible = self.decoder(observed, key_mask=None)
            gaussian_params = observed.new_empty((batch, 0, 14), dtype=torch.float32)

        camera_parameters = self._predict_camera_parameters(
            encoded_tokens, decoded_visible
        )
        if camera_parameters is None:
            cameras = None
        else:
            cameras = self._camera_from_parameters(camera_parameters, focal_length)

        # Render active prefix Gaussians per image
        rendered_images = []
        pos = []
        cols = []
        for index, total in enumerate(counts.tolist()):
            if total > 0:
                means, quats, scales, opacities, colors = self.decode_gaussian_params(
                    gaussian_params[index, :total], scale_factor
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
            else:
                zero_touch = (
                    self.gaussian_tokens.sum() * 0.0
                    + self.to_gaussians.weight.sum() * 0.0
                    + self.to_gaussians.bias.sum() * 0.0
                    + decoded_visible[index].sum() * 0.0
                )
                if cameras is not None:
                    zero_touch = zero_touch + cameras[index].sum() * 0.0
                rgb_chw = (
                    torch.ones(
                        (self.channels, *self.image_size),
                        device=device,
                        dtype=torch.float32,
                    )
                    + zero_touch.float()
                )
                means = gaussian_params.new_empty((0, 3))
                colors = gaussian_params.new_empty((0, 3))
            rendered_images.append(rgb_chw)
            if return_imgs:
                pos.append(F.pad(means, (0, 0, 0, slots - total)))
                cols.append(F.pad(colors, (0, 0, 0, slots - total)))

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
            "model_stage": self.model_stage,
            "camera_variant": self.camera_variant,
            "query_bank_capacity": self.max_gaussians,
            "reconstruction_loss_per_image": active_per_img,
            "count_log_prob": count_log_prob,
            "expected_count": expected_count,
            "raw_expected_count": rates.detach().float().sum(dim=-1),
            "counts": counts,
            "valid_gaussian_mask": active,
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


class FixedCameraCountOnlyImageNetGMAE(CountOnlyCameraImageNetGMAEBase):
    """ViT-Base ImageNet-1K Count-only GMAE with fixed orthographic camera."""

    camera_variant = "fixed"

    def _predict_camera_parameters(self, encoded_tokens, decoded_visible):
        return None


class CameraHeadCountOnlyImageNetGMAE(CountOnlyCameraImageNetGMAEBase):
    """ViT-Base ImageNet-1K Count-only GMAE with encoder-CLS camera head."""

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
        input_dim = self.encoder.norm.normalized_shape[0]
        self.camera_input_projection = nn.Sequential(
            nn.LayerNorm(input_dim, eps=1e-6),
            nn.Linear(input_dim, camera_dim),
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
        self._init_camera_modules()

    def _init_camera_modules(self) -> None:
        self._init_module_tree(self.camera_input_projection)
        self._init_module_tree(self.camera_pose_head)
        nn.init.zeros_(self.camera_pose_head.empty_camera_tokens)
        self.camera_pose_head.reset_zero_output()

    def _predict_camera_parameters(self, encoded_tokens, decoded_visible):
        if self.pool == "cls":
            global_feature = encoded_tokens[:, 0]
        else:
            global_feature = encoded_tokens.mean(dim=1)
        seed = self.camera_input_projection(global_feature).unsqueeze(1)
        return self.camera_pose_head(seed)


class CameraTokenCountOnlyImageNetGMAE(CountOnlyCameraImageNetGMAEBase):
    """ViT-Base ImageNet-1K Count-only GMAE with padding-clean decoder camera token."""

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
        self.camera_reader = CameraContextReader(
            input_dim=self.decoder_dim,
            dim=camera_dim,
            heads=camera_heads,
            depth=camera_reader_depth,
            mlp_ratio=camera_mlp_ratio,
            layer_scale_init=camera_layer_scale_init,
            dropout=camera_dropout,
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
        self._init_camera_modules()

    def _init_camera_modules(self) -> None:
        self._init_module_tree(self.camera_reader)
        nn.init.trunc_normal_(self.camera_reader.query_token, std=0.02)
        self._init_module_tree(self.camera_pose_head)
        nn.init.zeros_(self.camera_pose_head.empty_camera_tokens)
        self.camera_pose_head.reset_zero_output()

    def _predict_camera_parameters(self, encoded_tokens, decoded_visible):
        camera_seed = self.camera_reader(decoded_visible)
        return self.camera_pose_head(camera_seed)


def build_imagenet_count_only_camera_model(
    variant: str,
    model_config: dict,
    camera_config: dict | None = None,
    *,
    init_seed: int | None = None,
) -> CountOnlyCameraImageNetGMAEBase:
    """Build one of ('fixed', 'camera_head', 'camera_token') with matched trunk init."""
    if variant not in CAMERA_VARIANTS:
        raise ValueError(f"Unknown camera variant {variant!r}; expected one of {CAMERA_VARIANTS}")
    camera_cfg = dict(camera_config or {})

    def _construct():
        if variant == "fixed":
            return FixedCameraCountOnlyImageNetGMAE(**model_config)
        if variant == "camera_head":
            head_cfg = {k: v for k, v in camera_cfg.items() if k != "camera_reader_depth"}
            return CameraHeadCountOnlyImageNetGMAE(**model_config, **head_cfg)
        return CameraTokenCountOnlyImageNetGMAE(**model_config, **camera_cfg)

    if init_seed is None:
        return _construct()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(init_seed))
        return _construct()

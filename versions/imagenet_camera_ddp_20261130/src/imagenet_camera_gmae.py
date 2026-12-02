#!/usr/bin/env python3
"""Paper-aligned ViT-Base Gaussian MAE with Fixed / Head / Token cameras.

Implements the final ImageNet-1K architecture and objective from
"Gaussian Masked Autoencoders" (arXiv:2501.03229v1):
- Input: 224x224 RGB in [0, 1], patch_size=16 (14x14 = 196 patches)
- Masking ratio: 0.75 during pre-training (49 visible, 147 masked patches),
  while supporting any inference masking_ratio in [0.0, 1.0) via spatial
  decoder positional embeddings indexed by patch location.
- Encoder: ViT-Base (dim=768, depth=12, heads=12, dim_head=64, mlp_ratio=4)
- Lightweight Decoder: MAE-style ViT decoder (default dim=512, depth=8,
  heads=16, dim_head=32) + K=512 learnable Gaussian query tokens
- Gaussian scale: c * sigmoid(scale) with paper-optimal scale_factor c = 1.0
- Loss: RGB MSE strictly over the originally masked pixels (loss_target="masked",
  with "all" retained for Table 1c ablations). Full-image and visible-patch MSE
  are also returned as detached diagnostics at zero extra rasterization cost.
- Camera variants:
  1. "fixed": fixed orthographic projection (focal=base_focal, tx=0, ty=0)
  2. "camera_head": VGGT-style iterative pose refiner seeded from encoder CLS/mean
  3. "camera_token": dedicated learned camera token cross-attending visible
     decoder tokens before the iterative pose refiner
  Both learnable variants zero-initialize their final linear delta layer so all
  three variants start from the exact same rendered image and step-0 loss.
"""
from __future__ import annotations

from typing import Callable

from einops import rearrange
import torch
from torch import nn
import torch.nn.functional as F

try:
    from torch.compiler import disable as compiler_disable
except ImportError:
    from torch._dynamo import disable as compiler_disable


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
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


class PaperCameraGMAEBase(nn.Module):
    """Shared ViT-Base GMAE trunk with masked-pixel MSE and pluggable camera."""

    camera_variant = "base"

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
        num_gaussians: int = 512,
        add_gauss_pos: bool = False,
        qkv_bias: bool = True,
        rasterizer_fn: Callable | None = None,
    ):
        super().__init__()
        if not 0.0 <= masking_ratio < 1.0:
            raise ValueError("masking_ratio must be in [0.0, 1.0)")
        if pool not in {"cls", "mean"}:
            raise ValueError("pool must be 'cls' or 'mean'")
        if num_gaussians <= 0:
            raise ValueError("num_gaussians must be positive")

        self.image_size = _pair(image_size)
        self.patch_size = _pair(patch_size)
        self.channels = int(channels)
        self.masking_ratio = float(masking_ratio)
        self.pool = pool
        self.encoder_dim = int(encoder_dim)
        self.decoder_dim = int(decoder_dim)
        self.num_gaussians = int(num_gaussians)
        self.add_gauss_pos = bool(add_gauss_pos)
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

        self.enc_to_dec = (
            nn.Linear(encoder_dim, decoder_dim)
            if encoder_dim != decoder_dim
            else nn.Identity()
        )
        self.decoder_pos_embedding = nn.Parameter(
            torch.zeros(1, self.num_patches, decoder_dim)
        )
        self.gaussian_tokens = nn.Parameter(torch.zeros(num_gaussians, decoder_dim))
        if self.add_gauss_pos:
            self.gaussian_pos_emb = nn.Parameter(torch.zeros(num_gaussians, decoder_dim))
        else:
            self.register_parameter("gaussian_pos_emb", None)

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

        self._init_base_weights()

    def _init_base_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.gaussian_tokens, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.gaussian_pos_emb is not None:
            nn.init.trunc_normal_(self.gaussian_pos_emb, std=0.02)
        for module in (
            self.patch_to_emb,
            self.encoder,
            self.enc_to_dec,
            self.decoder,
            self.to_gaussians,
        ):
            self._init_module_tree(module)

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
        decoded_tokens: torch.Tensor,
        visible_count: int,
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
            # (viewmats_requires_grad=False) to avoid gsplat 1.5.3's CUDA warp
            # divergence crash in projection_ewa_3dgs_fused_bwd_kernel when any
            # Gaussian in a warp is frustum-clipped (radii == 0).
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
        decoder_tokens = self.enc_to_dec(encoded_tokens)
        unmasked_decoder_tokens = (
            decoder_tokens[:, 1:] if self.pool == "cls" else decoder_tokens
        )
        visible_pos = self.decoder_pos_embedding.expand(batch, -1, -1)[
            batch_range, unmasked_indices
        ]
        unmasked_decoder_tokens = unmasked_decoder_tokens + visible_pos.to(dtype)

        gaussian_tokens = self.gaussian_tokens
        if self.gaussian_pos_emb is not None:
            gaussian_tokens = gaussian_tokens + self.gaussian_pos_emb
        gaussian_tokens = gaussian_tokens.unsqueeze(0).expand(batch, -1, -1).to(device, dtype)
        all_decoder_tokens = torch.cat((unmasked_decoder_tokens, gaussian_tokens), dim=1)

        decoded_tokens = self.decoder(all_decoder_tokens)
        visible_count = unmasked_decoder_tokens.shape[1]

        camera_parameters = self._predict_camera_parameters(
            encoded_tokens, decoded_tokens, visible_count
        )
        if camera_parameters is None:
            cameras = None
        else:
            cameras = self._camera_from_parameters(camera_parameters, focal_length)

        gaussian_params = self.to_gaussians(decoded_tokens[:, visible_count:])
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
        patch_sq_err = (pred_patches - gt_patches_f32).square().mean(dim=-1)  # [B, num_patches]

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

        masked_mse_mean = masked_mse_per_img.mean()
        full_mse_mean = full_mse_per_img.mean()
        visible_mse_mean = visible_mse_per_img.mean()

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
            "masked_mse": masked_mse_mean.detach(),
            "full_image_mse": full_mse_mean.detach(),
            "visible_mse": visible_mse_mean.detach(),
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


class FixedCameraImageNetGMAE(PaperCameraGMAEBase):
    """Paper ViT-Base GMAE with fixed orthographic camera projection."""

    camera_variant = "fixed"

    def _predict_camera_parameters(self, encoded_tokens, decoded_tokens, visible_count):
        return None


class CameraHeadImageNetGMAE(PaperCameraGMAEBase):
    """Read encoder global feature (CLS or mean) into VGGT-style camera head."""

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

    def _predict_camera_parameters(self, encoded_tokens, decoded_tokens, visible_count):
        if self.pool == "cls":
            global_feature = encoded_tokens[:, 0]
        else:
            global_feature = encoded_tokens.mean(dim=1)
        seed = self.camera_input_projection(global_feature).unsqueeze(1)
        return self.camera_pose_head(seed)


class CameraTokenImageNetGMAE(PaperCameraGMAEBase):
    """Cross-attend visible decoder tokens with a dedicated learned camera token."""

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

    def _predict_camera_parameters(self, encoded_tokens, decoded_tokens, visible_count):
        visible_features = decoded_tokens[:, :visible_count]
        camera_seed = self.camera_reader(visible_features)
        return self.camera_pose_head(camera_seed)


def build_imagenet_camera_model(
    variant: str,
    model_config: dict,
    camera_config: dict | None = None,
    *,
    init_seed: int | None = None,
) -> PaperCameraGMAEBase:
    """Build one of ('fixed', 'camera_head', 'camera_token') with matched trunk init.

    When ``init_seed`` is supplied, the base GMAE trunk is initialized under the
    exact same CPU RNG sequence for all three variants before any camera-specific
    parameters are constructed.
    """
    if variant not in CAMERA_VARIANTS:
        raise ValueError(f"Unknown camera variant {variant!r}; expected one of {CAMERA_VARIANTS}")
    camera_cfg = dict(camera_config or {})

    def _construct():
        if variant == "fixed":
            return FixedCameraImageNetGMAE(**model_config)
        if variant == "camera_head":
            head_cfg = {k: v for k, v in camera_cfg.items() if k != "camera_reader_depth"}
            return CameraHeadImageNetGMAE(**model_config, **head_cfg)
        return CameraTokenImageNetGMAE(**model_config, **camera_cfg)

    if init_seed is None:
        return _construct()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(init_seed))
        return _construct()

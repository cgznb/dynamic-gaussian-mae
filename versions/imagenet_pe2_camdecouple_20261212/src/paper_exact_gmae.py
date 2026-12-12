"""PE2 trunk, fixed-camera reference and the historical evaluation factory.

Copied from imagenet_pe2_lewm_3d_20261209. Keep the exact MAE initialization
order, patch permutation convention and Gaussian parameterization in one place.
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

LOSS_TARGETS = ("masked", "all")
CAMERA_VARIANTS = ("B1", "B2")
CAMERA_MODELS = ("pinhole",)
QUAT_ACTIVATIONS = ("sigmoid", "raw")
CAMERA_SHIFT_MODES = ("principal_point",)
CAMERA_Z_MODES = ("fixed",)
CANONICAL_MODES = ("none", "soft")
CANONICAL_WEIGHT_MODES = ("opacity", "uniform")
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
        camera_shift_mode: str = "principal_point",
        camera_z_mode: str = "fixed",
        camera_max_shift: float = 1.0,
        xy_bound: float = 2.5,
        canonical_mode: str = "none",
        canonical_weight_mode: str = "opacity",
        canonical_r0: float = 0.70,
        canonical_s0: float = 0.08,
        batched_rasterize: bool = True,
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
        ):
            if value not in choices:
                raise ValueError(f"{name} must be one of {choices}")
        if min(xy_bound, canonical_r0, canonical_s0) <= 0:
            raise ValueError("xy_bound and canonical constants must be positive")
        if camera_max_shift < 0:
            raise ValueError("camera_max_shift must be nonnegative")
        self.camera_shift_mode = camera_shift_mode
        self.camera_z_mode = camera_z_mode
        self.camera_max_shift = float(camera_max_shift)
        self.xy_bound = float(xy_bound)
        self.canonical_mode = canonical_mode
        self.canonical_weight_mode = canonical_weight_mode
        self.canonical_r0 = float(canonical_r0)
        self.canonical_s0 = float(canonical_s0)
        self.batched_rasterize = bool(batched_rasterize)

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

    def _visible_inputs(
        self,
        img_rgb01: torch.Tensor,
        *,
        masking_ratio: float | None = None,
        rand_perm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare the same masked PE2 inputs for both feature extraction and training."""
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
        return tokens_for_encoder, gt_patches, masked_indices, unmasked_indices

    def encode_visible(self, img_rgb01: torch.Tensor, *, masking_ratio: float | None = None,
                       rand_perm: torch.Tensor | None = None):
        """Expose only normalized [CLS, visible patches] in the original PE2 order."""
        tokens, patches, masked, visible = self._visible_inputs(
            img_rgb01, masking_ratio=masking_ratio, rand_perm=rand_perm)
        return self.encoder(tokens), patches, masked, visible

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
            result = (means, quats, scales, opacities, colors)
            if return_stats:
                return (*result, self._compute_canonical_stats(means, scales, w))
            return result

    def compute_canonical_prior_loss(self, stats, *, center_w=0.02, spread_w=0.02,
                                     scale_w=0.01, svar_w=0.002):
        center = stats["centroid"].square().sum(-1).mean()
        spread = (stats["r_xy"] / self.canonical_r0).log().square().mean()
        scale = (stats["log_s_mean"] - math.log(self.canonical_s0)).square().mean()
        svar = stats["log_s_var"].mean()
        loss = center_w * center + spread_w * spread + scale_w * scale + svar_w * svar
        return loss, {"center": center.detach(), "spread": spread.detach(),
                      "scale": scale.detach(), "svar": svar.detach()}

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


class FixedCameraPaperExactGMAE(PaperExactGMAEBase):
    """Unmodulated PE2 reference for same-seed comparisons before rasterization."""

    camera_variant = "fixed"

    def predict_view_state(self, img, *, focal_length=560.0, scale_factor=1.0,
                           masking_ratio=None, rand_perm=None):
        encoded, patches, masked, visible = self.encode_visible(
            img, masking_ratio=masking_ratio, rand_perm=rand_perm)
        tokens = self.enc_to_dec(encoded)
        pos = self.decoder_pos_embed.to(tokens)
        cls = tokens[:, :1] + pos[:, :1]
        vis = tokens[:, 1:] + pos[0, 1:][visible]
        gs = self.gaussian_tokens
        if self.gaussian_pos_emb is not None:
            gs = gs + self.gaussian_pos_emb
        decoded = self.decoder(torch.cat((cls, vis, gs.expand(len(img), -1, -1).to(tokens)), 1))
        params = self.to_gaussians(decoded[:, tokens.shape[1]:])
        means, quats, scales, opacities, colors, stats = self.decode_gaussian_params(
            params.float(), scale_factor, return_stats=True)
        effective = img.new_zeros((len(img), 3), dtype=torch.float32)
        cameras = effective.clone()
        cameras[:, 0] = focal_length
        return dict(gt_patches=patches, masked_indices=masked, unmasked_indices=visible,
                    means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
                    gaussian_stats=stats, camera_parameters=effective, cameras=cameras,
                    effective_camera_parameters=effective)


def build_paper_exact_gmae_model(variant, model_config, camera_config=None, *,
                                 init_seed=None, rasterizer_fn=None):
    """Legacy file-based evaluators import the factory from this filename."""
    if __package__:
        from .cam_decouple_gmae import build_paper_exact_gmae_model as build
    else:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "_pe2_camdecouple_model", Path(__file__).with_name("cam_decouple_gmae.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        build = module.build_paper_exact_gmae_model
    return build(variant, model_config, camera_config,
                 init_seed=init_seed, rasterizer_fn=rasterizer_fn)


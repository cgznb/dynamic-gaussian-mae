"""VarGMAE-PE2 direction-one implementation.

This module keeps the Paper-Exact PE2 ViT-B encoder and fixed pinhole camera and
replaces only the decoder-side Gaussian representation.  It intentionally has no
spatial reader or spatial cross-attention path.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F

from .paper_exact_gmae import FixedCameraPaperExactGMAE
from .sigreg import _DDPAllReduceMean


DEFAULT_TIER_SIZES = (64, 64, 128, 256)
DEFAULT_OFFSET_RADII = (1.0, 0.50, 0.25, 0.12)
DEFAULT_SCALE_BIAS = (0.0, -0.5, -1.0, -1.5)
DEFAULT_OPA_BIAS = (0.0, -0.5, -1.5, -2.5)
DEFAULT_GATE_BIAS = (10.0, 0.8, 0.4, 0.0)


def _expanded_tier_ids(
    tier_sizes: tuple[int, ...], *, device: torch.device | None = None
) -> torch.Tensor:
    return torch.cat(
        [
            torch.full((int(size),), tier, dtype=torch.long, device=device)
            for tier, size in enumerate(tier_sizes)
        ],
        dim=0,
    )


def build_block_causal_mask(
    num_visible: int,
    tier_sizes: tuple[int, ...] = DEFAULT_TIER_SIZES,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build a boolean block-causal attention mask.

    The returned shape is ``[1, 1, V + K, V + K]`` and follows PyTorch SDPA's
    boolean convention where ``True`` means that the key may be attended to.
    Visible tokens attend only to visible tokens.  A tier attends to visible
    tokens and itself plus every earlier tier.
    """
    num_visible = int(num_visible)
    if num_visible < 0:
        raise ValueError("num_visible must be non-negative")
    tier_sizes = tuple(int(size) for size in tier_sizes)
    if any(size <= 0 for size in tier_sizes):
        raise ValueError(f"tier sizes must be positive, got {tier_sizes}")
    total = num_visible + sum(tier_sizes)
    mask = torch.zeros((total, total), dtype=torch.bool, device=device)
    mask[:num_visible, :num_visible] = True
    offset = num_visible
    for size in tier_sizes:
        end = offset + size
        mask[offset:end, :end] = True
        offset = end
    return mask.unsqueeze(0).unsqueeze(0)


class MaskedAttention(nn.Module):
    """Pre-LN multi-head attention with a static boolean SDPA mask."""

    def __init__(
        self,
        dim: int = 512,
        heads: int = 16,
        dim_head: int = 32,
        dropout: float = 0.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        if int(heads) * int(dim_head) <= 0:
            raise ValueError("heads and dim_head must be positive")
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.dropout_p = float(dropout)
        inner_dim = self.heads * self.dim_head
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=qkv_bias)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim), nn.Dropout(dropout)
        )

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q, k, v = self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        q = q.reshape(q.shape[0], q.shape[1], self.heads, self.dim_head).transpose(1, 2)
        k = k.reshape(k.shape[0], k.shape[1], self.heads, self.dim_head).transpose(1, 2)
        v = v.reshape(v.shape[0], v.shape[1], self.heads, self.dim_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.to_out(out)


class BlockCausalTransformer(nn.Module):
    """8-layer, 512-wide, 16-head block-causal decoder.

    ``tier_embed`` is added only to Gaussian slots.  ``num_visible`` is passed
    explicitly so the module can be used with a truncated Gaussian prefix.
    """

    def __init__(
        self,
        dim: int = 512,
        depth: int = 8,
        heads: int = 16,
        dim_head: int = 32,
        mlp_dim: int = 2048,
        dropout: float = 0.0,
        qkv_bias: bool = True,
        tier_sizes: tuple[int, ...] = DEFAULT_TIER_SIZES,
    ):
        super().__init__()
        self.dim = int(dim)
        self.tier_sizes = tuple(int(size) for size in tier_sizes)
        self.tier_embed = nn.Embedding(len(self.tier_sizes), self.dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        MaskedAttention(
                            dim=self.dim,
                            heads=heads,
                            dim_head=dim_head,
                            dropout=dropout,
                            qkv_bias=qkv_bias,
                        ),
                        nn.Sequential(
                            nn.LayerNorm(self.dim, eps=1e-6),
                            nn.Linear(self.dim, mlp_dim),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(mlp_dim, self.dim),
                            nn.Dropout(dropout),
                        ),
                    ]
                )
                for _ in range(int(depth))
            ]
        )
        self.norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.register_buffer(
            "tier_ids", _expanded_tier_ids(self.tier_sizes), persistent=False
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        num_visible: int | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"expected [B, L, D], got {tuple(x.shape)}")
        if x.shape[-1] != self.dim:
            raise ValueError(f"expected decoder dim {self.dim}, got {x.shape[-1]}")
        if num_visible is None:
            raise ValueError("num_visible is required for tier embeddings")
        num_visible = int(num_visible)
        num_gaussians = x.shape[1] - num_visible
        if num_visible < 0 or num_gaussians < 0 or num_gaussians > self.tier_ids.numel():
            raise ValueError(
                f"invalid visible/Gaussian split V={num_visible}, K={num_gaussians}"
            )
        if num_gaussians:
            tier_ids = self.tier_ids[:num_gaussians].to(device=x.device)
            tier = self.tier_embed(tier_ids).to(dtype=x.dtype).unsqueeze(0)
            x = torch.cat((x[:, :num_visible], x[:, num_visible:] + tier), dim=1)
        for attn, ff in self.layers:
            x = x + attn(x, attn_mask=attn_mask)
            x = x + ff(x)
        return self.norm(x)


class AnchorResidualGaussianHead(nn.Module):
    """Hierarchical anchor-residual 3D Gaussian head with differentiable gates."""

    def __init__(
        self,
        decoder_dim: int = 512,
        tier_sizes: tuple[int, ...] = DEFAULT_TIER_SIZES,
        tier_offset_radii: tuple[float, ...] = DEFAULT_OFFSET_RADII,
        tier_scale_bias: tuple[float, ...] = DEFAULT_SCALE_BIAS,
        tier_opa_bias: tuple[float, ...] = DEFAULT_OPA_BIAS,
        tier_gate_bias: tuple[float, ...] = DEFAULT_GATE_BIAS,
        xy_bound: float = 1.0,
        quat_activation: str = "sigmoid",
        parent_grad_scale: float = 0.2,
    ):
        super().__init__()
        lengths = {
            len(tier_sizes),
            len(tier_offset_radii),
            len(tier_scale_bias),
            len(tier_opa_bias),
            len(tier_gate_bias),
        }
        if len(lengths) != 1:
            raise ValueError("tier configuration tuples must have equal length")
        if any(int(size) <= 0 for size in tier_sizes):
            raise ValueError("tier sizes must be positive")
        if quat_activation not in ("sigmoid", "raw"):
            raise ValueError("quat_activation must be 'sigmoid' or 'raw'")
        self.tier_sizes = tuple(int(size) for size in tier_sizes)
        self.num_gaussians = sum(self.tier_sizes)
        self.tier_offset_radii = tuple(float(value) for value in tier_offset_radii)
        self.parent_grad_scale = float(parent_grad_scale)
        self.xy_bound = float(xy_bound)
        self.quat_activation = quat_activation
        self.to_gaussians = nn.Linear(int(decoder_dim), 14)
        self.gate_head = nn.Sequential(
            nn.LayerNorm(int(decoder_dim), eps=1e-6),
            nn.Linear(int(decoder_dim), 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        # The zero-initialized last layer gives a clean, bias-controlled gate
        # while still allowing its last-layer weights to receive gradients.
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.zeros_(self.gate_head[-1].bias)
        self.register_buffer(
            "scale_bias",
            torch.cat(
                [
                    torch.full((size, 3), float(bias), dtype=torch.float32)
                    for size, bias in zip(self.tier_sizes, tier_scale_bias)
                ],
                dim=0,
            ),
            persistent=False,
        )
        self.register_buffer(
            "opa_bias",
            torch.cat(
                [
                    torch.full((size,), float(bias), dtype=torch.float32)
                    for size, bias in zip(self.tier_sizes, tier_opa_bias)
                ],
                dim=0,
            ),
            persistent=False,
        )
        self.register_buffer(
            "gate_bias",
            torch.cat(
                [
                    torch.full((size,), float(bias), dtype=torch.float32)
                    for size, bias in zip(self.tier_sizes, tier_gate_bias)
                ],
                dim=0,
            ),
            persistent=False,
        )

    def _hierarchical_means(
        self, raw_means: torch.Tensor, k_cur: int
    ) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        offset = 0
        previous: torch.Tensor | None = None
        for tier, (size, radius) in enumerate(
            zip(self.tier_sizes, self.tier_offset_radii)
        ):
            if offset >= k_cur:
                break
            take = min(size, k_cur - offset)
            current_raw = raw_means[:, offset : offset + take]
            if tier == 0:
                xy = self.xy_bound * torch.tanh(current_raw[..., :2] / self.xy_bound)
                z = torch.tanh(current_raw[..., 2:3])
                current = torch.cat((xy, z), dim=-1)
            else:
                assert previous is not None
                parent_size = self.tier_sizes[tier - 1]
                repeat = max(1, size // parent_size)
                parent = previous.repeat_interleave(repeat, dim=1)[:, :take]
                anchor = (
                    self.parent_grad_scale * parent
                    + (1.0 - self.parent_grad_scale) * parent.detach()
                )
                current = anchor + float(radius) * torch.tanh(current_raw)
            parts.append(current)
            previous = current
            offset += take
        return torch.cat(parts, dim=1)

    def forward(
        self,
        decoded_gaussians: torch.Tensor,
        scale_factor: float = 1.0,
        gate_temp: float = 1.0,
        hard_ste: bool = False,
        gate_threshold: float = 0.05,
        force_all_active: bool = False,
    ) -> dict[str, torch.Tensor]:
        if decoded_gaussians.ndim != 3:
            raise ValueError(
                f"decoded_gaussians must be [B, K, D], got {tuple(decoded_gaussians.shape)}"
            )
        with torch.autocast(
            device_type=decoded_gaussians.device.type, enabled=False
        ):
            h = decoded_gaussians.float()
            k_cur = int(h.shape[1])
            if k_cur > self.num_gaussians:
                raise ValueError(f"K={k_cur} exceeds {self.num_gaussians}")
            raw = self.to_gaussians(h)
            raw_m, raw_q, raw_s, raw_o, raw_c = torch.split(
                raw, [3, 4, 3, 1, 3], dim=-1
            )
            means = self._hierarchical_means(raw_m, k_cur)
            quats = torch.sigmoid(raw_q) if self.quat_activation == "sigmoid" else raw_q
            quats = quats / quats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            scales = float(scale_factor) * torch.sigmoid(
                raw_s + self.scale_bias[:k_cur]
            )
            base_opacities = torch.sigmoid(
                raw_o.squeeze(-1) + self.opa_bias[:k_cur]
            )
            colors = torch.sigmoid(raw_c)

            gate_logits = (
                self.gate_head(h).squeeze(-1) + self.gate_bias[:k_cur]
            ) / max(float(gate_temp), 1e-3)
            raw_soft_gates = torch.sigmoid(gate_logits)
            tier0 = min(self.tier_sizes[0], k_cur)
            if tier0:
                tier0_gates = torch.ones_like(raw_soft_gates[:, :tier0])
                tail = raw_soft_gates[:, tier0:]
                if force_all_active and tail.numel():
                    # Value is exactly one while retaining a live autograd edge.
                    tail = torch.ones_like(tail) + (tail - tail.detach())
                soft_gates = torch.cat((tier0_gates, tail), dim=1)
            else:
                soft_gates = raw_soft_gates
            if hard_ste:
                hard_gates = (soft_gates > float(gate_threshold)).to(soft_gates)
                gates = hard_gates - soft_gates.detach() + soft_gates
            else:
                hard_gates = (soft_gates > float(gate_threshold)).to(soft_gates)
                gates = soft_gates
            eff_opacities = base_opacities * gates
        return {
            "means": means,
            "quats": quats,
            "scales": scales,
            "opacities": eff_opacities,
            "eff_opacities": eff_opacities,
            "base_opacities": base_opacities,
            "colors": colors,
            "gates": gates,
            "soft_gates": soft_gates,
            "hard_gates": hard_gates,
        }


def _render_for_loss(model, gs: dict[str, torch.Tensor], focal_length: float):
    if getattr(model, "var_mode", "gate") == "voxel":
        return model.render_vargmae_batch(gs, focal_length=focal_length)
    return model.render_view_batch(
        gs["means"],
        gs["quats"],
        gs["scales"],
        gs.get("opacities", gs.get("eff_opacities")),
        gs["colors"],
        focal_length=focal_length,
    )


def compute_vargmae_losses(
    model,
    gs: dict[str, torch.Tensor],
    gt_patches_f32: torch.Tensor,
    masked_indices: torch.Tensor,
    unmasked_indices: torch.Tensor,
    *,
    epoch: float,
    focal_length: float = 560.0,
    target_active_ratio: float = 0.60,
    lod_choices: tuple[int, ...] = (64, 128, 256),
    lod_weight: float = 0.15,
    budget_weight: float = 0.02,
    budget_warmup_epochs: float = 15.0,
    bin_weight: float = 0.005,
    bin_start_epoch: float = 20.0,
    tier0_size: int = 64,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Full reconstruction + random-prefix LOD + global budget + binarization."""
    if hasattr(model, "_validate_focal_length"):
        focal_length = model._validate_focal_length(focal_length)
    opacities = gs.get("opacities", gs.get("eff_opacities"))
    if opacities is None:
        raise KeyError("Gaussian state must contain opacities or eff_opacities")
    full_state = dict(gs, opacities=opacities)
    pred_full = _render_for_loss(model, full_state, focal_length)
    full_metrics = model.compute_patch_mse_metrics(
        pred_full, gt_patches_f32, masked_indices, unmasked_indices
    )
    loss_recon = full_metrics["loss"]

    if not lod_choices:
        raise ValueError("lod_choices must be non-empty")
    choice = int(torch.randint(len(lod_choices), (), device=opacities.device).item())
    k_m = min(int(lod_choices[choice]), int(gs["means"].shape[1]))
    prefix = {
        "means": gs["means"][:, :k_m],
        "quats": gs["quats"][:, :k_m],
        "scales": gs["scales"][:, :k_m],
        "opacities": opacities[:, :k_m],
        "colors": gs["colors"][:, :k_m],
    }
    pred_prefix = model.render_view_batch(
        prefix["means"],
        prefix["quats"],
        prefix["scales"],
        prefix["opacities"],
        prefix["colors"],
        focal_length=focal_length,
    )
    prefix_metrics = model.compute_patch_mse_metrics(
        pred_prefix, gt_patches_f32, masked_indices, unmasked_indices
    )
    loss_lod = prefix_metrics["loss"]

    gates = gs.get("gates")
    soft_gates = gs.get("soft_gates", gates)
    if gates is None or soft_gates is None:
        raise KeyError("Gaussian state must contain gates and soft_gates")
    per_img_ratio = gates.mean(dim=-1)
    global_mean_ratio = _DDPAllReduceMean.apply(per_img_ratio.mean())
    budget_error = global_mean_ratio - float(target_active_ratio)
    loss_budget = F.smooth_l1_loss(
        global_mean_ratio,
        torch.full_like(global_mean_ratio, float(target_active_ratio)),
        beta=0.05,
    )
    warmup = min(max(float(epoch) / max(float(budget_warmup_epochs), 1e-6), 0.0), 1.0)
    tail = soft_gates[:, int(tier0_size) :]
    loss_bin = (4.0 * tail * (1.0 - tail)).mean() if tail.numel() else loss_recon * 0.0
    bin_weight_now = float(bin_weight) if float(epoch) >= float(bin_start_epoch) else 0.0
    total = (
        loss_recon
        + float(lod_weight) * loss_lod
        + float(budget_weight) * warmup * loss_budget
        + bin_weight_now * loss_bin
    )
    hard_active = (opacities > 0.01).float().sum(dim=-1)
    aux = {
        "loss_recon": loss_recon.detach(),
        "loss_lod": loss_lod.detach(),
        "loss_budget": loss_budget.detach(),
        "loss_bin": loss_bin.detach(),
        "budget_error": budget_error.detach(),
        "active_k_mean": gates.sum(dim=-1).mean().detach(),
        "active_k_std": gates.sum(dim=-1).std(unbiased=False).detach(),
        "active_k_min": gates.sum(dim=-1).min().detach(),
        "active_k_max": gates.sum(dim=-1).max().detach(),
        "hard_active_k_mean": hard_active.mean().detach(),
    }
    return total, aux


class DifferentiableVoxelFusion(nn.Module):
    """Pure-PyTorch confidence-weighted 3D voxel fusion."""

    def __init__(self, voxel_size: float = 0.04, conf_beta: float = 5.0):
        super().__init__()
        if float(voxel_size) <= 0.0:
            raise ValueError("voxel_size must be positive")
        self.voxel_size = float(voxel_size)
        self.conf_beta = float(conf_beta)

    @staticmethod
    def _pack3(ijk: torch.Tensor) -> torch.Tensor:
        c = ijk.long() + (1 << 19)
        return (c[..., 0] << 40) | (c[..., 1] << 20) | c[..., 2]

    def fuse_single(
        self,
        means: torch.Tensor,
        quats: torch.Tensor,
        scales: torch.Tensor,
        opacities: torch.Tensor,
        colors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if means.ndim != 2 or means.shape[-1] != 3:
            raise ValueError("means must have shape [N, 3]")
        if means.shape[0] == 0:
            return means, quats, scales, opacities, colors
        ijk = torch.floor(means.detach() / self.voxel_size).long()
        _, inverse = torch.unique(self._pack3(ijk), return_inverse=True)
        num_voxels = int(inverse.max().item()) + 1
        scores = self.conf_beta * opacities.float()
        max_score = torch.full(
            (num_voxels,), -torch.inf, device=means.device, dtype=scores.dtype
        )
        max_score.scatter_reduce_(0, inverse, scores, reduce="amax", include_self=True)
        exp_score = torch.exp(scores - max_score[inverse])
        denom = torch.zeros_like(max_score).index_add_(0, inverse, exp_score)
        weights = exp_score / denom[inverse].clamp_min(1e-8)
        weights3 = weights.unsqueeze(-1)
        fused_means = torch.zeros(
            (num_voxels, 3), device=means.device, dtype=means.dtype
        ).index_add_(0, inverse, means * weights3)
        fused_colors = torch.zeros(
            (num_voxels, 3), device=colors.device, dtype=colors.dtype
        ).index_add_(0, inverse, colors * weights3)
        variance = scales.square() + (means - fused_means[inverse]).square()
        fused_scales = torch.zeros(
            (num_voxels, 3), device=scales.device, dtype=scales.dtype
        ).index_add_(0, inverse, variance * weights3)
        fused_scales = (fused_scales + 1e-8).sqrt()

        # Quaternion selection is discrete by design.  The differentiable
        # quantities used by the V2 contract remain means/scales/opacities/colors.
        order = torch.argsort(opacities.detach(), descending=True)
        sorted_inverse = inverse[order]
        positions = torch.arange(order.numel(), device=order.device)
        first = torch.full(
            (num_voxels,), order.numel(), device=order.device, dtype=torch.long
        )
        first.scatter_reduce_(
            0, sorted_inverse, positions, reduce="amin", include_self=True
        )
        fused_quats = quats[order[first]]
        log_trans = torch.log1p(-opacities.float().clamp(0.0, 1.0 - 1e-6))
        fused_opacities = 1.0 - torch.exp(
            torch.zeros((num_voxels,), device=opacities.device, dtype=opacities.dtype).index_add_(
                0, inverse, log_trans.to(opacities.dtype)
            )
        )
        return (
            fused_means,
            fused_quats,
            fused_scales,
            fused_opacities.clamp(0.0, 1.0),
            fused_colors,
        )

    def forward(self, *args):
        if len(args) != 5:
            raise TypeError("expected means, quats, scales, opacities, colors")
        means = args[0]
        if means.ndim == 2:
            return self.fuse_single(*args)
        if means.ndim != 3:
            raise ValueError("batched means must have shape [B, N, 3]")
        return [self.fuse_single(*(tensor[b] for tensor in args)) for b in range(means.shape[0])]

    def fuse_batch(self, *args) -> list[tuple[torch.Tensor, ...]]:
        return self.forward(*args)


def hard_clip_gaussians(
    gs: dict[str, torch.Tensor],
    *,
    threshold: float = 0.01,
    tier0_size: int = 64,
) -> list[dict[str, torch.Tensor]]:
    """Return per-image variable-length Gaussian tensors for inference."""
    opacities = gs.get("eff_opacities", gs.get("opacities"))
    if opacities is None:
        raise KeyError("Gaussian state must contain opacities or eff_opacities")
    batch = opacities.shape[0]
    output = []
    for index in range(batch):
        mask = opacities[index] > float(threshold)
        keep = min(int(tier0_size), mask.numel())
        if keep:
            mask = mask.clone()
            mask[:keep] = True
        output.append(
            {
                "means": gs["means"][index][mask],
                "quats": gs["quats"][index][mask],
                "scales": gs["scales"][index][mask],
                "opacities": opacities[index][mask],
                "colors": gs["colors"][index][mask],
                "active_k": mask.sum().to(dtype=torch.long),
            }
        )
    return output


class VarGMAEPE2(FixedCameraPaperExactGMAE):
    """Fixed-camera PE2 with the VarGMAE decoder and optional voxel fusion."""

    camera_variant = "fixed"
    fixed_focal_length = 560.0
    fixed_camera_z = 5.0

    def __init__(
        self,
        *args,
        var_mode: str = "gate",
        experiment: str = "A2",
        tier_sizes: tuple[int, ...] = DEFAULT_TIER_SIZES,
        gate_temp: float = 1.0,
        hard_ste: bool = False,
        voxel_size: float = 0.04,
        **kwargs,
    ):
        if var_mode not in ("gate", "voxel"):
            raise ValueError("var_mode must be 'gate' or 'voxel'")
        if experiment not in ("A1", "A2", "A3"):
            raise ValueError("experiment must be A1, A2, or A3")
        kwargs = dict(kwargs)
        kwargs.update(
            camera_model="pinhole",
            camera_z=5.0,
            num_gaussians=sum(int(size) for size in tier_sizes),
            decoder_depth=8,
            decoder_heads=16,
            decoder_dim_head=32,
            decoder_dim=512,
        )
        super().__init__(*args, **kwargs)
        self.var_mode = var_mode
        self.experiment = experiment
        self.tier_sizes = tuple(int(size) for size in tier_sizes)
        self.default_gate_temp = float(gate_temp)
        self.default_hard_ste = bool(hard_ste)
        self.decoder = BlockCausalTransformer(
            dim=512,
            depth=8,
            heads=16,
            dim_head=32,
            mlp_dim=2048,
            dropout=0.0,
            qkv_bias=True,
            tier_sizes=self.tier_sizes,
        )
        self.gaussian_head = AnchorResidualGaussianHead(
            decoder_dim=512,
            tier_sizes=self.tier_sizes,
            quat_activation=self.quat_activation,
            xy_bound=self.xy_bound,
            parent_grad_scale=0.2,
        )
        self.voxel_fusion = DifferentiableVoxelFusion(voxel_size=voxel_size)
        self._init_mae_module_tree(self.decoder)
        self._init_mae_module_tree(self.gaussian_head)
        nn.init.normal_(self.decoder.tier_embed.weight, std=0.02)
        nn.init.zeros_(self.gaussian_head.gate_head[-1].weight)
        nn.init.zeros_(self.gaussian_head.gate_head[-1].bias)
        if self.experiment in ("A1", "A3"):
            for parameter in self.gaussian_head.gate_head.parameters():
                parameter.requires_grad_(False)
        # Replace the base decoder projection in-place.  The alias keeps the
        # legacy parameter name visible to checkpoints and ensures DDP sees the
        # projection that is actually used by the new Gaussian head.
        self.to_gaussians = self.gaussian_head.to_gaussians

    @classmethod
    def _validate_focal_length(cls, focal_length: float) -> float:
        value = float(focal_length)
        if abs(value - cls.fixed_focal_length) > 1e-6:
            raise ValueError(
                f"VarGMAE-PE2 uses fixed focal_length={cls.fixed_focal_length}, got {value}"
            )
        return cls.fixed_focal_length

    def _decode_gaussian_tokens(
        self,
        visible_dec_with_cls: torch.Tensor,
        gaussian_tokens: torch.Tensor,
    ) -> torch.Tensor:
        visible_count = visible_dec_with_cls.shape[1]
        k_cur = gaussian_tokens.shape[1]
        tokens = torch.cat((visible_dec_with_cls, gaussian_tokens), dim=1)
        full_mask = build_block_causal_mask(
            visible_count, self.tier_sizes, device=tokens.device
        )
        total = visible_count + k_cur
        mask = full_mask[:, :, :total, :total]
        return self.decoder(
            tokens, num_visible=visible_count, attn_mask=mask
        )[:, visible_count:]

    def decode_gaussian_prefix(
        self,
        visible_dec_with_cls: torch.Tensor,
        *,
        prefix_k: int,
        gate_temp: float | None = None,
        hard_ste: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        if not 0 < int(prefix_k) <= self.num_gaussians:
            raise ValueError("prefix_k must be between 1 and num_gaussians")
        device, dtype = visible_dec_with_cls.device, visible_dec_with_cls.dtype
        gaussian_tokens = self.gaussian_tokens[: int(prefix_k)]
        if self.gaussian_pos_emb is not None:
            gaussian_tokens = gaussian_tokens + self.gaussian_pos_emb[: int(prefix_k)]
        gaussian_tokens = gaussian_tokens.unsqueeze(0).expand(
            visible_dec_with_cls.shape[0], -1, -1
        ).to(device=device, dtype=dtype)
        decoded = self._decode_gaussian_tokens(visible_dec_with_cls, gaussian_tokens)
        return self.gaussian_head(
            decoded,
            gate_temp=self.default_gate_temp if gate_temp is None else gate_temp,
            hard_ste=self.default_hard_ste if hard_ste is None else hard_ste,
            force_all_active=self.experiment in ("A1", "A3"),
        )

    def predict_view_state(
        self,
        img,
        *,
        focal_length: float = 560.0,
        scale_factor: float = 1.0,
        masking_ratio=None,
        rand_perm=None,
        detach_camera_backbone_for_sup=False,
        detach_camera_backbone_for_equiv=False,
        gaussian_prefix: int | None = None,
        gate_temp: float | None = None,
        hard_ste: bool | None = None,
    ):
        del detach_camera_backbone_for_sup, detach_camera_backbone_for_equiv
        focal_length = self._validate_focal_length(focal_length)
        device, batch = img.device, img.shape[0]
        batch_range = torch.arange(batch, device=device)[:, None]
        encoded_tokens, gt_patches, masked_indices, unmasked_indices = self.encode_visible(
            img, masking_ratio=masking_ratio, rand_perm=rand_perm
        )
        decoder_tokens = self.enc_to_dec(encoded_tokens)
        dec_pos = self.decoder_pos_embed.to(device=device, dtype=decoder_tokens.dtype)
        dec_cls = decoder_tokens[:, :1] + dec_pos[:, :1]
        vis_pos = dec_pos[:, 1:].expand(batch, -1, -1)[batch_range, unmasked_indices]
        visible_dec_with_cls = torch.cat((dec_cls, decoder_tokens[:, 1:] + vis_pos), dim=1)
        k_cur = self.num_gaussians if gaussian_prefix is None else int(gaussian_prefix)
        gaussian_state = self.decode_gaussian_prefix(
            visible_dec_with_cls,
            prefix_k=k_cur,
            gate_temp=gate_temp,
            hard_ste=hard_ste,
        )
        camera_parameters = img.new_zeros((batch, 3), dtype=torch.float32)
        cameras = self._camera_from_parameters(camera_parameters, focal_length)
        effective = self._effective_camera_parameters(camera_parameters)
        gaussian_state = dict(gaussian_state)
        gaussian_state.update(
            gt_patches=gt_patches,
            masked_indices=masked_indices,
            unmasked_indices=unmasked_indices,
            camera_parameters=camera_parameters,
            cameras=cameras,
            effective_camera_parameters=effective,
            camera_parameters_for_sup=effective,
            camera_parameters_for_equiv=effective,
            gaussian_stats={},
            wm_latent=None,
            scale_factor=torch.as_tensor(scale_factor, device=device),
        )
        return gaussian_state

    def render_vargmae_batch(
        self,
        gs: dict[str, torch.Tensor],
        *,
        focal_length: float = 560.0,
        cameras: torch.Tensor | None = None,
    ) -> torch.Tensor:
        focal_length = self._validate_focal_length(focal_length)
        if self.var_mode != "voxel":
            opacities = gs["opacities"] if "opacities" in gs else gs["eff_opacities"]
            return self.render_view_batch(
                gs["means"],
                gs["quats"],
                gs["scales"],
                opacities,
                gs["colors"],
                focal_length=focal_length,
                cameras=cameras,
            )
        images = []
        opacities = gs["opacities"] if "opacities" in gs else gs["eff_opacities"]
        fused = self.voxel_fusion.fuse_batch(
            gs["means"],
            gs["quats"],
            gs["scales"],
            opacities,
            gs["colors"],
        )
        for index, (means, quats, scales, opacities, colors) in enumerate(fused):
            rgb, _, _ = self.rasterize(
                means,
                quats,
                scales,
                opacities,
                colors,
                focal_length=focal_length,
                camera=None if cameras is None else cameras[index],
            )
            images.append(rgb[0].permute(2, 0, 1).float())
        # The dominant-quaternion selection is intentionally discrete.  Keep a
        # zero-valued autograd edge for the original quaternion predictions so
        # DDP(find_unused_parameters=False) still observes every head column in
        # the optional A3 path.
        return torch.stack(images) + gs["quats"].sum() * 0.0

    def infer_hard_clipped(
        self,
        gs: dict[str, torch.Tensor],
        *,
        focal_length: float = 560.0,
        threshold: float = 0.01,
    ) -> dict[str, object]:
        focal_length = self._validate_focal_length(focal_length)
        clipped = hard_clip_gaussians(gs, threshold=threshold, tier0_size=self.tier_sizes[0])
        images = []
        active = []
        for state in clipped:
            rgb, _, _ = self.rasterize(
                state["means"],
                state["quats"],
                state["scales"],
                state["opacities"],
                state["colors"],
                focal_length=focal_length,
            )
            images.append(rgb[0].permute(2, 0, 1).float())
            active.append(state["active_k"])
        return {
            "images": torch.stack(images),
            "gaussians": clipped,
            "active_k": torch.stack(active),
        }

    def forward(
        self,
        img,
        *,
        focal_length: float = 560.0,
        scale_factor: float = 1.0,
        loss_target: str = "masked",
        masking_ratio=None,
        rand_perm=None,
        return_state: bool = False,
        gaussian_prefix: int | None = None,
        gate_temp: float | None = None,
        hard_ste: bool | None = None,
    ):
        # Keep the base loss contract while replacing its state prediction.
        focal_length = self._validate_focal_length(focal_length)
        state = self.predict_view_state(
            img,
            focal_length=focal_length,
            scale_factor=scale_factor,
            masking_ratio=masking_ratio,
            rand_perm=rand_perm,
            gaussian_prefix=gaussian_prefix,
            gate_temp=gate_temp,
            hard_ste=hard_ste,
        )
        pred = self.render_vargmae_batch(state, focal_length=focal_length)
        metrics = self.compute_patch_mse_metrics(
            pred,
            state["gt_patches"],
            state["masked_indices"],
            state["unmasked_indices"],
            loss_target=loss_target,
        )
        if return_state:
            return metrics["loss"], state, metrics
        return metrics["loss"]


VarGMAE = VarGMAEPE2


def build_vargmae_model(**kwargs) -> VarGMAEPE2:
    return VarGMAEPE2(**kwargs)


__all__ = [
    "AnchorResidualGaussianHead",
    "BlockCausalTransformer",
    "DEFAULT_TIER_SIZES",
    "DifferentiableVoxelFusion",
    "VarGMAE",
    "VarGMAEPE2",
    "build_block_causal_mask",
    "build_vargmae_model",
    "compute_vargmae_losses",
    "hard_clip_gaussians",
]

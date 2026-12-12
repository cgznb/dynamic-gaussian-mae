"""PE2 CamDecouple-GMAE. Fixed 512 Gaussians, shared-photometry dual crops."""
from __future__ import annotations

import math
from typing import Callable

from einops import rearrange
import torch
from torch import nn
import torch.nn.functional as F

if __package__:
    from . import paper_exact_gmae as pe2
    from .sigreg import sigreg_loss
else:  # Standalone file loading by the PE2 evaluation suite.
    import importlib.util
    from pathlib import Path

    def _sibling(name):
        spec = importlib.util.spec_from_file_location(
            f"_camdecouple_{name}", Path(__file__).with_name(name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    pe2 = _sibling("paper_exact_gmae")
    sigreg_loss = _sibling("sigreg").sigreg_loss

CAMERA_VARIANTS = pe2.CAMERA_VARIANTS
CAMERA_DOF_MODES = ("fov_pp", "fov_pp_rot2")
DEFAULT_CAMERA_MAX_SHIFT = 1.5
DEFAULT_XVIEW_LOSS_WEIGHT = 0.10
DEFAULT_XVIEW_WARMUP_EPOCHS = 10.0
PRESETS = {
    "B1": dict(geo_to_sem_grad_scale=0.0, decoder_cam_modulation=False,
               ray_embed_enabled=False, canonical_mode="none", cam_sched_sample_epochs=0),
    "B2": dict(geo_to_sem_grad_scale=0.05, decoder_cam_modulation=True,
               ray_embed_enabled=True, canonical_mode="soft", cam_sched_sample_epochs=20),
}


class _GradScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.scale == 0.0:
            return torch.zeros_like(grad_output), None
        return grad_output * ctx.scale, None


def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 0.0:
        return x.detach()
    if scale == 1.0:
        return x
    return _GradScaleFn.apply(x, scale)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 0.01):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init_values)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class AsymmetricEncoderBlock(nn.Module):
    """后 4 层双流非对称编码块：语义流严格隔离，几何流单向只读语义 KV。"""

    def __init__(
        self,
        dim: int = 768,
        heads: int = 12,
        mlp_ratio: float = 4.0,
        geo_mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        layer_scale_init: float = 0.01,
        *,
        pe2_layer: nn.ModuleList | None = None,
    ):
        super().__init__()
        self.heads = heads
        self.dropout_p = float(dropout)
        # Reuse the *initialized* PE2 weights. Reinitializing a semantic or
        # decoder projection here would break equal-seed step-zero equivalence.
        if pe2_layer is None:
            if dim % heads:
                raise ValueError("dim must be divisible by heads")
            attn = pe2.Attention(dim, heads, dim // heads, dropout, qkv_bias)
            ff = pe2.FeedForward(dim, int(dim * mlp_ratio), dropout)
        else:
            attn, ff = pe2_layer
        self.head_dim = attn.dim_head
        self.norm1, self.to_qkv, self.to_out = attn.norm, attn.to_qkv, attn.to_out
        self.norm2, self.mlp = ff.net[0], ff.net[1:]
        inner = self.head_dim * heads
        self.geo_norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.geo_qkv = nn.Linear(dim, inner * 3, bias=qkv_bias)
        self.geo_out = nn.Linear(inner, dim)
        self.geo_ls1 = LayerScale(dim, layer_scale_init)
        self.geo_norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.geo_mlp = nn.Sequential(
            nn.Linear(dim, int(dim * geo_mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * geo_mlp_ratio), dim),
        )
        self.geo_ls2 = LayerScale(dim, layer_scale_init)

    def forward(
        self,
        x_sem: torch.Tensor,           # [B, 1+N_vis, 768]
        x_geo: torch.Tensor | None,   # None for pure semantic extraction
        geo_to_sem_grad_scale: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # 语义流：严格内部自注意（绝不读取 x_geo）
        sem_h = self.norm1(x_sem)
        qs, ks, vs = self.to_qkv(sem_h).chunk(3, dim=-1)
        qs = rearrange(qs, "b n (h d) -> b h n d", h=self.heads)
        ks = rearrange(ks, "b n (h d) -> b h n d", h=self.heads)
        vs = rearrange(vs, "b n (h d) -> b h n d", h=self.heads)
        sem_attn = F.scaled_dot_product_attention(
            qs, ks, vs, dropout_p=self.dropout_p if self.training else 0.0
        )
        sem_attn = rearrange(sem_attn, "b h n d -> b n (h d)")
        x_sem = x_sem + self.to_out(sem_attn)
        x_sem = x_sem + self.mlp(self.norm2(x_sem))
        if x_geo is None:
            return x_sem, None

        # 几何流：查询 [x_geo, GradScale(x_sem)]
        geo_h = self.geo_norm1(x_geo)
        qg, kg, vg = self.geo_qkv(geo_h).chunk(3, dim=-1)
        qg = rearrange(qg, "b n (h d) -> b h n d", h=self.heads)
        kg = rearrange(kg, "b n (h d) -> b h n d", h=self.heads)
        vg = rearrange(vg, "b n (h d) -> b h n d", h=self.heads)

        ks_vis = grad_scale(ks, geo_to_sem_grad_scale)
        vs_vis = grad_scale(vs, geo_to_sem_grad_scale)
        k_all = torch.cat([kg, ks_vis], dim=2)  # [B, H, 5 + 1 + N_vis, D]
        v_all = torch.cat([vg, vs_vis], dim=2)
        geo_attn = F.scaled_dot_product_attention(
            qg, k_all, v_all, dropout_p=self.dropout_p if self.training else 0.0
        )
        geo_attn = rearrange(geo_attn, "b h n d -> b n (h d)")
        x_geo = x_geo + self.geo_ls1(self.geo_out(geo_attn))
        x_geo = x_geo + self.geo_ls2(self.geo_mlp(self.geo_norm2(x_geo)))
        return x_sem, x_geo


class IterativeCrossAttnCameraHead(nn.Module):
    """修复单图 N=1 退化的迭代 Cross-Attention 相机精修头。"""

    def __init__(
        self,
        enc_dim: int = 768,
        cam_dim: int = 384,
        heads: int = 6,
        iterations: int = 3,
        num_params: int = 3,
        layer_scale_init: float = 0.01,
    ):
        super().__init__()
        self.iterations = int(iterations)
        self.num_params = int(num_params)
        if cam_dim % heads or iterations != 3 or num_params not in (3, 5):
            raise ValueError("Expected three rounds, 3/5 DoF, and cam_dim divisible by heads")
        self.heads = heads
        self.head_dim = cam_dim // heads

        # 输入投影：几何查询 [B, 5, 768] 与多层视觉上下文 [B, N_vis, 1536 + 2]
        self.geo_proj = nn.Sequential(nn.LayerNorm(enc_dim, eps=1e-6), nn.Linear(enc_dim, cam_dim))
        self.ctx_proj = nn.Sequential(nn.LayerNorm(2 * enc_dim + 2, eps=1e-6), nn.Linear(2 * enc_dim + 2, cam_dim))

        # 迭代条件嵌入 + 零初始化 AdaLN-Zero
        self.empty_cam_emb = nn.Parameter(torch.zeros(1, 1, cam_dim))
        self.embed_cam = nn.Sequential(
            nn.Linear(num_params, cam_dim),
            nn.SiLU(),
            nn.Linear(cam_dim, cam_dim),
        )
        self.adaln_norm = nn.LayerNorm(cam_dim, elementwise_affine=False, eps=1e-6)
        self.adaln_mod = nn.Sequential(nn.SiLU(), nn.Linear(cam_dim, 3 * cam_dim))
        nn.init.zeros_(self.adaln_mod[-1].weight)
        nn.init.zeros_(self.adaln_mod[-1].bias)

        # 权重共享的 5-token Self-Attn + Visual Cross-Attn
        self.self_norm = nn.LayerNorm(cam_dim, eps=1e-6)
        self.self_qkv = nn.Linear(cam_dim, 3 * cam_dim)
        self.self_out = nn.Linear(cam_dim, cam_dim)
        self.self_ls = LayerScale(cam_dim, layer_scale_init)

        self.cross_q_norm = nn.LayerNorm(cam_dim, eps=1e-6)
        self.cross_kv_norm = nn.LayerNorm(cam_dim, eps=1e-6)
        self.cross_q = nn.Linear(cam_dim, cam_dim)
        self.cross_kv = nn.Linear(cam_dim, 2 * cam_dim)
        self.cross_out = nn.Linear(cam_dim, cam_dim)
        self.cross_ls = LayerScale(cam_dim, layer_scale_init)

        self.ffn_norm = nn.LayerNorm(cam_dim, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(cam_dim, cam_dim * 4), nn.GELU(), nn.Linear(cam_dim * 4, cam_dim))
        self.ffn_ls = LayerScale(cam_dim, layer_scale_init)

        # 末层零初始化增量回归头
        self.out_norm = nn.LayerNorm(cam_dim, eps=1e-6)
        self.delta_head = nn.Sequential(
            nn.Linear(cam_dim, cam_dim // 2),
            nn.GELU(),
            nn.Linear(cam_dim // 2, num_params),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def _self_attn(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.self_qkv(self.self_norm(x)).chunk(3, dim=-1)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.self_out(rearrange(o, "b h n d -> b n (h d)"))

    def _cross_attn(self, q_in: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        q = rearrange(self.cross_q(self.cross_q_norm(q_in)), "b n (h d) -> b h n d", h=self.heads)
        k, v = self.cross_kv(self.cross_kv_norm(ctx)).chunk(2, dim=-1)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.cross_out(rearrange(o, "b h n d -> b n (h d)"))

    def forward(
        self,
        x_geo: torch.Tensor,          # [B, 5, 768]
        vis_l8: torch.Tensor,         # [B, N_vis, 768] (已过 grad_scale)
        vis_l12: torch.Tensor,        # [B, N_vis, 768] (已过 grad_scale)
        vis_xy_norm: torch.Tensor,    # [B, N_vis, 2] ∈ [-1, 1]
    ) -> list[torch.Tensor]:
        if x_geo.shape[1] != 5:
            raise ValueError("Expected one camera and four register tokens")
        q_base = self.geo_proj(x_geo)  # [B, 5, 384]
        ctx = self.ctx_proj(torch.cat([vis_l8, vis_l12, vis_xy_norm.to(vis_l8.dtype)], dim=-1))

        preds: list[torch.Tensor] = []
        pred: torch.Tensor | None = None
        h = q_base
        for _ in range(self.iterations):
            if pred is None:
                cond = self.empty_cam_emb.expand(h.shape[0], 1, -1).to(dtype=h.dtype)
            else:
                cond = self.embed_cam(pred.detach().to(dtype=h.dtype)).unsqueeze(1)
            shift, scale, gate = self.adaln_mod(cond).chunk(3, dim=-1)
            h_mod = self.adaln_norm(h) * (1.0 + scale) + shift
            h = h + (1.0 + gate) * self.self_ls(self._self_attn(h_mod))
            h = h + self.cross_ls(self._cross_attn(h, ctx))
            h = h + self.ffn_ls(self.ffn(self.ffn_norm(h)))
            delta = self.delta_head(self.out_norm(h[:, 0])).float()  # 仅由第 0 号 cam_token 回归
            pred = delta if pred is None else (pred + delta)
            preds.append(pred)
        return preds


def decode_bounded_fov_camera(
    raw_cam: torch.Tensor,          # [B, 3] or [B, 5]
    base_focal: float = 560.0,
    image_width: int = 224,
    fov_min_deg: float = 10.0,
    fov_max_deg: float = 110.0,
    max_shift: float = DEFAULT_CAMERA_MAX_SHIFT,
    camera_dof_mode: str | None = None,
) -> dict[str, torch.Tensor]:
    """将零初始化 raw_cam 映射为物理有界相机参数，同时输出等价的 log_f 供等变/SIGReg 使用。"""
    if raw_cam.ndim != 2 or raw_cam.shape[-1] not in (3, 5):
        raise ValueError("raw_cam must have shape [B, 3] or [B, 5]")
    expected = "fov_pp" if raw_cam.shape[-1] == 3 else "fov_pp_rot2"
    if camera_dof_mode is not None and camera_dof_mode != expected:
        raise ValueError(f"Expected {expected} for this prediction width")
    if base_focal <= 0 or image_width <= 0 or max_shift < 0:
        raise ValueError("Invalid base focal, image width or principal-point bound")
    raw = raw_cam.float()
    fov_min = math.radians(fov_min_deg)
    fov_max = math.radians(fov_max_deg)
    fov0 = 2.0 * math.atan((image_width / 2.0) / float(base_focal))
    if not 0 < fov_min < fov0 < fov_max < math.pi:
        raise ValueError("The base focal must lie inside the FoV range for this image width")
    p0 = (fov0 - fov_min) / (fov_max - fov_min)
    logit0 = math.log(p0 / (1.0 - p0))

    # Round once to fp32. This keeps f(0) exactly 560 without a zero-gradient
    # torch.where branch at the only operating point seen on the first step.
    fov = fov_min + (fov_max - fov_min) * torch.sigmoid(logit0 + raw[:, 0].double())
    focal = ((image_width / 2.0) / torch.tan(0.5 * fov)).float()
    log_f_delta = torch.log(focal / float(base_focal))

    px = max_shift * torch.tanh(raw[:, 1] / max_shift) if max_shift > 0 else raw[:, 1]
    py = max_shift * torch.tanh(raw[:, 2] / max_shift) if max_shift > 0 else raw[:, 2]

    out = dict(
        focal=focal,
        fov=fov.float(),
        cameras=torch.stack([focal, px, py], dim=-1),          # [B, 3] 供 rasterize
        effective=torch.stack([log_f_delta, px, py], dim=-1),  # [B, 3] 供 equiv & SIGReg
    )
    if raw.shape[-1] >= 5:
        pitch = (math.pi / 6.0) * torch.tanh(raw[:, 3])
        roll = (math.pi / 6.0) * torch.tanh(raw[:, 4])
        cp, sp = pitch.cos(), pitch.sin()
        cr, sr = roll.cos(), roll.sin()
        zero, one = torch.zeros_like(cp), torch.ones_like(cp)
        rx = torch.stack([
            torch.stack([one, zero, zero], -1),
            torch.stack([zero, cp, -sp], -1),
            torch.stack([zero, sp, cp], -1),
        ], -2)
        rz = torch.stack([
            torch.stack([cr, -sr, zero], -1),
            torch.stack([sr, cr, zero], -1),
            torch.stack([zero, zero, one], -1),
        ], -2)
        out["rotmat"] = (rz.unsqueeze(-1) * rx.unsqueeze(-3)).sum(-2)  # Rz @ Rx in fp32
        out["pitch"], out["roll"] = pitch, roll
    return out


class RayConditionedPatchEmbed(nn.Module):
    """零初始化 2 阶球谐相机射线嵌入（9D -> 512D），注入可见 Decoder Patch。"""

    def __init__(self, decoder_dim: int = 512):
        super().__init__()
        self.proj = nn.Linear(9, decoder_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @staticmethod
    def _sh2(d: torch.Tensor) -> torch.Tensor:
        x, y, z = d.unbind(-1)
        return torch.stack([
            torch.ones_like(x),
            x, y, z,
            x * y, y * z, 3.0 * z * z - 1.0, x * z, x * x - y * y,
        ], dim=-1)  # [B, N_vis, 9]

    def forward(
        self,
        vis_xy_px: torch.Tensor,    # [B, N_vis, 2], 像素中心坐标 (u, v)
        cameras: torch.Tensor,      # [B, 3]: (focal, px_norm, py_norm)
        image_size: tuple[int, int] = (224, 224),
    ) -> torch.Tensor:
        h, w = image_size
        focal, px, py = cameras.float().unbind(-1)  # [B]
        cx = (w * 0.5) + px * (w * 0.5)
        cy = (h * 0.5) + py * (h * 0.5)
        rx = (vis_xy_px[..., 0] - cx[:, None]) / focal[:, None].clamp_min(1.0)
        ry = (vis_xy_px[..., 1] - cy[:, None]) / focal[:, None].clamp_min(1.0)
        rz = torch.ones_like(rx)
        rays = F.normalize(torch.stack([rx, ry, rz], dim=-1), dim=-1, eps=1e-6)
        return self.proj(self._sh2(rays))


class CameraModulatedDecoderBlock(nn.Module):
    """带零初始化 Camera AdaLN-Zero 调制的解码层；预留 attn_mask 供后续零冲突融合方向一。"""

    def __init__(
        self,
        dim: int = 512,
        heads: int = 16,
        dim_head: int = 32,
        mlp_dim: int = 2048,
        dropout: float = 0.0,
        qkv_bias: bool = True,
        *,
        pe2_layer: nn.ModuleList | None = None,
    ):
        super().__init__()
        self.heads = heads
        self.dropout_p = float(dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        if pe2_layer is None:
            attn = pe2.Attention(dim, heads, dim_head, dropout, qkv_bias)
            ff = pe2.FeedForward(dim, mlp_dim, dropout)
        else:
            attn, ff = pe2_layer
        self.to_qkv, self.to_out, self.mlp = attn.to_qkv, attn.to_out, ff.net[1:]

        # 6 路零初始化 AdaLN-Zero: (s_sa, b_sa, g_sa, s_mlp, b_mlp, g_mlp)
        self.cam_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.cam_mod[-1].weight)
        nn.init.zeros_(self.cam_mod[-1].bias)

    def forward(
        self,
        x: torch.Tensor,                  # [B, V + K, 512]
        cam_cond: torch.Tensor,           # [B, 1, 512]
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        s_sa, b_sa, g_sa, s_mlp, b_mlp, g_mlp = self.cam_mod(cam_cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + s_sa) + b_sa
        q, k, v = self.to_qkv(h).chunk(3, dim=-1)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0
        )
        attn_out = self.to_out(rearrange(attn_out, "b h n d -> b n (h d)"))
        x = x + (1.0 + g_sa) * attn_out

        h2 = self.norm2(x) * (1.0 + s_mlp) + b_mlp
        x = x + (1.0 + g_mlp) * self.mlp(h2)
        return x


class _AsymmetricEncoder(nn.Module):
    """Keep the first eight PE2 modules intact and the final PE2 LayerNorm."""

    def __init__(self, trunk, dim, layer_scale_init):
        super().__init__()
        self.layers, self.norm = trunk.layers, trunk.norm
        for i in range(8, 12):
            attn = self.layers[i][0]
            self.layers[i] = AsymmetricEncoderBlock(
                dim, attn.heads, dropout=attn.dropout_p, qkv_bias=attn.to_qkv.bias is not None,
                layer_scale_init=layer_scale_init, pe2_layer=self.layers[i])

    def forward(self, tokens, geo_tokens=None, gamma=0.0):
        for i in range(8):
            attn, ff = self.layers[i]
            tokens = attn(tokens) + tokens
            tokens = ff(tokens) + tokens
        vis_l8 = tokens[:, 1:]
        geo = None if geo_tokens is None else geo_tokens.expand(len(tokens), -1, -1)
        for i in range(8, 12):
            tokens, geo = self.layers[i](tokens, geo, gamma)
        encoded = self.norm(tokens)
        if geo is None:
            return encoded
        # The direct L8 and L12 reads must obey the same firewall as the K/V reads.
        return encoded, geo, grad_scale(vis_l8, gamma), grad_scale(encoded[:, 1:], gamma)


class _CameraDecoder(nn.Module):
    def __init__(self, trunk, dim):
        super().__init__()
        self.norm = trunk.norm
        self.layers = nn.ModuleList([
            CameraModulatedDecoderBlock(dim, layer[0].heads, layer[0].dim_head,
                                        dropout=layer[0].dropout_p, pe2_layer=layer)
            for layer in trunk.layers
        ])

    def forward(self, x, cam_cond, attn_mask: torch.Tensor | None = None):
        for layer in self.layers:
            x = layer(x, cam_cond, attn_mask=attn_mask)
        return self.norm(x)


def dyntanh(residual: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    return tau * torch.tanh(residual.abs() / tau)


def camera_schedule_probability(epoch: float, epochs: float, training: bool) -> float:
    if not training or epochs <= 0:
        return 0.0
    return 0.8 * max(0.0, 1.0 - max(float(epoch), 0.0) / epochs)


def xview_weight_at_epoch(epoch_fraction: float, weight: float, warmup_epochs: float) -> float:
    """Ramp the cross-view loss independently of LR and camera sampling."""
    if warmup_epochs == 0:
        return weight
    return weight * min(1.0, max(0.0, epoch_fraction / warmup_epochs))


def _oracle_camera(camera_a, meta):
    alpha = meta["alpha_a2b"][:, None]
    zero = torch.zeros_like(meta["beta_x_a2b"])
    beta = torch.stack((zero, meta["beta_x_a2b"], meta["beta_y_a2b"]), -1)
    # The relative camera is exact even where a tight crop exceeds the learned bounds.
    return camera_a.detach() * alpha + beta


def _equivariance(ea, eb, meta, direction):
    """[iterations, batch, 3] in log-focal and normalized principal-point units."""
    alpha = meta["alpha_" + direction]
    beta = torch.stack((meta["beta_x_" + direction], meta["beta_y_" + direction]), -1)
    rf = eb[..., 0] - ea[..., 0] - alpha.log()
    rs = eb[..., 1:] - alpha[:, None] * ea[..., 1:] - beta
    return dyntanh(rf).mean(1) + dyntanh(rs).mean((1, 2)), rf[-1], rs[-1]


class CamDecoupleGMAE(pe2.PaperExactGMAEBase):
    """PE2 semantic encoder with an isolated five-token geometry branch."""

    def __init__(self, preset: str = "B2", *, geo_to_sem_grad_scale: float | None = None,
                 decoder_cam_modulation: bool | None = None, ray_embed_enabled: bool | None = None,
                 canonical_mode: str | None = None, cam_sched_sample_epochs: float | None = None,
                 camera_max_shift: float = DEFAULT_CAMERA_MAX_SHIFT,
                 xview_loss_weight: float = DEFAULT_XVIEW_LOSS_WEIGHT,
                 xview_warmup_epochs: float = DEFAULT_XVIEW_WARMUP_EPOCHS,
                 camera_dof_mode: str = "fov_pp", camera_dim: int = 384, camera_heads: int = 6,
                 camera_iterations: int = 3, camera_layer_scale_init: float = 0.01, **kwargs):
        if preset not in PRESETS or camera_dof_mode not in CAMERA_DOF_MODES:
            raise ValueError("Expected B1/B2 with fov_pp or fov_pp_rot2")
        if (kwargs.get("encoder_depth", 12), kwargs.get("decoder_depth", 8),
                kwargs.get("num_gaussians", 512)) != (12, 8, 512):
            raise ValueError("CamDecouple requires 12 encoder layers, 8 decoder layers and 512 Gaussians")
        config = PRESETS[preset]
        if canonical_mode is None:
            canonical_mode = config["canonical_mode"]
        if not 0 <= xview_warmup_epochs < math.inf or not 0 <= xview_loss_weight < math.inf:
            raise ValueError("Cross-view warmup and loss weight must be finite and nonnegative")
        super().__init__(canonical_mode=canonical_mode, camera_max_shift=camera_max_shift, **kwargs)
        self.xview_loss_weight = float(xview_loss_weight)
        self.xview_warmup_epochs = float(xview_warmup_epochs)
        self.preset = self.camera_variant = preset
        self.camera_dof_mode = camera_dof_mode
        self.geo_to_sem_grad_scale = (config["geo_to_sem_grad_scale"] if geo_to_sem_grad_scale is None
                                      else float(geo_to_sem_grad_scale))
        self.cam_sched_sample_epochs = (config["cam_sched_sample_epochs"] if cam_sched_sample_epochs is None
                                        else float(cam_sched_sample_epochs))
        self.decoder_cam_modulation = (config["decoder_cam_modulation"] if decoder_cam_modulation is None
                                       else decoder_cam_modulation)
        self.ray_embed_enabled = config["ray_embed_enabled"] if ray_embed_enabled is None else ray_embed_enabled
        if not 0 <= self.geo_to_sem_grad_scale <= 1 or not 0 <= self.cam_sched_sample_epochs < math.inf:
            raise ValueError("Invalid gradient scale or scheduled sampling duration")
        self.encoder = _AsymmetricEncoder(self.encoder, self.encoder_dim, camera_layer_scale_init)
        self.cam_token = nn.Parameter(torch.empty(1, 1, self.encoder_dim))
        self.cam_register_tokens = nn.Parameter(torch.empty(1, 4, self.encoder_dim))
        nn.init.normal_(self.cam_token, std=1e-6)
        nn.init.normal_(self.cam_register_tokens, std=1e-6)
        self.cam_head = IterativeCrossAttnCameraHead(
            self.encoder_dim, camera_dim, camera_heads, camera_iterations,
            3 if camera_dof_mode == "fov_pp" else 5, camera_layer_scale_init)
        self.ray_embed = RayConditionedPatchEmbed(self.decoder_dim) if self.ray_embed_enabled else None
        self.cam_cond_embed = None
        if self.decoder_cam_modulation:
            d = self.decoder_dim
            self.cam_cond_embed = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
            self.decoder = _CameraDecoder(self.decoder, d)
        # Index with the actual unmasked patch IDs after PE2 random shuffling.
        ph, pw = self.patch_size
        y, x = torch.meshgrid(torch.arange(self.grid_size[0]), torch.arange(self.grid_size[1]),
                              indexing="ij")
        xy_px = torch.stack(((x + 0.5) * pw, (y + 0.5) * ph), -1).reshape(-1, 2)
        self.register_buffer("patch_xy_px", xy_px, persistent=False)
        self.register_buffer("patch_xy_norm", xy_px / xy_px.new_tensor(self.image_size[::-1]) * 2 - 1,
                             persistent=False)

    @property
    def encoder_layers(self):
        return self.encoder.layers

    def _encode_camera(self, img, focal_length, masking_ratio, rand_perm):
        tokens, patches, masked, visible = self._visible_inputs(
            img, masking_ratio=masking_ratio, rand_perm=rand_perm)
        queries = torch.cat((self.cam_token, self.cam_register_tokens), dim=1)
        encoded, geo, vis_l8, vis_l12 = self.encoder(tokens, queries, self.geo_to_sem_grad_scale)
        preds = self.cam_head(geo, vis_l8, vis_l12, self.patch_xy_norm[visible])
        decoded = decode_bounded_fov_camera(
            torch.cat(preds), focal_length, self.image_size[1], max_shift=self.camera_max_shift,
            camera_dof_mode=self.camera_dof_mode)
        effective = decoded["effective"].reshape(len(preds), len(img), 3)
        rotmat = decoded.get("rotmat")
        return dict(gt_patches=patches, masked_indices=masked, unmasked_indices=visible,
                    encoded_tokens=encoded, camera_predictions=preds, camera_parameters=preds[-1],
                    cameras=decoded["cameras"][-len(img):], fov=decoded["fov"][-len(img):],
                    rotmat=None if rotmat is None else rotmat[-len(img):],
                    effective_iterations=effective, effective_camera_parameters=effective[-1])

    def _decode_view(self, state, focal_length, scale_factor, cameras):
        state["conditioning_cameras"] = cameras
        visible = state["unmasked_indices"]
        dec = self.enc_to_dec(state["encoded_tokens"])
        pos = self.decoder_pos_embed.to(dtype=dec.dtype)
        dec_cls = dec[:, :1] + pos[:, :1]
        dec_vis = dec[:, 1:] + pos[0, 1:][visible]
        if self.ray_embed is not None:
            rays = self.ray_embed(self.patch_xy_px[visible], cameras, self.image_size)
            dec_vis = dec_vis + rays.to(dec.dtype)
        gs = self.gaussian_tokens
        if self.gaussian_pos_emb is not None:
            gs = gs + self.gaussian_pos_emb
        seq = torch.cat((dec_cls, dec_vis, gs.expand(len(dec), -1, -1).to(dec.dtype)), 1)
        if self.cam_cond_embed is not None:
            cond = torch.cat(((cameras[:, :1] / focal_length).log(), cameras[:, 1:]), -1)
            decoded = self.decoder(seq, self.cam_cond_embed(cond).unsqueeze(1))
        else:
            decoded = self.decoder(seq)
        params = self.to_gaussians(decoded[:, dec.shape[1]:])
        means, quats, scales, opacities, colors, stats = self.decode_gaussian_params(
            params.float(), scale_factor, return_stats=True)
        state.update(means=means, quats=quats, scales=scales, opacities=opacities,
                     colors=colors, gaussian_stats=stats)
        return state

    def predict_view_state(self, img, *, focal_length=560.0, scale_factor=1.0,
                           masking_ratio=None, rand_perm=None):
        state = self._encode_camera(img, focal_length, masking_ratio, rand_perm)
        return self._decode_view(state, focal_length, scale_factor, state["cameras"])

    @pe2.compiler_disable(recursive=True)
    def rasterize(self, means, quats, scales, opacities, colors, focal_length=560.0,
                  camera=None, dtype=torch.float32, *, rotmat=None):
        """Fold R, z translation, principal-point shear and zoom into the cloud.

        Use scalar FP32 products (no TF32 3x3 products) for both [N,3] and
        [B,N,3]. gsplat sees a constant identity view and constant base K.
        """
        device, input_dtype = means.device, means.dtype
        height, width = self.image_size
        batch_shape = means.shape[:-2]
        with torch.autocast(device_type=device.type, enabled=False):
            means_f = means.float()
            rs = pe2.quat_to_rotmat(quats.float()) * scales.float().unsqueeze(-2)
            if rotmat is not None:
                rotation = rotmat.float().unsqueeze(-3)
                means_f = (rotation * means_f.unsqueeze(-2)).sum(-1)
                rs = (rotation.unsqueeze(-1) * rs.unsqueeze(-3)).sum(-2)
            base = float(focal_length)
            cx, cy = width / 2.0, height / 2.0
            if camera is None:
                camera = means_f.new_tensor([base, 0.0, 0.0]).expand(*batch_shape, 3)
            focal, px, py = camera.float().unbind(-1)
            sx, sy = cx * px / focal, cy * py / focal
            inv_zoom = 1.0 / (focal / base)
            x, y, z = means_f.unbind(-1)
            z = z + self.camera_z
            p_cam = torch.stack((x + sx[..., None] * z, y + sy[..., None] * z,
                                 z * inv_zoom[..., None]), -1)
            row_x, row_y, row_z = rs.unbind(-2)
            mrs = torch.stack((row_x + sx[..., None, None] * row_z,
                               row_y + sy[..., None, None] * row_z,
                               row_z * inv_zoom[..., None, None]), -2)
            left, right = mrs.unsqueeze(-2), mrs.unsqueeze(-3)
            if device.type == "cuda":
                # Match the PE2 accumulator order in the 3x3 covariance product.
                covars = torch.addcmul(
                    torch.addcmul(left[..., 0] * right[..., 0], left[..., 1], right[..., 1]),
                    left[..., 2], right[..., 2])
            else:
                covars = (left * right).sum(-1)
            k = means_f.new_tensor([[base, 0, cx], [0, base, cy], [0, 0, 1]])
            ks = k.expand(*batch_shape, 1, 3, 3).contiguous()
            view = torch.eye(4, device=device, dtype=torch.float32).expand(*batch_shape, 1, 4, 4).clone()
            assert not view.requires_grad and not ks.requires_grad
            rasterizer = self._custom_rasterizer_fn or pe2._default_gsplat_rasterizer()
            rgb, alpha, metadata = rasterizer(
                p_cam, None, None, opacities.float(), colors.float(), view, ks,
                width, height, covars=covars, camera_model="pinhole", rasterize_mode="classic",
                packed=False, backgrounds=means_f.new_ones((*batch_shape, 1, 3)))
        return rgb.to(input_dtype), alpha.to(input_dtype), metadata

    def render_view_batch(self, means, quats, scales, opacities, colors, *,
                          focal_length=560.0, cameras=None, rotmat=None):
        gs = (means, quats, scales, opacities, colors)
        if self.batched_rasterize:
            rgb, _, _ = self.rasterize(*gs, focal_length=focal_length, camera=cameras, rotmat=rotmat)
            return rgb[:, 0].permute(0, 3, 1, 2).float()
        images = []
        for i in range(len(means)):
            rgb, _, _ = self.rasterize(*(g[i] for g in gs), focal_length=focal_length,
                                       camera=None if cameras is None else cameras[i],
                                       rotmat=None if rotmat is None else rotmat[i])
            images.append(rgb[0].permute(2, 0, 1).float())
        return torch.stack(images)

    render_gaussians_batch = render_view_batch

    def _render_state(self, state, focal_length, cameras=None, detach=False, *, target=None):
        gs = [state[k] for k in ("means", "quats", "scales", "opacities", "colors")]
        if detach:
            gs = [g.detach() for g in gs]
        view = state if target is None else target
        if cameras is None:
            cameras = view["conditioning_cameras"]
        return self.render_view_batch(*gs, focal_length=focal_length, cameras=cameras,
                                      rotmat=view.get("conditioning_rotmat", view["rotmat"]))

    def _metrics(self, pred, state, loss_target, loss_reduction):
        return self.compute_patch_mse_metrics(pred, state["gt_patches"], state["masked_indices"],
                                              state["unmasked_indices"], loss_target, loss_reduction)

    def _canonical_loss(self, state, cfg):
        if self.canonical_mode == "none":
            return state["means"].new_zeros(())
        return self.compute_canonical_prior_loss(state["gaussian_stats"], **(cfg or {}))[0]

    def forward(self, img, focal_length=560.0, scale_factor=1.0, loss_target="masked",
                loss_reduction="mean", masking_ratio=None, rand_perm=None, return_imgs=False,
                return_mask=False, return_aux=False, canonical_loss_cfg=None, img_b=None,
                crop_meta=None, dual_cfg=None, epoch=None):
        if img_b is not None:
            return self.forward_dual_crop(
                img, img_b, crop_meta, focal_length=focal_length, scale_factor=scale_factor,
                loss_target=loss_target, loss_reduction=loss_reduction, masking_ratio=masking_ratio,
                rand_perm=rand_perm, dual_cfg=dual_cfg, canonical_loss_cfg=canonical_loss_cfg,
                epoch=epoch)
        state = self.predict_view_state(img, focal_length=focal_length, scale_factor=scale_factor,
                                        masking_ratio=masking_ratio, rand_perm=rand_perm)
        pred = self._render_state(state, focal_length)
        metrics = self._metrics(pred, state, loss_target, loss_reduction)
        canon = self._canonical_loss(state, canonical_loss_cfg)
        loss = metrics["loss"] + canon
        aux = self._aux_from_state(state, metrics)
        aux.update(loss_target=loss_target, canonical_loss=canon.detach())
        if return_imgs:
            result = (loss, pred.to(img.dtype), state["means"], state["colors"])
            if return_mask:
                mask = torch.zeros(len(img), self.num_patches, device=img.device, dtype=torch.bool)
                mask.scatter_(1, state["masked_indices"], True)
                mask = mask.reshape(len(img), 1, *self.grid_size)
                mask = mask.repeat_interleave(self.patch_size[0], 2).repeat_interleave(self.patch_size[1], 3)
                result = (*result, mask)
            return (*result, aux) if return_aux else result
        return (loss, aux) if return_aux else loss

    def forward_dual_crop(self, img_a, img_b, crop_meta, *, focal_length=560.0,
                          scale_factor=1.0, loss_target="masked", loss_reduction="mean",
                          masking_ratio=None, rand_perm=None, dual_cfg=None,
                          canonical_loss_cfg=None, epoch=None):
        """Use a single per-pair oracle draw for B conditioning and every B-target render."""
        cfg = dual_cfg or {}
        if crop_meta is None or img_a.shape != img_b.shape:
            raise ValueError("Dual crops require aligned image batches and crop metadata")
        meta = {k: v.to(img_a.device) for k, v in crop_meta.items()}
        pa, pb = rand_perm if isinstance(rand_perm, (tuple, list)) else (rand_perm, rand_perm)
        a = self._encode_camera(img_a, focal_length, masking_ratio, pa)
        b = self._encode_camera(img_b, focal_length, masking_ratio, pb)
        if epoch is None:
            epoch = cfg.get("epoch", 0.0)
        prob = camera_schedule_probability(epoch, self.cam_sched_sample_epochs, self.training)
        cb = b["cameras"]
        oracle = torch.zeros_like(cb[:, :1], dtype=torch.bool)
        if prob > 0:
            oracle = torch.rand(len(cb), 1, device=cb.device) < prob
            cb = torch.where(oracle, _oracle_camera(a["cameras"], meta), cb)
            if b["rotmat"] is not None:
                # Cropping the same source frame preserves orientation.
                b["conditioning_rotmat"] = torch.where(
                    oracle[..., None], a["rotmat"].detach(), b["rotmat"])
        self._decode_view(a, focal_length, scale_factor, a["cameras"])
        self._decode_view(b, focal_length, scale_factor, cb)
        ma = self._metrics(self._render_state(a, focal_length), a, loss_target, loss_reduction)
        mb = self._metrics(self._render_state(b, focal_length), b, loss_target, loss_reduction)
        metrics = {k: (ma[k] + mb[k]) * 0.5 for k in ma}
        detach = cfg.get("xview_detach_gaussians", True)
        a2b = self._render_state(a, focal_length, target=b, detach=detach)
        xview = self._overlap_mse(a2b, img_b, meta["box_in_b"])

        # Never substitute oracle values in supervision or in the camera statistic.
        ea, eb = a["effective_iterations"], b["effective_iterations"]
        terms, rf, rs = _equivariance(ea, eb, meta, "a2b")
        if cfg.get("dual_crop_symmetric", True):
            b2a = self._render_state(b, focal_length, target=a, detach=detach)
            xview = (xview + self._overlap_mse(b2a, img_a, meta["box_in_a"])) * 0.5
            terms = (terms + _equivariance(eb, ea, meta, "b2a")[0]) * 0.5
        equiv = (terms * terms.new_tensor([0.25, 0.5, 1.0])).sum() / 1.75
        cam_all = torch.cat((ea[-1], eb[-1]))
        shift_std = float(cfg.get("cam_sigreg_shift_std", 0.15))
        sigma = cam_all.new_tensor([cfg.get("cam_sigreg_focal_std", 0.20), shift_std, shift_std])
        cam_sigreg = sigreg_loss(
            cam_all / sigma, num_slices=int(cfg.get("cam_sigreg_slices", 64)),
            num_knots=int(cfg.get("sigreg_knots", 17)), t_max=float(cfg.get("sigreg_tmax", 3.0)),
            sync_ddp=bool(cfg.get("sync_ddp", self.training)))
        canon = 0.5 * (self._canonical_loss(a, canonical_loss_cfg) + self._canonical_loss(b, canonical_loss_cfg))
        # loss_configs supplies the effective weight. Only schedule it here for direct calls.
        xview_weight = cfg.get("xview_loss_weight")
        if xview_weight is None:
            xview_weight = xview_weight_at_epoch(epoch, self.xview_loss_weight, self.xview_warmup_epochs)
        loss = (metrics["loss"] + xview_weight * xview
                + cfg.get("equiv_loss_weight", 0.05) * equiv
                + cfg.get("cam_sigreg_weight", 0.02) * cam_sigreg + canon)
        aux = self._aux_from_state(a, metrics)
        # Keep the camera losses differentiable for the isolated firewall audit.
        aux.update(loss_target=loss_target, xview_mse=xview, canonical_loss=canon.detach(),
                   xview_loss_weight=xview.new_tensor(xview_weight),
                   equiv_per_iter=terms.detach(), equiv_loss=equiv, cam_sigreg_loss=cam_sigreg,
                   dual_logf_mae=rf.abs().mean().detach(), dual_shift_mae=rs.abs().mean().detach(),
                   dual_logf_delta=(eb[-1, :, 0] - ea[-1, :, 0]).detach(),
                   dual_logf_target=meta["alpha_a2b"].log().detach(), camera_b=b["cameras"].detach(),
                   effective_camera_parameters_b=eb[-1].detach(), conditioning_camera_b=cb.detach(),
                   cam_sched_prob=cb.new_tensor(prob), cam_oracle_fraction=oracle.float().mean(),
                   cam_oracle_mask=oracle[:, 0])
        return loss, aux


def build_paper_exact_gmae_model(variant: str, model_config: dict, camera_config: dict | None = None,
                                 *, init_seed: int | None = None,
                                 rasterizer_fn: Callable | None = None) -> CamDecoupleGMAE:
    """Build from a PE2-shaped checkpoint config without changing the caller's RNG."""
    kwargs = {**model_config, **(camera_config or {})}
    if rasterizer_fn is not None:
        kwargs["rasterizer_fn"] = rasterizer_fn
    with torch.random.fork_rng(devices=[], enabled=init_seed is not None):
        if init_seed is not None:
            torch.random.default_generator.manual_seed(int(init_seed))
        return CamDecoupleGMAE(preset=variant, **kwargs)

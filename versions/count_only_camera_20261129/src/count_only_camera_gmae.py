#!/usr/bin/env python3
"""Count-only dynamic Gaussian prefix integrated with Fixed/Head/Token cameras.

This module combines:
1. ``CountOnlyGMAE``: S1 8x8 spatial intensity reader whose summed rate defines
   a bounded Poisson total count ``K <= max_gaussians``, selecting the prefix
   ``gaussian_tokens[:K]`` with padding masked out in the decoder and direct
   original-GMAE ``tanh`` center prediction (no spatial allocation or anchors).
2. ``CameraGMAEBase`` / ``CameraHeadGMAE`` / ``CameraTokenGMAE``: differentiable
   orthographic camera rasterization via ``viewmat`` and zero-initialized
   VGGT-style iterative camera refinement heads with no camera supervision or
   camera regularization.

Readout contracts:
- ``fixed``: fixed orthographic camera (``zoom=1, tx=0, ty=0``).
- ``camera_head``: reads the encoder global feature (CLS token when
  ``pool='cls'``) before ``enc_to_dec``, matching ``CameraHeadGMAE``.
- ``camera_token``: reads the visible decoder output tokens
  ``decoded_tokens[:, :visible_count]`` (with inactive Gaussian slots masked
  out by ``key_mask``), matching ``CameraTokenGMAE``.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from gsplat import rasterization

from .count_only_gmae import CountOnlyGMAE
from .gmae import compiler_disable
from .gmae_camera import CameraContextReader, CameraPoseRefinementHead
from .spatial_gmae import DecodeResult, VisibleContext
from .spatial_reader import patch_positions

CAMERA_VARIANTS = ("fixed", "camera_head", "camera_token")


class CountOnlyCameraGMAEBase(CountOnlyGMAE):
    """Shared Count-only prefix decoder with differentiable orthographic camera."""

    camera_variant = "fixed"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _encode_visible_with_encoder_global(
        self, image: torch.Tensor, *, visible_indices=None, generator=None
    ) -> tuple[VisibleContext, torch.Tensor]:
        """Encode visible patches once and return both VisibleContext and raw encoder global."""
        if (
            image.ndim != 4
            or image.shape[0] == 0
            or tuple(image.shape[1:]) != (self.channels, *self.image_size)
            or not image.is_floating_point()
        ):
            raise ValueError("image must be a nonempty floating [B,C,H,W] of configured size")
        batch = len(image)
        ph = self.image_size[0] // self.patch_size[0]
        pw = self.image_size[1] // self.patch_size[1]
        num_patches = ph * pw
        if visible_indices is None:
            order = torch.rand(
                batch, num_patches, device=image.device, generator=generator
            ).argsort(dim=-1)
            split = int(self.masking_ratio * num_patches)
            masked_indices, visible_indices = order[:, :split], order[:, split:]
        else:
            if (
                not isinstance(visible_indices, torch.Tensor)
                or visible_indices.dtype != torch.int64
                or visible_indices.ndim != 2
                or visible_indices.shape[0] != batch
                or not 1 <= visible_indices.shape[1] <= num_patches
                or visible_indices.device != image.device
            ):
                raise ValueError(
                    "visible_indices must be int64 [B,Nv], 1<=Nv<=patches, on image device"
                )
            if ((visible_indices < 0) | (visible_indices >= num_patches)).any():
                raise ValueError("visible_indices outside the image patch grid")
            if visible_indices.shape[1] > 1:
                sorted_indices = visible_indices.sort(dim=-1).values
                if (sorted_indices[:, 1:] == sorted_indices[:, :-1]).any():
                    raise ValueError("visible_indices must be unique within each image")
            selected = torch.zeros(batch, num_patches, device=image.device, dtype=torch.bool)
            selected.scatter_(1, visible_indices, True)
            masked_indices = (~selected).nonzero(as_tuple=False)[:, 1].reshape(batch, -1)

        visible_indices = visible_indices.clone()
        b = torch.arange(batch, device=image.device)[:, None]
        visible_raw = self.to_patch(image)[b, visible_indices]
        visible = self.patch_to_emb(visible_raw)
        visible = visible + self.pos_embedding[:, 1:][0, visible_indices]
        if self.pool == "cls":
            cls = self.cls_token.expand(batch, -1, -1) + self.pos_embedding[:, :1]
            encoder_input = self.dropout(torch.cat((cls, visible), dim=1))
        else:
            encoder_input = self.dropout(visible)

        raw_encoded = self.encoder(encoder_input)
        encoder_global = raw_encoded[:, 0] if self.pool == "cls" else raw_encoded.mean(dim=1)

        encoded = self.enc_to_dec(raw_encoded)
        features = encoded[:, 1:] if self.pool == "cls" else encoded
        global_feature = encoded[:, 0] if self.pool == "cls" else encoded.mean(dim=1)

        pixel_mask = torch.zeros(batch, num_patches, device=image.device, dtype=torch.bool)
        pixel_mask.scatter_(1, visible_indices, True)
        pixel_mask = pixel_mask.reshape(batch, 1, ph, pw)
        pixel_mask = pixel_mask.repeat_interleave(self.patch_size[0], 2)
        pixel_mask = pixel_mask.repeat_interleave(self.patch_size[1], 3)
        context = VisibleContext(
            features,
            global_feature,
            visible_indices,
            patch_positions(visible_indices, (ph, pw)),
            image.masked_fill(~pixel_mask, 0),
            pixel_mask,
            masked_indices,
            tuple(self.image_size),
        )
        return context, encoder_global

    def _predict_camera_parameters(
        self,
        encoder_global: torch.Tensor,
        decoded_visible: torch.Tensor,
    ) -> torch.Tensor | None:
        return None

    def _camera_from_parameters(
        self, camera_parameters: torch.Tensor, base_focal_length: float
    ) -> torch.Tensor:
        """Map ``[log(focal/base), tx, ty]`` to ``[focal, tx, ty]``."""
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
        means,
        quats,
        scales,
        opacities,
        colors,
        focal_length: float = 175.0,
        camera: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        device = means.device
        input_dtype = means.dtype
        image_height, image_width = self.image_size

        base_focal = means.new_tensor(float(focal_length), dtype=dtype)
        zero = base_focal.new_zeros(())
        one = base_focal.new_ones(())
        if camera is None:
            focal = base_focal
            tx = zero
            ty = zero
        else:
            camera = camera.to(device=device, dtype=dtype)
            focal, tx, ty = camera.unbind(dim=-1)
        zoom = focal / base_focal
        camera_tx = zoom * tx
        camera_ty = zoom * ty
        cx = base_focal.new_tensor(image_width / 2.0)
        cy = base_focal.new_tensor(image_height / 2.0)
        depth = base_focal.new_tensor(5.0)

        viewmat = torch.stack(
            (
                torch.stack((zoom, zero, zero, camera_tx)),
                torch.stack((zero, zoom, zero, camera_ty)),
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

        with torch.autocast(device_type=device.type, enabled=False):
            rgb_image, alpha, metadata = rasterization(
                means.to(dtype),
                quats.to(dtype),
                scales.to(dtype),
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

    def decode_prefix(
        self,
        context: VisibleContext,
        counts: torch.Tensor,
        *,
        focal_length: float = 150.0,
        scale_factor: float = 0.15,
        encoder_global: torch.Tensor | None = None,
        return_camera: bool = False,
    ):
        self._validate_counts(counts, len(context.features), context.features.device)
        if (
            not math.isfinite(focal_length)
            or focal_length <= 0
            or not math.isfinite(scale_factor)
            or scale_factor <= 0
        ):
            raise ValueError("focal_length and scale_factor must be finite positive")
        slots = int(counts.max().item())
        active = torch.arange(slots, device=counts.device)[None] < counts[:, None]
        queries = (
            self.gaussian_tokens[:slots]
            .to(context.features)[None]
            .expand(len(counts), -1, -1)
        )
        queries = queries.masked_fill(~active[..., None], 0)
        visible_count = context.features.shape[1]
        if visible_count > self.feat_pos_emb.num_embeddings:
            raise ValueError(
                "visible-token count exceeds the original decoder embedding capacity"
            )
        observed = context.features + self.feat_pos_emb.weight[:visible_count].to(
            context.features
        )
        tokens = torch.cat((observed, queries), dim=1)
        key_mask = torch.cat(
            (torch.ones(observed.shape[:2], dtype=torch.bool, device=counts.device), active),
            dim=1,
        )
        decoded_all = self._decode_with_padding_mask(tokens, key_mask)
        decoded_visible = decoded_all[:, :visible_count]
        decoded_gaussians = decoded_all[:, visible_count:]

        camera_seed_global = (
            context.global_feature if encoder_global is None else encoder_global
        )
        camera_parameters = self._predict_camera_parameters(
            camera_seed_global, decoded_visible
        )
        cameras = (
            None
            if camera_parameters is None
            else self._camera_from_parameters(camera_parameters, focal_length)
        )

        parameters = self.to_gaussians(decoded_gaussians).float().masked_fill(
            ~active[..., None], 0
        )
        predictions, all_means, all_colors = [], [], []
        for b, total in enumerate(counts.tolist()):
            if total:
                means, quats, scales, opacities, colors = self.decode_gaussian_params(
                    parameters[b, :total], scale_factor
                )
                rendered, _, _ = self.rasterize(
                    means,
                    quats,
                    scales,
                    opacities,
                    colors,
                    focal_length=focal_length,
                    camera=None if cameras is None else cameras[b],
                )
                prediction = rendered[0].permute(2, 0, 1)
            else:
                zero_touch = parameters[b].sum() * 0
                if cameras is not None:
                    zero_touch = zero_touch + cameras[b].sum() * 0
                prediction = (
                    parameters.new_ones(self.channels, *context.image_hw) + zero_touch
                )
                means = parameters.new_empty(0, 3)
                colors = parameters.new_empty(0, 3)
            predictions.append(prediction)
            all_means.append(F.pad(means, (0, 0, 0, slots - total)))
            all_colors.append(F.pad(colors, (0, 0, 0, slots - total)))

        result = DecodeResult(
            torch.stack(predictions),
            parameters,
            torch.stack(all_means),
            torch.stack(all_colors),
        )
        if return_camera:
            return result, active, camera_parameters, cameras
        return result, active

    def forward(
        self,
        img,
        focal_length=150.0,
        scale_factor=0.15,
        return_imgs=False,
        loss_reduction="mean",
        return_mask=False,
        return_aux=False,
        count_mode=None,
        visible_indices=None,
        generator=None,
        count_generator=None,
        forced_counts=None,
    ):
        if loss_reduction not in {"mean", "sum"}:
            raise ValueError("loss_reduction must be mean or sum")
        context, encoder_global = self._encode_visible_with_encoder_global(
            img, visible_indices=visible_indices, generator=generator
        )
        rates, _ = self.predict_intensity_from_context(context)
        mode = count_mode or ("sample" if self.training else "deterministic")
        counts, log_probability, expected = self.sample_total(
            rates, mode, count_generator, forced_counts
        )
        decoded, active, camera_parameters, cameras = self.decode_prefix(
            context,
            counts,
            focal_length=focal_length,
            scale_factor=scale_factor,
            encoder_global=encoder_global,
            return_camera=True,
        )
        squared = (decoded.reconstructions.float() - img.float()).square()
        per_image = squared.mean((1, 2, 3))
        loss = per_image.mean() if loss_reduction == "mean" else per_image.sum()
        mask = ~context.visible_pixel_mask

        if camera_parameters is None:
            camera_output_energy = per_image.new_zeros(())
        else:
            camera_output_energy = camera_parameters.detach().float().square().mean()

        if return_aux:
            def region_mse(region):
                denominator = region.sum((1, 2, 3)) * self.channels
                return (
                    squared.masked_fill(~region, 0).sum((1, 2, 3))
                    / denominator.clamp_min(1)
                )

            aux = dict(
                reconstruction_mse=per_image.mean(),
                reconstruction_loss_per_image=per_image,
                count_log_prob=log_probability,
                expected_count=expected,
                raw_expected_count=rates.float().sum(-1),
                counts=counts,
                intensity=rates.reshape(len(img), *self.intensity_grid),
                valid_gaussian_mask=active,
                gaussian_means=decoded.gaussian_means,
                colors=decoded.colors,
                gaussian_parameters=decoded.raw_parameters,
                visible_mse=region_mse(context.visible_pixel_mask),
                masked_mse=region_mse(mask),
                model_stage="count_only",
                camera_variant=self.camera_variant,
                camera_output_energy=camera_output_energy,
                camera_parameters=(
                    None if camera_parameters is None else camera_parameters.detach()
                ),
                camera=None if cameras is None else cameras.detach(),
                query_selection="learned_bank_prefix",
                spatial_allocation=False,
                query_bank_capacity=self.max_gaussians,
            )
            if return_imgs:
                aux["reconstructions"] = decoded.reconstructions
            if return_mask:
                aux["mask"] = mask
            return aux

        if return_imgs:
            output = (
                loss,
                decoded.reconstructions,
                decoded.gaussian_means,
                decoded.colors,
            )
            return (*output, mask) if return_mask else output
        return loss


class FixedCameraCountOnlyGMAE(CountOnlyCameraGMAEBase):
    """Count-only dynamic Gaussian prefix with fixed orthographic camera."""

    camera_variant = "fixed"


class CameraHeadCountOnlyGMAE(CountOnlyCameraGMAEBase):
    """Count-only dynamic Gaussian prefix with encoder-CLS camera refinement head."""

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

    def _predict_camera_parameters(
        self,
        encoder_global: torch.Tensor,
        decoded_visible: torch.Tensor,
    ) -> torch.Tensor:
        seed = self.camera_input_projection(encoder_global).unsqueeze(1)
        return self.camera_pose_head(seed)


class CameraTokenCountOnlyGMAE(CountOnlyCameraGMAEBase):
    """Count-only dynamic Gaussian prefix with decoder-visible camera token reader."""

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

    def _predict_camera_parameters(
        self,
        encoder_global: torch.Tensor,
        decoded_visible: torch.Tensor,
    ) -> torch.Tensor:
        camera_seed = self.camera_reader(decoded_visible)
        return self.camera_pose_head(camera_seed)


def build_count_only_camera_model(
    variant: str,
    model_config: dict,
    count_config: dict,
    camera_config: dict | None = None,
) -> CountOnlyCameraGMAEBase:
    """Construct one of the three matched Count-only + Camera variants."""
    camera_config = {} if camera_config is None else dict(camera_config)
    common = dict(model_config)
    common.update(count_config)
    if variant == "fixed":
        return FixedCameraCountOnlyGMAE(**common)
    if variant == "camera_head":
        camera_config.pop("camera_reader_depth", None)
        return CameraHeadCountOnlyGMAE(**common, **camera_config)
    if variant == "camera_token":
        return CameraTokenCountOnlyGMAE(**common, **camera_config)
    raise ValueError(f"Unknown camera variant: {variant!r}; expected one of {CAMERA_VARIANTS}")

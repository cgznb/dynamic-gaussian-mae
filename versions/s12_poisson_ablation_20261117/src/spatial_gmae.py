"""Spatial intensity/query readers with reusable visible-only model interfaces.

The legacy Gaussian query field is retained in S1 and replaced in S2.
Observation, placement and rendering do not retain or accept the hidden target;
only forward computes loss.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .intensity_gmae import IntensityGMAE, bounded_poisson_statistics, fixed_total_counts
from .spatial_reader import SpatialCrossAttentionReader, fourier_encode, patch_positions
from .continuous_density import ContinuousDensitySampler, DensityConfig
from .poisson_relaxation import sample_total_count, TotalCountSample
from .sampling_types import SamplingState


@dataclass(frozen=True)
class VisibleContext:
    features: torch.Tensor
    global_feature: torch.Tensor
    visible_indices: torch.Tensor
    visible_positions: torch.Tensor
    visible_rgb: torch.Tensor
    visible_pixel_mask: torch.Tensor
    masked_indices: torch.Tensor
    image_hw: tuple[int, int]


@dataclass(frozen=True)
class GaussianPlacement:
    positions: torch.Tensor
    valid_mask: torch.Tensor
    cell_ids: torch.Tensor
    cell_counts: torch.Tensor
    totals: torch.Tensor


@dataclass(frozen=True)
class DecodeResult:
    reconstructions: torch.Tensor
    raw_parameters: torch.Tensor
    gaussian_means: torch.Tensor
    colors: torch.Tensor


class SpatialIntensityGMAE(IntensityGMAE):
    """Position-conditioned intensity reading, with independent query reading in S2."""

    def __init__(self, *args, model_stage="intensity_ca", reader_heads=8,
                 reader_depth=1, reader_chunk_size=128, reader_dropout=0.0,
                 reader_ffn_ratio=4.0, poisson_mode="legacy_joint_score",
                 density_config=None, **kwargs):
        if model_stage not in {"intensity_ca", "dual_ca"}:
            raise ValueError("SpatialIntensityGMAE requires intensity_ca or dual_ca")
        super().__init__(*args, **kwargs)
        self.model_stage = model_stage
        if poisson_mode not in {"legacy_joint_score", "transport_score", "density_score"}:
            raise ValueError("unsupported Poisson mode")
        if poisson_mode != "legacy_joint_score" and model_stage != "dual_ca":
            raise ValueError("continuous placement requires dual_ca")
        if poisson_mode == "density_score" and self.fixed_gaussians is None:
            raise ValueError("density_score requires a fixed total for this ablation")
        self.poisson_mode = poisson_mode
        # The old embedding indexes random list order rather than image position.
        del self.feat_pos_emb
        self.reader_config = dict(dim=self.decoder_dim, heads=reader_heads,
            depth=reader_depth, ffn_ratio=reader_ffn_ratio, dropout=reader_dropout,
            query_chunk_size=reader_chunk_size, fourier_bands=self.fourier_bands,
            sigma_min=0.02, sigma_max=1.0, sigma_initial=0.25)
        self.intensity_reader = SpatialCrossAttentionReader(
            dim=self.decoder_dim, heads=reader_heads, depth=reader_depth,
            ffn_ratio=reader_ffn_ratio, dropout=reader_dropout,
            query_chunk_size=reader_chunk_size, fourier_bands=self.fourier_bands)
        if model_stage == "dual_ca":
            self.query_reader = copy.deepcopy(self.intensity_reader)
        self.observed_pos_proj = nn.Linear(2 + 4 * self.fourier_bands, self.decoder_dim)
        nn.init.zeros_(self.observed_pos_proj.weight)
        nn.init.zeros_(self.observed_pos_proj.bias)
        if poisson_mode != "legacy_joint_score":
            self.position_sampler = ContinuousDensitySampler(self.intensity_grid, self.max_gaussians,
                density_config or DensityConfig())

    def fourier_encode(self, positions):
        return fourier_encode(positions, bands=self.fourier_bands)

    def encode_visible(self, image, *, visible_indices=None, generator=None):
        """Embed gathered visible raw patches only; explicit indices never resample."""
        if (image.ndim != 4 or image.shape[0] == 0 or
                tuple(image.shape[1:]) != (self.channels, *self.image_size) or
                not image.is_floating_point()):
            raise ValueError("image must be a nonempty floating [B,C,H,W] of configured size")
        batch = len(image)
        ph = self.image_size[0] // self.patch_size[0]
        pw = self.image_size[1] // self.patch_size[1]
        num_patches = ph * pw
        if visible_indices is None:
            order = torch.rand(batch, num_patches, device=image.device,
                               generator=generator).argsort(dim=-1)
            split = int(self.masking_ratio * num_patches)
            masked_indices, visible_indices = order[:, :split], order[:, split:]
        else:
            if (not isinstance(visible_indices, torch.Tensor) or
                    visible_indices.dtype != torch.int64 or visible_indices.ndim != 2 or
                    visible_indices.shape[0] != batch or
                    not 1 <= visible_indices.shape[1] <= num_patches or
                    visible_indices.device != image.device):
                raise ValueError("visible_indices must be int64 [B,Nv], 1<=Nv<=patches, on image device")
            if ((visible_indices < 0) | (visible_indices >= num_patches)).any():
                raise ValueError("visible_indices outside the image patch grid")
            if visible_indices.shape[1] > 1:
                sorted_indices = visible_indices.sort(dim=-1).values
                if (sorted_indices[:, 1:] == sorted_indices[:, :-1]).any():
                    raise ValueError("visible_indices must be unique within each image")
            selected = torch.zeros(batch, num_patches, device=image.device, dtype=torch.bool)
            selected.scatter_(1, visible_indices, True)
            masked_indices = (~selected).nonzero(as_tuple=False)[:, 1].reshape(batch, -1)
        # Own the indices in this context, so mutating caller indices is harmless.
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
        encoded = self.enc_to_dec(self.encoder(encoder_input))
        features = encoded[:, 1:] if self.pool == "cls" else encoded
        global_feature = encoded[:, 0] if self.pool == "cls" else encoded.mean(dim=1)
        pixel_mask = torch.zeros(batch, num_patches, device=image.device, dtype=torch.bool)
        pixel_mask.scatter_(1, visible_indices, True)
        pixel_mask = pixel_mask.reshape(batch, 1, ph, pw)
        pixel_mask = pixel_mask.repeat_interleave(self.patch_size[0], 2)
        pixel_mask = pixel_mask.repeat_interleave(self.patch_size[1], 3)
        return VisibleContext(features, global_feature, visible_indices,
            patch_positions(visible_indices, (ph, pw)),
            image.masked_fill(~pixel_mask, 0), pixel_mask, masked_indices,
            tuple(self.image_size))

    def predict_intensity_from_context(self, context):
        centers = self.intensity_cell_centers.float()[None].expand(len(context.features), -1, -1)
        cell_features = self.intensity_reader(centers, context.features,
            context.visible_positions, context.global_feature)
        inputs = torch.cat((cell_features, self.fourier_encode(centers).to(cell_features),
            context.global_feature[:, None].expand(-1, centers.shape[1], -1)), dim=-1)
        rates = F.softplus(self.intensity_head(inputs).squeeze(-1).float()).clamp_min(1e-8)
        return rates, cell_features

    def sample_counts(self, rates, count_mode="sample", generator=None):
        if self.fixed_gaussians is not None:
            return fixed_total_counts(rates, self.fixed_gaussians, count_mode, generator)
        if generator is None or count_mode != "sample":
            return super().sample_counts(rates, count_mode)
        logits, log_partition, expected = bounded_poisson_statistics(rates, self.max_gaussians)
        totals = torch.multinomial(logits.detach().softmax(-1), 1,
                                   generator=generator).squeeze(-1)
        maximum = int(totals.max().item())
        counts = torch.zeros_like(rates, dtype=torch.long)
        if maximum:
            cells = torch.multinomial(rates.detach().float(), maximum, replacement=True,
                                      generator=generator)
            active = torch.arange(maximum, device=rates.device)[None] < totals[:, None]
            counts.scatter_add_(1, cells, active.long())
        cf = counts.float()
        log_prob = (cf * rates.float().log() - torch.lgamma(cf + 1)).sum(-1) - log_partition
        return counts, totals, log_prob, expected

    def make_base_placement(self, cell_counts, totals, count_mode, generator=None):
        """Generate base anchors once. Source cell IDs survive subsequent decoding."""
        if count_mode not in {"sample", "deterministic"}:
            raise ValueError("count_mode must be 'sample' or 'deterministic'")
        if (cell_counts.ndim != 2 or cell_counts.shape[0] == 0 or
                cell_counts.shape[1] != math.prod(self.intensity_grid) or
                cell_counts.dtype != torch.int64 or totals.dtype != torch.int64 or
                totals.shape != (len(cell_counts),) or totals.device != cell_counts.device):
            raise ValueError("cell_counts/totals must be int64 [B,J]/[B] on the same device")
        if ((cell_counts < 0).any() or (totals < 0).any() or
                (totals > self.max_gaussians).any() or
                not torch.equal(cell_counts.sum(-1), totals)):
            raise ValueError("counts must sum to totals within max_gaussians")
        if generator is None or count_mode == "deterministic":
            positions, active = self._positions_from_counts(cell_counts, totals, count_mode)
        else:
            maximum = int(totals.max().item())
            positions = torch.zeros(len(totals), maximum, 2,
                device=totals.device, dtype=torch.float32)
            active = torch.arange(maximum, device=totals.device)[None] < totals[:, None]
            gh, gw = self.intensity_grid
            for b in range(len(totals)):
                n = int(totals[b].item())
                ids = torch.repeat_interleave(torch.arange(gh * gw, device=totals.device), cell_counts[b])
                offset = torch.rand(n, 2, device=totals.device, generator=generator)
                positions[b, :n, 0] = (ids.remainder(gw) + offset[:, 0]) / gw
                positions[b, :n, 1] = (ids.div(gw, rounding_mode="floor") + offset[:, 1]) / gh
        cell_ids = torch.full(active.shape, -1, device=totals.device, dtype=torch.int64)
        for b in range(len(totals)):
            cell_ids[b, :int(totals[b].item())] = torch.repeat_interleave(
                torch.arange(cell_counts.shape[1], device=totals.device), cell_counts[b])
        return GaussianPlacement(positions, active, cell_ids, cell_counts.clone(), totals.clone())

    def _validate_placement(self, context, placement):
        batch = len(context.features)
        device = context.features.device
        cells = math.prod(self.intensity_grid)
        if (placement.positions.ndim != 3 or placement.positions.shape[0] != batch or
                placement.positions.shape[-1] != 2 or not placement.positions.is_floating_point()):
            raise ValueError("placement positions must be floating [B,Kpad,2]")
        shape = placement.positions.shape[:2]
        if (placement.valid_mask.shape != shape or placement.valid_mask.dtype != torch.bool or
                placement.cell_ids.shape != shape or placement.cell_ids.dtype != torch.int64 or
                placement.cell_counts.shape != (batch, cells) or placement.cell_counts.dtype != torch.int64 or
                placement.totals.shape != (batch,) or placement.totals.dtype != torch.int64):
            raise ValueError("placement masks, IDs, counts and totals have incompatible shapes or dtypes")
        if any(t.device != device for t in (placement.positions, placement.valid_mask,
                placement.cell_ids, placement.cell_counts, placement.totals)):
            raise ValueError("placement and context must share a device")
        if ((placement.cell_counts < 0).any() or (placement.totals < 0).any() or
                (placement.totals > self.max_gaussians).any() or
                not torch.equal(placement.cell_counts.sum(-1), placement.totals)):
            raise ValueError("placement counts must sum to totals within max_gaussians")
        prefix = torch.arange(shape[1], device=device)[None] < placement.totals[:, None]
        if not torch.equal(prefix, placement.valid_mask) or (placement.totals > shape[1]).any():
            raise ValueError("valid anchors must form a prefix of length totals")
        ids = placement.cell_ids[placement.valid_mask]
        if ((ids < 0) | (ids >= cells)).any() or (placement.cell_ids[~placement.valid_mask] != -1).any():
            raise ValueError("valid cell IDs must be in the grid; padding cell IDs must be -1")
        histogram = torch.zeros_like(placement.cell_counts).scatter_add(1,
            placement.cell_ids.clamp_min(0), placement.valid_mask.long())
        if not torch.equal(histogram, placement.cell_counts):
            raise ValueError("placement cell IDs disagree with source cell counts")
        valid_positions = placement.positions[placement.valid_mask]
        if (not torch.isfinite(valid_positions).all() or
                ((valid_positions < 0) | (valid_positions > 1)).any()):
            raise ValueError("valid anchors must be finite normalized (x,y) coordinates")

    def make_gaussian_queries(self, context, placement):
        self._validate_placement(context, placement)
        return self.make_queries_from_positions(context, placement.positions, placement.valid_mask)

    def make_queries_from_positions(self, context, positions, valid_mask):
        if (positions.ndim != 3 or positions.shape[0] != len(context.features)
                or positions.shape[-1] != 2 or not positions.is_floating_point()
                or valid_mask.shape != positions.shape[:2] or valid_mask.dtype != torch.bool
                or positions.device != context.features.device or valid_mask.device != positions.device):
            raise ValueError("coordinates/mask must match the visible context")
        active = positions[valid_mask]
        if not torch.isfinite(active).all() or ((active < 0) | (active > 1)).any():
            raise ValueError("active coordinates must be finite and normalized")
        # Neutralize padding before grid_sample/trigonometry as well as after
        # the MLP; invalid anchors may carry nonfinite sentinel values.
        positions = positions.masked_fill(~valid_mask[..., None], 0)
        if self.model_stage == "dual_ca":
            local = self.query_reader(positions, context.features,
                context.visible_positions, context.global_feature,
                query_valid_mask=valid_mask)
        else:
            # S1 deliberately retains the legacy field on this branch only.
            field = self._visible_feature_field(context.features, context.visible_indices,
                                                context.global_feature)
            local = self._sample_field(field, positions)
        inputs = torch.cat((local, self.fourier_encode(positions).to(local),
            context.global_feature[:, None].expand(-1, local.shape[1], -1)), dim=-1)
        return self.dynamic_query(inputs).masked_fill(~valid_mask[..., None], 0)

    def decode_and_render(self, context, placement, *, focal_length=150.0, scale_factor=0.15):
        """Decode a fixed observation and fixed anchors without target access or RNG."""
        queries = self.make_gaussian_queries(context, placement)
        return self._decode_placement(context, placement, queries, focal_length, scale_factor)

    def decode_sampling_state(self, context, state, *, focal_length=150.0, scale_factor=0.15):
        state.validate(context, self.max_gaussians)
        queries = self.make_queries_from_positions(context, state.positions, state.valid_mask)
        return self._decode_placement(context, state, queries, focal_length, scale_factor)

    def _decode_placement(self, context, placement, queries, focal_length, scale_factor):
        if not math.isfinite(focal_length) or focal_length <= 0:
            raise ValueError("focal_length must be finite and positive")
        if not math.isfinite(scale_factor) or scale_factor <= 0:
            raise ValueError("scale_factor must be finite and positive")
        if context.image_hw != tuple(self.image_size):
            raise ValueError("context image size differs from the model")
        batch = len(context.features)
        if placement.positions.shape[:2] != placement.valid_mask.shape or len(placement.totals) != batch:
            raise ValueError("placement shapes do not match context batch")
        observed = context.features + self.observed_pos_proj(
            self.fourier_encode(context.visible_positions).to(context.features))
        tokens = torch.cat((observed, queries), dim=1)
        key_mask = torch.cat((torch.ones(observed.shape[:2], device=observed.device,
                                        dtype=torch.bool), placement.valid_mask), dim=1)
        decoded = self._decode_with_padding_mask(tokens, key_mask)[:, observed.shape[1]:]
        parameters = self.to_gaussians(decoded).float()
        parameters = parameters.masked_fill(~placement.valid_mask[..., None], 0)
        predictions, means_list, colors_list = [], [], []
        maximum = placement.positions.shape[1]
        for b in range(batch):
            n = int(placement.totals[b].item())
            if n:
                raw = parameters[b, :n]
                means, quats, scales, opacities, colors = self.decode_gaussian_params(raw, scale_factor)
                residual = raw[:, :2].tanh() * raw.new_tensor((0.5 / self.intensity_grid[1],
                                                             0.5 / self.intensity_grid[0]))
                uv = (placement.positions[b, :n] + residual).clamp(0, 1)
                hw = raw.new_tensor((self.image_size[1], self.image_size[0]))
                principal = raw.new_tensor((self.image_size[1] // 2, self.image_size[0] // 2))
                means = torch.cat(((uv * hw - principal) / focal_length, means[:, 2:]), dim=-1)
                rendered, _, _ = self.rasterize(means, quats, scales, opacities, colors, focal_length)
                prediction = rendered[0].permute(2, 0, 1)
            else:
                prediction = parameters.new_ones(self.channels, *context.image_hw) + parameters[b].sum() * 0
                means = parameters.new_empty(0, 3)
                colors = parameters.new_empty(0, 3)
            predictions.append(prediction)
            means_list.append(F.pad(means, (0, 0, 0, maximum - n)))
            colors_list.append(F.pad(colors, (0, 0, 0, maximum - n)))
        return DecodeResult(torch.stack(predictions), parameters,
                            torch.stack(means_list), torch.stack(colors_list))

    def sample_continuous_placement(self, rates, count_mode, *, count_generator=None, position_generator=None):
        if self.poisson_mode == "legacy_joint_score":
            raise ValueError("continuous placement requires a continuous density mode")
        if count_mode not in {"sample", "deterministic"}:
            raise ValueError("unknown count/position mode")
        if self.fixed_gaussians is None:
            count = sample_total_count(rates, self.max_gaussians, count_mode, count_generator)
        else:
            # No Poisson call and no count-RNG consumption for either fixed arm.
            totals = torch.full((len(rates),), self.fixed_gaussians, device=rates.device, dtype=torch.long)
            count = TotalCountSample(totals, rates.float().sum(-1)*0, totals.float())
        slots = int(count.totals.max().item())
        with torch.autocast(device_type=rates.device.type, enabled=False):
            raw = rates.float()
            weights = (raw / raw.sum(-1, keepdim=True)).reshape(len(rates), *self.intensity_grid)
            valid = torch.arange(slots, device=rates.device)[None] < count.totals[:, None]
            noise = self.position_sampler.noise(len(rates), slots, raw, count_mode, position_generator)
            noise = noise.masked_fill(~valid[..., None], 0)
            sampler_weights = weights.detach() if self.poisson_mode == "density_score" else weights
            positions, diagnostics = self.position_sampler(sampler_weights, noise)
            positions = positions.masked_fill(~valid[..., None], 0)
            spatial_log_prob = None
            if self.poisson_mode == "density_score":
                # Joint log PDF of the iid anchors, at held-fixed samples. Sum,
                # not mean, over K; a density may exceed one, so log PDF may be positive.
                spatial_log_prob = self.position_sampler.joint_log_prob(weights, positions, valid)
        return SamplingState(positions, valid, count.totals, count.expected, count.log_prob,
                             raw.sum(-1), weights, diagnostics, spatial_log_prob)

    def _forward_transport(self, img, focal_length, scale_factor, return_imgs, loss_reduction,
                           return_mask, return_aux, mode, visible_indices, generator,
                           return_cell_features, count_generator, position_generator):
        context = self.encode_visible(img, visible_indices=visible_indices, generator=generator)
        rates, cell_features = self.predict_intensity_from_context(context)
        state = self.sample_continuous_placement(rates, mode, count_generator=count_generator,
                                                  position_generator=position_generator)
        decoded = self.decode_sampling_state(context, state, focal_length=focal_length, scale_factor=scale_factor)
        squared = (decoded.reconstructions.float()-img.float()).square()
        per_image = squared.mean((1, 2, 3))
        loss = per_image.mean() if loss_reduction == "mean" else per_image.sum()
        mask = ~context.visible_pixel_mask
        if return_aux:
            def region_mse(region):
                denominator = region.sum((1, 2, 3))*self.channels
                return squared.masked_fill(~region, 0).sum((1, 2, 3))/denominator.clamp_min(1)
            with torch.no_grad():
                gh, gw = self.intensity_grid
                anchors = state.positions.detach()
                bins = ((anchors[..., 1]*gh).long().clamp(0, gh-1)*gw
                        + (anchors[..., 0]*gw).long().clamp(0, gw-1))
                histogram = torch.zeros_like(rates, dtype=torch.long).scatter_add(1, bins, state.valid_mask.long())
                residual = decoded.raw_parameters[..., :2].tanh()*rates.new_tensor((0.5/gw, 0.5/gh))
                unclipped = anchors + residual
                boundary = (((unclipped <= 0) | (unclipped >= 1)).any(-1) & state.valid_mask).sum(-1)
                boundary = boundary.float()/state.totals.clamp_min(1)
                padding = 1-state.valid_mask.float().mean() if state.valid_mask.numel() else rates.new_zeros(())
            aux = dict(reconstruction_loss_per_image=per_image, total_log_prob=state.total_log_prob,
                policy_estimator=("spatial_only_score" if self.poisson_mode == "density_score" else
                                  "no_score" if self.fixed_gaussians is not None else "total_only_score"),
                poisson_mode=self.poisson_mode, spatial_log_prob=state.spatial_log_prob,
                expected_count=state.expected_count, raw_expected_count=state.raw_rate_sum,
                counts=state.totals, rates=rates, intensity=rates.reshape(len(img), *self.intensity_grid),
                spatial_weights=state.spatial_weights, spatial_histogram=histogram,
                positions=state.positions, valid_gaussian_mask=state.valid_mask,
                gaussian_means=decoded.gaussian_means, colors=decoded.colors,
                model_stage=self.model_stage, visible_mse=region_mse(context.visible_pixel_mask),
                masked_mse=region_mse(mask), visible_indices=context.visible_indices,
                masked_indices=context.masked_indices, coordinate_boundary_fraction=boundary,
                padding_fraction=padding, **state.diagnostics)
            if return_imgs:
                aux["reconstructions"] = decoded.reconstructions
            if return_mask:
                aux["mask"] = mask
            if return_cell_features:
                aux["cell_features"] = cell_features
            return aux
        if return_imgs:
            outputs = (loss, decoded.reconstructions, decoded.gaussian_means, decoded.colors)
            return (*outputs, mask) if return_mask else outputs
        return loss

    def forward(self, img, focal_length=150.0, scale_factor=0.15, return_imgs=False,
                loss_reduction="mean", return_mask=False, return_aux=False, count_mode=None,
                *, visible_indices=None, generator=None, return_cell_features=False,
                count_generator=None, position_generator=None):
        if loss_reduction not in {"mean", "sum"}:
            raise ValueError("loss_reduction must be 'mean' or 'sum'")
        mode = count_mode or ("sample" if self.training else "deterministic")
        if self.poisson_mode != "legacy_joint_score":
            return self._forward_transport(img, focal_length, scale_factor, return_imgs, loss_reduction,
                return_mask, return_aux, mode, visible_indices, generator, return_cell_features,
                count_generator, position_generator)
        context = self.encode_visible(img, visible_indices=visible_indices, generator=generator)
        rates, cell_features = self.predict_intensity_from_context(context)
        cell_counts, totals, log_prob, expected = self.sample_counts(rates, mode, generator=generator)
        placement = self.make_base_placement(cell_counts, totals, mode, generator=generator)
        decoded = self.decode_and_render(context, placement, focal_length=focal_length,
                                         scale_factor=scale_factor)
        squared = (decoded.reconstructions.float() - img.float()).square()
        per_image = squared.mean(dim=(1, 2, 3))
        loss = per_image.mean() if loss_reduction == "mean" else per_image.sum()
        mask = ~context.visible_pixel_mask
        if return_aux:
            def region_mse(region):
                denominator = region.sum(dim=(1, 2, 3)) * self.channels
                return squared.masked_fill(~region, 0).sum(dim=(1, 2, 3)) / denominator.clamp_min(1)
            aux = dict(reconstruction_loss_per_image=per_image, count_log_prob=log_prob,
                expected_count=expected, raw_expected_count=rates.sum(-1), counts=totals,
                cell_counts=cell_counts, intensity=rates.reshape(len(img), *self.intensity_grid),
                positions=placement.positions, valid_gaussian_mask=placement.valid_mask,
                cell_ids=placement.cell_ids, gaussian_means=decoded.gaussian_means,
                colors=decoded.colors, model_stage=self.model_stage,
                visible_mse=region_mse(context.visible_pixel_mask), masked_mse=region_mse(mask),
                visible_indices=context.visible_indices, masked_indices=context.masked_indices)
            if return_imgs:
                aux["reconstructions"] = decoded.reconstructions
            if return_mask:
                aux["mask"] = mask
            if return_cell_features:
                aux["cell_features"] = cell_features
            return aux
        if return_imgs:
            outputs = (loss, decoded.reconstructions, decoded.gaussian_means, decoded.colors)
            return (*outputs, mask) if return_mask else outputs
        return loss

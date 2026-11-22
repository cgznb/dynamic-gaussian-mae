"""S1 total-count prediction and a learned prefix of original GMAE queries.

There is no spatial allocation or anchor sampler. The original Gaussian head
predicts centers directly, without adding or clipping an anchor residual.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .intensity_gmae import bounded_poisson_statistics
from .spatial_gmae import SpatialIntensityGMAE, DecodeResult


class CountOnlyGMAE(SpatialIntensityGMAE):
    def __init__(self, *args, max_gaussians=1024, fixed_gaussians=None, **kwargs):
        if isinstance(max_gaussians, bool) or not isinstance(max_gaussians, int) or max_gaussians < 1:
            raise ValueError("query bank capacity must be a positive integer")
        if fixed_gaussians is not None:
            raise ValueError("count-only experiments learn K; fixed_gaussians is unsupported")
        if kwargs.pop("model_stage", "count_only") != "count_only":
            raise ValueError("CountOnlyGMAE requires model_stage=count_only")
        super().__init__(*args, max_gaussians=max_gaussians, fixed_gaussians=None,
                         model_stage="intensity_ca", **kwargs)
        self.model_stage = "count_only"
        # These modules are specific to position-conditioned query construction.
        del self.dynamic_query
        del self.observed_pos_proj
        num_patches = math.prod(h // p for h, p in zip(self.image_size, self.patch_size))
        self.feat_pos_emb = nn.Embedding(num_patches - int(self.masking_ratio * num_patches), self.decoder_dim)
        # A private CPU RNG gives equal shared weights and equal query prefixes
        # across capacities without advancing the training RNG by bank size.
        query_seed = int(torch.randint(0, 2**31 - 1, ()).item())
        generator = torch.Generator(device="cpu").manual_seed(query_seed)
        self.gaussian_tokens = nn.Parameter(torch.randn(max_gaussians, self.decoder_dim, generator=generator))
        self.num_gaussians = max_gaussians

    def sample_total(self, rates, mode, generator=None, forced_counts=None):
        if mode not in {"sample", "deterministic"}:
            raise ValueError("unknown count mode")
        with torch.autocast(device_type=rates.device.type, enabled=False):
            logits, _, expected = bounded_poisson_statistics(rates, self.max_gaussians)
            log_probabilities = torch.log_softmax(logits, -1)
            if forced_counts is not None:
                self._validate_counts(forced_counts, len(rates), rates.device)
                counts = forced_counts.clone()
            elif mode == "sample":
                counts = torch.multinomial(log_probabilities.detach().exp(), 1,
                                           generator=generator).squeeze(-1)
            else:
                counts = expected.detach().round().long().clamp(0, self.max_gaussians)
            log_probability = log_probabilities.gather(-1, counts[:, None]).squeeze(-1)
        return counts, log_probability, expected

    def _validate_counts(self, counts, batch, device):
        if (not isinstance(counts, torch.Tensor) or counts.dtype != torch.int64 or
                counts.shape != (batch,) or counts.device != device or
                ((counts < 0) | (counts > self.max_gaussians)).any()):
            raise ValueError("counts must be int64 [batch] within the query-bank capacity")

    def decode_prefix(self, context, counts, *, focal_length=150.0, scale_factor=0.15):
        self._validate_counts(counts, len(context.features), context.features.device)
        if not math.isfinite(focal_length) or focal_length <= 0 or not math.isfinite(scale_factor) or scale_factor <= 0:
            raise ValueError("focal_length and scale_factor must be finite positive")
        slots = int(counts.max().item())
        active = torch.arange(slots, device=counts.device)[None] < counts[:, None]
        queries = self.gaussian_tokens[:slots].to(context.features)[None].expand(len(counts), -1, -1)
        queries = queries.masked_fill(~active[..., None], 0)
        visible_count = context.features.shape[1]
        if visible_count > self.feat_pos_emb.num_embeddings:
            raise ValueError("visible-token count exceeds the original decoder embedding capacity")
        observed = context.features + self.feat_pos_emb.weight[:visible_count].to(context.features)
        tokens = torch.cat((observed, queries), 1)
        key_mask = torch.cat((torch.ones(observed.shape[:2], dtype=torch.bool, device=counts.device), active), 1)
        decoded = self._decode_with_padding_mask(tokens, key_mask)[:, visible_count:]
        parameters = self.to_gaussians(decoded).float().masked_fill(~active[..., None], 0)
        predictions, all_means, all_colors = [], [], []
        for b, total in enumerate(counts.tolist()):
            if total:
                means, quats, scales, opacities, colors = self.decode_gaussian_params(parameters[b, :total], scale_factor)
                rendered, _, _ = self.rasterize(means, quats, scales, opacities, colors, focal_length)
                prediction = rendered[0].permute(2, 0, 1)
            else:
                prediction = parameters.new_ones(self.channels, *context.image_hw) + parameters[b].sum() * 0
                means, colors = parameters.new_empty(0, 3), parameters.new_empty(0, 3)
            predictions.append(prediction)
            all_means.append(F.pad(means, (0, 0, 0, slots-total)))
            all_colors.append(F.pad(colors, (0, 0, 0, slots-total)))
        return DecodeResult(torch.stack(predictions), parameters, torch.stack(all_means), torch.stack(all_colors)), active

    def forward(self, img, focal_length=150.0, scale_factor=0.15, return_imgs=False,
                loss_reduction="mean", return_mask=False, return_aux=False,
                count_mode=None, visible_indices=None, generator=None,
                count_generator=None, forced_counts=None):
        if loss_reduction not in {"mean", "sum"}:
            raise ValueError("loss_reduction must be mean or sum")
        context = self.encode_visible(img, visible_indices=visible_indices, generator=generator)
        rates, _ = self.predict_intensity_from_context(context)
        mode = count_mode or ("sample" if self.training else "deterministic")
        counts, log_probability, expected = self.sample_total(rates, mode, count_generator, forced_counts)
        decoded, active = self.decode_prefix(context, counts, focal_length=focal_length, scale_factor=scale_factor)
        squared = (decoded.reconstructions.float() - img.float()).square()
        per_image = squared.mean((1, 2, 3))
        loss = per_image.mean() if loss_reduction == "mean" else per_image.sum()
        mask = ~context.visible_pixel_mask
        if return_aux:
            def region_mse(region):
                denominator = region.sum((1, 2, 3)) * self.channels
                return squared.masked_fill(~region, 0).sum((1, 2, 3)) / denominator.clamp_min(1)
            aux = dict(reconstruction_loss_per_image=per_image, count_log_prob=log_probability,
                expected_count=expected, raw_expected_count=rates.float().sum(-1), counts=counts,
                intensity=rates.reshape(len(img), *self.intensity_grid),
                valid_gaussian_mask=active, gaussian_means=decoded.gaussian_means,
                colors=decoded.colors, gaussian_parameters=decoded.raw_parameters,
                visible_mse=region_mse(context.visible_pixel_mask), masked_mse=region_mse(mask),
                model_stage="count_only", query_selection="learned_bank_prefix",
                spatial_allocation=False, query_bank_capacity=self.max_gaussians)
            if return_imgs:
                aux["reconstructions"] = decoded.reconstructions
            if return_mask:
                aux["mask"] = mask
            return aux
        if return_imgs:
            output = (loss, decoded.reconstructions, decoded.gaussian_means, decoded.colors)
            return (*output, mask) if return_mask else output
        return loss

"""Gaussian MAE with a spatial intensity field and dynamically generated queries.

The intensity grid stores *integrated cell rates*, not RGB, opacity, or point
probabilities. Before the resource bound, independent counts are Poisson(rate).
For safe variable-size attention we condition their sum on K <= max_gaussians;
the normalization and actual bounded expectation are kept differentiable.
Sampling discrete counts needs a score-function loss in the training runner.
There is no per-Gaussian learned query or parameter bank in this model.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .gmae import GMAE


def bounded_poisson_statistics(rates: torch.Tensor, maximum: int):
    """Return total-count logits, log partition, and E[K | K <= maximum].

    rates has shape [B, cells]. The common exp(-sum rates) term cancels in
    this conditional law. Float32 arithmetic is intentional under AMP.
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


def bounded_poisson_log_prob(rates: torch.Tensor, cell_counts: torch.Tensor,
                             maximum: int) -> torch.Tensor:
    """Exact joint log P(N_1,...,N_J | sum N <= maximum)."""
    if rates.shape != cell_counts.shape:
        raise ValueError("rates and cell_counts must have identical [B, cells] shapes")
    if torch.any(cell_counts < 0) or torch.any(cell_counts.sum(-1) > maximum):
        raise ValueError("cell counts are outside the bounded Poisson support")
    _, log_partition, _ = bounded_poisson_statistics(rates, maximum)
    rate = rates.float().clamp_min(1e-8)
    counts = cell_counts.to(torch.float32)
    return (counts * rate.log() - torch.lgamma(counts + 1)).sum(-1) - log_partition


def largest_remainder_counts(rates: torch.Tensor, totals: torch.Tensor) -> torch.Tensor:
    """Allocate integer totals deterministically in proportion to cell rates."""
    weights = rates.float().clamp_min(1e-8)
    quotas = weights / weights.sum(-1, keepdim=True) * totals[:, None]
    allocation = quotas.floor().long()
    remaining = totals.long() - allocation.sum(-1)
    # Stable sorting resolves equal remainders by cell index, including K=0.
    order = torch.argsort(quotas - allocation, dim=-1, descending=True, stable=True)
    ranks = torch.arange(weights.shape[1], device=rates.device)[None, :]
    increments = (ranks < remaining[:, None]).long()
    return allocation.scatter_add(1, order, increments)


def fixed_total_counts(rates, total, count_mode="sample", generator=None,
                       allocation_mode="learned"):
    """Learn cell allocation conditional on an exact, image-independent total.

    The learned mode is Multinomial(total, rates / sum(rates)); the uniform
    mode uses Multinomial(total, 1 / cells) and has no trainable allocation
    likelihood. No Poisson total-count likelihood belongs here.
    """
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ValueError("fixed total must be a nonnegative integer")
    if rates.ndim != 2 or rates.shape[1] == 0:
        raise ValueError("rates must have shape [batch, nonempty cells]")
    if allocation_mode not in {"learned", "uniform"}:
        raise ValueError("allocation_mode must be 'learned' or 'uniform'")
    weights = (rates.float().clamp_min(1e-8) if allocation_mode == "learned"
               else torch.ones_like(rates, dtype=torch.float32))
    totals = torch.full((len(rates),), total, dtype=torch.long, device=rates.device)
    if count_mode == "sample":
        counts = torch.zeros_like(rates, dtype=torch.long)
        if total:
            cells = torch.multinomial(weights.detach(), total, replacement=True, generator=generator)
            counts.scatter_add_(1, cells, torch.ones_like(cells))
    elif count_mode == "deterministic":
        counts = largest_remainder_counts(weights.detach(), totals)
    else:
        raise ValueError("count_mode must be 'sample' or 'deterministic'")
    if allocation_mode == "uniform":
        # The sampling law is parameter-free, so its score-function gradient
        # is exactly zero. Keep a zero diagnostic instead of a random constant.
        log_probability = rates.new_zeros(len(rates), dtype=torch.float32)
    else:
        log_weights = weights.log()
        log_probabilities = log_weights - torch.logsumexp(log_weights, dim=-1, keepdim=True)
        cf = counts.float()
        log_probability = (torch.lgamma(totals.float() + 1)
            - torch.lgamma(cf + 1).sum(-1) + (cf * log_probabilities).sum(-1))
    expected = weights.new_full((len(rates),), float(total))
    return counts, totals, log_probability, expected


class IntensityGMAE(GMAE):
    """Visible-feature intensity prediction and a shared dynamic query MLP."""

    def __init__(self, *args, intensity_grid=(8, 8), initial_expected_count=512.0,
                 max_gaussians=1024, fourier_bands=4, fixed_gaussians=None,
                 allocation_mode="learned", **kwargs):
        if len(intensity_grid) != 2 or any(int(x) != x or x <= 0 for x in intensity_grid):
            raise ValueError("intensity_grid must contain two positive integers")
        if initial_expected_count <= 0 or max_gaussians < 0:
            raise ValueError("initial_expected_count must be positive; max_gaussians nonnegative")
        if int(max_gaussians) != max_gaussians or int(fourier_bands) != fourier_bands or fourier_bands < 0:
            raise ValueError("max_gaussians and fourier_bands must be nonnegative integers")
        if kwargs.get("add_gauss_pos", False):
            raise ValueError("IntensityGMAE has no learned per-Gaussian position bank")
        if fixed_gaussians is not None and (isinstance(fixed_gaussians, bool)
                or not isinstance(fixed_gaussians, int) or not 0 <= fixed_gaussians <= max_gaussians):
            raise ValueError("fixed_gaussians must be an integer within [0, max_gaussians]")
        if allocation_mode not in {"learned", "uniform"}:
            raise ValueError("allocation_mode must be 'learned' or 'uniform'")
        # Construct the compatible backbone, then remove its fixed query bank.
        kwargs = dict(kwargs)
        kwargs["num_gaussians"] = 1
        kwargs["add_gauss_pos"] = False
        super().__init__(*args, **kwargs)
        del self.gaussian_tokens
        self.num_gaussians = None
        self.intensity_grid = tuple(int(x) for x in intensity_grid)
        self.max_gaussians = int(max_gaussians)
        self.fixed_gaussians = fixed_gaussians
        self.allocation_mode = allocation_mode
        self.fourier_bands = int(fourier_bands)
        self.initial_expected_count = float(initial_expected_count)
        positional_dim = 2 + 4 * self.fourier_bands
        input_dim = 2 * self.decoder_dim + positional_dim
        self.intensity_head = nn.Sequential(nn.Linear(input_dim, self.decoder_dim),
                                           nn.GELU(), nn.Linear(self.decoder_dim, 1))
        self.dynamic_query = nn.Sequential(nn.Linear(input_dim, self.decoder_dim),
                                          nn.GELU(), nn.Linear(self.decoder_dim, self.decoder_dim),
                                          nn.LayerNorm(self.decoder_dim))
        # Spatially uniform initial rates do not impose a fixed sampled count.
        rate = self.initial_expected_count / math.prod(self.intensity_grid)
        inverse_softplus = rate + math.log(-math.expm1(-rate))
        nn.init.zeros_(self.intensity_head[-1].weight)
        nn.init.constant_(self.intensity_head[-1].bias, inverse_softplus)
        gh, gw = self.intensity_grid
        yy, xx = torch.meshgrid((torch.arange(gh) + .5) / gh,
                                (torch.arange(gw) + .5) / gw, indexing="ij")
        self.register_buffer("intensity_cell_centers", torch.stack((xx, yy), dim=-1).reshape(-1, 2),
                             persistent=False)

    def fourier_encode(self, positions):
        if not self.fourier_bands:
            return positions
        frequency = 2 ** torch.arange(self.fourier_bands, device=positions.device, dtype=positions.dtype)
        phase = positions[..., None] * frequency * (2 * math.pi)
        return torch.cat((positions, phase.sin().flatten(-2), phase.cos().flatten(-2)), dim=-1)

    def _visible_encoding(self, img):
        """Masked patch content is never consumed by the intensity/query heads."""
        patches = self.to_patch(img)
        embedded = self.patch_to_emb(patches)
        batch, num_patches, _ = embedded.shape
        if self.pool == "cls":
            tokens = torch.cat((self.cls_token.expand(batch, -1, -1), embedded), dim=1)
            tokens = self.dropout(tokens + self.pos_embedding[:, :num_patches + 1])
            patch_tokens = tokens[:, 1:]
        else:
            patch_tokens = self.dropout(embedded + self.pos_embedding[:, 1:num_patches + 1])
        order = torch.rand(batch, num_patches, device=img.device).argsort(dim=-1)
        split = int(self.masking_ratio * num_patches)
        masked_indices, visible_indices = order[:, :split], order[:, split:]
        b = torch.arange(batch, device=img.device)[:, None]
        visible = patch_tokens[b, visible_indices]
        encoder_input = torch.cat((tokens[:, :1], visible), dim=1) if self.pool == "cls" else visible
        encoded = self.enc_to_dec(self.encoder(encoder_input))
        global_feature = encoded[:, 0] if self.pool == "cls" else encoded.mean(dim=1)
        patch_features = encoded[:, 1:] if self.pool == "cls" else encoded
        return patch_features, global_feature, visible_indices, masked_indices

    def _visible_feature_field(self, features, indices, global_feature):
        batch, _, dim = features.shape
        ph = self.image_size[0] // self.patch_size[0]
        pw = self.image_size[1] // self.patch_size[1]
        values = features.new_zeros(batch, ph * pw, dim)
        values = values.scatter(1, indices[..., None].expand(-1, -1, dim), features)
        visible = features.new_zeros(batch, ph * pw, 1)
        visible = visible.scatter(1, indices[..., None], 1.)
        values = values.transpose(1, 2).reshape(batch, dim, ph, pw)
        visible = visible.transpose(1, 2).reshape(batch, 1, ph, pw)
        # Smooth only observed feature sums and their support, then normalize.
        summed = F.avg_pool2d(values, 5, stride=1, padding=2, count_include_pad=False)
        support = F.avg_pool2d(visible, 5, stride=1, padding=2, count_include_pad=False)
        return torch.where(support > 0, summed / support.clamp_min(1e-6),
                           global_feature[:, :, None, None])

    @staticmethod
    def _sample_field(field, positions):
        if positions.shape[1] == 0:
            return field.new_empty(field.shape[0], 0, field.shape[1])
        # CPU grid_sample has no BF16 kernel; use FP32 at this boundary too.
        sampled = F.grid_sample(field.float(), (2 * positions.float() - 1)[:, None],
                                mode="bilinear", padding_mode="border", align_corners=False)
        return sampled.squeeze(2).transpose(1, 2).to(field.dtype)

    def predict_intensity(self, field, global_feature):
        positions = self.intensity_cell_centers.to(field).expand(field.shape[0], -1, -1)
        local = self._sample_field(field, positions)
        inputs = torch.cat((local, self.fourier_encode(positions),
                            global_feature[:, None].expand(-1, positions.shape[1], -1)), dim=-1)
        # Softplus and count probabilities stay FP32 even during BF16 AMP.
        return F.softplus(self.intensity_head(inputs).squeeze(-1).float()).clamp_min(1e-8)

    def sample_counts(self, rates, count_mode="sample"):
        sampling_rates = rates
        if self.allocation_mode == "uniform":
            # Preserve the learned global rate for dynamic K, while removing
            # all spatial preference from the cell allocation distribution.
            sampling_rates = rates.float().mean(dim=-1, keepdim=True).expand_as(rates)
        if self.fixed_gaussians is not None:
            return fixed_total_counts(sampling_rates, self.fixed_gaussians, count_mode,
                                      allocation_mode=self.allocation_mode)
        logits, log_partition, expected = bounded_poisson_statistics(sampling_rates, self.max_gaussians)
        if count_mode == "sample":
            totals = torch.distributions.Categorical(logits=logits.detach()).sample()
            maximum = int(totals.max().item())
            if maximum:
                cells = torch.multinomial(sampling_rates.detach().float(), maximum, replacement=True)
                active = torch.arange(maximum, device=rates.device)[None] < totals[:, None]
                counts = torch.zeros_like(rates, dtype=torch.long).scatter_add(1, cells, active.long())
            else:
                counts = torch.zeros_like(rates, dtype=torch.long)
        elif count_mode == "deterministic":
            totals = expected.detach().round().long().clamp(0, self.max_gaussians)
            counts = largest_remainder_counts(sampling_rates.detach(), totals)
        else:
            raise ValueError("count_mode must be 'sample' or 'deterministic'")
        if self.allocation_mode == "uniform":
            # Only the total-count distribution is parameterized in this mode.
            log_prob = logits.gather(1, totals[:, None]).squeeze(1) - log_partition
        else:
            count_float = counts.to(torch.float32)
            log_prob = (count_float * rates.float().log() - torch.lgamma(count_float + 1)).sum(-1) - log_partition
        return counts, totals, log_prob, expected

    def _positions_from_counts(self, cell_counts, totals, count_mode):
        batch, cells = cell_counts.shape
        maximum = int(totals.max().item())
        positions = torch.zeros(batch, maximum, 2, device=cell_counts.device, dtype=torch.float32)
        active = torch.arange(maximum, device=cell_counts.device)[None] < totals[:, None]
        gh, gw = self.intensity_grid
        for b in range(batch):
            n = int(totals[b].item())
            if not n:
                continue
            indices = torch.repeat_interleave(torch.arange(cells, device=cell_counts.device), cell_counts[b])
            if count_mode == "sample":
                offset = torch.rand(n, 2, device=cell_counts.device)
            else:
                # Reproducible positions within each cell, without learned slots.
                starts = torch.repeat_interleave(cell_counts[b].cumsum(0) - cell_counts[b], cell_counts[b])
                ordinal = torch.arange(n, device=cell_counts.device) - starts
                per_cell = cell_counts[b][indices]
                offset = torch.stack(((ordinal.float() + .5) / per_cell,
                                      torch.frac((ordinal.float() + .5) * .61803398875)), dim=-1)
            positions[b, :n, 0] = (indices.remainder(gw) + offset[:, 0]) / gw
            positions[b, :n, 1] = (indices.div(gw, rounding_mode="floor") + offset[:, 1]) / gh
        return positions, active

    def _decode_with_padding_mask(self, tokens, key_mask):
        """Use the original decoder's parameters with masked padded keys."""
        for attention, feed_forward in self.decoder.layers:
            normalized = attention.norm(tokens)
            batch, length, _ = normalized.shape
            q, k, v = (x.reshape(batch, length, attention.heads, -1).transpose(1, 2)
                       for x in attention.to_qkv(normalized).chunk(3, dim=-1))
            logits = torch.matmul(q, k.transpose(-1, -2)) * attention.scale
            logits = logits.masked_fill(~key_mask[:, None, None, :], torch.finfo(logits.dtype).min)
            weights = attention.dropout(torch.softmax(logits, dim=-1))
            output = torch.matmul(weights, v).transpose(1, 2).reshape(batch, length, -1)
            tokens = tokens + attention.to_out(output)
            tokens = tokens + feed_forward(tokens)
        return self.decoder.norm(tokens)

    def forward(self, img, focal_length=150.0, scale_factor=.15, return_imgs=False,
                loss_reduction="mean", return_mask=False, return_aux=False, count_mode=None):
        if loss_reduction not in {"mean", "sum"}:
            raise ValueError("loss_reduction must be 'mean' or 'sum'")
        if focal_length <= 0:
            raise ValueError("focal_length must be positive")
        mode = count_mode or ("sample" if self.training else "deterministic")
        patch_features, global_feature, visible, masked = self._visible_encoding(img)
        field = self._visible_feature_field(patch_features, visible, global_feature)
        rates = self.predict_intensity(field, global_feature)
        cell_counts, totals, log_prob, expected = self.sample_counts(rates, mode)
        positions, active = self._positions_from_counts(cell_counts, totals, mode)
        local = self._sample_field(field, positions)
        inputs = torch.cat((local, self.fourier_encode(positions).to(local),
                            global_feature[:, None].expand(-1, positions.shape[1], -1)), dim=-1)
        queries = self.dynamic_query(inputs)
        observed = patch_features + self.feat_pos_emb.weight
        tokens = torch.cat((observed, queries), dim=1)
        key_mask = torch.cat((torch.ones(observed.shape[:2], device=img.device, dtype=torch.bool), active), dim=1)
        decoded = self._decode_with_padding_mask(tokens, key_mask)[:, observed.shape[1]:]
        parameters = self.to_gaussians(decoded).float()
        predictions, means_list, colors_list = [], [], []
        for b, image in enumerate(img):
            n = int(totals[b].item())
            if n:
                raw = parameters[b, :n]
                means, quats, scales, opacities, colors = self.decode_gaussian_params(raw, scale_factor)
                # Orthographic projection: pixel = focal * world_xy + principal point.
                residual = raw[:, :2].tanh() * raw.new_tensor((.5 / self.intensity_grid[1],
                                                             .5 / self.intensity_grid[0]))
                uv = (positions[b, :n] + residual).clamp(0, 1)
                hw = raw.new_tensor((self.image_size[1], self.image_size[0]))
                principal = raw.new_tensor((self.image_size[1] // 2, self.image_size[0] // 2))
                # The inherited orthographic camera does not identify metric depth:
                # z is only a predicted latent ordering/clipping coordinate.
                means = torch.cat(((uv * hw - principal) / focal_length, means[:, 2:]), dim=-1)
                rendered, _, _ = self.rasterize(means, quats, scales, opacities, colors, focal_length)
                prediction = rendered[0].permute(2, 0, 1)
            else:
                # No splats => the renderer's white background, with zero pathwise
                # derivative. The discrete score-function term still learns rates.
                prediction = torch.ones_like(image, dtype=torch.float32) + parameters[b].sum() * 0
                means = parameters.new_empty(0, 3)
                colors = parameters.new_empty(0, 3)
            predictions.append(prediction)
            means_list.append(F.pad(means, (0, 0, 0, positions.shape[1] - n)))
            colors_list.append(F.pad(colors, (0, 0, 0, positions.shape[1] - n)))
        reconstruction = torch.stack(predictions)
        per_image_loss = (reconstruction.float() - img.float()).square().mean(dim=(1, 2, 3))
        loss = per_image_loss.mean() if loss_reduction == "mean" else per_image_loss.sum()
        gaussian_means, colors = torch.stack(means_list), torch.stack(colors_list)
        mask = None
        if return_mask:
            ph = self.image_size[0] // self.patch_size[0]
            pw = self.image_size[1] // self.patch_size[1]
            mask = torch.zeros(len(img), ph * pw, device=img.device, dtype=torch.bool)
            mask.scatter_(1, masked, True)
            mask = mask.reshape(len(img), 1, ph, pw).repeat_interleave(self.patch_size[0], 2)
            mask = mask.repeat_interleave(self.patch_size[1], 3)
        if return_aux:
            result = dict(reconstruction_loss_per_image=per_image_loss, count_log_prob=log_prob,
                          expected_count=expected, raw_expected_count=rates.sum(-1), counts=totals,
                          cell_counts=cell_counts, intensity=rates.reshape(len(img), *self.intensity_grid),
                          positions=positions, valid_gaussian_mask=active,
                          gaussian_means=gaussian_means, colors=colors)
            if return_imgs:
                result["reconstructions"] = reconstruction
            if return_mask:
                result["mask"] = mask
            return result
        if return_imgs:
            outputs = (loss, reconstruction, gaussian_means, colors)
            return (*outputs, mask) if return_mask else outputs
        return loss

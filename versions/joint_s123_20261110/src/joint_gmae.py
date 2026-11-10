"""Joint online training of spatial allocation, Gaussian queries and gain prediction.

The reconstruction task updates the complete dual-reader backbone. The signed
gain auxiliary task additionally updates the encoder and intensity reader through
shared features. Its current reconstruction and counterfactual labels are
detached. Discrete append decisions are not advertised as differentiable.

Unlike staged S3, the online backbone is never frozen. Labels are recomputed with
the current weights, in evaluation mode, for the exact context and placement
given to the gain predictor. No historical/EMA teacher is used.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import math

import torch
from torch import nn
from torch.nn import functional as F

from .gain_controller import (GainConfig, GainInferenceResult, append_cell_block,
                              slice_context, slice_placement)
from .gain_predictor import ReconstructionGainPredictor
from .spatial_gmae import SpatialIntensityGMAE


@contextmanager
def evaluating(module):
    """Temporarily disable dropout without touching parameters or grad flags."""
    modes = [(child, child.training) for child in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for child, training in modes:
            child.training = training


class JointGainPredictor(ReconstructionGainPredictor):
    """The staged gain head with differentiable cell/global feature inputs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Start close to zero physical gain while allowing nonzero shared-feature
        # gradients from the first update. Zero weights would block that path.
        nn.init.normal_(self.output_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.output_head[-1].bias)

    def configuration(self):
        return dict(super().configuration(), shared_feature_gradients=True,
                    reconstruction_gradients=False, fixed_gain_unit=True)

    def forward(self, context, reconstruction, placement, cell_features=None):
        batch, cells = len(reconstruction), math.prod(self.intensity_grid)
        if cell_features is None or cell_features.shape != (batch, cells, self.dim):
            raise ValueError("Differentiable cell_features [B,cells,D] are required")
        if context.global_feature.shape != (batch, self.dim):
            raise ValueError("Global features must match the gain predictor")
        if (placement.cell_counts.shape != (batch, cells)
                or placement.totals.shape != (batch,)
                or (placement.cell_counts < 0).any()
                or not torch.equal(placement.cell_counts.sum(-1), placement.totals)):
            raise ValueError("Malformed gain placement counts")
        # image_inputs intentionally detaches the current reconstruction. The
        # image branch itself remains trainable. The feature branch below does
        # not detach the online backbone's cell/global features.
        state = self.image_branch(self.image_inputs(context, reconstruction))
        centers = self.cell_centers.float()[None].expand(batch, -1, -1)
        with torch.autocast(device_type=state.device.type, enabled=False):
            sampled = F.grid_sample(state.float(), (2 * centers - 1)[:, None],
                mode="bilinear", padding_mode="border", align_corners=False)
        state_features = sampled.squeeze(2).transpose(1, 2).to(state.dtype)
        local = cell_features.to(state_features)
        counts = placement.cell_counts.float().log1p() / max(math.log1p(self.max_gaussians), 1e-8)
        total = placement.totals.float() / max(self.max_gaussians, 1)
        features = torch.cat((local,
            context.global_feature[:, None].expand(-1, cells, -1).to(local),
            self._coordinates(centers).to(local), state_features,
            counts[..., None].to(local), total[:, None, None].expand(-1, cells, -1).to(local)), -1)
        hidden = self.state_attention(self.input_projection(features))
        return self.output_head(hidden).squeeze(-1).float()

    def _coordinates(self, centers):
        from .spatial_reader import fourier_encode
        return fourier_encode(centers, self.fourier_bands)


def sample_candidate_cells(placement, candidates, capacity, block_size, *, generator=None):
    """Uniform candidates without replacement; capacity-invalid rows are -1."""
    cells = placement.cell_counts.shape[1]
    selected = torch.full((len(placement.totals), min(candidates, cells)), -1,
                          dtype=torch.long, device=placement.totals.device)
    for index, total in enumerate(placement.totals.tolist()):
        if total + block_size <= capacity:
            selected[index] = torch.randperm(cells, generator=generator)[:selected.shape[1]].to(selected.device)
    return selected


@torch.no_grad()
def online_candidate_gains(backbone, context, placement, reconstruction, targets,
                           selected_cells, block_size):
    """Stop-gradient signed MSE changes for independent same-state actions."""
    if backbone.training or any(child.training for child in backbone.modules()):
        raise ValueError("Online counterfactuals require eval mode, not frozen parameters")
    batch, cells = placement.cell_counts.shape
    if (selected_cells.ndim != 2 or selected_cells.shape[0] != batch
            or selected_cells.dtype != torch.long or selected_cells.device != placement.totals.device
            or (selected_cells < -1).any() or (selected_cells >= cells).any()):
        raise ValueError("Candidates must be valid int64 [B,m] cells or -1")
    if targets.shape != reconstruction.shape or len(targets) != batch:
        raise ValueError("Targets and current reconstruction must have the same image shape")
    if not torch.isfinite(targets).all() or not torch.isfinite(reconstruction).all():
        raise FloatingPointError("Nonfinite reconstruction/target for gain labels")
    labels = reconstruction.new_zeros(selected_cells.shape, dtype=torch.float32)
    valid = ((selected_cells >= 0)
             & (placement.totals[:, None] + block_size <= backbone.max_gaussians))
    with torch.autocast(device_type=targets.device.type, enabled=False):
        baseline_error = (reconstruction.float() - targets.float()).square()
        for candidate in range(selected_cells.shape[1]):
            active = valid[:, candidate]
            if not active.any():
                continue
            selected = selected_cells[:, candidate].masked_fill(~active, -1)
            alternative = append_cell_block(placement, selected, block_size,
                                           intensity_grid=backbone.intensity_grid)
            indices = active.nonzero(as_tuple=False).flatten()
            prediction = backbone.decode_and_render(slice_context(context, indices),
                slice_placement(alternative, indices)).reconstructions.float()
            # Subtract per pixel before reducing to preserve small signed gains.
            gain = (baseline_error[indices] - (prediction - targets[indices].float()).square()).mean((1, 2, 3))
            if not torch.isfinite(gain).all():
                raise FloatingPointError("Nonfinite online counterfactual gain")
            labels[indices, candidate] = gain
    return labels.detach(), valid.detach()


class JointGMAE(nn.Module):
    model_stage = "joint_s123"

    def __init__(self, *args, gain_scale=1e-3, gain_block_size=8,
                 gain_max_rounds=4, gain_candidates_per_state=4,
                 gain_exploration_prob=.5, gain_count_cost=.001,
                 gain_reference_budget=512., **kwargs):
        super().__init__()
        if "model_stage" in kwargs and kwargs.pop("model_stage") not in {"dual_ca", "joint_s123"}:
            raise ValueError("Joint training requires both spatial readers from the start")
        self.backbone = SpatialIntensityGMAE(*args, model_stage="dual_ca", **kwargs)
        self.gain_config = GainConfig(block_size=gain_block_size, max_rounds=gain_max_rounds,
            candidates_per_state=gain_candidates_per_state, exploration_prob=gain_exploration_prob,
            count_cost=gain_count_cost, reference_budget=gain_reference_budget)
        if gain_block_size > self.backbone.max_gaussians:
            raise ValueError("Gain block must fit within model Gaussian capacity")
        self.gain_predictor = JointGainPredictor(dim=self.backbone.decoder_dim,
            intensity_grid=self.backbone.intensity_grid, max_gaussians=self.backbone.max_gaussians,
            fourier_bands=self.backbone.fourier_bands,
            heads=self.backbone.reader_config["heads"], gain_scale=gain_scale)
        self.gain_predictor.trained_block_size = gain_block_size

    @property
    def reader_config(self):
        return self.backbone.reader_config

    @property
    def max_gaussians(self):
        return self.backbone.max_gaussians

    @property
    def intensity_grid(self):
        return self.backbone.intensity_grid

    @property
    def decoder_dim(self):
        return self.backbone.decoder_dim

    @property
    def fourier_bands(self):
        return self.backbone.fourier_bands

    @property
    def image_size(self):
        return self.backbone.image_size

    def configuration(self):
        return dict(model_stage=self.model_stage, backbone_stage="dual_ca",
            gain_config=asdict(self.gain_config), gain_predictor=self.gain_predictor.configuration(),
            gain_scale=float(self.gain_predictor.gain_scale),
            gain_label_source="same_step_online_backbone_eval_no_grad",
            gain_feature_gradients="encoder_and_intensity_reader",
            gain_reconstruction_gradients=False, discrete_controller_differentiable=False,
            gain_numeric_policy="fp32", frozen_parameters=False)

    def _base_state(self, context):
        rates, cell_features = self.backbone.predict_intensity_from_context(context)
        with torch.no_grad():
            counts, totals, _, expected = self.backbone.sample_counts(rates.detach(), "deterministic")
            placement = self.backbone.make_base_placement(counts, totals, "deterministic")
            reconstruction = self.backbone.decode_and_render(context, placement).reconstructions.detach()
        return placement, reconstruction, rates, cell_features, expected

    @torch.no_grad()
    def _prefix(self, context, placement, reconstruction, cell_features, depth, *, generator=None):
        config = self.gain_config
        cells = math.prod(self.intensity_grid)
        for _ in range(depth):
            eligible = placement.totals + config.block_size <= self.max_gaussians
            if not eligible.any():
                break
            scores = self.gain_predictor(context, reconstruction, placement, cell_features)
            chosen = scores.argmax(-1)
            uniform = torch.randint(cells, (len(eligible),), generator=generator).to(eligible.device)
            explore = (torch.rand(len(eligible), generator=generator) < config.exploration_prob).to(eligible.device)
            chosen = torch.where(explore, uniform, chosen).masked_fill(~eligible, -1)
            placement = append_cell_block(placement, chosen, config.block_size, self.intensity_grid)
            reconstruction = self.backbone.decode_and_render(context, placement).reconstructions.detach()
        return placement, reconstruction

    def gain_training_aux(self, images, visible_indices, *, generator=None):
        """A differentiable shared-feature branch with detached online labels."""
        with evaluating(self.backbone), torch.autocast(device_type=images.device.type, enabled=False):
            # Explicit indices keep the exact observation used for reconstruction.
            # Gradient recording stays enabled for encoder/intensity-reader features.
            context = self.backbone.encode_visible(images.float(), visible_indices=visible_indices)
            placement, reconstruction, _, cell_features, _ = self._base_state(context)
            depth = int(torch.randint(max(self.gain_config.max_rounds, 1), (1,), generator=generator))
            placement, reconstruction = self._prefix(context, placement, reconstruction,
                                                     cell_features, depth, generator=generator)
            selected = sample_candidate_cells(placement, self.gain_config.candidates_per_state,
                self.max_gaussians, self.gain_config.block_size, generator=generator)
            # Prediction and every candidate share these exact context, placement,
            # reconstruction tensors and current model parameters.
            normalized = self.gain_predictor(context, reconstruction, placement, cell_features)
            labels, valid = online_candidate_gains(self.backbone, context, placement,
                reconstruction, images, selected, self.gain_config.block_size)
            predicted = normalized.gather(1, selected.clamp_min(0))
            scale = self.gain_predictor.gain_scale.float()
            gain_loss = ((predicted - labels / scale).square())[valid].mean() if valid.any() else normalized.sum() * 0
            if not torch.isfinite(gain_loss):
                raise FloatingPointError("Nonfinite joint gain loss")
            zero = gain_loss.detach().new_zeros(())
            return dict(gain_loss=gain_loss, gain_mse=gain_loss.detach(),
                gain_valid_candidates=valid.sum().detach(),
                gain_label_rms=labels[valid].square().mean().sqrt() if valid.any() else zero,
                gain_predicted_mean=(predicted[valid].detach() * scale).mean() if valid.any() else zero,
                gain_label_mean=labels[valid].mean() if valid.any() else zero,
                gain_positive_fraction=(labels[valid] > 0).float().mean() if valid.any() else zero,
                gain_rollout_depth=zero.new_tensor(depth),
                gain_labels=labels, gain_candidate_cells=selected, gain_valid_mask=valid)

    def forward(self, img, focal_length=150., scale_factor=.15, return_imgs=False,
                loss_reduction="mean", return_mask=False, return_aux=False, count_mode=None,
                *, visible_indices=None, generator=None, return_cell_features=False,
                compute_gain=None):
        auxiliary = self.backbone(img, focal_length=focal_length, scale_factor=scale_factor,
            return_imgs=return_imgs, loss_reduction=loss_reduction, return_mask=return_mask,
            return_aux=True, count_mode=count_mode, visible_indices=visible_indices,
            generator=generator, return_cell_features=return_cell_features)
        if compute_gain is None:
            compute_gain = self.training and count_mode != "deterministic"
        if compute_gain:
            auxiliary.update(self.gain_training_aux(img, auxiliary["visible_indices"], generator=generator))
        else:
            zero = auxiliary["reconstruction_loss_per_image"].sum() * 0
            auxiliary.update(gain_loss=zero, gain_mse=zero.detach(),
                gain_valid_candidates=zero.detach(), gain_label_rms=zero.detach(),
                gain_predicted_mean=zero.detach(), gain_label_mean=zero.detach(),
                gain_positive_fraction=zero.detach(), gain_rollout_depth=zero.detach())
        auxiliary["model_stage"] = self.model_stage
        if return_aux:
            return auxiliary
        losses = auxiliary["reconstruction_loss_per_image"]
        loss = losses.mean() if loss_reduction == "mean" else losses.sum()
        if return_imgs:
            output = (loss, auxiliary["reconstructions"], auxiliary["gaussian_means"], auxiliary["colors"])
            return (*output, auxiliary["mask"]) if return_mask else output
        return loss

    @torch.no_grad()
    def predict_from_context(self, context, *, count_cost=None, reference_budget=None,
                             max_rounds=None):
        """Target-free deterministic decisions. No true-error acceptance/rollback."""
        config = self.gain_config
        rounds_limit = config.max_rounds if max_rounds is None else max_rounds
        if isinstance(rounds_limit, bool) or not isinstance(rounds_limit, int) or rounds_limit < 0:
            raise ValueError("max_rounds must be a nonnegative integer")
        cost = config.count_cost if count_cost is None else count_cost
        budget = config.reference_budget if reference_budget is None else reference_budget
        if not math.isfinite(cost) or cost < 0 or not math.isfinite(budget) or budget <= 0:
            raise ValueError("Invalid gain cost/reference budget")
        with evaluating(self), torch.autocast(device_type=context.features.device.type, enabled=False):
            placement, reconstruction, rates, cell_features, expected = self._base_state(context)
            base_reconstruction, base_count = reconstruction.clone(), placement.totals.clone()
            batch, device = len(base_count), base_count.device
            rounds = torch.zeros(batch, dtype=torch.long, device=device)
            chosen_cells = torch.full((batch, rounds_limit), -1, dtype=torch.long, device=device)
            chosen_gains = torch.zeros(batch, rounds_limit, device=device)
            stopped = torch.zeros(batch, dtype=torch.bool, device=device)
            reasons = ["max_rounds"] * batch
            threshold = cost * config.block_size / budget
            for round_index in range(rounds_limit):
                capacity = placement.totals + config.block_size > self.max_gaussians
                for index in ((~stopped) & capacity).nonzero(as_tuple=False).flatten().tolist():
                    reasons[index] = "capacity"
                stopped |= capacity
                if stopped.all():
                    break
                gains = self.gain_predictor.predicted_gain(context, reconstruction, placement, cell_features)
                if not torch.isfinite(gains).all():
                    raise FloatingPointError("Nonfinite joint controller scores")
                best_gain, best_cell = gains.max(-1)
                low = (~stopped) & (best_gain <= threshold)
                for index in low.nonzero(as_tuple=False).flatten().tolist():
                    reasons[index] = "predicted_gain"
                stopped |= low
                active = ~stopped
                if not active.any():
                    break
                selected = best_cell.masked_fill(~active, -1)
                placement = append_cell_block(placement, selected, config.block_size, self.intensity_grid)
                indices = active.nonzero(as_tuple=False).flatten()
                updated = self.backbone.decode_and_render(slice_context(context, indices),
                    slice_placement(placement, indices)).reconstructions
                reconstruction = reconstruction.clone()
                reconstruction[indices] = updated
                chosen_cells[active, round_index] = best_cell[active]
                chosen_gains[active, round_index] = best_gain[active]
                rounds += active.long()
            final_count = placement.totals.clone()
            return GainInferenceResult(reconstruction, base_reconstruction, placement, expected,
                base_count, final_count - base_count, final_count, rounds, chosen_cells,
                chosen_gains, reasons, rates, cell_features)

    @torch.no_grad()
    def predict(self, images, *, visible_indices=None, count_cost=None,
                reference_budget=None, max_rounds=None):
        with evaluating(self), torch.autocast(device_type=images.device.type, enabled=False):
            context = self.backbone.encode_visible(images.float(), visible_indices=visible_indices)
            return self.predict_from_context(context, count_cost=count_cost,
                reference_budget=reference_budget, max_rounds=max_rounds)

    @torch.no_grad()
    def evaluate_batch(self, images, *, count_cost=.001, reference_budget=512., visible_indices=None):
        """Return per-image validation outcomes and physical gain error sums."""
        with evaluating(self), torch.autocast(device_type=images.device.type, enabled=False):
            context = self.backbone.encode_visible(images.float(), visible_indices=visible_indices)
            result = self.predict_from_context(context, count_cost=count_cost, reference_budget=reference_budget)
            base_mse = (result.base_reconstructions - images.float()).square().mean((1, 2, 3))
            final_squared = (result.reconstructions - images.float()).square()
            final_mse = final_squared.mean((1, 2, 3))
            # Probe a fixed cell subset at the base state. The subset does not
            # depend on targets or predicted scores and consumes no random draws.
            base_counts, base_totals, _, _ = self.backbone.sample_counts(result.rates, "deterministic")
            base_placement = self.backbone.make_base_placement(base_counts, base_totals, "deterministic")
            cells = min(self.gain_config.candidates_per_state, math.prod(self.intensity_grid))
            selected = torch.linspace(0, math.prod(self.intensity_grid) - 1, cells,
                device=images.device).round().long()[None].expand(len(images), -1)
            labels, valid = online_candidate_gains(self.backbone, context, base_placement,
                result.base_reconstructions, images, selected, self.gain_config.block_size)
            predicted = self.gain_predictor.predicted_gain(context, result.base_reconstructions,
                base_placement, result.cell_features).gather(1, selected)
            def region_mse(mask):
                return final_squared.masked_fill(~mask, 0).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) * images.shape[1]).clamp_min(1)
            return dict(base_mse=base_mse, final_mse=final_mse,
                base_count=result.base_count, added_count=result.added_count, final_count=result.final_count,
                expected_count=result.base_expected_count,
                objective=final_mse + count_cost * result.final_count.float() / reference_budget,
                gain_squared_error_sum=(predicted - labels).square()[valid].sum(),
                gain_label_count=valid.sum(), gain_labels=labels, gain_valid_mask=valid,
                visible_mse=region_mse(context.visible_pixel_mask),
                masked_mse=region_mse(~context.visible_pixel_mask),
                reconstructions=result.reconstructions, base_reconstructions=result.base_reconstructions,
                mask=~context.visible_pixel_mask,
                intensity=result.rates.reshape(len(images), *self.intensity_grid),
                rounds_used=result.rounds_used, stop_reason=result.stop_reason)


def joint_validate_batch(model, images, **kwargs):
    return model.evaluate_batch(images, **kwargs)

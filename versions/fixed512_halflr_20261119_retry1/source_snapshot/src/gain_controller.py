"""Target-free gain inference and deterministic, append-only Gaussian actions."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math

import torch

from .spatial_gmae import GaussianPlacement


APPEND_ACTION_VERSION = "cell_kronecker_v1"


@dataclass(frozen=True)
class GainConfig:
    block_size: int = 8
    max_rounds: int = 4
    candidates_per_state: int = 4
    exploration_prob: float = .5
    count_cost: float = .001
    reference_budget: float = 512.
    action_version: str = APPEND_ACTION_VERSION

    def __post_init__(self):
        for name in ("block_size", "candidates_per_state"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.max_rounds, bool) or not isinstance(self.max_rounds, int) or self.max_rounds < 0:
            raise ValueError("max_rounds must be a nonnegative integer")
        if not math.isfinite(self.exploration_prob) or not 0 <= self.exploration_prob <= 1:
            raise ValueError("exploration_prob must be in [0, 1]")
        if not math.isfinite(self.count_cost) or self.count_cost < 0:
            raise ValueError("count_cost must be finite and nonnegative")
        if not math.isfinite(self.reference_budget) or self.reference_budget <= 0:
            raise ValueError("reference_budget must be finite and positive")
        if self.action_version != APPEND_ACTION_VERSION:
            raise ValueError("unsupported append action version")


@dataclass(frozen=True)
class AppendAction:
    selected_cells: torch.Tensor
    added_positions: torch.Tensor
    active_mask: torch.Tensor
    base_totals: torch.Tensor
    base_cell_counts: torch.Tensor
    block_size: int
    version: str = APPEND_ACTION_VERSION


@dataclass(frozen=True)
class GainInferenceResult:
    reconstructions: torch.Tensor
    base_reconstructions: torch.Tensor
    placement: GaussianPlacement
    base_expected_count: torch.Tensor
    base_count: torch.Tensor
    added_count: torch.Tensor
    final_count: torch.Tensor
    rounds_used: torch.Tensor
    selected_cells: torch.Tensor
    selected_predicted_gains: torch.Tensor
    stop_reason: list[str]
    rates: torch.Tensor
    cell_features: torch.Tensor

    @property
    def counts(self):
        """Actual final counts; the Poisson expectation belongs to the base only."""
        return self.final_count

    @property
    def reconstruction(self):
        return self.reconstructions

    @property
    def base_reconstruction(self):
        return self.base_reconstructions


def _validate_placement(placement):
    positions, valid, counts, totals = (placement.positions, placement.valid_mask,
                                       placement.cell_counts, placement.totals)
    if positions.ndim != 3 or positions.shape[-1] != 2 or not positions.is_floating_point():
        raise ValueError("placement positions must be floating [B,Kpad,2]")
    batch, maximum = positions.shape[:2]
    if batch == 0 or valid.shape != (batch, maximum) or valid.dtype != torch.bool:
        raise ValueError("placement valid_mask must be bool [B,Kpad] with nonempty batch")
    if (counts.ndim != 2 or counts.shape[0] != batch or counts.shape[1] == 0
            or counts.dtype != torch.long or totals.shape != (batch,) or totals.dtype != torch.long
            or placement.cell_ids.shape != valid.shape or placement.cell_ids.dtype != torch.long):
        raise ValueError("placement counts, totals and cell_ids have inconsistent shapes or dtypes")
    if any(tensor.device != positions.device for tensor in (valid, counts, totals, placement.cell_ids)):
        raise ValueError("placement tensors must share one device")
    expected_mask = torch.arange(maximum, device=positions.device)[None] < totals[:, None]
    if ((counts < 0).any() or (totals < 0).any() or (totals > maximum).any()
            or not torch.equal(valid, expected_mask) or not torch.equal(counts.sum(-1), totals)):
        raise ValueError("placement must have valid prefixes and counts summing to totals")
    if not torch.isfinite(positions[valid]).all() or (positions[valid] < 0).any() or (positions[valid] > 1).any():
        raise ValueError("valid anchors must have finite coordinates in [0,1]")
    if ((placement.cell_ids[valid] < 0).any() or (placement.cell_ids[valid] >= counts.shape[1]).any()
            or (placement.cell_ids[~valid] != -1).any()):
        raise ValueError("placement cell IDs are outside the valid cell range")
    actual_counts = torch.zeros_like(counts)
    actual_counts.scatter_add_(1, placement.cell_ids.clamp_min(0), valid.long())
    if not torch.equal(actual_counts, counts):
        raise ValueError("placement cell IDs must agree with source-cell counts")


def make_append_action(placement, selected_cells, block_size, intensity_grid=(8, 8)):
    """Create a reusable action without moving or changing any existing anchor."""
    _validate_placement(placement)
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if (len(intensity_grid) != 2 or any(isinstance(x, bool) or int(x) != x or x <= 0 for x in intensity_grid)
            or math.prod(intensity_grid) != placement.cell_counts.shape[1]):
        raise ValueError("intensity_grid must match placement cell_counts")
    batch = len(placement.totals)
    if (not isinstance(selected_cells, torch.Tensor) or selected_cells.shape != (batch,)
            or selected_cells.dtype != torch.long or selected_cells.device != placement.positions.device):
        raise ValueError("selected_cells must be int64 [B] on the placement device")
    cells = placement.cell_counts.shape[1]
    if (selected_cells < -1).any() or (selected_cells >= cells).any():
        raise ValueError("selected cell must be -1 (inactive) or a valid cell ID")
    active = selected_cells >= 0
    safe_cells = selected_cells.clamp_min(0)
    current = placement.cell_counts.gather(1, safe_cells[:, None]).squeeze(1)
    gh, gw = (int(x) for x in intensity_grid)
    with torch.autocast(device_type=placement.positions.device.type, enabled=False):
        ordinal = current.float()[:, None] + torch.arange(1, block_size + 1,
            device=placement.positions.device, dtype=torch.float32)[None]
        u = torch.frac(ordinal * ((math.sqrt(5) - 1) / 2))
        v = torch.frac(ordinal * (math.sqrt(2) - 1))
        x = (safe_cells.remainder(gw).float()[:, None] + u) / gw
        y = (safe_cells.div(gw, rounding_mode="floor").float()[:, None] + v) / gh
        added_positions = torch.stack((x, y), dim=-1).masked_fill(~active[:, None, None], 0)
    return AppendAction(selected_cells.clone(), added_positions, active.clone(),
        placement.totals.clone(), current.clone(), block_size)


def apply_append_action(placement, action):
    """Execute the exact coordinates saved by make_append_action, without RNG."""
    _validate_placement(placement)
    if action.version != APPEND_ACTION_VERSION:
        raise ValueError("unsupported append action version")
    batch = len(placement.totals)
    device = placement.positions.device
    if (isinstance(action.block_size, bool) or not isinstance(action.block_size, int)
            or action.block_size <= 0 or action.selected_cells.shape != (batch,)
            or action.selected_cells.dtype != torch.long or action.selected_cells.device != device
            or action.active_mask.shape != (batch,) or action.active_mask.dtype != torch.bool
            or action.active_mask.device != device or action.base_totals.shape != (batch,)
            or action.base_cell_counts.shape != (batch,)
            or action.added_positions.shape != (batch, action.block_size, 2)
            or action.added_positions.dtype != torch.float32 or action.added_positions.device != device):
        raise ValueError("malformed append action tensors")
    if ((action.selected_cells < -1).any()
            or (action.selected_cells >= placement.cell_counts.shape[1]).any()
            or not torch.equal(action.active_mask, action.selected_cells >= 0)
            or not torch.isfinite(action.added_positions).all()
            or (action.added_positions < 0).any() or (action.added_positions > 1).any()):
        raise ValueError("invalid append action cell IDs, coordinates, or active mask")
    if not torch.equal(placement.totals, action.base_totals):
        raise ValueError("append action belongs to a different placement total")
    current = placement.cell_counts.gather(1, action.selected_cells.clamp_min(0)[:, None]).squeeze(1)
    if not torch.equal(current, action.base_cell_counts):
        raise ValueError("append action belongs to different source-cell counts")
    totals = placement.totals + action.active_mask.long() * action.block_size
    maximum = int(totals.max().item())
    positions = torch.zeros(len(totals), maximum, 2, device=totals.device, dtype=torch.float32)
    valid = torch.arange(maximum, device=totals.device)[None] < totals[:, None]
    cell_ids = torch.full(valid.shape, -1, device=totals.device, dtype=torch.long)
    cell_counts = placement.cell_counts.clone()
    for index in range(len(totals)):
        old_total = int(placement.totals[index].item())
        positions[index, :old_total] = placement.positions[index, :old_total]
        cell_ids[index, :old_total] = placement.cell_ids[index, :old_total]
        if action.active_mask[index]:
            positions[index, old_total:old_total + action.block_size] = action.added_positions[index]
            cell_ids[index, old_total:old_total + action.block_size] = action.selected_cells[index]
            cell_counts[index, action.selected_cells[index]] += action.block_size
    return GaussianPlacement(positions, valid, cell_ids, cell_counts, totals)


def append_cell_block(placement, selected_cells, block_size, intensity_grid=(8, 8)):
    return apply_append_action(placement, make_append_action(
        placement, selected_cells, block_size, intensity_grid=intensity_grid))


def slice_context(context, indices):
    """Select observations without re-encoding, drawing masks or retaining targets."""
    return replace(context, **{field.name: getattr(context, field.name)[indices]
        for field in fields(context) if isinstance(getattr(context, field.name), torch.Tensor)})


def slice_placement(placement, indices):
    return GaussianPlacement(*(getattr(placement, field.name)[indices] for field in fields(placement)))


def require_frozen_teacher(teacher):
    if getattr(teacher, "model_stage", None) != "dual_ca":
        raise ValueError("S3 teacher must be a dual_ca (S2) model")
    if teacher.training or any(module.training for module in teacher.modules()):
        raise ValueError("S3 teacher must be in eval mode")
    if any(parameter.requires_grad for parameter in teacher.parameters()):
        raise ValueError("S3 teacher parameters must all have requires_grad=False")
    if any(parameter.is_floating_point() and parameter.dtype != torch.float32
           for parameter in teacher.parameters()):
        raise ValueError("S3 teacher parameters must use FP32")
    if any(buffer.is_floating_point() and buffer.dtype != torch.float32
           for buffer in teacher.buffers()):
        raise ValueError("S3 teacher floating-point buffers must use FP32")
    if teacher.max_gaussians < 0:
        raise ValueError("S3 teacher max_gaussians must be nonnegative")


@torch.no_grad()
def build_base_state(context, teacher, *, focal_length=150., scale_factor=.15):
    """Run deterministic S2 base inference using an already encoded context."""
    require_frozen_teacher(teacher)
    with torch.autocast(device_type=context.features.device.type, enabled=False):
        rates, cell_features = teacher.predict_intensity_from_context(context)
        counts, totals, _, expected = teacher.sample_counts(rates, "deterministic")
        placement = teacher.make_base_placement(counts, totals, "deterministic")
        reconstruction = teacher.decode_and_render(context, placement,
            focal_length=focal_length, scale_factor=scale_factor).reconstructions
    return placement, reconstruction.detach(), rates.detach(), cell_features.detach(), expected.detach()


@torch.no_grad()
def predict_with_gain(context, teacher, gain_predictor, config=None, *, focal_length=150., scale_factor=.15):
    """Execute gain decisions without targets, real-error acceptance, or rollback."""
    config = config or GainConfig()
    if not isinstance(config, GainConfig):
        raise ValueError("config must be a GainConfig")
    require_frozen_teacher(teacher)
    if gain_predictor.training or any(module.training for module in gain_predictor.modules()):
        raise ValueError("gain predictor must be in eval mode for inference")
    trained_block_size = getattr(gain_predictor, "trained_block_size", None)
    if trained_block_size is not None and trained_block_size != config.block_size:
        raise ValueError("block_size differs from the action used to train this gain predictor")
    gain_scale = torch.as_tensor(gain_predictor.gain_scale, device=context.features.device).float()
    if gain_scale.numel() != 1 or not torch.isfinite(gain_scale).all() or (gain_scale <= 0).any():
        raise ValueError("gain_scale must be a finite positive scalar")
    gain_scale = gain_scale.reshape(())
    placement, reconstruction, rates, cell_features, expected = build_base_state(
        context, teacher, focal_length=focal_length, scale_factor=scale_factor)
    base_reconstruction = reconstruction.clone()
    base_count = placement.totals.clone()
    batch = len(base_count)
    device = base_count.device
    rounds = torch.zeros(batch, dtype=torch.long, device=device)
    selected_cells = torch.full((batch, config.max_rounds), -1, device=device, dtype=torch.long)
    selected_gains = torch.zeros(batch, config.max_rounds, device=device, dtype=torch.float32)
    stopped = torch.zeros(batch, device=device, dtype=torch.bool)
    reasons = ["max_rounds"] * batch
    threshold = config.count_cost * config.block_size / config.reference_budget
    for round_index in range(config.max_rounds):
        capacity = placement.totals + config.block_size > teacher.max_gaussians
        for index in ((~stopped) & capacity).nonzero(as_tuple=False).flatten().tolist():
            reasons[index] = "capacity"
        stopped |= capacity
        if stopped.all():
            break
        with torch.autocast(device_type=context.features.device.type, enabled=False):
            normalized = gain_predictor(context, reconstruction, placement, cell_features=cell_features)
            gains = normalized.float() * gain_scale
        if gains.shape != placement.cell_counts.shape or not torch.isfinite(gains).all():
            raise FloatingPointError("gain predictor must return finite [B,cells] scores")
        # torch.argmax returns the first index on ties, so the cell-ID tie break is stable.
        best_gains, best_cells = gains.max(dim=-1)
        low_gain = (~stopped) & (best_gains <= threshold)
        for index in low_gain.nonzero(as_tuple=False).flatten().tolist():
            reasons[index] = "predicted_gain"
        stopped |= low_gain
        active = ~stopped
        if not active.any():
            break
        selected = best_cells.masked_fill(~active, -1)
        action = make_append_action(placement, selected, config.block_size, teacher.intensity_grid)
        placement = apply_append_action(placement, action)
        active_indices = active.nonzero(as_tuple=False).flatten()
        with torch.autocast(device_type=context.features.device.type, enabled=False):
            updated = teacher.decode_and_render(slice_context(context, active_indices),
                slice_placement(placement, active_indices), focal_length=focal_length,
                scale_factor=scale_factor).reconstructions
        reconstruction = reconstruction.clone()
        reconstruction[active_indices] = updated
        selected_cells[active, round_index] = best_cells[active]
        selected_gains[active, round_index] = best_gains[active]
        rounds += active.long()
    final_count = placement.totals.clone()
    return GainInferenceResult(reconstruction, base_reconstruction, placement, expected,
        base_count, final_count - base_count, final_count, rounds,
        selected_cells, selected_gains, reasons, rates, cell_features)

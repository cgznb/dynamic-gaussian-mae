"""Training-only counterfactual gain labels; targets never enter the controller."""
from __future__ import annotations

import torch

from src.gain_controller import (append_cell_block, require_frozen_teacher,
                                 slice_context, slice_placement)


@torch.no_grad()
def supervise_candidates(context, teacher, placement, base_reconstruction, targets,
                         selected_cells, block_size, intensity_grid=None,
                         *, focal_length=150., scale_factor=.15):
    """Return detached signed full-image gains and valid masks, both [B,m].

    Every candidate is independently appended to the exact same placement. A
    negative candidate cell marks padding. Capacity failures remain invalid;
    their zero storage values must not be treated as supervised zero gains.
    """
    require_frozen_teacher(teacher)
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    batch = len(placement.totals)
    if (selected_cells.ndim != 2 or selected_cells.shape[0] != batch
            or selected_cells.dtype != torch.long or selected_cells.device != placement.totals.device):
        raise ValueError("selected_cells must be int64 [B,m] on the placement device")
    if (targets.shape != base_reconstruction.shape or len(targets) != batch
            or targets.device != base_reconstruction.device):
        raise ValueError("targets and current reconstruction must share [B,C,H,W] shape and device")
    if not torch.isfinite(targets).all() or not torch.isfinite(base_reconstruction).all():
        raise ValueError("target and current reconstruction must be finite")
    cells = placement.cell_counts.shape[1]
    if (selected_cells < -1).any() or (selected_cells >= cells).any():
        raise ValueError("candidate cell must be -1 (invalid) or a valid cell ID")
    labels = torch.zeros(selected_cells.shape, device=selected_cells.device, dtype=torch.float32)
    valid = ((selected_cells >= 0)
             & (placement.totals[:, None] + block_size <= teacher.max_gaussians))
    grid = teacher.intensity_grid if intensity_grid is None else intensity_grid
    with torch.autocast(device_type=targets.device.type, enabled=False):
        # Per-pixel subtraction before reduction preserves small gain differences.
        current_error = (base_reconstruction.float() - targets.float()).square()
        for candidate in range(selected_cells.shape[1]):
            active = valid[:, candidate]
            if not active.any():
                continue
            selected = selected_cells[:, candidate].masked_fill(~active, -1)
            alternative = append_cell_block(placement, selected, block_size, intensity_grid=grid)
            indices = active.nonzero(as_tuple=False).flatten()
            prediction = teacher.decode_and_render(slice_context(context, indices),
                slice_placement(alternative, indices), focal_length=focal_length,
                scale_factor=scale_factor).reconstructions.float()
            candidate_error = (prediction - targets[indices].float()).square()
            gains = (current_error[indices] - candidate_error).mean(dim=(1, 2, 3))
            if not torch.isfinite(gains).all():
                raise FloatingPointError("nonfinite counterfactual gain labels")
            labels[indices, candidate] = gains
    return labels.detach(), valid.detach()


# Explicit alias for callers using the design document's descriptive name.
candidate_gain_labels = supervise_candidates

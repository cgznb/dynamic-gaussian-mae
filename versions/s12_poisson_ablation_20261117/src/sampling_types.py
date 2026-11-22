"""Hard cardinality with differentiable continuous anchors; no source cells."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingState:
    positions: torch.Tensor
    valid_mask: torch.Tensor
    totals: torch.Tensor
    expected_count: torch.Tensor
    total_log_prob: torch.Tensor
    raw_rate_sum: torch.Tensor
    spatial_weights: torch.Tensor
    diagnostics: dict
    spatial_log_prob: torch.Tensor | None = None

    def validate(self, context, maximum):
        batch, device = len(context.features), context.features.device
        if (self.positions.ndim != 3 or self.positions.shape[0] != batch
                or self.positions.shape[-1] != 2 or not self.positions.is_floating_point()):
            raise ValueError("continuous positions must be floating [batch,slots,2]")
        shape = self.positions.shape[:2]
        if (self.valid_mask.shape != shape or self.valid_mask.dtype != torch.bool
                or self.totals.shape != (batch,) or self.totals.dtype != torch.int64):
            raise ValueError("continuous masks and totals have incompatible shape/type")
        tensors = (self.positions, self.valid_mask, self.totals, self.expected_count,
                   self.total_log_prob, self.raw_rate_sum, self.spatial_weights)
        if any(t.device != device for t in tensors):
            raise ValueError("sampling state and context must share a device")
        if self.spatial_log_prob is not None:
            if (self.spatial_log_prob.shape != (batch,) or self.spatial_log_prob.device != device
                    or not torch.isfinite(self.spatial_log_prob).all()):
                raise ValueError("spatial log density must be finite [batch] on the context device")
        if ((self.totals < 0).any() or (self.totals > maximum).any()
                or (self.totals > shape[1]).any() or shape[1] > maximum):
            raise ValueError("hard counts exceed storage or capacity")
        prefix = torch.arange(shape[1], device=device)[None] < self.totals[:, None]
        if not torch.equal(prefix, self.valid_mask):
            raise ValueError("valid positions must form a prefix of length K")
        for value in (self.expected_count, self.total_log_prob, self.raw_rate_sum):
            if value.shape != (batch,) or not torch.isfinite(value).all():
                raise ValueError("per-image sampling statistics must be finite")
        if ((self.expected_count < 0).any() or (self.expected_count > maximum+1e-3).any()
                or (self.raw_rate_sum <= 0).any() or (self.total_log_prob > 1e-5).any()):
            raise ValueError("sampling statistics are outside their support")
        if (self.spatial_weights.ndim != 3 or self.spatial_weights.shape[0] != batch
                or not torch.isfinite(self.spatial_weights).all() or (self.spatial_weights < 0).any()
                or not torch.allclose(self.spatial_weights.sum((-2,-1)),
                                      self.spatial_weights.new_ones(batch),atol=2e-6,rtol=2e-6)):
            raise ValueError("spatial basis weights must be normalized [batch,height,width]")
        active = self.positions[self.valid_mask]
        if not torch.isfinite(active).all() or ((active < 0) | (active > 1)).any():
            raise ValueError("active coordinates must lie in [0,1]")

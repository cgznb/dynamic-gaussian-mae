"""Total-only bounded Poisson sampling for transport_score (no soft gates)."""
from dataclasses import dataclass

import torch

from .intensity_gmae import bounded_poisson_statistics


@dataclass(frozen=True)
class TotalCountSample:
    totals: torch.Tensor
    log_prob: torch.Tensor
    expected: torch.Tensor


def sample_total_count(rates, maximum, mode="sample", generator=None):
    if (rates.ndim != 2 or len(rates) == 0 or rates.shape[1] == 0
            or not rates.is_floating_point() or not torch.isfinite(rates).all() or (rates <= 0).any()):
        raise ValueError("rates must be finite positive [batch,cells]")
    with torch.autocast(device_type=rates.device.type, enabled=False):
        logits, _, expected = bounded_poisson_statistics(rates, maximum)
        log_probabilities = torch.log_softmax(logits, -1)
        if mode == "sample":
            totals = torch.multinomial(log_probabilities.detach().exp(), 1, generator=generator).squeeze(-1)
        elif mode == "deterministic":
            totals = expected.detach().round().long().clamp(0, maximum)
        else:
            raise ValueError("unknown count mode")
        log_prob = log_probabilities.gather(-1, totals[:, None]).squeeze(-1)
    return TotalCountSample(totals, log_prob, expected)

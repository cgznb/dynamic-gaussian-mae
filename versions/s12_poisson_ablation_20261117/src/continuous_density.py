"""Parameter-free spatial density and first-order implicit inverse-CDF sampling.

Production statistics use FP32 outside autocast; FP64 inputs stay FP64 for
mathematical tests. The inverse has a correct first derivative, not a Hessian.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class DensityConfig:
    bandwidth_cells: float = 0.65
    uniform_mix: float = 0.001
    inverse_iterations: int = 32
    eval_position_seed: int = 2044

    def __post_init__(self):
        if not math.isfinite(self.bandwidth_cells) or self.bandwidth_cells <= 0:
            raise ValueError("density bandwidth must be finite and positive")
        if not math.isfinite(self.uniform_mix) or not 0 < self.uniform_mix < 1:
            raise ValueError("density uniform mix must be in (0,1)")
        if (isinstance(self.inverse_iterations, bool) or not isinstance(self.inverse_iterations, int)
                or not 24 <= self.inverse_iterations <= 80):
            raise ValueError("inverse CDF iterations must be an integer in [24,80]")
        if (isinstance(self.eval_position_seed, bool) or not isinstance(self.eval_position_seed, int)
                or not 0 <= self.eval_position_seed < 2**63):
            raise ValueError("evaluation position seed must be a nonnegative int64")


class TruncatedGaussianBasis:
    """Uniform component followed by normalized Gaussian bases on [0,1]."""
    def __init__(self, cells, bandwidth_cells, reference):
        centers = (torch.arange(cells, device=reference.device, dtype=reference.dtype) + 0.5) / cells
        self.centers = centers
        self.sigma = bandwidth_cells / cells
        self.lower = torch.special.ndtr(-centers / self.sigma)
        self.normalizer = torch.special.ndtr((1 - centers) / self.sigma) - self.lower
        if not torch.isfinite(self.normalizer).all() or (self.normalizer <= 0).any():
            raise ValueError("density bandwidth is numerically degenerate")

    def cdf(self, value):
        normal = (torch.special.ndtr((value[..., None] - self.centers) / self.sigma)
                  - self.lower) / self.normalizer
        return torch.cat((value[..., None], normal), -1)

    def pdf(self, value):
        z = (value[..., None] - self.centers) / self.sigma
        normal = torch.exp(-0.5 * z.square()) / (math.sqrt(2 * math.pi) * self.sigma * self.normalizer)
        return torch.cat((torch.ones_like(value[..., None]), normal), -1)


def implicit_inverse_cdf(noise, weights, basis, iterations):
    """Return roots, residuals, and densities; differentiate mixture weights.

    Weights broadcast to [..., Q, components]. Noise is external randomness.
    The zero-valued correction retains the complete upstream weight graph,
    including the y dependence of the conditional x mixture.
    """
    with torch.no_grad():
        lo, hi = torch.zeros_like(noise), torch.ones_like(noise)
        for _ in range(iterations):
            mid = (lo + hi) * 0.5
            below = (basis.cdf(mid) * weights).sum(-1) < noise
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        root = (lo + hi) * 0.5
    cdf = (basis.cdf(root) * weights).sum(-1)
    pdf = (basis.pdf(root) * weights).sum(-1).detach()
    if not torch.isfinite(pdf).all() or (pdf <= 0).any():
        raise FloatingPointError("inverse CDF encountered a nonpositive/nonfinite PDF")
    corrected = root - (cdf - cdf.detach()) / pdf
    return corrected, (cdf.detach() - noise).abs(), pdf


class ContinuousDensitySampler(nn.Module):
    """Fixed separable truncated Gaussian bases; no trainable parameters."""
    basis_version = "truncated_gaussian_separable_v1"
    position_sequence_version = "sobol_scrambled_xy_v1"

    def __init__(self, grid, maximum, config=None):
        super().__init__()
        self.grid = tuple(grid)
        if len(self.grid) != 2 or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in self.grid):
            raise ValueError("density grid must contain two positive integers")
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 0:
            raise ValueError("maximum must be a nonnegative integer")
        self.maximum = maximum
        self.config = config or DensityConfig()
        engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=self.config.eval_position_seed)
        noise = engine.draw(maximum, dtype=torch.float64) if maximum else torch.empty(0, 2, dtype=torch.float64)
        # Regenerated from configuration; adds no model-state keys or parameters.
        self.register_buffer("eval_noise", noise, persistent=False)

    def noise(self, batch, slots, reference, mode, generator=None):
        if not 0 <= slots <= self.maximum:
            raise ValueError("requested position slots exceed capacity")
        if mode == "sample":
            return torch.rand(batch, slots, 2, device=reference.device, dtype=reference.dtype, generator=generator)
        if mode == "deterministic":
            return self.eval_noise[:slots].to(reference)[None].expand(batch, -1, -1)
        raise ValueError("unknown count/position mode")

    def forward(self, weights, xy_noise):
        if weights.ndim != 3 or tuple(weights.shape[1:]) != self.grid:
            raise ValueError("density weights must have shape [batch,grid_height,grid_width]")
        if (xy_noise.ndim != 3 or xy_noise.shape[0] != len(weights) or xy_noise.shape[-1] != 2
                or xy_noise.shape[1] > self.maximum or xy_noise.device != weights.device):
            raise ValueError("position noise must have shape [batch,slots,2] on the weights device")
        if (not weights.is_floating_point() or not xy_noise.is_floating_point()
                or not torch.isfinite(weights).all() or (weights < 0).any()
                or not torch.isfinite(xy_noise).all() or ((xy_noise < 0) | (xy_noise > 1)).any()):
            raise ValueError("density weights/noise must be finite and in their support")
        dtype = torch.float64 if weights.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=weights.device.type, enabled=False):
            w, noise = weights.to(dtype), xy_noise.detach().to(dtype)
            if not torch.allclose(w.sum((-2, -1)), w.new_ones(len(w)), atol=2e-6, rtol=2e-6):
                raise ValueError("density weights must sum to one")
            if noise.shape[1] == 0:
                zero = w.sum((-2, -1)) * 0
                return noise + zero[:, None, None], dict(cdf_residual_max=zero.detach(),
                    minimum_pdf=zero.detach() + 1, conditional_weight_error_max=zero.detach())
            eps = self.config.uniform_mix
            y_basis = TruncatedGaussianBasis(self.grid[0], self.config.bandwidth_cells, w)
            x_basis = TruncatedGaussianBasis(self.grid[1], self.config.bandwidth_cells, w)
            marginal = torch.cat((w.new_full((len(w), 1), eps), (1-eps)*w.sum(-1)), -1)
            # Noise coordinates are consistently (x,y), matching model anchors.
            y, y_error, y_pdf = implicit_inverse_cdf(noise[..., 1], marginal[:, None],
                                                    y_basis, self.config.inverse_iterations)
            # y must retain its graph: x depends on y through these weights.
            vertical_pdf = y_basis.pdf(y)[..., 1:]
            contributions = (1-eps)*torch.einsum("bqa,bac->bqc", vertical_pdf, w)
            marginal_pdf = eps + contributions.sum(-1)
            conditional = torch.cat(((eps/marginal_pdf)[..., None],
                                     contributions/marginal_pdf[..., None]), -1)
            x, x_error, x_pdf = implicit_inverse_cdf(noise[..., 0], conditional, x_basis,
                                                    self.config.inverse_iterations)
            return torch.stack((x, y), -1), dict(
                cdf_residual_max=torch.maximum(x_error.amax(-1), y_error.amax(-1)),
                minimum_pdf=torch.minimum(x_pdf.amin(-1), y_pdf.amin(-1)),
                conditional_weight_error_max=(conditional.detach().sum(-1)-1).abs().amax(-1))

    def density(self, weights, positions):
        """Normalized joint PDF, useful for distribution checks and diagnostics."""
        dtype = torch.float64 if weights.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=weights.device.type, enabled=False):
            w, xy = weights.to(dtype), positions.to(dtype)
            yp = TruncatedGaussianBasis(self.grid[0], self.config.bandwidth_cells, w).pdf(xy[..., 1])[..., 1:]
            xp = TruncatedGaussianBasis(self.grid[1], self.config.bandwidth_cells, w).pdf(xy[..., 0])[..., 1:]
            return self.config.uniform_mix + (1-self.config.uniform_mix)*torch.einsum("bqa,bac,bqc->bq", yp, w, xp)

    def joint_log_prob(self, weights, positions, valid_mask):
        """Score likelihood of iid ordered anchors, with samples held fixed.

        A PDF is not a categorical probability: its log can be positive.
        Summing over active K anchors is required; averaging would scale the
        spatial policy gradient by 1/K. Padding contributes exactly zero.
        """
        if valid_mask.shape != positions.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("spatial score requires a boolean mask matching positions")
        samples = positions.detach().masked_fill(~valid_mask[..., None], 0)
        return self.density(weights, samples).log().masked_fill(~valid_mask, 0).sum(-1)

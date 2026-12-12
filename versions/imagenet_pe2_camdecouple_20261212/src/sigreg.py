"""Differentiable Epps--Pulley SIGReg utilities used by the PE2 LeWorldModel.

Everything here is deliberately float32: the characteristic function relies on
cos()/sin()/exp() and collapses catastrophically in bf16.  In distributed runs
the projected characteristic functions are averaged across ranks, but the
autograd path stays local so that DDP's own gradient averaging is the *only*
world-size scaling applied during backward (see the module-level contract below).

DDP gradient contract
---------------------
For ``W`` ranks with local empirical characteristic functions ``phi_r`` and the
global mean ``bar_phi = 1/W * sum_r phi_r``, a scalar loss ``L(bar_phi)`` has
true total gradient ``dL/dtheta = (dL/dbar_phi) * (1/W) * sum_r dphi_r/dtheta``.
DDP already averages local parameter gradients after backward, so each rank must
receive exactly ``g_r = (dL/dbar_phi) * dphi_r/dtheta``.  ``_DDPAllReduceMean``
therefore all-reduces in forward (AVG) and returns ``grad_output`` unchanged in
backward -- dividing there too would double-apply the ``1/W``.

The integral is reported in its natural, unscaled units: its gradient already
carries the ``1/N`` mean, so it matches a ``mean``-reduced reconstruction MSE and
is invariant to ``world_size`` and ``batch_size``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist


class _DDPAllReduceMean(torch.autograd.Function):
    """All-reduce (mean) in forward; leave the backward gradient untouched."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            y = x.clone()
            try:
                dist.all_reduce(y, op=dist.ReduceOp.AVG)
            except (RuntimeError, ValueError):
                # Gloo in the sealed environment does not implement AVG; SUM/W
                # is numerically identical in forward and keeps backward local.
                dist.all_reduce(y, op=dist.ReduceOp.SUM)
                y.div_(float(dist.get_world_size()))
            return y
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # Identity by contract: DDP averages parameter gradients itself.
        return grad_output


def _dist_active() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _sample_unit_slices(
    dim: int,
    num_slices: int,
    *,
    device: torch.device,
    generator: Optional[torch.Generator],
    sync_ddp: bool,
) -> torch.Tensor:
    """Draw ``[dim, num_slices]`` column-normalised Cramer--Wold directions."""
    active = bool(sync_ddp) and _dist_active()
    if active:
        rank = dist.get_rank()
        if rank == 0:
            u = torch.randn((dim, num_slices), device=device, dtype=torch.float32, generator=generator)
        else:
            u = torch.empty((dim, num_slices), device=device, dtype=torch.float32)
        # Every rank must project onto the *same* random directions.
        dist.broadcast(u, src=0)
    else:
        u = torch.randn((dim, num_slices), device=device, dtype=torch.float32, generator=generator)
    return u / u.norm(dim=0, keepdim=True).clamp_min(torch.finfo(torch.float32).eps)


def sigreg_loss(
    x: torch.Tensor,
    *,
    num_slices: int = 256,
    num_knots: int = 17,
    t_max: float = 3.0,
    sync_ddp: bool = True,
    scale_by_batch: bool = False,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Epps--Pulley sketched isotropic Gaussian regulariser for ``x`` of shape [N, D].

    The value is the average (over slices) of a trapezoidal ``L^2`` distance
    between the empirical characteristic function of the projected samples and
    ``phi_0(t) = exp(-t^2 / 2)``, weighted by ``phi_0`` itself.  Perfect collapse
    ``x == c`` evaluates to ``sqrt(2*pi) - 2*sqrt(pi) + sqrt(2*pi/3) ~= 0.409``
    while an exact standard normal at N=1024 has a noise floor of ~0.0015.
    """
    if x.ndim != 2:
        raise ValueError(f"sigreg_loss expects x with shape [N, D], got {tuple(x.shape)}")
    if x.shape[0] < 2:
        raise ValueError("sigreg_loss requires at least two samples")
    if int(num_slices) < 1:
        raise ValueError("num_slices must be >= 1")
    if int(num_knots) < 2:
        raise ValueError("num_knots must be >= 2")
    if float(t_max) <= 0.0:
        raise ValueError("t_max must be > 0")

    # Trigonometry in bf16 destroys the statistic; force fp32 end to end.
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x_f32 = x.float()
        n_local, dim = x_f32.shape
        u = _sample_unit_slices(
            dim,
            int(num_slices),
            device=x_f32.device,
            generator=generator,
            sync_ddp=bool(sync_ddp),
        )
        projections = x_f32 @ u

        # Symmetric nodes on [-t_max, t_max]: 2 * num_knots - 1 equally spaced points.
        t = torch.linspace(
            -float(t_max),
            float(t_max),
            2 * int(num_knots) - 1,
            device=x_f32.device,
            dtype=torch.float32,
        )
        dt = (2.0 * float(t_max)) / float(t.numel() - 1)
        w = torch.full_like(t, dt)
        w[0] *= 0.5
        w[-1] *= 0.5

        phase = projections.unsqueeze(-1) * t.view(1, 1, -1)
        c_loc = torch.cos(phase).mean(dim=0)
        s_loc = torch.sin(phase).mean(dim=0)
        active = bool(sync_ddp) and _dist_active()
        if active:
            c_bar = _DDPAllReduceMean.apply(c_loc)
            s_bar = _DDPAllReduceMean.apply(s_loc)
        else:
            c_bar, s_bar = c_loc, s_loc

        phi0 = torch.exp(-0.5 * t.square()).view(1, -1)
        integrand = phi0 * ((c_bar - phi0).square() + s_bar.square())
        loss = (integrand * w.view(1, -1)).sum(dim=-1).mean()
        if scale_by_batch:
            world = dist.get_world_size() if active else 1
            loss = loss * float(n_local * world)
        return loss.float()


def latent_collapse_metrics(z: torch.Tensor) -> dict[str, float]:
    """Spread and spectral effective-rank diagnostics for latent states [N, D]."""
    if z.ndim != 2 or z.shape[0] < 2:
        raise ValueError(f"latent_collapse_metrics expects z with shape [N>=2, D], got {tuple(z.shape)}")
    with torch.no_grad():
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            z_f32 = z.float()
            std = z_f32.std(dim=0, unbiased=True)
            centered = z_f32 - z_f32.mean(dim=0, keepdim=True)
            cov = centered.T @ centered / float(z_f32.shape[0] - 1)
            eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
            total = eig.sum()
            if float(total) <= 0.0:
                eff_rank = 0.0
            else:
                p = eig / total
                positive = p > 0
                entropy = -(p[positive] * p[positive].log()).sum()
                eff_rank = float(entropy.exp().item())
            return {
                "z_std_mean": float(std.mean().item()),
                "z_std_min": float(std.min().item()),
                "z_eff_rank": eff_rank,
            }

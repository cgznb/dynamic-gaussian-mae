from __future__ import annotations

import contextlib
import os
import socket

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from src.var_gmae import (
    AnchorResidualGaussianHead,
    BlockCausalTransformer,
    DifferentiableVoxelFusion,
    VarGMAEPE2,
    build_block_causal_mask,
    compute_vargmae_losses,
)


def _dummy_rasterizer(
    means, quats, scales, opacities, colors, viewmats, Ks, width, height, **kwargs
):
    # Every differentiable rasterizer input contributes to the test image.  This
    # keeps the DDP contract meaningful without replacing the GPU gsplat smoke.
    terms = [means.float().mean(), opacities.float().mean(), colors.float().mean()]
    if kwargs.get("covars") is not None:
        terms.append(kwargs["covars"].float().mean())
    value = torch.stack(terms).sum()
    rgb = value.expand(1, int(height), int(width), 3)
    alpha = torch.sigmoid(opacities.float().mean()).expand(1, int(height), int(width), 1)
    return rgb, alpha, {}


def _small_model(*, experiment="A2", device="cpu", rasterizer_fn=_dummy_rasterizer):
    return VarGMAEPE2(
        image_size=32,
        patch_size=16,
        encoder_depth=1,
        encoder_heads=4,
        encoder_dim_head=32,
        num_gaussians=512,
        experiment=experiment,
        var_mode="voxel" if experiment == "A3" else "gate",
        rasterizer_fn=rasterizer_fn,
    ).to(device)


def _decoder_and_head_prefix(k: int):
    torch.manual_seed(123)
    decoder = BlockCausalTransformer(tier_sizes=(64, 64, 128, 256)).eval()
    head = AnchorResidualGaussianHead().eval()
    visible = torch.randn(2, 5, 512)
    tokens = torch.randn(2, 512, 512)
    full = torch.cat((visible, tokens), dim=1)
    full_mask = build_block_causal_mask(5)
    out_full = decoder(full, num_visible=5, attn_mask=full_mask)[:, 5:]
    prefix = torch.cat((visible, tokens[:, :k]), dim=1)
    prefix_mask = full_mask[:, :, : 5 + k, : 5 + k]
    out_prefix = decoder(prefix, num_visible=5, attn_mask=prefix_mask)[:, 5:]
    return head(out_full[:, :k]), head(out_prefix)


def test_block_causal_zero_prefix_drift():
    for k in (64, 128, 256):
        full, prefix = _decoder_and_head_prefix(k)
        for name in ("means", "scales", "colors"):
            error = (full[name] - prefix[name]).abs().max().item()
            assert error < 1e-5, f"{name} K={k} drift={error}"


def test_tier0_always_active_and_gate_gradients():
    torch.manual_seed(7)
    head = AnchorResidualGaussianHead()
    decoded = torch.randn(3, 512, 512, requires_grad=True)
    state = head(decoded, gate_temp=0.7)
    state["gates"].retain_grad()
    assert torch.equal(state["gates"][:, :64], torch.ones_like(state["gates"][:, :64]))
    loss = state["opacities"].sum() + 0.01 * state["means"].square().mean()
    loss.backward()
    assert head.gate_head[-1].weight.grad is not None
    assert head.gate_head[-1].weight.grad.abs().sum().item() > 0.0
    for start, end in ((64, 128), (128, 256), (256, 512)):
        assert state["gates"][:, start:end].requires_grad
        assert state["gates"][:, start:end].grad_fn is not None
        assert state["gates"].grad[:, start:end].abs().sum().item() > 0.0


def test_voxel_fusion_differentiable():
    fusion = DifferentiableVoxelFusion(voxel_size=0.04)
    means = torch.tensor(
        [[0.00, 0.00, 0.00], [0.01, 0.01, 0.00], [0.20, 0.00, 0.00]],
        dtype=torch.float32,
        requires_grad=True,
    )
    quats = torch.randn(3, 4)
    scales = torch.rand(3, 3, requires_grad=True)
    opacities = torch.rand(3).clamp(0.1, 0.9).detach().requires_grad_()
    colors = torch.rand(3, 3, requires_grad=True)
    fused = fusion(means, quats, scales, opacities, colors)
    assert fused[0].shape[0] == 2
    loss = fused[0].sum() + fused[2].sum() + fused[3].sum() + fused[4].sum()
    loss.backward()
    for tensor in (means, scales, opacities, colors):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def _single_process_group():
    port = _free_port()
    init = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("gloo", init_method=init, rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("experiment", ("A1", "A2"))
def test_ddp_all_params_used(experiment):
    with _single_process_group():
        model = _small_model(experiment=experiment)
        wrapped = DDP(model, find_unused_parameters=False)
        optimizer = torch.optim.AdamW(wrapped.parameters(), lr=1e-4)
        images = torch.rand(1, 3, 32, 32)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            state = wrapped.module.predict_view_state(images, gate_temp=1.0, hard_ste=False)
            loss, _ = compute_vargmae_losses(
                wrapped.module,
                state,
                state["gt_patches"],
                state["masked_indices"],
                state["unmasked_indices"],
                epoch=0.0,
            )
            loss.backward()
            optimizer.step()
        missing = [
            name
            for name, parameter in wrapped.module.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ]
        assert not missing, f"DDP unused parameters: {missing[:8]}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_single_gpu_2step_smoke():
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    peak = {}
    for experiment in ("A1", "A2", "A3"):
        torch.cuda.reset_peak_memory_stats(device)
        model = _small_model(experiment=experiment, device=device, rasterizer_fn=None)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        images = torch.rand(2, 3, 32, 32, device=device)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            state = model.predict_view_state(
                images,
                gate_temp=1.0 if experiment != "A2" else 0.75,
                hard_ste=False,
            )
            loss, _ = compute_vargmae_losses(
                model,
                state,
                state["gt_patches"],
                state["masked_indices"],
                state["unmasked_indices"],
                epoch=float(step),
                lod_weight=0.0 if experiment == "A1" else 0.05,
                budget_weight=0.0 if experiment in ("A1", "A3") else 0.01,
                bin_weight=0.0 if experiment in ("A1", "A3") else 0.001,
            )
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
        hard = model.infer_hard_clipped(state)
        assert hard["active_k"].min().item() >= 64
        assert hard["active_k"].max().item() <= 512
        assert torch.isfinite(hard["images"]).all()
        peak[experiment] = {
            "allocated": torch.cuda.max_memory_allocated(device),
            "reserved": torch.cuda.max_memory_reserved(device),
        }
        del model, optimizer, images, state, loss
        torch.cuda.empty_cache()
    assert peak

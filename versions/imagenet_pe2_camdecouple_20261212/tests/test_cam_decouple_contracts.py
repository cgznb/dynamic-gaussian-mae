"""CamDecouple B1/B2 contracts. Only the last test needs CUDA and gsplat."""

from datetime import timedelta
import gc
from pathlib import Path
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cam_decouple_gmae import (
    CamDecoupleGMAE, CameraModulatedDecoderBlock, IterativeCrossAttnCameraHead,
    camera_schedule_probability, decode_bounded_fov_camera,
)
from src.paper_exact_gmae import FixedCameraPaperExactGMAE
from src.sigreg import sigreg_loss
from training.imagenet_data import PairedDualCropTransform


# Keep depth, masking and all 512 Gaussians intact even in the narrow CPU tests.
TRUNK = dict(encoder_dim=48, encoder_heads=3, encoder_dim_head=16,
             decoder_dim=32, decoder_heads=4, decoder_dim_head=8,
             xy_bound=2.5, batched_rasterize=True)
CAMERA = dict(camera_dim=24, camera_heads=3)


@pytest.fixture(scope="module", autouse=True)
def _limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _views(device="cpu"):
    # Two different off-centre nested crops in shared photometric coordinates.
    a = torch.rand(2, 3, 224, 224, device=device)
    crops = [(8, 24, 168, 168), (32, 12, 160, 160)]
    b = torch.cat([
        F.interpolate(a[i:i + 1, :, top:top + h, left:left + w], size=(224, 224),
                      mode="bilinear", align_corners=False)
        for i, (top, left, h, w) in enumerate(crops)
    ])
    rows = [PairedDualCropTransform.geometry((0, 0, 224, 224), crop, 224) for crop in crops]
    meta = {k: torch.stack([row[k] for row in rows]).to(device) for k in rows[0]}
    return a, b, meta


def _cpu_rasterizer(means, quats, scales, opacities, colors, viewmats, Ks, width, height,
                    *, covars, **kwargs):
    """Cheap differentiable stand-in for the CUDA operation in the Gloo tests."""
    assert means.shape == (2, 512, 3)
    assert not viewmats.requires_grad and not Ks.requires_grad
    assert torch.equal(viewmats, torch.eye(4).expand_as(viewmats))
    signal = means + covars.diagonal(dim1=-2, dim2=-1) + colors * opacities[..., None]
    rgb = signal.mean(1).sigmoid()[:, None, None, None, :].expand(-1, 1, height, width, 3)
    return rgb, torch.ones_like(rgb[..., :1]), {}


def _cpu_model(preset):
    return CamDecoupleGMAE(preset=preset, rasterizer_fn=_cpu_rasterizer, **TRUNK, **CAMERA)


def _first_update(head):
    # Step zero is constant by design. Move the readout with a real gradient
    # before checking either the firewall or the effect of visual context.
    inputs = (torch.randn(2, 5, 48), torch.randn(2, 4, 48), torch.randn(2, 4, 48),
              torch.rand(2, 4, 2) * 2 - 1)
    predictions = head(*inputs)
    assert len(predictions) == 3
    assert all(p.shape == (2, 3) and p.count_nonzero() == 0 for p in predictions)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.03, weight_decay=0.0)
    F.mse_loss(predictions[-1], torch.randn_like(predictions[-1])).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return inputs


def test_semantic_firewall_zero_grad_when_gamma0():
    torch.manual_seed(41)
    model = _cpu_model("B1")
    _first_update(model.cam_head)
    a, b, meta = _views()
    _, aux = model(a, img_b=b, crop_meta=meta)
    assert aux["equiv_loss"].requires_grad and aux["cam_sigreg_loss"].requires_grad
    (aux["equiv_loss"] + aux["cam_sigreg_loss"]).backward()
    assert model.cam_head.cross_q.weight.grad.abs().max() > 0
    assert model.cam_token.grad.abs().max() > 0
    assert len(model.encoder_layers) == 12
    protected = [model.cls_token, *model.patch_embed.parameters(),
                 *model.encoder_layers[:8].parameters()]
    assert all(p.grad is None or p.grad.count_nonzero() == 0 for p in protected)


def test_camera_head_cross_attn_non_degenerate():
    torch.manual_seed(42)
    head = IterativeCrossAttnCameraHead(enc_dim=48, cam_dim=24, heads=3)
    inputs = _first_update(head)
    pred = head(*inputs)[-1]
    for level in (1, 2):
        changed = list(inputs)
        changed[level] = changed[level].clone()
        changed[level][:, 0] *= -1
        delta = (head(*changed)[-1] - pred).abs().max()
        assert delta > 1e-4, (level, delta.item())
    pred.square().mean().backward()
    assert head.cross_q.weight.grad.abs().max() > 0
    assert head.cross_kv.weight.grad.abs().max() > 0


@torch.no_grad()
def test_zero_init_pe2_equivalence():
    torch.manual_seed(43)
    baseline = FixedCameraPaperExactGMAE(**TRUNK).eval()
    a, _, _ = _views()
    perm = torch.rand(2, 196).argsort(-1)
    ref_tokens = baseline.encode_visible(a, rand_perm=perm)
    # Reconstruct the fixed PE2 path independently of the new decoder wrapper.
    visible = baseline.enc_to_dec(ref_tokens[0])
    pos = baseline.decoder_pos_embed
    cls = visible[:, :1] + pos[:, :1]
    patches = visible[:, 1:] + pos[0, 1:][ref_tokens[-1]]
    gaussians = baseline.gaussian_tokens.expand(2, -1, -1)
    decoded = baseline.decoder(torch.cat((cls, patches, gaussians), dim=1))
    raw = baseline.to_gaussians(decoded[:, -512:])
    ref_gaussians = baseline.decode_gaussian_params(raw)
    for preset in ("B1", "B2"):
        torch.manual_seed(43)
        model = _cpu_model(preset).eval()
        tokens = model.encode_visible(a, rand_perm=perm)
        assert len(tokens) == 4 and tokens[0].shape == (2, 50, 48)
        for got, expected in zip(tokens, ref_tokens):
            torch.testing.assert_close(got, expected, atol=0, rtol=0)
        state = model.predict_view_state(a, rand_perm=perm)
        assert (state["cameras"][:, 0] == 560.0).all()
        assert state["effective_camera_parameters"].count_nonzero() == 0
        for key, expected in zip(("means", "quats", "scales", "opacities", "colors"), ref_gaussians):
            torch.testing.assert_close(state[key], expected, atol=2e-6, rtol=1e-5)
        if preset == "B1":
            assert model.ray_embed is None
            continue
        assert model.ray_embed(torch.rand(2, 49, 2) * 224, state["cameras"]).count_nonzero() == 0
        assert len(model.decoder.layers) == 8
        for block in model.decoder.layers:
            modulation = block.cam_mod(torch.randn(2, 1, 32))
            assert modulation.shape == (2, 1, 6 * 32) and modulation.count_nonzero() == 0


def _check_sigreg_gradient(rank):
    torch.manual_seed(44)
    projection = DDP(nn.Linear(4, 3, bias=False), find_unused_parameters=False)
    features = torch.randn(8, 4)
    reference = projection.module.weight.detach().clone().requires_grad_()
    local_loss = sigreg_loss(projection(features.chunk(2)[rank]), num_slices=64,
                             generator=torch.Generator().manual_seed(100 + rank), sync_ddp=True)
    local_loss.backward()
    global_loss = sigreg_loss(F.linear(features, reference), num_slices=64,
                              generator=torch.Generator().manual_seed(100), sync_ddp=False)
    global_loss.backward()
    assert reference.grad.norm() > 1e-4
    torch.testing.assert_close(local_loss, global_loss, rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(projection.module.weight.grad, reference.grad, rtol=2e-5, atol=1e-6)


def _assert_gradients(model):
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    unused = [name for name, p in params if p.grad is None]
    assert not unused, unused
    finite = torch.stack([torch.isfinite(p.grad).all() for _, p in params])
    if not finite.all():
        pytest.fail(f"Non-finite gradients: {[name for (name, _), ok in zip(params, finite) if not ok]}")


def _ddp_worker(rank, port):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=90)
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=timeout)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timeout)
    try:
        _check_sigreg_gradient(rank)
        for preset in ("B1", "B2"):
            model = DDP(_cpu_model(preset), find_unused_parameters=False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            torch.manual_seed(45 + rank)
            for epoch in (0.0, 20.0):
                optimizer.zero_grad(set_to_none=True)
                a, b, meta = _views()
                loss, aux = model(a, img_b=b, crop_meta=meta, dual_cfg={"epoch": epoch, "sync_ddp": True})
                assert torch.isfinite(loss) and torch.isfinite(aux["cam_sigreg_loss"])
                loss.backward()
                _assert_gradients(model)
                optimizer.step()
    finally:
        dist.destroy_process_group()


def test_ddp_all_params_used_and_sigreg_grad():
    # Let the OS assign an ephemeral port and keep it bound through both workers.
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    mp.spawn(_ddp_worker, args=(store.port,), nprocs=2, join=True)


def _gpu_steps(preset):
    torch.manual_seed(46)
    torch.cuda.reset_peak_memory_stats()
    model = CamDecoupleGMAE(preset=preset).cuda().train()
    assert model.num_gaussians == 512 and model.encoder_dim == 768 and model.decoder_dim == 512
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
    losses = []
    for epoch in (0.0, 20.0):
        optimizer.zero_grad(set_to_none=True)
        a, b, meta = _views("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, aux = model(a, img_b=b, crop_meta=meta, dual_cfg={"epoch": epoch})
        for value in (loss, aux["camera"], aux["equiv_loss"], aux["cam_sigreg_loss"], aux["xview_mse"]):
            assert torch.isfinite(value).all()
        loss.backward()
        _assert_gradients(model)
        optimizer.step()
        assert torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()
        losses.append(loss.item())
    torch.cuda.synchronize()
    print(f"{preset} gsplat batch=2 losses={losses} "
          f"peak_allocated_MiB={torch.cuda.max_memory_allocated() / 2**20:.2f} "
          f"peak_reserved_MiB={torch.cuda.max_memory_reserved() / 2**20:.2f}", flush=True)


def test_single_gpu_2step_smoke():
    if not torch.cuda.is_available():
        pytest.skip("Real gsplat smoke test requires CUDA")
    for preset in ("B1", "B2"):
        try:
            _gpu_steps(preset)
        finally:
            gc.collect()
            torch.cuda.empty_cache()


def test_geo_grad_scaled_once_and_semantic_tokens_isolated():
    torch.manual_seed(47)
    model = _cpu_model("B2").eval()
    _first_update(model.cam_head)
    image, _, _ = _views()
    perm = torch.rand(2, 196).argsort(-1)
    probes = (model.cls_token, model.patch_embed.weight, model.encoder_layers[9].to_qkv.weight,
              model.cam_token)
    gradients = []
    for gamma in (1.0, 0.05):
        model.geo_to_sem_grad_scale = gamma
        state = model._encode_camera(image, 560, 0.75, perm)
        gradients.append(torch.autograd.grad(state["camera_parameters"].sum(), probes))
    for index, (before, after) in enumerate(zip(*gradients)):
        assert before.norm() > 0
        # Only the semantic side should see the factor, even via the L8/L12 reads.
        expected = before if index == 3 else before * 0.05
        assert (after - expected).norm() / expected.norm() < 2e-5
    with torch.no_grad():
        model.cam_register_tokens.normal_()
        model.cam_token.normal_()
        changed = model._encode_camera(image, 560, 0.75, perm)
        assert torch.equal(changed["encoded_tokens"], state["encoded_tokens"])
        assert not torch.equal(changed["cameras"], state["cameras"])


def test_scheduled_camera_loss_and_eval():
    torch.manual_seed(48)
    model = _cpu_model("B2")
    _first_update(model.cam_head)
    a, b, meta = _views()
    perm = torch.rand(2, 196).argsort(-1)
    assert [camera_schedule_probability(e, 20, True) for e in (0, 10, 20, 30)] == [0.8, 0.4, 0, 0]
    renders, rays, conds, predictions = [], [], [], []
    original = model.rasterize

    def record_render(*args, **kwargs):
        renders.append(kwargs["camera"])
        return original(*args, **kwargs)

    model.rasterize = record_render
    model.ray_embed.register_forward_pre_hook(lambda _, args: rays.append(args[1]))
    model.cam_cond_embed.register_forward_pre_hook(lambda _, args: conds.append(args[0]))
    model.cam_head.register_forward_hook(lambda _, args, pred: predictions.append(pred))
    # A deterministic pair with one oracle and one predicted target at epoch 10.
    torch.manual_seed(1)
    loss, aux = model(a, img_b=b, crop_meta=meta, rand_perm=perm, epoch=10)
    assert aux["cam_oracle_mask"].tolist() == [False, True]
    alpha = meta["alpha_a2b"]
    beta = torch.stack((meta["beta_x_a2b"], meta["beta_y_a2b"]), -1)
    expected = aux["camera_b"].clone()
    expected[1] = aux["camera"][1] * alpha[1]
    expected[1, 1:] += beta[1]
    assert torch.equal(expected, rays[1]) and torch.equal(renders[1], renders[2])
    assert torch.equal(renders[1], expected) and torch.equal(renders[0], renders[3])
    torch.testing.assert_close(conds[1][:, 0], (expected[:, 0] / 560).log())
    torch.testing.assert_close(conds[1][:, 1:], expected[:, 1:])
    zero = torch.autograd.grad(rays[1][1].sum(), (predictions[0][-1], predictions[1][-1]),
                               allow_unused=True, retain_graph=True)
    assert all(g is None or g.count_nonzero() == 0 for g in zero)
    # Independently compute both directions, all three rounds and position-1 SIGReg.
    ca, cb = [torch.stack([decode_bounded_fov_camera(p)["effective"] for p in pred])
              for pred in predictions]
    residual = cb[..., 1:] - alpha[:, None] * ca[..., 1:] - beta
    logf = cb[..., 0] - ca[..., 0] - alpha.log()
    terms = 0.5 * (2 * logf.abs()).tanh().mean(1) + 0.25 * (
        (2 * residual.abs()).tanh() + (2 * residual.abs() / alpha[:, None]).tanh()).mean((1, 2))
    torch.testing.assert_close(aux["equiv_per_iter"], terms)
    torch.testing.assert_close(aux["equiv_loss"], (terms[0] + 2 * terms[1] + 4 * terms[2]) / 7)
    gen = torch.Generator().manual_seed(1)
    torch.rand(2, 1, generator=gen)  # only the scheduled-sampling draw precedes SIGReg
    reference = sigreg_loss(torch.cat((ca[-1], cb[-1])) / torch.tensor([.20, .15, .15]),
                            generator=gen, num_slices=64, sync_ddp=False)
    torch.testing.assert_close(aux["cam_sigreg_loss"], reference)
    assert aux["canonical_loss"] > 0
    torch.testing.assert_close(loss, aux["reconstruction_mse"] + 0.10 * aux["xview_mse"] +
                               .05 * aux["equiv_loss"] + .02 * reference + aux["canonical_loss"])
    for train, epoch in ((True, 20), (False, 0)):
        model.train(train)
        with torch.no_grad():
            _, aux = model(a, img_b=b, crop_meta=meta, rand_perm=perm, epoch=epoch)
        assert aux["cam_sched_prob"] == 0 and aux["cam_oracle_fraction"] == 0
        assert torch.equal(aux["camera_b"], aux["conditioning_camera_b"])


@pytest.mark.parametrize("preset", ["B1", "B2"])
@torch.no_grad()
def test_xview_warmup_applied_once(preset):
    from training.train_cam_decouple_ddp import loss_configs, parse_args

    cli = ["--check-only", "--preset", preset]
    args = parse_args(cli)
    assert args.xview_warmup_epochs == 10.0 and args.xview_loss_weight == 0.10
    for epoch, expected in ((0, 0), (2.5, .025), (5, .05), (10, .10), (20, .10)):
        dual, _ = loss_configs(args, epoch)
        assert dual["xview_loss_weight"] == pytest.approx(expected)
    override = parse_args([*cli, "--xview-warmup-epochs", "0", "--xview-loss-weight", "0.25"])
    assert loss_configs(override, 0)[0]["xview_loss_weight"] == .25
    shorter = parse_args([*cli, "--xview-warmup-epochs", "4", "--xview-loss-weight", "0.20"])
    assert loss_configs(shorter, 1)[0]["xview_loss_weight"] == pytest.approx(.05)

    torch.manual_seed(50)
    model = _cpu_model(preset)
    assert args.camera_max_shift == model.camera_max_shift == 1.5
    a, b, meta = _views()
    dual, canon = loss_configs(args, 5)
    for config in (dual, {"epoch": 5}):
        loss, aux = model(a, img_b=b, crop_meta=meta, dual_cfg=config, canonical_loss_cfg=canon)
        assert aux["xview_loss_weight"].item() == pytest.approx(.05)
        torch.testing.assert_close(loss, aux["reconstruction_mse"] + .05 * aux["xview_mse"] +
                                   .05 * aux["equiv_loss"] + .02 * aux["cam_sigreg_loss"] +
                                   aux["canonical_loss"])


def test_xview_stops_at_gaussians():
    torch.manual_seed(49)
    model = _cpu_model("B1")
    a, b, meta = _views()
    _, aux = model(a, img_b=b, crop_meta=meta)
    assert aux["canonical_loss"] == 0 and aux["cam_sched_prob"] == 0
    aux["xview_mse"].backward()
    assert model.cam_head.delta_head[-1].weight.grad.norm() > 0
    assert model.to_gaussians.weight.grad is None and model.gaussian_tokens.grad is None
    assert all(p.grad is None for p in model.decoder.parameters())


def test_fov_and_rot2_anisotropic_covariance():
    raw = torch.tensor([[0., .1, -.2, .7, -.9], [2., .2, .3, -.8, .1]], requires_grad=True)
    cam = decode_bounded_fov_camera(raw, camera_dof_mode="fov_pp_rot2")
    assert cam["focal"][0] == 560
    assert torch.autograd.grad(cam["focal"].sum(), raw, retain_graph=True)[0][0, 0] < 0
    extremes = decode_bounded_fov_camera(torch.tensor([[-1000., -100., 100.], [1000., 100., -100.]]))
    torch.testing.assert_close(torch.rad2deg(extremes["fov"]), torch.tensor([10., 110.]))
    torch.testing.assert_close(extremes["cameras"][:, 1:], torch.tensor([[-1.5, 1.5], [1.5, -1.5]]))
    r = cam["rotmat"]
    torch.testing.assert_close(r @ r.transpose(-1, -2), torch.eye(3).expand_as(r))
    torch.testing.assert_close(torch.linalg.det(r), torch.ones(2))
    # Independently construct Rz @ Rx in closed form and project an anisotropic cloud.
    pitch, roll = ((torch.pi / 6) * raw[:, 3:].tanh()).unbind(-1)
    c, s, u, v = pitch.cos(), pitch.sin(), roll.cos(), roll.sin()
    expected_r = torch.stack((u, -v*c, v*s, v, u*c, -u*s, s*0, s, c), -1).view(2, 3, 3)
    torch.testing.assert_close(r, expected_r)
    captured = []

    def capture(points, q, scale, opacities, colors, views, ks, width, height, *, covars, **kwargs):
        assert q is None and scale is None and not views.requires_grad and not ks.requires_grad
        assert torch.equal(views, torch.eye(4).expand_as(views))
        captured.append((points, covars))
        return colors, opacities, {}

    model = CamDecoupleGMAE("B2", camera_dof_mode="fov_pp_rot2", rasterizer_fn=capture,
                            **TRUNK, **CAMERA)
    means = torch.tensor([.3, -.2, .4]).expand(2, 1, 3)
    scales = torch.tensor([.2, .4, .8]).expand_as(means)
    quat = torch.tensor([1., 0., 0., 0.]).expand(2, 1, 4)
    model.rasterize(means, quat, scales, torch.ones(2, 1), means,
                    camera=cam["cameras"], rotmat=r)
    points, covars = captured[0]
    transform = torch.eye(3).repeat(2, 1, 1)
    transform[:, :2, 2] = 112 * cam["cameras"][:, 1:] / cam["focal"][:, None]
    transform[:, 2, 2] = 560 / cam["focal"]
    pos = (expected_r @ means.transpose(-1, -2)).squeeze(-1) + torch.tensor([0., 0., 5.])
    torch.testing.assert_close(points[:, 0], (transform @ pos[:, :, None]).squeeze(-1))
    m = transform @ expected_r @ scales[:, 0].diag_embed()
    torch.testing.assert_close(covars[:, 0], m @ m.transpose(-1, -2))
    for value in (points, covars):
        grad = torch.autograd.grad(value.sum(), raw, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and (grad[:, 3:].abs() > 0).all()


def test_decoder_uses_optional_attention_mask():
    torch.manual_seed(50)
    block = CameraModulatedDecoderBlock(dim=32, heads=4, dim_head=8, mlp_dim=128)
    cond, x = torch.randn(2, 1, 32), torch.randn(2, 10, 32)
    changed = x.clone()
    changed[:, 5:] *= -1
    mask = torch.ones(10, 10, dtype=torch.bool).tril()
    assert torch.equal(block(x, cond, attn_mask=mask)[:, :5], block(changed, cond, mask)[:, :5])
    assert not torch.equal(block(x, cond)[:, :5], block(changed, cond)[:, :5])

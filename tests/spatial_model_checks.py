#!/usr/bin/env python3
"""S1/S2 contracts and gradients with a differentiable CPU mock renderer."""
from dataclasses import fields, replace
import json
from pathlib import Path
import sys
import types

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)


def mock_rasterization(means, quats, scales, opacities, colors, viewmats, Ks,
                       width, height, **kwargs):
    assert means.dtype == colors.dtype == torch.float32
    signal = (means[:, :2].mean() + quats.mean() + scales.mean()
              + opacities.mean() + colors.mean())
    image = signal.sigmoid().expand(1, height, width, 3)
    return image, image.new_ones(1, height, width, 1), {}


mock_gsplat = types.ModuleType("gsplat")
mock_gsplat.rasterization = mock_rasterization
sys.modules["gsplat"] = mock_gsplat

from src.spatial_gmae import SpatialIntensityGMAE


def tiny_model(**kwargs):
    config = dict(image_size=(24, 16), patch_size=8, encoder_dim=16,
                  encoder_depth=1, encoder_heads=2, encoder_dim_head=8,
                  decoder_dim=16, decoder_depth=1, decoder_heads=2,
                  decoder_dim_head=8, masking_ratio=.65, dropout=0,
                  intensity_grid=(2, 2), initial_expected_count=5,
                  max_gaussians=12, fourier_bands=2,
                  reader_heads=2, reader_chunk_size=3)
    config.update(kwargs)
    return SpatialIntensityGMAE(**config)


def fails(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except (ValueError, TypeError, NotImplementedError):
        return
    raise AssertionError("Expected invalid input to be rejected")


def context_and_content_checks():
    torch.manual_seed(1044)
    model = tiny_model().eval()
    image = torch.rand(2, 3, 24, 16)
    visible = torch.tensor([[0, 5, 2], [4, 1, 3]])
    embedded_shapes = []
    handle = model.patch_to_emb.register_forward_pre_hook(
        lambda module, inputs: embedded_shapes.append(tuple(inputs[0].shape)))
    context = model.encode_visible(image, visible_indices=visible)
    handle.remove()
    assert embedded_shapes == [(2, 3, 192)], embedded_shapes
    assert torch.equal(context.visible_indices, visible)
    assert context.features.shape == (2, 3, 16)
    assert context.visible_positions.dtype == torch.float32
    assert torch.allclose(context.visible_positions[0, :2],
                          torch.tensor([[.25, 1 / 6], [.75, 5 / 6]]))
    assert context.visible_pixel_mask.dtype == torch.bool
    assert context.visible_pixel_mask.shape == (2, 1, 24, 16)
    hidden = ~context.visible_pixel_mask
    assert torch.count_nonzero(context.visible_rgb.masked_select(hidden.expand_as(image))) == 0
    assert torch.equal(context.visible_rgb, image.masked_fill(hidden, 0))
    changed = torch.where(hidden, torch.rand_like(image) * 17, image)
    other = model.encode_visible(changed, visible_indices=visible)
    for item in fields(context):
        a, b = getattr(context, item.name), getattr(other, item.name)
        assert torch.equal(a, b) if torch.is_tensor(a) else a == b, item.name
    assert not any(name in {"image", "target", "patches"} for name in vars(context))

    rates, cell_features = model.predict_intensity_from_context(context)
    other_rates, _ = model.predict_intensity_from_context(other)
    assert torch.equal(rates, other_rates)
    assert rates.shape == (2, 4) and cell_features.shape == (2, 4, 16)
    assert (rates > 0).all() and torch.isfinite(rates).all()
    counts, totals, _, _ = model.sample_counts(rates, "deterministic")
    placement = model.make_base_placement(counts, totals, "deterministic")
    queries = model.make_gaussian_queries(context, placement)
    assert torch.equal(queries, model.make_gaussian_queries(other, placement))

    # Decode accepts only the retained observation and anchors. It neither
    # re-encodes nor mutates them, so repeated counterfactuals can share context.
    before = {item.name: getattr(context, item.name).clone()
              for item in fields(context) if torch.is_tensor(getattr(context, item.name))}
    model.encoder.register_forward_pre_hook(
        lambda *args: (_ for _ in ()).throw(AssertionError("decode re-encoded image")))
    decoded = model.decode_and_render(context, placement)
    again = model.decode_and_render(context, placement)
    alternate = model.decode_and_render(other, placement)
    assert torch.equal(decoded.reconstructions, again.reconstructions)
    assert torch.equal(decoded.reconstructions, alternate.reconstructions)
    assert decoded.raw_parameters.shape == (*placement.valid_mask.shape, 14)
    for name, value in before.items():
        assert torch.equal(value, getattr(context, name)), name

    checker = tiny_model().eval()
    before_rng = torch.get_rng_state().clone()
    first = checker(image, visible_indices=visible, return_aux=True,
                    return_imgs=True, return_mask=True, count_mode="deterministic")
    assert torch.equal(before_rng, torch.get_rng_state())
    second = checker(changed, visible_indices=visible, return_aux=True,
                     return_imgs=True, return_mask=True, count_mode="deterministic")
    for name in ("intensity", "positions", "reconstructions", "counts", "mask"):
        assert torch.equal(first[name], second[name]), name
    assert not torch.equal(first["reconstruction_loss_per_image"],
                           second["reconstruction_loss_per_image"])
    for bad in (visible.float(), visible[:1], visible[:, :0],
                torch.tensor([[0, 0], [1, 2]]),
                torch.tensor([[0, 6], [1, 2]]),
                torch.tensor([[0, -1], [1, 2]])):
        fails(checker.encode_visible, image, visible_indices=bad)
    for nv in (1, 4, 6):
        explicit = torch.arange(nv)[None].expand(2, -1)
        assert checker.encode_visible(image, visible_indices=explicit).features.shape[1] == nv


def stage_and_gradient_checks():
    torch.manual_seed(44)
    model = tiny_model()
    names = dict(model.named_parameters())
    assert not any("gaussian_tokens" in name or "gaussian_pos_emb" in name
                   or "feat_pos_emb" in name or "query_reader" in name for name in names)
    assert torch.count_nonzero(model.observed_pos_proj.weight) == 0
    assert torch.count_nonzero(model.observed_pos_proj.bias) == 0
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in tiny_model(max_gaussians=31).parameters())
    fails(tiny_model, model_stage="invalid_stage")
    calls = {"reader": 0, "field": 0, "sample": 0}
    model.intensity_reader.register_forward_hook(
        lambda *args: calls.__setitem__("reader", calls["reader"] + 1))
    for name, key in (("_visible_feature_field", "field"), ("_sample_field", "sample")):
        original = getattr(model, name)
        def tracked(*args, _original=original, _key=key, **kwargs):
            calls[_key] += 1
            return _original(*args, **kwargs)
        setattr(model, name, tracked)
    # The legacy head starts with exactly zero output weights. Deliberately
    # perturb only this test fixture to check the upstream policy path.
    torch.nn.init.normal_(model.intensity_head[-1].weight, std=.02)
    images = torch.rand(3, 3, 24, 16)
    auxiliary = model(images, return_imgs=True, return_mask=True, return_aux=True)
    assert calls == {"reader": 1, "field": 1, "sample": 1}, calls
    assert auxiliary["model_stage"] == "intensity_ca"
    assert auxiliary["reconstructions"].shape == images.shape
    assert torch.equal(auxiliary["valid_gaussian_mask"].sum(-1), auxiliary["counts"])
    assert torch.equal(auxiliary["cell_counts"].sum(-1), auxiliary["counts"])
    from repro.train_intensity_celeba_paper200 import count_objective
    args = types.SimpleNamespace(count_cost=.001, reference_budget=512)
    objective, _ = count_objective(auxiliary, args, dict(value=.2, updates=3))
    objective.backward()
    for prefix in ("intensity_reader.", "dynamic_query.", "encoder."):
        gradients = [p.grad for name, p in model.named_parameters()
                     if name.startswith(prefix) and p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients), prefix
        assert sum(float(g.abs().sum()) for g in gradients) > 0, prefix
    error = (auxiliary["reconstructions"] - images).square()
    for key, mask in (("visible_mse", ~auxiliary["mask"]),
                      ("masked_mse", auxiliary["mask"])):
        expanded = mask.expand_as(error)
        exact = (error * expanded).sum((1, 2, 3)) / expanded.sum((1, 2, 3)).clamp_min(1)
        assert torch.allclose(auxiliary[key], exact, atol=1e-7), key


def dual_reader_checks():
    torch.manual_seed(44)
    model = tiny_model(model_stage="dual_ca").eval()
    first = dict(model.intensity_reader.named_parameters())
    second = dict(model.query_reader.named_parameters())
    assert first.keys() == second.keys()
    for name in first:
        assert torch.equal(first[name], second[name]), name
        assert first[name] is not second[name] and first[name].data_ptr() != second[name].data_ptr(), name
    selected = next(iter(second))
    original_intensity = first[selected].detach().clone()
    with torch.no_grad():
        second[selected].add_(.5)
    assert torch.equal(first[selected], original_intensity)

    def forbidden(*args, **kwargs):
        raise AssertionError("S2 consumed the legacy feature field")
    model._visible_feature_field = forbidden
    model._sample_field = forbidden
    images = torch.rand(2, 3, 24, 16)
    visible = torch.tensor([[0, 3, 5], [1, 2, 4]])
    auxiliary = model(images, visible_indices=visible, return_aux=True,
                      return_imgs=True, return_mask=True, count_mode="deterministic")
    assert auxiliary["model_stage"] == "dual_ca"
    auxiliary["reconstruction_loss_per_image"].mean().backward()
    gradients = [p.grad for p in model.query_reader.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert sum(float(g.abs().sum()) for g in gradients) > 0
    changed = torch.where(auxiliary["mask"], torch.rand_like(images) * 15, images)
    alternate = model(changed, visible_indices=visible, return_aux=True,
                      return_imgs=True, count_mode="deterministic")
    for key in ("intensity", "positions", "reconstructions"):
        assert torch.equal(auxiliary[key], alternate[key]), key


def placement_and_padding_checks(model_stage="intensity_ca"):
    model = tiny_model(model_stage=model_stage).eval()
    image = torch.rand(3, 3, 24, 16)
    context = model.encode_visible(image, visible_indices=torch.tensor([[0, 4]]).expand(3, -1))
    counts = torch.tensor([[0, 0, 0, 0], [1, 0, 1, 0], [3, 3, 3, 3]])
    totals = counts.sum(-1)
    placement = model.make_base_placement(counts, totals, "deterministic")
    assert torch.equal(placement.valid_mask.sum(-1), totals)
    assert torch.equal(placement.totals, totals)
    assert torch.equal(placement.cell_counts, counts)
    assert torch.equal(placement.cell_ids.masked_select(~placement.valid_mask),
                       torch.full((int((~placement.valid_mask).sum()),), -1, dtype=torch.long))
    for b in range(3):
        active_ids = placement.cell_ids[b, placement.valid_mask[b]]
        assert torch.equal(torch.bincount(active_ids, minlength=4), counts[b])
    queries = model.make_gaussian_queries(context, placement)
    assert torch.count_nonzero(queries.masked_select(~placement.valid_mask[..., None])) == 0
    result = model.decode_and_render(context, placement)
    assert torch.isfinite(result.reconstructions).all()
    assert torch.equal(result.reconstructions[0], torch.ones_like(image[0]))
    # Extra padding cannot affect valid outputs through decoder attention.
    pad = 4
    padded = replace(placement,
        positions=torch.nn.functional.pad(placement.positions, (0, 0, 0, pad), value=.75),
        valid_mask=torch.nn.functional.pad(placement.valid_mask, (0, pad), value=False),
        cell_ids=torch.nn.functional.pad(placement.cell_ids, (0, pad), value=-1))
    repeated = model.decode_and_render(context, padded)
    assert torch.allclose(result.reconstructions, repeated.reconstructions, atol=2e-6)
    assert torch.allclose(result.raw_parameters[placement.valid_mask],
                          repeated.raw_parameters[:, :placement.positions.shape[1]][placement.valid_mask], atol=2e-6)
    clean_positions = padded.positions.detach().clone().requires_grad_()
    sentinel_positions = padded.positions.detach().clone()
    sentinel_positions[..., 0].masked_fill_(~padded.valid_mask, float("nan"))
    sentinel_positions[..., 1].masked_fill_(~padded.valid_mask, float("inf"))
    sentinel_positions.requires_grad_()
    clean_result = model.decode_and_render(context, replace(padded, positions=clean_positions))
    sentinel_result = model.decode_and_render(context, replace(padded, positions=sentinel_positions))
    assert torch.allclose(clean_result.reconstructions, sentinel_result.reconstructions, atol=2e-6)
    clean_grad = torch.autograd.grad(clean_result.reconstructions.mean(), clean_positions,
                                     retain_graph=True)[0]
    sentinel_grad = torch.autograd.grad(sentinel_result.reconstructions.mean(), sentinel_positions,
                                        retain_graph=True)[0]
    assert torch.isfinite(sentinel_grad).all()
    assert torch.allclose(clean_grad, sentinel_grad, atol=2e-6)
    assert torch.count_nonzero(sentinel_grad.masked_select(~padded.valid_mask[..., None])) == 0
    model.zero_grad(set_to_none=True)
    sentinel_result.reconstructions.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    malformed_mask = placement.valid_mask.clone()
    malformed_mask[1, 1] = False
    malformed_mask[1, 2] = True
    fails(model.decode_and_render, context, replace(placement, valid_mask=malformed_mask))
    malformed_ids = placement.cell_ids.clone()
    malformed_ids[1, 0] = 4
    fails(model.decode_and_render, context, replace(placement, cell_ids=malformed_ids))
    malformed_ids[1, 0] = 1
    fails(model.decode_and_render, context, replace(placement, cell_ids=malformed_ids))
    malformed_ids = placement.cell_ids.clone()
    malformed_ids[0, 0] = 0
    fails(model.decode_and_render, context, replace(placement, cell_ids=malformed_ids))
    malformed_positions = placement.positions.clone()
    malformed_positions[1, 0, 0] = float("nan")
    fails(model.decode_and_render, context, replace(placement, positions=malformed_positions))
    fails(model.make_base_placement, counts, totals + 1, "deterministic")
    fails(model.make_base_placement, counts.float(), totals, "deterministic")
    fails(model.make_base_placement, counts + 4, totals + 16, "deterministic")
    zero_model = tiny_model(max_gaussians=0, model_stage=model_stage)
    auxiliary = zero_model(image[:1], return_aux=True, return_imgs=True)
    assert auxiliary["counts"].item() == auxiliary["expected_count"].item() == 0
    assert auxiliary["positions"].shape == (1, 0, 2)
    assert auxiliary["gaussian_means"].shape == (1, 0, 3)
    assert torch.equal(auxiliary["reconstructions"], torch.ones_like(image[:1]))
    (auxiliary["reconstruction_loss_per_image"].mean()
     + auxiliary["count_log_prob"].mean()).backward()


if __name__ == "__main__":
    context_and_content_checks()
    stage_and_gradient_checks()
    placement_and_padding_checks()
    dual_reader_checks()
    placement_and_padding_checks("dual_ca")
    print(json.dumps(dict(status="passed", stages=["intensity_ca", "dual_ca"],
        explicit_visible_content_isolation=True, context_reused_without_encoding=True,
        count_objective_reader_gradient=True, padding_and_zero_counts=True,
        independent_query_reader_and_no_s2_feature_field=True,
        visible_masked_mse_denominators=True,
        boundary="CPU differentiable mock renderer; no reconstruction-quality claim"), indent=2))

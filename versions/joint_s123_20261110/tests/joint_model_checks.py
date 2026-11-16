#!/usr/bin/env python3
"""Scientific contracts for the joint model, using a CPU mock renderer."""
from dataclasses import fields, replace
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
# Installs a differentiable CPU gsplat stand-in before importing model modules.
from spatial_model_checks import fails
from src.joint_gmae import JointGMAE, online_candidate_gains, evaluating
from src.gain_controller import append_cell_block
from src.spatial_gmae import VisibleContext
from training.train_dynamic import count_objective

torch.set_num_threads(1)


def tiny_joint(**kwargs):
    config = dict(image_size=(24, 16), patch_size=8, encoder_dim=16,
        encoder_depth=1, encoder_heads=2, encoder_dim_head=8, decoder_dim=16,
        decoder_depth=1, decoder_heads=2, decoder_dim_head=8, masking_ratio=.65,
        dropout=.2, intensity_grid=(2, 2), initial_expected_count=4,
        max_gaussians=12, fourier_bands=2, reader_heads=2, reader_chunk_size=3,
        gain_scale=1e-3, gain_block_size=2, gain_max_rounds=3,
        gain_candidates_per_state=4)
    config.update(kwargs)
    return JointGMAE(**config)


def grad_norm(module):
    values = [p.grad.float().square().sum() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.


def joint_gradient_checks():
    torch.manual_seed(44)
    model = tiny_joint().train()
    images = torch.rand(2, 3, 24, 16)
    visible = torch.tensor([[0, 5, 2], [4, 1, 3]])
    states = {name: value.clone() for name, value in model.state_dict().items()}
    aux = model(images, return_aux=True, return_imgs=True,
                visible_indices=visible, count_mode="sample")
    assert aux["gain_valid_candidates"] > 0
    assert aux["gain_loss"].requires_grad and not aux["gain_labels"].requires_grad
    assert model.training and model.backbone.training
    assert all(p.requires_grad for p in model.parameters())
    assert all(torch.equal(states[name], value) for name, value in model.state_dict().items())
    # A gain-only backward MUST update the shared representation. This catches
    # accidentally reusing the staged S3 predictor's detach() implementation.
    aux["gain_loss"].backward()
    assert grad_norm(model.gain_predictor) > 0
    assert grad_norm(model.backbone.encoder) > 0
    assert grad_norm(model.backbone.intensity_reader) > 0
    assert grad_norm(model.backbone.query_reader) == 0
    assert grad_norm(model.backbone.decoder) == 0
    model.zero_grad(set_to_none=True)
    aux = model(images, return_aux=True, visible_indices=visible)
    objective, _ = count_objective(aux, SimpleNamespace(count_cost=.001,
        reference_budget=512.), {"value": 0., "updates": 0})
    combined = objective + .01 * aux["gain_loss"]
    combined.backward()
    for module in (model.backbone.encoder, model.backbone.intensity_head,
                   model.backbone.intensity_reader, model.backbone.query_reader,
                   model.backbone.decoder, model.gain_predictor):
        assert grad_norm(module) > 0
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    before = {name: p.clone() for name, p in model.named_parameters()}
    optimizer.step()
    for prefix in ("backbone.encoder.", "backbone.intensity_reader.",
                   "backbone.query_reader.", "gain_predictor."):
        assert any(not torch.equal(before[name], p) for name, p in model.named_parameters()
                   if name.startswith(prefix)), prefix
    # eval/no_grad labels never toggle requires_grad, clear gradients, or mutate
    # parameters. Mixed child modes are also restored after exceptions.
    model.backbone.encoder.eval()
    modes = [child.training for child in model.modules()]
    try:
        with evaluating(model):
            raise RuntimeError("deliberate test")
    except RuntimeError:
        pass
    assert modes == [child.training for child in model.modules()]


def context_for(batch=2):
    mask = torch.zeros(batch, 1, 24, 16, dtype=torch.bool)
    mask[:, :, :8, :8] = True
    return VisibleContext(torch.zeros(batch, 1, 16), torch.zeros(batch, 16),
        torch.zeros(batch, 1, dtype=torch.long), torch.zeros(batch, 1, 2),
        torch.zeros(batch, 3, 24, 16), mask,
        torch.arange(1, 6)[None].expand(batch, -1), (24, 16))


class ControlledOnline(torch.nn.Module):
    """Trainable online model with known positive, negative and zero actions."""
    def __init__(self, maximum=40):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.1))
        self.builder = tiny_joint(max_gaussians=maximum).backbone
        self.max_gaussians, self.intensity_grid = maximum, (2, 2)
        self.calls = []

    def decode_and_render(self, context, placement):
        assert not torch.is_grad_enabled() and not self.training
        self.calls.append((context, placement))
        value = ((placement.cell_counts[:, 0] - 1).float()
                 - (placement.cell_counts[:, 1] - 1).float()) * self.weight
        return SimpleNamespace(reconstructions=value[:, None, None, None].expand(-1, 3, 24, 16))


def same_state_signed_label_checks():
    backbone = ControlledOnline().eval()
    context = context_for()
    counts = torch.tensor([[1, 1, 0, 0]]).expand(2, -1).clone()
    placement = backbone.builder.make_base_placement(counts, counts.sum(-1), "deterministic")
    reconstruction = torch.zeros(2, 3, 24, 16)
    targets = torch.stack((torch.full_like(reconstruction[0], .2), torch.ones_like(reconstruction[1])))
    candidates = torch.tensor([[0, 1, 2], [0, 1, 2]])
    labels, valid = online_candidate_gains(backbone, context, placement,
        reconstruction, targets, candidates, 8)
    expected = torch.tensor([[-.32, -.96, 0.], [.96, -2.24, 0.]])
    assert torch.allclose(labels, expected, atol=1e-6)
    assert valid.all() and not labels.requires_grad
    assert backbone.weight.requires_grad and backbone.weight.grad is None
    reverse, reverse_valid = online_candidate_gains(backbone, context, placement,
        reconstruction, targets, candidates.flip(1), 8)
    assert torch.equal(reverse.flip(1), labels) and torch.equal(reverse_valid.flip(1), valid)
    assert all(torch.equal(item[1].totals, torch.full((2,), 10)) for item in backbone.calls)
    assert torch.equal(placement.totals, torch.full((2,), 2))
    # Predictions use observations, labels may use the hidden target. This
    # separation is intended, and true gains must never choose the action.
    other_targets = torch.where(context.visible_pixel_mask, targets, targets + 1)
    other, _ = online_candidate_gains(backbone, context, placement,
        reconstruction, other_targets, candidates, 8)
    assert not torch.equal(other, labels)
    backbone.max_gaussians = 9
    called = len(backbone.calls)
    empty, valid = online_candidate_gains(backbone, context, placement,
        reconstruction, targets, candidates, 8)
    assert not valid.any() and not empty.any() and len(backbone.calls) == called
    backbone.train()
    fails(online_candidate_gains, backbone, context, placement, reconstruction, targets, candidates, 8)


def inference_and_visibility_checks():
    torch.manual_seed(9)
    model = tiny_joint(dropout=.3).train()
    images = torch.rand(2, 3, 24, 16)
    visible = torch.tensor([[0, 5, 2], [4, 1, 3]])
    with evaluating(model), torch.no_grad():
        context = model.backbone.encode_visible(images, visible_indices=visible)
    changed = torch.where(context.visible_pixel_mask, images, torch.rand_like(images) * 7)
    assert "targets" not in inspect.signature(model.predict).parameters
    assert "targets" not in inspect.signature(model.predict_from_context).parameters
    rng = torch.get_rng_state().clone()
    first = model.predict(images, visible_indices=visible)
    second = model.predict(changed, visible_indices=visible)
    assert torch.equal(rng, torch.get_rng_state())
    for name in ("reconstructions", "base_reconstructions", "base_count", "final_count",
                 "selected_cells", "selected_predicted_gains"):
        assert torch.equal(getattr(first, name), getattr(second, name)), name
    assert model.training and model.backbone.training
    base_only = model.predict(images, visible_indices=visible, max_rounds=0)
    assert torch.equal(base_only.reconstructions, base_only.base_reconstructions)
    assert not base_only.added_count.any()
    # Force optimistic model predictions: finite capacity must stop additions,
    # and already existing anchors may not move during the append action.
    original_forward = model.gain_predictor.forward
    model.gain_predictor.forward = lambda context, reconstruction, placement, cell_features=None: reconstruction.new_ones((len(reconstruction), 4))
    result = model.predict(images, visible_indices=visible, max_rounds=20)
    assert (result.final_count <= model.max_gaussians).all()
    assert (result.final_count + model.gain_config.block_size > model.max_gaussians).all()
    assert result.stop_reason == ["capacity", "capacity"]
    assert torch.equal(result.added_count, result.rounds_used * model.gain_config.block_size)
    for b, total in enumerate(base_only.base_count):
        assert torch.equal(result.placement.positions[b, :total], base_only.placement.positions[b, :total])
    # Zero predicted gain exactly equals a zero-cost threshold, so it stops.
    model.gain_predictor.forward = lambda context, reconstruction, placement, cell_features=None: reconstruction.new_zeros((len(reconstruction), 4))
    stopped = model.predict(images, visible_indices=visible, count_cost=0)
    assert not stopped.added_count.any() and stopped.stop_reason == ["predicted_gain"] * 2
    model.gain_predictor.forward = original_forward
    validation = model.evaluate_batch(images, visible_indices=visible)
    assert validation["gain_label_count"] > 0
    assert torch.isfinite(validation["gain_squared_error_sum"])
    assert validation["gain_squared_error_sum"] >= 0
    assert torch.equal(validation["final_count"], validation["base_count"] + validation["added_count"])
    assert validation["mask"].dtype == torch.bool
    assert torch.equal(validation["mask"], ~context.visible_pixel_mask)
    assert all(not item.requires_grad for item in validation.values() if torch.is_tensor(item))


def capacity_zero_gain_checks():
    torch.manual_seed(3)
    model = tiny_joint(initial_expected_count=11.99).train()
    # Force the deterministic gain base to fill capacity. Stochastic main
    # reconstruction still trains; lack of valid candidates is not a zero label.
    original = model.backbone.sample_counts
    def capped(rates, count_mode="sample", generator=None):
        if count_mode != "deterministic":
            return original(rates, count_mode, generator=generator)
        counts = torch.full_like(rates, 3, dtype=torch.long)
        totals = counts.sum(-1)
        return counts, totals, rates.sum(-1) * 0, totals.float()
    model.backbone.sample_counts = capped
    aux = model(torch.rand(2, 3, 24, 16), return_aux=True)
    assert aux["gain_valid_candidates"] == 0
    assert aux["gain_loss"].requires_grad and aux["gain_loss"] == 0
    (aux["reconstruction_loss_per_image"].mean() + .01 * aux["gain_loss"]).backward()
    assert grad_norm(model.backbone.query_reader) > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


if __name__ == "__main__":
    joint_gradient_checks()
    same_state_signed_label_checks()
    inference_and_visibility_checks()
    capacity_zero_gain_checks()
    print(json.dumps(dict(status="passed", gain_only_shared_encoder_and_reader_gradient=True,
        joint_all_module_optimizer_updates=True, same_state_online_signed_labels=True,
        labels_stop_gradient_and_parameters_not_frozen=True,
        candidate_order_independent=True, hidden_targets_do_not_change_inference=True,
        append_preserves_existing_anchors=True, capacity_and_exact_zero_threshold=True,
        mode_restoration=True, validation_uses_physical_gain_units=True,
        boundary="CPU differentiable mock renderer; no GPU capacity or quality claim"), indent=2))

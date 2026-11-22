#!/usr/bin/env python3
"""Gain actions, true signed labels, observable inputs and controller checks."""
from dataclasses import replace
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_model_checks import fails, tiny_model
from src.spatial_gmae import VisibleContext
from src.gain_predictor import ReconstructionGainPredictor
from src.gain_controller import (GainConfig, append_cell_block, make_append_action,
                                 apply_append_action, build_base_state, predict_with_gain)
from training.gain_supervision import supervise_candidates

torch.set_num_threads(1)


def context_for(batch=2):
    height, width, dim = 24, 16, 16
    mask = torch.zeros(batch, 1, height, width, dtype=torch.bool)
    mask[:, :, :8, :8] = True
    rgb = torch.rand(batch, 3, height, width).masked_fill(~mask, 0)
    global_feature = torch.zeros(batch, dim)
    global_feature[:, 0] = torch.arange(batch)
    return VisibleContext(torch.zeros(batch, 1, dim), global_feature,
        torch.zeros(batch, 1, dtype=torch.long), torch.tensor([[[.25, 1 / 6]]]).expand(batch, -1, -1),
        rgb, mask, torch.arange(1, 6)[None].expand(batch, -1), (height, width))


class ControlledTeacher(torch.nn.Module):
    """A fixed teacher whose cell-0/1/2 append effects have known signs."""
    def __init__(self, maximum=40):
        super().__init__()
        self.model_stage = "dual_ca"
        self.max_gaussians = maximum
        self.intensity_grid = (2, 2)
        self.decoder_dim = 16
        self.builder = tiny_model(max_gaussians=maximum)
        self.seen_totals = []
        self.eval().requires_grad_(False)

    def predict_intensity_from_context(self, context):
        batch = len(context.features)
        return torch.ones(batch, 4), torch.zeros(batch, 4, 16)

    def sample_counts(self, rates, count_mode="deterministic"):
        assert count_mode == "deterministic"
        counts = torch.tensor([[1, 1, 0, 0]]).expand(len(rates), -1).clone()
        totals = counts.sum(-1)
        return counts, totals, torch.zeros(len(rates)), totals.float()

    def make_base_placement(self, *args, **kwargs):
        return self.builder.make_base_placement(*args, **kwargs)

    def decode_and_render(self, context, placement, **kwargs):
        self.seen_totals.append(placement.totals.clone())
        value = ((placement.cell_counts[:, 0] - 1).float()
                 - (placement.cell_counts[:, 1] - 1).float()) * .1
        images = value[:, None, None, None].expand(-1, 3, *context.image_hw).clone()
        return SimpleNamespace(reconstructions=images)


class ScriptedPredictor(torch.nn.Module):
    def __init__(self, value=None):
        super().__init__()
        self.register_buffer("gain_scale", torch.tensor(1.))
        self.value = value

    def forward(self, context, reconstruction, placement, cell_features=None):
        if self.value is not None:
            return reconstruction.new_full((len(reconstruction), 4), self.value)
        rounds = (placement.totals - 2) // 8
        allowed = context.global_feature[:, 0].long() * 2
        best = torch.where(rounds < allowed, .2, -.1)
        # All cells tie, so the controller must consistently choose cell 0.
        return best[:, None].expand(-1, 4)


def action_and_label_checks():
    context = context_for()
    teacher = ControlledTeacher()
    base, reconstruction, _, _, _ = build_base_state(context, teacher)
    original = {name: getattr(base, name).clone()
                for name in ("positions", "valid_mask", "cell_ids", "cell_counts", "totals")}
    selected = torch.tensor([0, 3])
    action = make_append_action(base, selected, 8, intensity_grid=(2, 2))
    appended = apply_append_action(base, action)
    direct = append_cell_block(base, selected, 8, intensity_grid=(2, 2))
    for name, value in original.items():
        assert torch.equal(getattr(base, name), value), name
    assert torch.equal(appended.positions, direct.positions)
    assert torch.equal(appended.totals, base.totals + 8)
    for b in range(2):
        n = int(base.totals[b])
        assert torch.equal(appended.positions[b, :n], base.positions[b, :n])
        assert torch.equal(appended.cell_ids[b, :n], base.cell_ids[b, :n])
        assert torch.equal(appended.positions[b, n:n + 8], action.added_positions[b])
        assert appended.cell_counts[b, selected[b]] == base.cell_counts[b, selected[b]] + 8
        added = appended.positions[b, n:n + 8]
        col, row = int(selected[b]) % 2, int(selected[b]) // 2
        assert ((added[:, 0] >= col / 2) & (added[:, 0] < (col + 1) / 2)).all()
        assert ((added[:, 1] >= row / 2) & (added[:, 1] < (row + 1) / 2)).all()
    torch.manual_seed(77)
    repeated = make_append_action(base, selected, 8, intensity_grid=(2, 2))
    assert torch.equal(action.added_positions, repeated.added_positions)
    inactive = append_cell_block(base, torch.tensor([-1, 2]), 8, intensity_grid=(2, 2))
    assert inactive.totals.tolist() == [2, 10]
    assert torch.equal(inactive.positions[0, :2], base.positions[0])

    target = torch.stack((torch.full_like(reconstruction[0], .2), torch.ones_like(reconstruction[1])))
    candidates = torch.tensor([[0, 1, 2], [0, 1, 2]])
    labels, valid = supervise_candidates(context, teacher, base, reconstruction, target,
                                         candidates, 8)
    expected = torch.tensor([[-.32, -.96, 0.], [.96, -2.24, 0.]])
    assert torch.allclose(labels, expected, atol=1e-6), (labels, expected)
    assert valid.all() and not labels.requires_grad
    assert (labels[:, 1] < 0).all() and torch.equal(labels[:, 2], torch.zeros(2))
    reverse, reverse_valid = supervise_candidates(context, teacher, base, reconstruction, target,
                                                  candidates.flip(1), 8)
    assert torch.equal(reverse.flip(1), labels) and torch.equal(reverse_valid.flip(1), valid)
    assert all(torch.equal(totals, torch.full_like(totals, 10))
               for totals in teacher.seen_totals[1:])
    # A hidden target can change the labels while leaving all retained
    # observations and the appended action exactly the same.
    other_target = torch.where(context.visible_pixel_mask, target, target + 1)
    alternate, _ = supervise_candidates(context, teacher, base, reconstruction, other_target,
                                         candidates, 8)
    assert not torch.equal(alternate, labels)
    calls = len(teacher.seen_totals)
    empty_labels, empty_valid = supervise_candidates(context, teacher, base, reconstruction,
        target, torch.full((2, 2), -1, dtype=torch.long), 8)
    assert not empty_valid.any() and torch.count_nonzero(empty_labels) == 0
    assert len(teacher.seen_totals) == calls
    capped_teacher = ControlledTeacher(maximum=9)
    capped_base, capped_reconstruction, _, _, _ = build_base_state(context, capped_teacher)
    _, capped_valid = supervise_candidates(context, capped_teacher, capped_base,
        capped_reconstruction, target, candidates, 8)
    assert not capped_valid.any() and len(capped_teacher.seen_totals) == 1
    teacher.train()
    fails(supervise_candidates, context, teacher, base, reconstruction, target, candidates, 8)
    teacher.eval()
    one_parameter = next(teacher.parameters())
    one_parameter.requires_grad_(True)
    fails(supervise_candidates, context, teacher, base, reconstruction, target, candidates, 8)
    one_parameter.requires_grad_(False)


def predictor_and_freeze_checks():
    torch.manual_seed(44)
    teacher = tiny_model(model_stage="dual_ca", max_gaussians=40).eval().requires_grad_(False)
    images = torch.rand(2, 3, 24, 16)
    visible = torch.tensor([[0, 3], [2, 5]])
    with torch.no_grad():
        context = teacher.encode_visible(images, visible_indices=visible)
        placement, reconstruction, _, cell_features, _ = build_base_state(context, teacher)
    predictor = ReconstructionGainPredictor(dim=16, heads=2, intensity_grid=(2, 2),
        max_gaussians=40, fourier_bands=2, gain_scale=.01)
    assert not any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
                   or isinstance(module, torch.nn.Dropout) and module.p != 0
                   for module in predictor.modules())
    image_input = predictor.image_inputs(context, reconstruction)
    assert image_input.shape == (2, 10, 24, 16)
    assert torch.count_nonzero(image_input[:, 7:].masked_select(
        ~context.visible_pixel_mask.expand(-1, 3, -1, -1))) == 0
    changed = torch.where(context.visible_pixel_mask, images, torch.rand_like(images) * 20)
    with torch.no_grad():
        alternate = teacher.encode_visible(changed, visible_indices=visible)
    assert torch.equal(image_input, predictor.image_inputs(alternate, reconstruction))
    prediction = predictor(context, reconstruction, placement, cell_features)
    assert torch.equal(prediction, predictor(alternate, reconstruction, placement, cell_features))
    assert torch.allclose(predictor.predicted_gain(context, reconstruction, placement, cell_features),
                          prediction * .01)
    before = {name: value.clone() for name, value in teacher.state_dict().items()}
    candidates = torch.tensor([[0, 2], [1, 3]])
    labels, valid = supervise_candidates(context, teacher, placement, reconstruction,
                                         images, candidates, 8)
    prediction.retain_grad()
    supervised = prediction.gather(1, candidates)
    loss = ((supervised - labels / predictor.gain_scale) ** 2)[valid].mean()
    loss.backward()
    unprobed = torch.ones_like(prediction, dtype=torch.bool).scatter_(1, candidates, False)
    assert torch.count_nonzero(prediction.grad[unprobed]) == 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in predictor.parameters())
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    assert not teacher.training
    assert all(torch.equal(value, teacher.state_dict()[name]) for name, value in before.items())
    predictor.eval()
    actual_control = predict_with_gain(context, teacher, predictor, GainConfig(max_rounds=2))
    hidden_control = predict_with_gain(alternate, teacher, predictor, GainConfig(max_rounds=2))
    assert torch.equal(actual_control.selected_cells, hidden_control.selected_cells)
    assert torch.equal(actual_control.final_count, hidden_control.final_count)
    assert torch.equal(actual_control.reconstructions, hidden_control.reconstructions)
    # No positivity transform: force an exact negative output fixture.
    with torch.no_grad():
        predictor.output_head[-1].weight.zero_()
        predictor.output_head[-1].bias.fill_(-.5)
    assert torch.equal(predictor(context, reconstruction, placement, cell_features),
                       torch.full((2, 4), -.5))
    zero_teacher = tiny_model(model_stage="dual_ca", max_gaussians=0).eval().requires_grad_(False)
    with torch.no_grad():
        zero_context = zero_teacher.encode_visible(images)
        zero_placement, zero_recon, _, zero_features, _ = build_base_state(zero_context, zero_teacher)
    zero_head = ReconstructionGainPredictor(dim=16, heads=2, intensity_grid=(2, 2),
                                           max_gaussians=0, fourier_bands=2)
    assert torch.isfinite(zero_head(zero_context, zero_recon, zero_placement, zero_features)).all()


def controller_checks():
    assert "target" not in inspect.signature(predict_with_gain).parameters
    for invalid in (dict(block_size=0), dict(max_rounds=-1), dict(reference_budget=0),
                    dict(exploration_prob=1.1), dict(count_cost=-1)):
        fails(GainConfig, **invalid)
    context = context_for(batch=3)
    teacher = ControlledTeacher()
    negative = predict_with_gain(context, teacher, ScriptedPredictor(-1).eval(), GainConfig())
    assert negative.added_count.tolist() == [0, 0, 0]
    assert all(reason == "predicted_gain" for reason in negative.stop_reason)
    threshold = .001 * 8 / 512
    tied = predict_with_gain(context, teacher, ScriptedPredictor(threshold).eval(), GainConfig())
    assert tied.added_count.tolist() == [0, 0, 0]
    capacity = predict_with_gain(context, ControlledTeacher(maximum=9),
                                ScriptedPredictor(1).eval(), GainConfig())
    assert capacity.added_count.tolist() == [0, 0, 0]
    assert all(reason == "capacity" for reason in capacity.stop_reason)
    result = predict_with_gain(context, teacher, ScriptedPredictor().eval(), GainConfig())
    assert result.rounds_used.tolist() == [0, 2, 4], result.rounds_used
    assert result.added_count.tolist() == [0, 16, 32]
    assert torch.equal(result.final_count, result.base_count + result.added_count)
    assert torch.equal(result.added_count, 8 * result.rounds_used)
    assert result.stop_reason == ["predicted_gain", "predicted_gain", "max_rounds"]
    for b, rounds in enumerate(result.rounds_used):
        assert torch.equal(result.selected_cells[b, :rounds], torch.zeros(rounds, dtype=torch.long))
        assert (result.selected_cells[b, rounds:] == -1).all()
    class NoCall(ScriptedPredictor):
        def forward(self, *args, **kwargs):
            raise AssertionError("max_rounds=0 consulted the predictor")
    zero = predict_with_gain(context, teacher, NoCall().eval(), GainConfig(max_rounds=0))
    assert torch.equal(zero.reconstructions, zero.base_reconstructions)
    assert zero.added_count.tolist() == [0, 0, 0]


if __name__ == "__main__":
    action_and_label_checks()
    predictor_and_freeze_checks()
    controller_checks()
    print(json.dumps(dict(status="passed", append_preserves_old_anchors=True,
        signed_full_image_counterfactual_labels=True, candidate_order_independent=True,
        gain_inputs_have_no_hidden_content=True, only_gain_head_receives_gradient=True,
        per_image_controller_stops_and_capacity=True, exact_threshold_stops=True,
        max_rounds_zero_equals_base=True, boundary="CPU mocks; no quality claim"), indent=2))

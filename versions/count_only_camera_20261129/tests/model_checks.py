#!/usr/bin/env python3
"""CPU mathematical and architectural unit tests for Count-only + Camera models.

Uses a differentiable mock rasterizer that depends on BOTH Gaussian parameters
and the orthographic camera ``viewmats`` so camera gradients are verified.
"""
from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
import sys
import types
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)


def mock_rasterization(
    means, quats, scales, opacities, colors, viewmats, Ks, width, height, **kwargs
):
    # Apply orthographic viewmat to means so zoom/tx/ty gradients flow realistically.
    ones = torch.ones_like(means[:, :1])
    hom = torch.cat((means, ones), dim=-1)
    cam_xyz = hom @ viewmats[0].transpose(0, 1)
    proj_xy = cam_xyz[:, :2] * Ks[0, 0, 0] + Ks[0, :2, 2]
    signal = (
        0.01 * proj_xy.mean()
        + cam_xyz[:, 2].mean()
        + quats.mean()
        + scales.mean()
        + opacities.mean()
        + colors.mean()
    )
    image = signal.sigmoid().expand(1, height, width, 3)
    return image, image.new_ones(1, height, width, 1), {}


mock_gsplat = types.ModuleType("gsplat")
mock_gsplat.rasterization = mock_rasterization
sys.modules["gsplat"] = mock_gsplat

from src.count_only_camera_gmae import (
    CAMERA_VARIANTS,
    build_count_only_camera_model,
)
from src.gmae import GMAE
from src.gmae_camera import CameraHeadGMAE, CameraTokenGMAE
from training import train_count_only_camera as trainer

BASE = dict(
    image_size=(24, 16),
    patch_size=8,
    encoder_dim=16,
    encoder_depth=1,
    encoder_heads=2,
    encoder_dim_head=8,
    decoder_dim=16,
    decoder_depth=1,
    decoder_heads=2,
    decoder_dim_head=8,
    masking_ratio=0.65,
    dropout=0.0,
)

TINY_CAMERA = dict(
    camera_dim=16,
    camera_heads=2,
    camera_reader_depth=1,
    camera_trunk_depth=1,
    camera_iterations=2,
    camera_mlp_ratio=2.0,
    camera_layer_scale_init=0.01,
    camera_dropout=0.0,
)


def tiny_model(variant: str = "fixed", maximum: int = 12):
    count_cfg = dict(
        intensity_grid=(2, 2),
        initial_expected_count=5.0,
        max_gaussians=maximum,
        fourier_bands=2,
        reader_heads=2,
        reader_depth=1,
        reader_chunk_size=3,
        reader_dropout=0.0,
        reader_ffn_ratio=4.0,
    )
    return build_count_only_camera_model(
        variant, BASE, count_cfg, {} if variant == "fixed" else TINY_CAMERA
    )


class CountOnlyCameraModelChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(44)

    def test_matched_initialization_across_variants_and_capacities(self):
        states = {}
        for variant in CAMERA_VARIANTS:
            for maximum in (6, 12):
                torch.manual_seed(44)
                model = tiny_model(variant, maximum)
                states[(variant, maximum)] = model.state_dict()
                for forbidden in ("query_reader", "dynamic_query", "position_sampler", "observed_pos_proj"):
                    self.assertFalse(hasattr(model, forbidden))

        ref = states[("fixed", 6)]
        for key, sd in states.items():
            for name, value in ref.items():
                other = sd[name]
                expected = other[:6] if name == "gaussian_tokens" else other
                self.assertTrue(torch.equal(value, expected), f"{key} differs on {name}")

        # Full production factory matched init across 512 / 1024 and all 3 variants
        prod_ref = None
        for variant in CAMERA_VARIANTS:
            for maximum in (512, 1024):
                torch.manual_seed(44)
                args = trainer.arguments(
                    [
                        "--variant",
                        variant,
                        "--image-dir",
                        "/tmp",
                        "--partition-file",
                        "/tmp/unused",
                        "--outdir",
                        "/tmp/unused_run",
                        "--max-gaussians",
                        str(maximum),
                        "--count-cost",
                        "0.001",
                    ]
                )
                model = trainer.build_model(args)
                self.assertEqual(tuple(model.gaussian_tokens.shape), (maximum, 384))
                self.assertEqual(model.camera_variant, variant)
                sd = model.state_dict()
                if prod_ref is None:
                    prod_ref = sd
                else:
                    for name, value in prod_ref.items():
                        other = sd[name]
                        expected = other[:512] if name == "gaussian_tokens" else other
                        self.assertTrue(
                            torch.equal(value, expected),
                            f"prod ({variant},{maximum}) differs on {name}",
                        )

    def test_zero_init_camera_starts_neutral(self):
        images = torch.rand(2, 3, 24, 16)
        for variant in ("camera_head", "camera_token"):
            model = tiny_model(variant, 12).eval()
            aux = model(
                images,
                focal_length=150.0,
                forced_counts=torch.tensor([6, 8]),
                return_aux=True,
            )
            torch.testing.assert_close(
                aux["camera_parameters"], torch.zeros(2, 3), atol=1e-6, rtol=0
            )
            expected_cam = torch.tensor([[150.0, 0.0, 0.0], [150.0, 0.0, 0.0]])
            torch.testing.assert_close(aux["camera"], expected_cam, atol=1e-5, rtol=0)

    def test_exact_forward_equivalence_at_fixed_K_for_all_variants(self):
        images = torch.rand(2, 3, 24, 16)
        for variant, ref_cls, extra in (
            ("fixed", GMAE, {}),
            (
                "camera_head",
                CameraHeadGMAE,
                {k: v for k, v in TINY_CAMERA.items() if k != "camera_reader_depth"},
            ),
            ("camera_token", CameraTokenGMAE, TINY_CAMERA),
        ):
            torch.manual_seed(77)
            model = tiny_model(variant, 12).eval()
            # Perturb final camera layer away from zero so camera path is actively exercised!
            if variant != "fixed":
                with torch.no_grad():
                    model.camera_pose_head.camera_branch[-1].weight.fill_(0.05)
                    model.camera_pose_head.camera_branch[-1].bias.copy_(
                        torch.tensor([0.1, -0.05, 0.08])
                    )
            baseline = ref_cls(**BASE, num_gaussians=12, **extra).eval()
            baseline.load_state_dict(
                {name: model.state_dict()[name] for name in baseline.state_dict()},
                strict=True,
            )

            torch.manual_seed(333)
            if variant == "fixed":
                expected = baseline(images, return_imgs=True, return_mask=True, loss_reduction="mean")
                expected_cam = None
            else:
                expected_full = baseline(
                    images,
                    return_imgs=True,
                    return_mask=True,
                    return_aux=True,
                    loss_reduction="mean",
                )
                expected = expected_full[:-1]
                expected_cam = expected_full[-1]["camera"]

            torch.manual_seed(333)
            actual = model(
                images,
                return_imgs=True,
                return_mask=True,
                forced_counts=torch.full((2,), 12, dtype=torch.long),
                loss_reduction="mean",
            )
            for left, right in zip(expected, actual):
                torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-6)

            if variant != "fixed":
                torch.manual_seed(333)
                actual_aux = model(
                    images,
                    return_aux=True,
                    forced_counts=torch.full((2,), 12, dtype=torch.long),
                    loss_reduction="mean",
                )
                torch.testing.assert_close(
                    actual_aux["camera"], expected_cam, atol=2e-6, rtol=2e-6
                )

    def test_padding_zero_K_and_visible_token_isolation(self):
        images = torch.rand(2, 3, 24, 16)
        visible = torch.tensor([[0, 5, 2], [4, 1, 3]])
        for variant in CAMERA_VARIANTS:
            model = tiny_model(variant, 12).eval()
            if variant != "fixed":
                with torch.no_grad():
                    model.camera_pose_head.camera_branch[-1].weight.normal_(std=0.05)
                    model.camera_pose_head.camera_branch[-1].bias.normal_(std=0.05)
            context, enc_global = model._encode_visible_with_encoder_global(
                images, visible_indices=visible
            )
            for counts in (
                torch.tensor([0, 6]),
                torch.tensor([3, 6]),
                torch.tensor([0, 0]),
            ):
                result, active, cam_params, cams = model.decode_prefix(
                    context, counts, encoder_global=enc_global, return_camera=True
                )
                self.assertTrue(torch.equal(active.sum(-1), counts))
                self.assertTrue(torch.isfinite(result.reconstructions).all())
                for b in range(2):
                    one_ctx = replace(
                        context,
                        **{
                            f.name: getattr(context, f.name)[b : b + 1]
                            for f in fields(context)
                            if torch.is_tensor(getattr(context, f.name))
                        },
                    )
                    exp_res, _, _, exp_cams = model.decode_prefix(
                        one_ctx,
                        counts[b : b + 1],
                        encoder_global=enc_global[b : b + 1],
                        return_camera=True,
                    )
                    torch.testing.assert_close(
                        result.reconstructions[b : b + 1],
                        exp_res.reconstructions,
                        atol=2e-6,
                        rtol=2e-6,
                    )
                    if cams is not None:
                        torch.testing.assert_close(
                            cams[b : b + 1], exp_cams, atol=2e-6, rtol=2e-6
                        )
                    if counts[b] == 0:
                        self.assertTrue(
                            torch.equal(result.reconstructions[b], torch.ones_like(images[b]))
                        )

            # Inactive queries receive exact zero gradient and do not affect outputs or camera
            counts = torch.tensor([3, 3])
            model.zero_grad(set_to_none=True)
            res0, _, _, cam0 = model.decode_prefix(
                context, counts, encoder_global=enc_global, return_camera=True
            )
            res0.reconstructions.square().sum().backward()
            self.assertGreater(float(model.gaussian_tokens.grad[:3].abs().sum()), 0.0)
            self.assertEqual(float(model.gaussian_tokens.grad[3:].abs().sum()), 0.0)
            with torch.no_grad():
                model.gaussian_tokens[3:] += 1e5
            res1, _, _, cam1 = model.decode_prefix(
                context, counts, encoder_global=enc_global, return_camera=True
            )
            torch.testing.assert_close(res0.reconstructions, res1.reconstructions, atol=0, rtol=0)
            if cam0 is not None:
                torch.testing.assert_close(cam0, cam1, atol=0, rtol=0)

    def test_gradient_paths_and_reinforce_camera_isolation(self):
        images = torch.rand(2, 3, 24, 16)
        for variant in CAMERA_VARIANTS:
            for count_cost in (0.0, 0.001):
                model = tiny_model(variant, 12).train()
                args = types.SimpleNamespace(count_cost=count_cost, reference_budget=512.0)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.01
                )
                reader_seen = False
                camera_seen = variant == "fixed"

                for _ in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    aux = model(
                        images, forced_counts=torch.tensor([3, 5]), return_aux=True
                    )
                    # 1. Pure reconstruction MSE must NOT flow to intensity_head
                    direct_count = torch.autograd.grad(
                        aux["reconstruction_loss_per_image"].mean(),
                        tuple(model.intensity_head.parameters()),
                        allow_unused=True,
                        retain_graph=True,
                    )
                    self.assertTrue(all(g is None for g in direct_count))

                    # 2. Pure policy + cardinality loss must NOT flow to camera or gaussian_tokens
                    objective, diag = trainer.count_objective(aux, args, dict(value=0.2))
                    policy_only = diag["policy_loss"] + diag["cardinality_penalty"]
                    if variant != "fixed":
                        cam_from_policy = torch.autograd.grad(
                            policy_only,
                            tuple(model.camera_pose_head.parameters()),
                            allow_unused=True,
                            retain_graph=True,
                        )
                        self.assertTrue(all(g is None for g in cam_from_policy))

                    # 3. Full objective backward updates query, count, and camera cleanly
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float("inf"), error_if_nonfinite=True
                    )
                    self.assertGreater(trainer.parameter_gradient_norm(model, "gaussian_tokens"), 0.0)
                    self.assertGreater(trainer.parameter_gradient_norm(model, "intensity_head."), 0.0)
                    reader_seen |= trainer.parameter_gradient_norm(model, "intensity_reader.") > 0.0
                    if variant != "fixed":
                        camera_seen |= (
                            trainer.parameter_gradient_norm(model, "camera_pose_head.") > 0.0
                        )
                    optimizer.step()

                self.assertTrue(reader_seen, f"{variant} cc={count_cost} reader never saw grad")
                self.assertTrue(camera_seen, f"{variant} cc={count_cost} camera never saw grad")

                # Zero-count batch stays finite and still gives gradients to count branch
                optimizer.zero_grad(set_to_none=True)
                zero_aux = model(
                    images, forced_counts=torch.zeros(2, dtype=torch.long), return_aux=True
                )
                zero_obj, _ = trainer.count_objective(zero_aux, args, dict(value=0.2))
                zero_obj.backward()
                self.assertTrue(torch.isfinite(zero_obj))
                if count_cost > 0:
                    self.assertGreater(
                        trainer.parameter_gradient_norm(model, "intensity_head."), 0.0
                    )

    def test_only_total_rate_matters_and_visible_only_invariant(self):
        images = torch.rand(2, 3, 24, 16)
        visible = torch.tensor([[0, 5, 2], [4, 1, 3]])
        for variant in CAMERA_VARIANTS:
            model = tiny_model(variant, 12).eval()
            rates = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)
            counts, logq, expected = model.sample_total(
                rates, "sample", forced_counts=torch.tensor([4])
            )
            derivative = torch.autograd.grad(logq.sum(), rates)[0]
            oracle = ((counts - expected) / rates.sum(-1))[:, None].expand_as(rates)
            torch.testing.assert_close(derivative, oracle, atol=2e-6, rtol=2e-5)

            a = model(
                images,
                visible_indices=visible,
                count_mode="deterministic",
                return_aux=True,
                return_imgs=True,
                return_mask=True,
            )
            changed = torch.where(a["mask"], torch.rand_like(images) * 9.0, images)
            b = model(
                changed,
                visible_indices=visible,
                count_mode="deterministic",
                return_aux=True,
                return_imgs=True,
            )
            for key in ("counts", "intensity", "reconstructions", "gaussian_means"):
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
            if a["camera"] is not None:
                torch.testing.assert_close(a["camera"], b["camera"], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

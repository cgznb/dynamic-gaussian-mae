#!/usr/bin/env python3
"""CPU contracts for all scheme combinations and detached sparse supervision.

The differentiable rasterizer here tests graph wiring, not CUDA image accuracy;
real gsplat geometry and numerical parity are covered by test_cam_symbreak.py.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import torch

SPEC = importlib.util.spec_from_file_location(
    "cam_symbreak_combination_model", Path(__file__).resolve().parents[1] / "src" / "paper_exact_gmae.py"
)
MODEL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODEL)


def differentiable_rasterizer(means, quats, scales, opacities, colors,
                              viewmats, Ks, width, height, *, covars, **kwargs):
    assert not viewmats.requires_grad and not Ks.requires_grad
    batch_shape = means.shape[:-2]
    # Depend on each Gaussian attribute and camera-folded mean/covariance.
    position = means.mean(-2).sum(-1)
    covariance = covars.mean((-3, -2, -1))
    color = (colors * opacities.unsqueeze(-1)).mean(-2)
    rgb = torch.sigmoid(color + (position + covariance).unsqueeze(-1))
    rgb = rgb.reshape(*batch_shape, 1, 1, 1, 3).expand(*batch_shape, 1, height, width, 3)
    alpha = opacities.mean(-1).reshape(*batch_shape, 1, 1, 1, 1).expand(*batch_shape, 1, height, width, 1)
    return rgb, alpha, {}


def build_model(variant, canonical_mode="hard", **extra):
    config = dict(
        image_size=32, patch_size=8, encoder_dim=32, encoder_depth=1,
        encoder_heads=2, encoder_dim_head=16, decoder_dim=32, decoder_depth=1,
        decoder_heads=2, decoder_dim_head=16, num_gaussians=12,
        canonical_mode=canonical_mode, camera_shift_mode="principal_point", xy_bound=2.5,
    )
    config.update(extra)
    camera = dict(camera_dim=24, camera_heads=2, camera_trunk_depth=1, camera_iterations=1)
    return MODEL.build_paper_exact_gmae_model(
        variant, config, camera, init_seed=110, rasterizer_fn=differentiable_rasterizer
    )


def metadata(batch=2):
    values = dict(alpha_a2b=1.5, alpha_b2a=2 / 3, beta_x_a2b=.2, beta_y_a2b=-.3,
                  beta_x_b2a=-.2 / 1.5, beta_y_b2a=.3 / 1.5)
    result = {name: torch.full((batch,), value) for name, value in values.items()}
    result.update(box_in_a=torch.tensor([[2, 2, 30, 30]] * batch),
                  box_in_b=torch.tensor([[2, 2, 30, 30]] * batch))
    return result


class ModelCombinationContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_all_schemes_sparse_and_detached_gradients(self):
        """All registered parameters must participate even for an empty EXIF rank."""
        images = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(42))
        targets = torch.full((2, 3), 0.2)
        for variant in MODEL.CAMERA_VARIANTS:
            for canonical_mode in ("soft", "hard"):
                for detach in (False, True):
                    for empty in (False, True):
                        for batched in (False, True):
                            with self.subTest(variant=variant, canonical=canonical_mode,
                                              detach=detach, empty=empty, batched=batched):
                                model = build_model(variant, canonical_mode, batched_rasterize=batched)
                                valid = torch.zeros_like(targets) if empty else torch.ones_like(targets)
                                confidence = torch.zeros(2) if empty else torch.ones(2)
                                loss, aux = model(
                                    images, img_b=images.flip(-1), crop_meta=metadata(),
                                    cam_sup_targets=(targets, targets), cam_sup_valid=(valid, valid),
                                    cam_sup_conf=(confidence, confidence),
                                    cam_sup_cfg={"detach_encoder": detach},
                                    dual_cfg={"xview_detach_gaussians": detach},
                                )
                                self.assertTrue(torch.isfinite(loss))
                                if empty:
                                    self.assertEqual(float(aux["cam_sup_loss"]), 0.0)
                                loss.backward()
                                for name, parameter in model.named_parameters():
                                    self.assertIsNotNone(parameter.grad, name)
                                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_detach_supervision_only_affects_camera_branch(self):
        """Detached targets update the camera modules, while reconstruction retains its graph."""
        images = torch.rand(2, 3, 32, 32)
        for variant in ("camera_head", "camera_token"):
            for detach in (False, True):
                with self.subTest(variant=variant, detach=detach):
                    model = build_model(variant, "none")
                    # Leave zero-init step 0 so the feature-gradient check is nontrivial.
                    with torch.no_grad():
                        model.camera_pose_head.pose_branch[-1].weight.fill_(0.02)
                    state = model.predict_view_state(images, detach_camera_backbone_for_sup=detach)
                    supervision, _ = MODEL.compute_camera_supervision_loss(
                        state["camera_parameters_for_sup"], torch.full((2, 3), 0.5),
                        torch.ones(2, 3), torch.ones(2),
                    )
                    supervision.backward()
                    trunk = [p for n, p in model.named_parameters()
                             if n.startswith(("patch_embed.", "encoder.", "decoder.", "enc_to_dec."))]
                    if detach:
                        self.assertTrue(all(p.grad is None for p in trunk))
                    else:
                        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in trunk))
                    self.assertGreater(float(model.camera_pose_head.pose_branch[-1].weight.grad.abs().sum()), 0)
                    # A subsequent reconstruction must still use every registered parameter.
                    model.zero_grad(set_to_none=True)
                    model(images).backward()
                    self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_hard_degenerate_cloud_and_opacity_statistics(self):
        model = build_model("fixed", "hard")
        for amplitude in (0.0, 1e-8, 1.0):
            raw = (amplitude * torch.randn(2, 12, 14)).requires_grad_()
            means, quats, scales, opacities, colors, stats = model.decode_gaussian_params(raw, return_stats=True)
            weights = (opacities + 1e-4) / (opacities + 1e-4).sum(-1, keepdim=True)
            centroid = (weights.unsqueeze(-1) * means).sum(-2)
            radius = (weights * means[..., :2].square().sum(-1)).sum(-1).sqrt()
            gscale = ((weights.unsqueeze(-1) * scales.log()).sum(-2).mean(-1)).exp()
            self.assertLess(float(centroid.abs().max()), 1e-5)
            self.assertLess(float((radius - .7).abs().max()), 1e-4)
            self.assertLess(float((gscale - .08).abs().max()), 1e-4)
            (means.square().mean() + scales.square().mean() + stats["log_s_var"].mean()).backward()
            self.assertTrue(torch.isfinite(raw.grad).all())
        with self.assertRaisesRegex(ValueError, "at least two"):
            build_model("fixed", "hard", num_gaussians=1)
        # The same low-opacity point shifts a soft weighted centroid much less
        # than the uniform ablation; compare decoded positions, not raw logits.
        raw = torch.zeros(1, 12, 14)
        raw[0, -1, :3] = 10.0
        raw[0, -1, 10] = -9.21024
        weighted = build_model("fixed", "soft").decode_gaussian_params(raw, return_stats=True)[-1]
        uniform = build_model("fixed", "soft", canonical_weight_mode="uniform").decode_gaussian_params(raw, return_stats=True)[-1]
        self.assertLess(float(weighted["centroid_xy_norm"]), .01 * float(uniform["centroid_xy_norm"]))

    def test_fixed_cam_sup_zero_and_trainer_audit_regressions(self):
        """Regression checks: fixed ignores cam_sup, equiv not muted by xview warmup, 8/16-rank CF balance."""
        import sys
        pkg = Path(__file__).resolve().parents[1]
        if str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
        from training import train_cam_symbreak_ddp as trainer

        images = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(7))
        perm = torch.stack([torch.arange(16), torch.arange(16)])
        fixed = build_model("fixed", "none")
        targets = torch.full((2, 3), 0.75)
        valid = torch.ones(2, 3)
        conf = torch.ones(2)
        loss_plain, aux_plain = fixed(images, rand_perm=perm, return_aux=True)
        loss_sup, aux_sup = fixed(
            images, rand_perm=perm, return_aux=True,
            cam_sup_targets=targets, cam_sup_valid=valid, cam_sup_conf=conf,
            cam_sup_cfg={"weight": 0.05},
        )
        self.assertTrue(torch.equal(loss_plain, loss_sup))
        self.assertEqual(float(aux_sup["cam_sup_loss"]), 0.0)

        args = trainer.parse_args([
            "--variant", "camera_head", "--outdir", "/tmp/unused",
            "--dual-crop", "--camera-shift-mode", "principal_point",
            "--xview-loss-weight", "0.5", "--xview-warmup-epochs", "10",
            "--equiv-loss-weight", "0.1",
        ])
        dual0, _, _, _ = trainer.loss_configs(args, 0.0)
        self.assertEqual(dual0["xview_loss_weight"], 0.0)
        self.assertAlmostEqual(dual0["equiv_loss_weight"], 0.1)

        total_val, limit = 4096, 512
        cf_ids = set()
        for k in range(limit):
            b = int(k * total_val // limit)
            nxt = int((k + 1) * total_val // limit)
            span = max(1, nxt - b)
            cf_ids.add(b + ((k + (k // span)) % span))
        self.assertEqual(len(cf_ids), limit)
        for ws in (8, 16):
            counts = [sum(1 for i in range(r, total_val, ws) if i in cf_ids) for r in range(ws)]
            self.assertEqual(counts, [limit // ws] * ws)
        launcher_text = (pkg / "launch_1x8.sh").read_text(encoding="utf-8")
        self.assertIn("torch_extensions_cam_symbreak_${PRESET}_${VARIANT}_node${NODE_RANK}", launcher_text)
        self.assertIn('export TMPDIR="${GMAE_TMPDIR:-/tmp/gmae_cs_n${NODE_RANK}}"', launcher_text)
        self.assertNotIn("tmp_cam_symbreak_", launcher_text)
        sample_tmpdir = "/tmp/gmae_cs_n0"
        self.assertLessEqual(len(sample_tmpdir), 40)
        # Verify real PyTorch DataLoader multiprocessing with num_workers=2 binds AF_UNIX sockets cleanly under TMPDIR.
        import os, subprocess
        env = dict(os.environ, TMPDIR=sample_tmpdir)
        Path(sample_tmpdir).mkdir(parents=True, exist_ok=True)
        probe = (
            "import torch; from torch.utils.data import DataLoader, TensorDataset; "
            "ds = TensorDataset(torch.randn(8, 3, 8, 8)); "
            "dl = DataLoader(ds, batch_size=2, num_workers=2); "
            "batches = [x[0].shape for x in dl]; "
            "assert len(batches) == 4, batches"
        )
        res = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"DataLoader num_workers=2 failed under TMPDIR={sample_tmpdir}: {res.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

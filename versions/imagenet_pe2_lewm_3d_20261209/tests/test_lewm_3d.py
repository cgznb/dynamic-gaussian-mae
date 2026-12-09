#!/usr/bin/env python3
"""Section 6 acceptance suite for the PE2 LeWorldModel-3D package.

Run with the repository virtualenv: ``.venv/bin/python tests/test_lewm_3d.py``.
pytest is not installed in the sealed environment, so this file is plain
unittest and is executable as a script.  Tests 7 and 8 drive the real trainer
and the real public launcher; nothing here is a stand-in for the acceptance
criteria.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
BASE = REPO / "versions/imagenet_paper_exact_v2_20261202"
CAM = REPO / "versions/imagenet_paper_exact_v2_cam_symbreak_20261203"
DOWNSTREAM = REPO / "versions/imagenet_unified_downstream_20261205"
LAUNCHER = REPO / "scripts/launch_imagenet_pe2_lewm_3d_1x8.sh"
ART = Path(os.environ.get("LEWM3D_TEST_ARTIFACTS",
                          str(REPO / "work/lewm_3d_acceptance_20261209")))
ART.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG))

from src.sigreg import latent_collapse_metrics, sigreg_loss  # noqa: E402
from src.world_model import CameraActionPredictor, LatentProjector  # noqa: E402
from src.paper_exact_gmae import build_paper_exact_gmae_model  # noqa: E402
from training.imagenet_data import PairedDualCropTransform  # noqa: E402

GAUSS_KEYS = ("means", "quats", "scales", "opacities", "colors")
INFERENCE_KEYS = GAUSS_KEYS + ("cameras", "effective_camera_parameters")


def _dummy_rasterizer(means, quats, scales, opacities, colors, viewmats, Ks,
                      width, height, covars=None, **kwargs):
    """Differentiable CPU stand-in for gsplat; checks wiring and gradients only."""
    assert not viewmats.requires_grad and not Ks.requires_grad
    cov = covars.mean() if covars is not None else scales.mean()
    value = torch.sigmoid(means.mean(-2) + colors.mean(-2)
                          + 0.1 * opacities.mean() + 0.1 * cov)
    rgb = value.reshape(*value.shape[:-1], 1, 1, 1, 3).expand(
        *value.shape[:-1], 1, height, width, 3).clone()
    return rgb, torch.ones_like(rgb[..., :1]), {}


def _tiny_config(**extra):
    cfg = dict(image_size=(32, 32), patch_size=8, encoder_dim=32,
               encoder_depth=1, encoder_heads=4, encoder_dim_head=8,
               decoder_dim=32, decoder_depth=1, decoder_heads=4,
               decoder_dim_head=8, num_gaussians=8, masking_ratio=.5,
               camera_model="pinhole", camera_z=5., quat_activation="sigmoid",
               normalize_encoder_input=True, camera_shift_mode="principal_point",
               xy_bound=2.5, camera_max_log_focal_delta=1.2,
               camera_max_shift=1.5)
    cfg.update(extra)
    return cfg


def _camera_config():
    return dict(camera_dim=32, camera_heads=4, camera_reader_depth=1,
                camera_trunk_depth=1, camera_iterations=1)


def _pair_meta(batch=2):
    """Nested same-center crops: an exactly known identity A->B action."""
    one = PairedDualCropTransform.geometry((0, 0, 32, 32), (0, 0, 32, 32), 32,
                                           margin_px=0)
    return {k: v.unsqueeze(0).repeat(batch, *([1] * v.ndim)) for k, v in one.items()}


def _s1_fix_wm(**overrides):
    """The lewm3d_s1_fix loss weights, as loss_configs would emit them."""
    cfg = dict(wm_pred_weight=.02, wm_sigreg_weight=.05, cam_sigreg_weight=.02,
               cam_sigreg_active=True, cam_sigreg_focal_std=.20,
               cam_sigreg_shift_std=.15, cam_sigreg_slices=64,
               wm_sigreg_slices=256, sigreg_knots=17, sigreg_tmax=3.0,
               wm_stopgrad_target=False, cam_equiv_detach_encoder=False,
               sync_ddp=True)
    cfg.update(overrides)
    return cfg


def _build(variant="camera_head", *, wm=True, **cfg):
    model_cfg = _tiny_config(wm_enabled=bool(wm), wm_predictor_enabled=bool(wm), **cfg)
    return build_paper_exact_gmae_model(variant, model_cfg, _camera_config(),
                                        init_seed=3, rasterizer_fn=_dummy_rasterizer)


def _load_source_file(path, name, package_path=None):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if package_path is not None:
        pkg = types.ModuleType(name.rsplit(".", 1)[0])
        pkg.__path__ = [str(package_path)]
        sys.modules[pkg.__name__] = pkg
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _ddp_sigreg_worker(rank, world, target, reference):
    init_file = target["init"]
    dist.init_process_group("gloo", init_method=f"file://{init_file}",
                            rank=rank, world_size=world)
    try:
        x = torch.load(target["data"], map_location="cpu")
        chunk = x.shape[0] // world
        local = x[rank * chunk:(rank + 1) * chunk]
        w = torch.ones(x.shape[1], requires_grad=True)
        gen = torch.Generator(device="cpu").manual_seed(int(target["seed"]))
        loss = sigreg_loss(local * w, num_slices=int(target["slices"]),
                           num_knots=int(target["knots"]), generator=gen, sync_ddp=True)
        loss.backward()
        # Exactly the averaging DDP performs on parameter gradients after backward.
        dist.all_reduce(w.grad, op=dist.ReduceOp.SUM)
        w.grad.div_(world)
        if rank == 0:
            ref = torch.load(reference, map_location="cpu")
            torch.save({"loss": loss.detach(), "grad": w.grad.detach(),
                        "loss_ok": bool(torch.allclose(loss.detach(), ref["loss"], atol=1e-5, rtol=1e-4)),
                        "grad_ok": bool(torch.allclose(w.grad, ref["grad"], atol=1e-5, rtol=1e-4)),
                        "grad_max_error": float((w.grad - ref["grad"]).abs().max())},
                       reference + ".ddp")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _make_images(root, split, count, size=64, seed=0):
    rng = random.Random(seed)
    folder = Path(root) / split / "class0"
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        img = Image.new("RGB", (size, size), (rng.randrange(256),) * 3)
        draw = ImageDraw.Draw(img)
        for _ in range(6):
            x0, y0 = rng.randrange(size), rng.randrange(size)
            draw.ellipse((x0, y0, min(size, x0 + rng.randrange(8, 30)),
                          min(size, y0 + rng.randrange(8, 30))),
                         fill=(rng.randrange(256), rng.randrange(256), rng.randrange(256)))
        img.save(folder / f"{i:03d}.png")


def _trainer_wrapper(root):
    """Real trainer entrypoint with only the GPU rasterizer swapped for CPU."""
    path = Path(root) / "run_trainer_cpu.py"
    path.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(PKG)!r})\n"
        "import src.paper_exact_gmae as model_module\n"
        "from tests.test_lewm_3d import _dummy_rasterizer\n"
        "model_module._default_gsplat_rasterizer = lambda: _dummy_rasterizer\n"
        "from training import train_cam_symbreak_ddp as trainer\n"
        "sys.exit(trainer.main())\n"
    )
    return path


def _run(cmd, log_name, env=None):
    log = ART / log_name
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **(env or {}))
    with log.open("w") as handle:
        proc = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT,
                              cwd=str(REPO), env=env, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"command failed ({proc.returncode}): {cmd}; see {log}")
    return log


class LeWM3DAcceptance(unittest.TestCase):
    # ------------------------------------------------------------------ 1
    def test_sigreg_gaussian_vs_collapsed(self):
        gen = torch.Generator().manual_seed(123)
        normal = sigreg_loss(torch.randn(4096, 16, generator=gen), num_slices=256)
        collapsed = sigreg_loss(torch.full((4096, 16), 1.3), num_slices=256)
        dim_collapsed = sigreg_loss(
            torch.cat((torch.randn(4096, 2, generator=gen), torch.zeros(4096, 14)), 1),
            num_slices=256)
        self.assertLess(float(normal), .005)
        self.assertGreater(float(collapsed), .35)
        self.assertGreater(float(dim_collapsed), .15)
        self.assertTrue(torch.isfinite(torch.stack((normal, collapsed, dim_collapsed))).all())

    # ------------------------------------------------------------------ 2
    def test_sigreg_ddp_gradient_equivalence(self):
        torch.manual_seed(19)
        x = torch.randn(64, 6)
        seed, slices, knots = 29, 48, 9
        w = torch.ones(6, requires_grad=True)
        gen = torch.Generator().manual_seed(seed)
        loss = sigreg_loss(x * w, num_slices=slices, num_knots=knots,
                           generator=gen, sync_ddp=False)
        loss.backward()
        with tempfile.TemporaryDirectory(prefix="lewm_ddp_", dir=ART) as td:
            target = {"init": str(Path(td) / "init"), "data": str(Path(td) / "x.pt"),
                      "seed": seed, "slices": slices, "knots": knots}
            Path(target["init"]).touch()
            torch.save(x, target["data"])
            reference = str(Path(td) / "ref.pt")
            torch.save({"loss": loss.detach(), "grad": w.grad.detach()}, reference)
            mp.spawn(_ddp_sigreg_worker, args=(2, target, reference), nprocs=2, join=True)
            got = torch.load(reference + ".ddp")
        self.assertTrue(got["loss_ok"], float(got["loss"]))
        self.assertTrue(got["grad_ok"], got["grad_max_error"])

    # ------------------------------------------------------------------ 3
    def test_sigreg_batch_size_invariance(self):
        values, grads = [], []
        for n in (32, 512):
            scale = torch.tensor(1.0, requires_grad=True)
            gen = torch.Generator().manual_seed(7)
            y = sigreg_loss(torch.ones(n, 8) * scale, num_slices=64, generator=gen)
            y.backward()
            values.append(float(y))
            grads.append(float(scale.grad))
        self.assertTrue(all(math.isfinite(v) and v > 0 for v in values + grads))
        self.assertGreater(values[0] / values[1], 0.8)
        self.assertLess(values[0] / values[1], 1.25)
        self.assertGreater(grads[0] / max(grads[1], 1e-12), 0.8)
        self.assertLess(grads[0] / max(grads[1], 1e-12), 1.25)

    # ------------------------------------------------------------------ 4
    def test_photometric_shared_zero_conflict(self):
        size = 224
        rng = random.Random(5)
        img = Image.new("RGB", (size, size))
        pix = img.load()
        for y in range(size):
            for x in range(size):
                pix[x, y] = (x * 9 % 256, y * 5 % 256, (x * y) % 256)
        draw = ImageDraw.Draw(img)
        for _ in range(8):
            x0, y0 = rng.randrange(size), rng.randrange(size)
            draw.rectangle((x0, y0, min(size, x0 + 60), min(size, y0 + 60)),
                           fill=(rng.randrange(256), rng.randrange(256), rng.randrange(256)))
        box = (0, 0, size, size)
        shared = PairedDualCropTransform(size, randaug_mode="photometric_shared",
                                         deterministic_seed=11)
        plain = PairedDualCropTransform(size, randaug_mode="none", deterministic_seed=11)
        per_crop = PairedDualCropTransform(size, randaug_mode="photometric",
                                           deterministic_seed=11)
        a, b, _ = shared(img, boxes=(box, box), hflipped=False)
        self.assertEqual(float((a - b).abs().max()), 0.0)

        reference = plain(img, boxes=(box, box), hflipped=False)[0]
        changed = 0
        for seed in range(8):
            va, vb, _ = shared(img, seed=seed, boxes=(box, box), hflipped=False)
            self.assertEqual(float((va - vb).abs().max()), 0.0)
            if float((va - reference).abs().max()) > 0.0:
                changed += 1
        self.assertGreaterEqual(changed, 6, "photometric_shared must actually alter pixels")
        # The old per-crop mode is precisely the conflict this mode removes.
        pa, pb, _ = per_crop(img, seed=3, boxes=(box, box), hflipped=False)
        self.assertGreater(float((pa - pb).abs().max()), 0.0)

    # ------------------------------------------------------------------ 5
    def test_lewm3d_forward_backward_zero_unused_params(self):
        torch.manual_seed(4)
        img_a, img_b = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
        meta = _pair_meta(2)
        cases = [
            ("camera_head", _s1_fix_wm()),
            ("camera_head", _s1_fix_wm(wm_pred_weight=0.0)),
            ("camera_head", _s1_fix_wm(cam_equiv_detach_encoder=True)),
            ("camera_head", _s1_fix_wm(wm_stopgrad_target=True)),
            ("fixed", _s1_fix_wm()),
        ]
        for variant, wcfg in cases:
            with self.subTest(variant=variant, **{k: wcfg[k] for k in
                                                 ("wm_pred_weight", "cam_equiv_detach_encoder",
                                                  "wm_stopgrad_target")}):
                model = _build(variant)
                model.train()
                torch.manual_seed(100)  # masks + SIGReg slices; replayed by the reference below
                loss, aux = model.forward_dual_crop(
                    img_a, img_b, meta, focal_length=40.,
                    dual_cfg={"xview_loss_weight": .1, "equiv_loss_weight": .05,
                              "cam_anchor_weight": 0., "dual_crop_symmetric": True},
                    wm_cfg=wcfg)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                for key in ("wm_pred_loss", "wm_sigreg_loss", "cam_sigreg_loss"):
                    self.assertIn(key, aux)
                    self.assertTrue(torch.isfinite(aux[key]))
                self.assertGreater(float(aux["wm_sigreg_loss"]), 0.)
                if variant == "fixed":
                    self.assertEqual(float(aux["cam_sigreg_loss"]), 0.)
                else:
                    self.assertGreater(float(aux["cam_sigreg_loss"]), 0.)
                # wm_pred_loss is logged unweighted: at warmup step 0 the predictor
                # still runs (weight 0.0) so DDP sees every wm_* parameter.
                self.assertGreater(float(aux["wm_pred_loss"]), 0.)
                if wcfg["wm_pred_weight"] == 0:
                    ref_model = _build(variant)
                    ref_model.train()
                    torch.manual_seed(100)
                    ref_loss, ref_aux = ref_model.forward_dual_crop(
                        img_a, img_b, meta, focal_length=40.,
                        dual_cfg={"xview_loss_weight": .1, "equiv_loss_weight": .05,
                                  "cam_anchor_weight": 0., "dual_crop_symmetric": True},
                        wm_cfg=_s1_fix_wm(wm_pred_weight=1.0))
                    self.assertAlmostEqual(float(ref_loss - ref_aux["wm_pred_loss"]),
                                           float(loss), places=5)
                unused = [n for n, p in model.named_parameters()
                          if p.requires_grad and p.grad is None]
                self.assertEqual(unused, [])
                for name, p in model.named_parameters():
                    self.assertTrue(torch.isfinite(p.grad).all(), name)

    # ------------------------------------------------------------------ 6
    def test_lewm3d_predictor_identity_init(self):
        torch.manual_seed(11)
        for z, action in ((torch.randn(5, 32), torch.randn(5, 3)),
                          (torch.randn(7, 256), torch.randn(7, 3) * 3.0)):
            p = CameraActionPredictor(z.shape[1], action_dim=3, depth=2)
            self.assertTrue(bool((action != 0).all()))
            self.assertLess(float((p(z, action) - z).abs().max()), 1e-5)
        for in_dim, hidden, out in ((24, 16, 32), (48, 64, 256)):
            project = LatentProjector(in_dim, hidden, out)
            y = project(torch.randn(4, in_dim))
            self.assertEqual(tuple(y.shape), (4, out))
            self.assertTrue(torch.isfinite(y).all())
            # The projector keeps a plain output layer (no trailing normalisation).
            self.assertIsInstance(project.net[-1], torch.nn.Linear)

    # ------------------------------------------------------------------ 7
    def test_lewm3d_resume_and_inference_compat(self):
        root = Path(tempfile.mkdtemp(prefix="cli_", dir=ART))
        data = root / "data"
        _make_images(data, "train", 24, seed=1)
        _make_images(data, "val", 8, seed=2)
        run = root / "run"
        wrapper = _trainer_wrapper(root)
        common = [
            sys.executable, str(wrapper), "--variant", "camera_head",
            "--data-root", str(data), "--no-strict-imagenet1k",
            "--index-cache", str(root / "index.json.gz"), "--outdir", str(run),
            "--device", "cpu", "--precision", "fp32", "--image-size", "64",
            "--patch-size", "16", "--encoder-dim", "64", "--encoder-depth", "2",
            "--encoder-heads", "4", "--encoder-dim-head", "16", "--decoder-dim", "64",
            "--decoder-depth", "2", "--decoder-heads", "4", "--decoder-dim-head", "16",
            "--camera-dim", "32", "--camera-heads", "4", "--camera-trunk-depth", "2",
            "--camera-iterations", "2", "--num-gaussians", "32", "--epochs", "3",
            "--warmup-epochs", "1", "--per-gpu-batch-size", "4", "--grad-accum-steps", "2",
            "--expected-world-size", "1", "--expected-effective-batch-size", "8",
            "--val-samples", "8", "--cf-eval-samples", "8", "--val-batch-size", "4",
            "--workers", "0", "--threads", "2", "--focal-length", "160",
            "--camera-shift-mode", "principal_point", "--xy-bound", "2.5",
            "--dual-crop", "--dual-crop-randaug", "photometric_shared",
            "--batched-rasterize", "--xview-detach-gaussians",
            "--xview-loss-weight", "0.1", "--xview-warmup-epochs", "10",
            "--equiv-loss-weight", "0.05", "--cam-anchor-weight", "0.0",
            "--cam-sigreg-weight", "0.02", "--cam-sigreg-warmup-epochs", "1",
            "--cam-sigreg-slices", "16", "--wm-feat-mode", "mean_cls",
            "--wm-dim", "32", "--wm-projector-hidden-dim", "64", "--wm-predictor-depth", "2",
            "--wm-pred-weight", "0.02", "--wm-sigreg-weight", "0.05",
            "--wm-warmup-epochs", "1", "--wm-sigreg-slices", "32",
            "--save-every-steps", "1", "--log-every-steps", "1",
        ]
        _run(common + ["--max-steps", "2"], "lewm_resume_phase1.log")
        self.assertTrue((run / "last.pt").is_file())
        _run(common + ["--auto-resume", "--max-steps", "4"], "lewm_resume_phase2.log")
        log_text = (ART / "lewm_resume_phase2.log").read_text()
        self.assertNotIn("invariant", log_text.lower())
        completion = json.loads((run / "completion.json").read_text())
        self.assertEqual(completion["step"], 4)
        self.assertEqual(completion["recipe"], "paper_exact_v2_lewm_3d")
        config = json.loads((run / "config.json").read_text())
        self.assertTrue(config["model_config"]["wm_enabled"])
        self.assertTrue(config["model_config"]["wm_predictor_enabled"])
        self.assertIn("src/sigreg.py", config["source_sha256"])
        self.assertIn("src/world_model.py", config["source_sha256"])

        ckpt = torch.load(run / "last.pt", map_location="cpu")
        self.assertTrue(any(k.startswith("wm_projector.") for k in ckpt["model"]))
        self.assertTrue(any(k.startswith("wm_predictor.") for k in ckpt["model"]))
        self.assertEqual(ckpt["step"], 4)

        # Validation diagnostics actually ran and stayed world-size independent.
        with (run / "metrics.csv").open() as handle:
            import csv
            rows = list(csv.DictReader(handle))
        val_rows = [r for r in rows if r.get("val_wm_z_eff_rank")]
        self.assertTrue(val_rows, "validation must log LeWM diagnostics")
        self.assertGreater(float(val_rows[-1]["val_wm_sigreg"]), 0.)
        self.assertGreater(float(val_rows[-1]["val_wm_z_eff_rank"]), 0.)
        self.assertGreater(float(val_rows[-1]["val_cam_sigreg"]), 0.)
        self.assertIn("train_wm_pred_loss", rows[0])
        self.assertIn("train_cam_sigreg_loss", rows[0])

        # ---- inference / checkpoint compatibility through the sealed downstream adapter path
        source = _load_source_file(PKG / "src/paper_exact_gmae.py",
                                   "_unified_sealed_model_source.model",
                                   package_path=PKG / "src")
        model = source.build_paper_exact_gmae_model(
            ckpt["variant"], ckpt["config"]["model_config"], ckpt["config"]["camera_config"])
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval().requires_grad_(False)
        img = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(3))
        out = model.predict_view_state(img[:1], focal_length=160.)
        old = _load_source_file(CAM / "src/paper_exact_gmae.py", "_lewm3d_old_model")
        old_model = old.build_paper_exact_gmae_model(
            "camera_head", _tiny_config(image_size=(64, 64), patch_size=16,
                                        encoder_dim=64, encoder_depth=2, encoder_heads=4,
                                        encoder_dim_head=16, decoder_dim=64, decoder_depth=2,
                                        decoder_heads=4, decoder_dim_head=16,
                                        num_gaussians=32),
            _camera_config())
        ref = old_model.predict_view_state(img[:1], focal_length=160.)
        for key in INFERENCE_KEYS:
            self.assertIn(key, out)
            self.assertIsInstance(out[key], torch.Tensor)
            self.assertEqual(tuple(out[key].shape), tuple(ref[key].shape), key)
            self.assertEqual(out[key].dtype, ref[key].dtype, key)
        self.assertTrue(torch.isfinite(out["effective_camera_parameters"]).all())

        # ---- a sealed cam_symbreak checkpoint (no wm_* parameters) still loads strictly
        plain = old_model.state_dict()
        compat = _build("camera_head", wm=False,
                        image_size=(64, 64), patch_size=16, encoder_dim=64,
                        encoder_depth=2, encoder_heads=4, encoder_dim_head=16,
                        decoder_dim=64, decoder_depth=2, decoder_heads=4,
                        decoder_dim_head=16, num_gaussians=32)
        compat.load_state_dict(plain, strict=True)
        self.assertFalse(any(k.startswith("wm_") for k in compat.state_dict()))

    # ------------------------------------------------------------------ 8
    def test_production_check_only_preflight(self):
        self.assertTrue(LAUNCHER.is_file())
        commands = [("lewm3d_s1_fix", "camera_head"),
                    ("lewm3d_s1_fix", "fixed"),
                    ("lewm3d_s1_fix_detach_cam", "camera_head")]
        for preset, variant in commands:
            with self.subTest(preset=preset, variant=variant):
                proc = subprocess.run(
                    ["bash", str(LAUNCHER), "--check-only", preset, variant,
                     "--max-steps", "31200"],
                    cwd=str(REPO), check=True, capture_output=True, text=True)
                report = json.loads(proc.stdout)
                self.assertEqual(report["status"], "preflight_ok")
                self.assertEqual(report["effective_batch_size"], 4096)
                self.assertEqual(report["per_gpu_batch_size"], 64)
                self.assertEqual(report["grad_accum_steps"], 8)
                self.assertTrue(report["batched_rasterize"])
                self.assertEqual(report["dual_crop_randaug"], "photometric_shared")
                self.assertEqual(report["recipe"], "paper_exact_v2_lewm_3d")
                self.assertTrue(report["wm_enabled"])
                self.assertGreater(report["wm_parameters"], 0)
                self.assertIn("src/sigreg.py", report["source_sha256"])
                self.assertIn("src/world_model.py", report["source_sha256"])
                cfg = report["symbreak_config"]
                self.assertAlmostEqual(cfg["cam_sigreg_weight"], .02)
                self.assertAlmostEqual(cfg["cam_sigreg_focal_std"], .20)
                self.assertAlmostEqual(cfg["cam_sigreg_shift_std"], .15)
                self.assertEqual(cfg["cam_sigreg_slices"], 64)
                self.assertAlmostEqual(cfg["wm_pred_weight"], .02)
                self.assertAlmostEqual(cfg["wm_sigreg_weight"], .05)
                self.assertEqual(cfg["wm_sigreg_slices"], 256)
                self.assertEqual(cfg["wm_feat_mode"], "mean_cls")
                self.assertEqual(cfg["wm_dim"], 256)
                self.assertEqual(cfg["wm_projector_hidden_dim"], 512)
                self.assertEqual(cfg["wm_predictor_depth"], 2)
                self.assertEqual(cfg["cam_equiv_detach_encoder"],
                                 preset == "lewm3d_s1_fix_detach_cam")

    # ------------------------------------------------------- guard rails
    def test_default_bit_identical_to_sealed_cam_symbreak(self):
        """wm_enabled=False must reproduce the sealed cam_symbreak package bit for bit."""
        old = _load_source_file(CAM / "src/paper_exact_gmae.py", "_lewm3d_sealed_cam_model")
        new = _load_source_file(PKG / "src/paper_exact_gmae.py", "_lewm3d_new_cam_model")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        cfg = _tiny_config(image_size=(64, 64), patch_size=16, encoder_dim=64, encoder_depth=2,
                           encoder_heads=4, encoder_dim_head=16, decoder_dim=64, decoder_depth=2,
                           decoder_heads=4, decoder_dim_head=16, num_gaussians=32)
        dual = {"xview_loss_weight": .1, "equiv_loss_weight": .05, "cam_anchor_weight": 0.,
                "dual_crop_symmetric": True, "xview_detach_gaussians": True}
        for device in devices:
            raster = _dummy_rasterizer if device == "cpu" else None
            gen = torch.Generator().manual_seed(91)
            imgs = torch.rand(2, 3, 64, 64, generator=gen).to(device)
            imgs_b = torch.rand(2, 3, 64, 64, generator=gen).to(device)
            perm = torch.rand(2, 16, generator=gen).argsort(-1).to(device)
            meta = {k: v.unsqueeze(0).repeat(2, *([1] * v.ndim)) for k, v in
                    PairedDualCropTransform.geometry((4, 6, 48, 48), (0, 0, 64, 64), 64).items()}
            for variant in ("fixed", "camera_head", "camera_token"):
                with self.subTest(device=device, variant=variant):
                    om = old.build_paper_exact_gmae_model(variant, cfg, _camera_config(), init_seed=44,
                                                          rasterizer_fn=raster).to(device)
                    nm = new.build_paper_exact_gmae_model(variant, cfg, _camera_config(), init_seed=44,
                                                          rasterizer_fn=raster).to(device)
                    osd, nsd = om.state_dict(), nm.state_dict()
                    self.assertEqual(list(osd), list(nsd))
                    for key in osd:
                        self.assertTrue(torch.equal(osd[key], nsd[key]), key)
                    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda"
                           else torch.autocast("cpu", enabled=False))
                    with ctx:
                        a = om(imgs, rand_perm=perm, return_imgs=True, return_aux=True)
                        b = nm(imgs, rand_perm=perm, return_imgs=True, return_aux=True)
                        da = om(imgs, img_b=imgs_b, crop_meta=meta, rand_perm=perm, dual_cfg=dual,
                                focal_length=160.)
                        db = nm(imgs, img_b=imgs_b, crop_meta=meta, rand_perm=perm, dual_cfg=dual,
                                focal_length=160.)
                        sa = om.predict_view_state(imgs, rand_perm=perm)
                        sb = nm.predict_view_state(imgs, rand_perm=perm)
                    self.assertTrue(torch.equal(a[0], b[0]))
                    self.assertTrue(torch.equal(a[1], b[1]))
                    self.assertTrue(torch.equal(da[0], db[0]))
                    for key in da[1]:
                        if isinstance(da[1][key], torch.Tensor):
                            self.assertTrue(torch.equal(da[1][key], db[1][key]), key)
                    self.assertTrue(set(sa) <= set(sb))
                    for key in sa:
                        if isinstance(sa[key], torch.Tensor):
                            self.assertTrue(torch.equal(sa[key], sb[key]), key)
                    del om, nm

    def test_sealed_packages_unmodified(self):
        for sealed in (BASE, CAM):
            seal = json.loads((sealed / "source_seal.json").read_text())
            for file, expected in seal["files"].items():
                self.assertEqual(hashlib.sha256(Path(file).read_bytes()).hexdigest(),
                                 expected, file)

    def test_option_validation_and_grouping(self):
        from training import train_cam_symbreak_ddp as trainer
        with self.assertRaises(SystemExit):
            trainer.parse_args(["--variant", "camera_head", "--outdir", "/tmp/x",
                                "--wm-pred-weight", "0.02"])
        args = trainer.parse_args([
            "--variant", "camera_head", "--outdir", "/tmp/x", "--dual-crop",
            "--camera-shift-mode", "principal_point",
            "--wm-pred-weight", "0.02", "--wm-sigreg-weight", "0.05",
            "--cam-sigreg-weight", "0.02"])
        dual, _, _, wm = trainer.loss_configs(args, 0.0)
        self.assertEqual(wm["wm_pred_weight"], 0.0)      # warmup step 0
        self.assertEqual(wm["wm_sigreg_weight"], 0.05)   # full from step 1
        self.assertEqual(wm["cam_sigreg_weight"], 0.02)  # default cam warmup 0 -> full weight
        self.assertTrue(wm["cam_sigreg_active"])
        self.assertTrue(wm["sync_ddp"])
        self.assertAlmostEqual(trainer.loss_configs(args, 5.0)[3]["wm_pred_weight"], 0.01)
        args_w = trainer.parse_args([
            "--variant", "camera_head", "--outdir", "/tmp/x", "--dual-crop",
            "--camera-shift-mode", "principal_point", "--cam-sigreg-weight", "0.02",
            "--cam-sigreg-warmup-epochs", "2"])
        wm0 = trainer.loss_configs(args_w, 0.0)[3]
        self.assertEqual(wm0["cam_sigreg_weight"], 0.0)  # ramped weight 0 ...
        self.assertTrue(wm0["cam_sigreg_active"])        # ... but the term still executes
        self.assertFalse(trainer.model_and_camera_configs(args_w)[0]["wm_enabled"])
        model_cfg, _ = trainer.model_and_camera_configs(args)
        self.assertTrue(model_cfg["wm_enabled"])
        self.assertTrue(model_cfg["wm_predictor_enabled"])
        model = _build("camera_head")
        opt = trainer.build_optimizer(model, 1e-4, args)
        wm_ids = {id(p) for n, p in model.named_parameters() if n.startswith("wm_")}
        seen = [p for group in opt.param_groups for p in group["params"] if id(p) in wm_ids]
        self.assertEqual(len(seen), len(wm_ids))
        for group in opt.param_groups:
            if any(id(p) in wm_ids for p in group["params"]):
                self.assertEqual(group["lr_scale"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

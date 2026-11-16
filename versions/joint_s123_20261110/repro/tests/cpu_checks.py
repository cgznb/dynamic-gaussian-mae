#!/usr/bin/env python3
"""CPU checks for geometry/gradients and checkpoint resume; rendering is mocked."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
# CPU-only tests must not initialize CUDA RNG contexts through checkpoint helpers.
torch.cuda.is_available = lambda: False


def mock_rasterization(means, quats, scales, opacities, colors, viewmats, Ks,
                       width, height, **kwargs):
    assert all(t.dtype == torch.float32 for t in
        (means, quats, scales, opacities, colors, viewmats, Ks))
    signal = means.mean() + quats.mean() + scales.mean() + opacities.mean() + colors.mean()
    yy = torch.linspace(0, 1, height).view(1, height, 1, 1)
    xx = torch.linspace(0, 2, width).view(1, 1, width, 1)
    rgb = (signal + yy + xx).expand(1, height, width, 3)
    return rgb, torch.ones(1, height, width, 1), {}


fake_gsplat = types.ModuleType("gsplat")
fake_gsplat.rasterization = mock_rasterization
sys.modules["gsplat"] = fake_gsplat
from src.gmae import GMAE


def model_check():
    torch.manual_seed(44)
    model = GMAE(image_size=(24, 16), patch_size=8, encoder_dim=16,
        encoder_depth=1, encoder_heads=2, encoder_dim_head=8, decoder_dim=16,
        decoder_depth=1, decoder_heads=2, decoder_dim_head=8,
        num_gaussians=4, masking_ratio=0.65, add_gauss_pos=True, dropout=0)
    images = torch.rand(2, 3, 24, 16)
    torch.manual_seed(123)
    loss, prediction, _, _, mask = model(images, return_imgs=True,
        return_mask=True, loss_reduction="mean")
    assert prediction.shape == images.shape
    assert mask.shape == (2, 1, 24, 16)
    assert mask.sum().item() == 2 * 3 * 8 * 8
    assert torch.allclose(prediction[:, :, -1, 0] - prediction[:, :, 0, 0],
        torch.ones(2, 3), atol=1e-5)
    assert torch.allclose(prediction[:, :, 0, -1] - prediction[:, :, 0, 0],
        torch.full((2, 3), 2.0), atol=1e-5)
    loss.backward()
    gradient = model.to_gaussians.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0
    assert model.gaussian_pos_emb.weight.grad.abs().sum() > 0
    torch.manual_seed(123)
    summed = model(images, loss_reduction="sum")
    assert torch.allclose(summed, 2 * loss.detach(), atol=1e-5)
    return dict(status="passed", rectangular_chw=True, float32_render_boundary=True,
        nonintegral_mask_visible_token_count=True, gaussian_position_gradient=True,
        mask_pixels=int(mask.sum()), batch_mean_sum_consistency=True,
        predictor_gradient_norm=float(gradient.norm()))


class MockModel(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(3, 1, 1))

    def forward(self, images, *args, return_imgs=False, return_mask=False, **kwargs):
        mask = (torch.rand(len(images), 1, 26, 22) < 0.75).repeat_interleave(8, 2).repeat_interleave(8, 3)
        prediction = torch.sigmoid(torch.nn.functional.dropout(self.weight,
            p=.1, training=self.training)).expand_as(images)
        loss = torch.nn.functional.mse_loss(prediction, images)
        if not return_imgs:
            return loss
        output = (loss, prediction, torch.zeros(len(images), 4, 3), torch.zeros(len(images), 4, 3))
        return (*output, mask) if return_mask else output


def runner_check():
    specification = importlib.util.spec_from_file_location("training_probe", ROOT / "repro/train_celeba.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module.GMAE = MockModel
    with tempfile.TemporaryDirectory(prefix="gmae_cpu_check_") as temporary:
        root = Path(temporary)
        images = root / "images"
        images.mkdir()
        partition = root / "list_eval_partition.txt"
        partition.write_text("".join(f"{i:06d}.jpg {0 if i <= 162770 else 1 if i <= 182637 else 2}\n"
            for i in range(1, 202600)))
        for index in list(range(1, 9)) + [162771, 162772]:
            array = np.full((218, 178, 3), index % 255, dtype=np.uint8)
            Image.fromarray(array).save(images / f"{index:06d}.jpg")

        def run(outdir, maximum_steps, resume=None):
            outdir.mkdir(exist_ok=True)
            (outdir / "visualizations").mkdir(exist_ok=True)
            args = argparse.Namespace(image_dir=images, partition_file=partition,
                outdir=outdir, epochs=2, batch_size=2, precision="fp32", device="cpu",
                memory_fraction=.2, threads=1, workers=0, seed=44, val_seed=1044,
                lr=1e-4, weight_decay=.01, max_steps=maximum_steps, train_limit=8,
                val_samples=2, vis_samples=2, log_every=1, val_every=2, save_every=2,
                resume=resume)
            module.train(args, outdir, lambda *args, **kwargs: None)

        run(root / "resumed", 3)
        before = json.loads((root / "resumed/completion.json").read_text())
        assert before["step"] == 3
        run(root / "resumed", 4, root / "resumed/last.pt")
        run(root / "direct", 4)
        resumed = torch.load(root / "resumed/last.pt", weights_only=False)
        direct = torch.load(root / "direct/last.pt", weights_only=False)
        assert (resumed["step"], resumed["epoch"], resumed["next_batch"]) == (4, 1, 0)
        for name, value in resumed["model"].items():
            assert torch.equal(value, direct["model"][name]), name
        assert torch.equal(resumed["rng"]["torch"], direct["rng"]["torch"])
        assert list((root / "resumed").glob("completion.before_resume_step_3.*.json"))
        assert len(list((root / "resumed/visualizations").glob("*.png"))) >= 3
    return dict(status="passed", official_partition_counts_checked=True,
        rgb_center_crop=True, baseline_png_and_score=True, atomic_checkpoint=True,
        three_to_four_step_resume=True, resumed_weights_equal_uninterrupted=True,
        resumed_torch_rng_equal_uninterrupted=True, stale_completion_archived=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/preflight/cpu_checks.json")
    args = parser.parse_args()
    model = model_check()
    runner = runner_check()
    import hashlib
    report = dict(status="passed", torch_version=str(torch.__version__),
        gmae_with_mock_rasterizer=model, runner_with_mock_model=runner,
        source_sha256={relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            for relative in ("src/gmae.py", "repro/train_celeba.py", "repro/tests/cpu_checks.py")},
        boundary="CPU only; synthetic temporary images; mocked renderer/model; no real CUDA gsplat or training-efficacy claim")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

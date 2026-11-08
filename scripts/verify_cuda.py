#!/usr/bin/env python
"""Small real-CUDA forward/backward check for the pinned gsplat renderer."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys

import gsplat
import torch
from gsplat import rasterization


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / ".cache/environment_verification.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the gsplat smoke check")
    device = torch.device("cuda")
    means = torch.tensor([[0.12, -0.15, 0.1], [-0.18, 0.08, -0.1]], device=device, requires_grad=True)
    quats = torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]], device=device, requires_grad=True)
    scales = torch.tensor([[0.12, 0.16, 0.09], [0.15, 0.08, 0.11]], device=device, requires_grad=True)
    opacities = torch.tensor([0.8, 0.7], device=device, requires_grad=True)
    colors = torch.tensor([[0.8, 0.2, 0.3], [0.2, 0.8, 0.4]], device=device, requires_grad=True)
    viewmats = torch.eye(4, device=device)[None]
    viewmats[:, 2, 3] = 5.
    intrinsics = torch.tensor([[[32., 0., 16.], [0., 32., 12.], [0., 0., 1.]]], device=device)
    rendered, alpha, _ = rasterization(
        means, quats, scales, opacities, colors,
        viewmats, intrinsics, 32, 24,
        camera_model="ortho", rasterize_mode="classic",
        packed=False,
        backgrounds=torch.ones((1, 3), device=device),
    )
    assert tuple(rendered.shape) == (1, 24, 32, 3), rendered.shape
    assert torch.isfinite(rendered).all() and torch.isfinite(alpha).all()
    target = torch.linspace(0., 1., 32, device=device)[None, None, :, None].expand_as(rendered)
    loss = torch.nn.functional.mse_loss(rendered, target)
    loss.backward()
    gradients = {}
    for name, tensor in zip(("means", "quats", "scales", "opacities", "colors"), (means, quats, scales, opacities, colors)):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all(), name
        gradients[name] = float(tensor.grad.abs().sum())
    assert gradients["colors"] > 0 and gradients["means"] > 0
    torch.cuda.synchronize()
    receipt = {
        "status": "passed_real_cuda_forward_backward",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torchvision": importlib.metadata.version("torchvision"),
        "gsplat": gsplat.__version__,
        "gsplat_path": gsplat.__file__,
        "gpu": torch.cuda.get_device_name(),
        "shape": list(rendered.shape),
        "camera_model": "ortho",
        "packed": False,
        "loss": float(loss.detach()),
        "gradient_abs_sums": gradients,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
        "note": "Two Gaussians at 32x24; verifies CUDA renderer/autograd only, not a model training result.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""8-GPU DDP Online 90-Epoch ImageNet-1K Linear Probing for GMAE Camera Suite.

Strictly matches MAE (He et al., 2022, Table 10) & GMAE (arXiv:2501.03229v1,
Table 1 / Appendix A) linear probing protocols with zero encoder modification
and zero hyperparameter tuning on ImageNet val:

- Frozen ViT-Base encoder loaded strictly from pretrained checkpoint (`best.pt`),
  evaluated in `eval()` mode under `torch.no_grad()` with `masking_ratio=0.0`
  and `bf16` autocast (exact `[0, 1]` RGB input matching GMAE pretraining).
- Online training augmentation: `RandomResizedCrop(224, scale=(0.08, 1.0),
  interpolation=BICUBIC, antialias=True) + RandomHorizontalFlip() + ToTensor()`.
- Validation transform: `Resize(256, BICUBIC, antialias=True) + CenterCrop(224)
  + ToTensor()` across ALL 50,000 ImageNet-1K validation images (disjoint exact
  rank shards with distributed sum all-reduce, zero duplicate padding).
- Multi-head simultaneous probing in ONE frozen-encoder pass (completely
  disjoint parameters, buffers, losses, optimizers, and schedules):
    1. `lars_mean`     : Mean Patch (768d),  LARS (blr=0.1 -> lr=1.6 @ B=4096)
    2. `lars_cls`      : CLS Token (768d),   LARS (blr=0.1 -> lr=1.6 @ B=4096)
    3. `lars_mean_cls` : Mean+CLS (1536d),   LARS (blr=0.1 -> lr=1.6 @ B=4096)
    4. `adamw_mean`    : Mean Patch (768d),  AdamW (blr=1e-4 -> lr=1.6e-3 @ B=4096)
    5. `adamw_cls`     : CLS Token (768d),   AdamW (blr=1e-4 -> lr=1.6e-3 @ B=4096)
- Every head uses exact distributed `GlobalBatchNorm1d(dim, affine=False, eps=1e-6)`
  (float64 global mean/var all-reduce matching full effective batch statistics on
  both CUDA/NCCL and CPU/Gloo) followed by `Linear(dim, 1000)` initialized with
  `trunc_normal_(std=0.01)` and zero bias.
- Low-priority preemption resilience: atomic `last.pt` saved after every epoch,
  `--auto-resume` continues seamlessly from the next unfinished epoch, and
  completed variants (`completion.json`) are skipped automatically.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

PRETRAIN_PKG_ROOT = Path("/personal_fast_storage/GMAE/versions/imagenet_camera_ddp_20261130")
if str(PRETRAIN_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PRETRAIN_PKG_ROOT))

from src.imagenet_camera_gmae import CAMERA_VARIANTS, build_imagenet_camera_model
from training.imagenet_data import (
    ExactStepDistributedSampler,
    ImageNetPretrainDataset,
    build_eval_transform,
    build_or_load_imagenet_index,
    select_stratified_subset,
    shard_validation_indices,
)


DEFAULT_PRETRAIN_RUN_ROOT = Path(
    "/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_camera_ddp_20261130"
)
DEFAULT_DATA_ROOT = Path("/projects/xts0030/public/datasets/imagenet")
DEFAULT_INDEX_CACHE = Path(
    "/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz"
)
DEFAULT_EVAL_ROOT = Path(
    "/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet1k_vitb_camera_20261202/online_linear_probe_90ep"
)


@dataclass(frozen=True)
class HeadSpec:
    name: str
    feature: str  # "mean" | "cls" | "mean_cls"
    dim: int
    optimizer: str  # "lars" | "adamw"
    blr: float
    weight_decay: float = 0.0
    momentum: float = 0.9
    trust_coefficient: float = 0.001
    betas: tuple[float, float] = (0.9, 0.999)


def build_head_specs(encoder_dim: int) -> tuple[HeadSpec, ...]:
    d = int(encoder_dim)
    return (
        HeadSpec(name="lars_mean", feature="mean", dim=d, optimizer="lars", blr=0.1),
        HeadSpec(name="lars_cls", feature="cls", dim=d, optimizer="lars", blr=0.1),
        HeadSpec(name="lars_mean_cls", feature="mean_cls", dim=2 * d, optimizer="lars", blr=0.1),
        HeadSpec(name="adamw_mean", feature="mean", dim=d, optimizer="adamw", blr=1e-4),
        HeadSpec(name="adamw_cls", feature="cls", dim=d, optimizer="adamw", blr=1e-4),
    )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def build_linprobe_train_transform(
    image_size: int = 224,
    *,
    crop_scale: tuple[float, float] = (0.08, 1.0),
) -> transforms.Compose:
    """MAE/GMAE linear probing online transform (strict [0, 1] RGB, no mean/std norm)."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=crop_scale,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )


class LARS(torch.optim.Optimizer):
    """Exact LARS optimizer from facebookresearch/mae/util/lars.py.

    No rate scaling or weight decay is applied to <= 1D parameters (e.g. biases).
    """

    def __init__(
        self,
        params,
        lr: float = 0.0,
        weight_decay: float = 0.0,
        momentum: float = 0.9,
        trust_coefficient: float = 0.001,
    ):
        defaults = dict(
            lr=float(lr),
            weight_decay=float(weight_decay),
            momentum=float(momentum),
            trust_coefficient=float(trust_coefficient),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            wd = g["weight_decay"]
            mu_coeff = g["momentum"]
            trust = g["trust_coefficient"]
            lr = g["lr"]
            for p in g["params"]:
                dp = p.grad
                if dp is None:
                    continue
                if p.ndim > 1:
                    if wd != 0.0:
                        dp = dp.add(p, alpha=wd)
                    param_norm = torch.norm(p)
                    update_norm = torch.norm(dp)
                    one = torch.ones_like(param_norm)
                    q = torch.where(
                        param_norm > 0.0,
                        torch.where(
                            update_norm > 0.0,
                            trust * param_norm / update_norm,
                            one,
                        ),
                        one,
                    )
                    dp = dp.mul(q)
                param_state = self.state[p]
                if "mu" not in param_state:
                    param_state["mu"] = torch.zeros_like(p)
                mu = param_state["mu"]
                if mu.device != p.device or mu.dtype != p.dtype:
                    mu = mu.to(device=p.device, dtype=p.dtype)
                    param_state["mu"] = mu
                mu.mul_(mu_coeff).add_(dp)
                p.add_(mu, alpha=-lr)
        return loss


class GlobalBatchNorm1d(nn.Module):
    """Exact distributed non-affine BatchNorm1d for detached frozen features.

    Computes exact float64 global batch mean/variance across all DDP ranks
    (compatible with both CUDA/NCCL and CPU/Gloo) and maintains standard
    unbiased running variance matching PyTorch BatchNorm1d(affine=False).
    """

    def __init__(self, num_features: int, eps: float = 1e-6, momentum: float = 0.1):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.register_buffer("running_mean", torch.zeros(self.num_features, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(self.num_features, dtype=torch.float32))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.num_features:
            raise ValueError(
                f"Expected 2D tensor (*, {self.num_features}), got {tuple(x.shape)}"
            )
        x_f32 = x.detach().float()
        if self.training:
            d = self.num_features
            x64 = x_f32.to(torch.float64)
            local_sum = x64.sum(dim=0)
            local_sq = (x64 * x64).sum(dim=0)
            local_n = torch.tensor([float(x.shape[0])], device=x.device, dtype=torch.float64)
            stats = torch.cat((local_sum, local_sq, local_n), dim=0)
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            n_total = stats[-1].clamp_min(1.0)
            mean64 = stats[:d] / n_total
            var64 = (stats[d : 2 * d] / n_total - mean64 * mean64).clamp_min(0.0)
            if float(n_total.item()) > 1.0:
                unbiased_var64 = var64 * (n_total / (n_total - 1.0))
            else:
                unbiased_var64 = var64
            mean32 = mean64.to(torch.float32)
            var32 = var64.to(torch.float32)
            unbiased_var32 = unbiased_var64.to(torch.float32)
            with torch.no_grad():
                m = self.momentum
                self.running_mean.mul_(1.0 - m).add_(mean32, alpha=m)
                self.running_var.mul_(1.0 - m).add_(unbiased_var32, alpha=m)
                self.num_batches_tracked.add_(1)
            return (x_f32 - mean32) * torch.rsqrt(var32 + self.eps)
        return (x_f32 - self.running_mean) * torch.rsqrt(self.running_var + self.eps)


class SingleLinearProbeHead(nn.Module):
    """GlobalBatchNorm1d(affine=False, eps=1e-6) + Linear(dim, num_classes)."""

    def __init__(self, dim: int, num_classes: int = 1000):
        super().__init__()
        self.bn = GlobalBatchNorm1d(dim, eps=1e-6, momentum=0.1)
        self.fc = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.bn(x))


class MultiHeadLinearProbe(nn.Module):
    """Collection of completely disjoint linear probe heads sharing no parameters."""

    def __init__(self, head_specs: tuple[HeadSpec, ...], num_classes: int = 1000):
        super().__init__()
        self.head_specs = head_specs
        self.heads = nn.ModuleDict(
            {spec.name: SingleLinearProbeHead(spec.dim, num_classes=num_classes) for spec in head_specs}
        )

    def forward(
        self,
        features: dict[str, torch.Tensor],
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        logits_map: dict[str, torch.Tensor] = {}
        losses_map: dict[str, torch.Tensor] = {}
        total_loss: torch.Tensor | None = None
        for spec in self.head_specs:
            logits = self.heads[spec.name](features[spec.feature])
            logits_map[spec.name] = logits
            if targets is not None:
                loss = F.cross_entropy(logits, targets)
                losses_map[spec.name] = loss
                total_loss = loss if total_loss is None else (total_loss + loss)
        return total_loss, losses_map, logits_map


def compute_cosine_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float = 0.0,
) -> float:
    """MAE step-wise linear warmup + cosine decay schedule."""
    if total_steps <= 0:
        return 0.0
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_head_optimizers(
    probe_module: MultiHeadLinearProbe,
    *,
    effective_batch_size: int,
) -> tuple[dict[str, torch.optim.Optimizer], dict[str, float]]:
    optimizers: dict[str, torch.optim.Optimizer] = {}
    peak_lrs: dict[str, float] = {}
    for spec in probe_module.head_specs:
        peak_lr = float(spec.blr) * float(effective_batch_size) / 256.0
        peak_lrs[spec.name] = peak_lr
        params = list(probe_module.heads[spec.name].fc.parameters())
        if spec.optimizer == "lars":
            optimizers[spec.name] = LARS(
                params,
                lr=peak_lr,
                weight_decay=spec.weight_decay,
                momentum=spec.momentum,
                trust_coefficient=spec.trust_coefficient,
            )
        elif spec.optimizer == "adamw":
            optimizers[spec.name] = torch.optim.AdamW(
                params,
                lr=peak_lr,
                betas=spec.betas,
                weight_decay=spec.weight_decay,
            )
        else:
            raise ValueError(f"Unsupported head optimizer: {spec.optimizer}")
    return optimizers, peak_lrs


@torch.no_grad()
def extract_frozen_features(
    encoder_model: nn.Module,
    imgs: torch.Tensor,
    *,
    device_type: str,
    use_bf16: bool,
) -> dict[str, torch.Tensor]:
    if use_bf16 and device_type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            enc_tokens, _, _, _ = encoder_model.encode_visible(imgs, masking_ratio=0.0)
    else:
        enc_tokens, _, _, _ = encoder_model.encode_visible(imgs, masking_ratio=0.0)
    if enc_tokens.ndim != 3 or enc_tokens.shape[1] < 2:
        raise RuntimeError(f"Unexpected encoded token shape: {tuple(enc_tokens.shape)}")
    cls_feat = enc_tokens[:, 0].float()
    mean_feat = enc_tokens[:, 1:].mean(dim=1).float()
    mean_cls_feat = torch.cat((mean_feat, cls_feat), dim=-1)
    return {
        "mean": mean_feat,
        "cls": cls_feat,
        "mean_cls": mean_cls_feat,
    }


def batch_topk_hits(logits: torch.Tensor, targets: torch.Tensor) -> tuple[int, int]:
    num_classes = logits.shape[-1]
    k = min(5, num_classes)
    topk = torch.topk(logits, k=k, dim=-1).indices
    top1 = int((topk[:, 0] == targets).sum().item())
    top5 = int((topk == targets[:, None]).any(dim=-1).sum().item())
    return top1, top5


def setup_distributed(backend_override: str | None = None) -> tuple[bool, int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if backend_override:
            backend = backend_override
        else:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        return True, rank, world_size, local_rank, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, 0, device


def barrier_if_distributed(is_dist: bool) -> None:
    if is_dist and dist.is_initialized():
        dist.barrier()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_worker_init_fn(base_seed: int, rank: int):
    def _init_fn(worker_id: int) -> None:
        s = (base_seed + rank * 1009 + worker_id * 37) % (2**32 - 1)
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)

    return _init_fn


def load_frozen_backbone(
    variant: str,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model_cfg = dict(cfg["model_config"])
    cam_cfg = cfg.get("camera_config")
    model = build_imagenet_camera_model(variant, model_cfg, cam_cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    if model.pool != "cls":
        raise ValueError(f"Expected pool='cls' backbone for CLS & Mean probing, got {model.pool!r}")
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    model.eval()
    meta = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_step": ckpt.get("step"),
        "encoder_dim": int(model.encoder_dim),
        "image_size": list(model.image_size),
        "patch_size": list(model.patch_size),
        "pool": model.pool,
        "num_patches": int(model.num_patches),
    }
    return model, meta


@torch.no_grad()
def evaluate_probe(
    encoder_model: nn.Module,
    probe_module: MultiHeadLinearProbe,
    val_loader: DataLoader,
    *,
    device: torch.device,
    use_bf16: bool,
    is_dist: bool,
) -> dict[str, dict[str, float]]:
    encoder_model.eval()
    probe_module.eval()
    head_names = [spec.name for spec in probe_module.head_specs]
    num_heads = len(head_names)
    # Accumulate [loss_sum, top1_hits, top5_hits] per head + total count
    acc = torch.zeros((num_heads, 3), device=device, dtype=torch.float64)
    total_count = torch.zeros((1,), device=device, dtype=torch.float64)

    for imgs, targets, _ in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        bsz = imgs.shape[0]
        feats = extract_frozen_features(
            encoder_model, imgs, device_type=device.type, use_bf16=use_bf16
        )
        _, losses_map, logits_map = probe_module(feats, targets)
        total_count[0] += float(bsz)
        for i, hname in enumerate(head_names):
            top1, top5 = batch_topk_hits(logits_map[hname], targets)
            acc[i, 0] += float(losses_map[hname].item()) * float(bsz)
            acc[i, 1] += float(top1)
            acc[i, 2] += float(top5)

    if is_dist and dist.is_initialized():
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_count, op=dist.ReduceOp.SUM)

    n = max(1.0, float(total_count[0].item()))
    results: dict[str, dict[str, float]] = {}
    for i, hname in enumerate(head_names):
        results[hname] = {
            "val_loss": round(float(acc[i, 0].item() / n), 6),
            "val_top1": round(100.0 * float(acc[i, 1].item() / n), 4),
            "val_top5": round(100.0 * float(acc[i, 2].item() / n), 4),
            "val_samples": int(round(n)),
        }
    return results


def append_metrics_csv(
    csv_path: Path,
    epoch: int,
    step: int,
    elapsed_sec: float,
    img_per_sec: float,
    head_specs: tuple[HeadSpec, ...],
    train_metrics: dict[str, dict[str, float]],
    val_metrics: dict[str, dict[str, float]],
    lrs: dict[str, float],
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["epoch", "step", "elapsed_sec", "img_per_sec"]
    for spec in head_specs:
        h = spec.name
        fieldnames.extend(
            [
                f"{h}_lr",
                f"{h}_train_loss",
                f"{h}_train_top1",
                f"{h}_val_loss",
                f"{h}_val_top1",
                f"{h}_val_top5",
            ]
        )
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    row: dict[str, Any] = {
        "epoch": epoch,
        "step": step,
        "elapsed_sec": round(elapsed_sec, 2),
        "img_per_sec": round(img_per_sec, 1),
    }
    for spec in head_specs:
        h = spec.name
        row[f"{h}_lr"] = f"{lrs[h]:.6e}"
        row[f"{h}_train_loss"] = f"{train_metrics[h]['train_loss']:.6f}"
        row[f"{h}_train_top1"] = f"{train_metrics[h]['train_top1']:.4f}"
        row[f"{h}_val_loss"] = f"{val_metrics[h]['val_loss']:.6f}"
        row[f"{h}_val_top1"] = f"{val_metrics[h]['val_top1']:.4f}"
        row[f"{h}_val_top5"] = f"{val_metrics[h]['val_top5']:.4f}"
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def update_suite_summary(suite_root: Path, variants: tuple[str, ...] = CAMERA_VARIANTS) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "updated_at": utc_now(),
        "suite_root": str(suite_root),
        "paper_table1_baseline_top1": 61.9,
        "variants": {},
    }
    for v in variants:
        vdir = suite_root / v
        comp = vdir / "completion.json"
        prog = vdir / "progress.json"
        if comp.is_file():
            d = json.loads(comp.read_text(encoding="utf-8"))
            summary["variants"][v] = {
                "status": "completed",
                "epochs_completed": d.get("epochs_completed"),
                "checkpoint_epoch": d.get("backbone", {}).get("checkpoint_epoch"),
                "best_val": d.get("best_val"),
                "final_val": d.get("final_val"),
                "elapsed_sec": d.get("total_elapsed_sec"),
            }
        elif prog.is_file():
            d = json.loads(prog.read_text(encoding="utf-8"))
            summary["variants"][v] = {
                "status": d.get("status", "running"),
                "epochs_completed": d.get("epoch"),
                "best_val": d.get("best_val"),
                "last_val": d.get("last_val"),
                "updated_at": d.get("updated_at"),
            }
        else:
            summary["variants"][v] = {"status": "not_started"}
    atomic_write_json(suite_root / "suite_summary.json", summary)
    return summary


def resolve_default_checkpoint(pretrain_run_root: Path, variant: str, seed: int = 44) -> Path:
    return pretrain_run_root / f"{variant}_vitb_mask75_sf1_b4096_seed{seed}" / "best.pt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="8-GPU DDP Online 90-Epoch ImageNet-1K Linear Probing for GMAE."
    )
    p.add_argument("--variant", required=True, choices=CAMERA_VARIANTS)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--pretrain-run-root", type=Path, default=DEFAULT_PRETRAIN_RUN_ROOT)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--index-cache", type=Path, default=DEFAULT_INDEX_CACHE)
    p.add_argument("--outdir", type=Path, default=None)
    p.add_argument("--suite-root", type=Path, default=DEFAULT_EVAL_ROOT)
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--per-gpu-batch-size", type=int, default=512)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--val-batch-size", type=int, default=512)
    p.add_argument("--expected-world-size", type=int, default=8)
    p.add_argument("--expected-effective-batch-size", type=int, default=4096)
    p.add_argument("--num-classes", type=int, default=1000)
    p.add_argument("--crop-scale-min", type=float, default=0.08)
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--train-samples-limit", type=int, default=None)
    p.add_argument("--val-samples-limit", type=int, default=None)
    p.add_argument("--strict-imagenet1k", action="store_true", default=True)
    p.add_argument("--no-strict-imagenet1k", dest="strict_imagenet1k", action="store_false")
    p.add_argument("--backend", choices=("nccl", "gloo"), default=None)
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--check-only", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, int(args.threads)))

    ckpt_path = args.checkpoint or resolve_default_checkpoint(args.pretrain_run_root, args.variant)
    outdir = args.outdir or (args.suite_root / args.variant)
    suite_root = args.suite_root

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing pretrained checkpoint: {ckpt_path}")

    if args.check_only:
        index_payload = build_or_load_imagenet_index(
            args.data_root,
            args.index_cache,
            strict_imagenet1k=args.strict_imagenet1k,
            is_rank0=True,
        )
        backbone, meta = load_frozen_backbone(args.variant, ckpt_path, torch.device("cpu"))
        meta["checkpoint_sha256"] = sha256_file(ckpt_path)
        head_specs = build_head_specs(meta["encoder_dim"])
        eff_batch = args.expected_world_size * args.per_gpu_batch_size * args.grad_accum_steps
        if eff_batch != args.expected_effective_batch_size:
            raise ValueError(
                f"Expected eff_batch={args.expected_effective_batch_size}, got {eff_batch}"
            )
        steps_per_epoch = index_payload["summary"]["train_images"] // eff_batch
        report = {
            "status": "check_ok",
            "variant": args.variant,
            "outdir": str(outdir),
            "backbone": meta,
            "dataset_summary": index_payload["summary"],
            "effective_batch_size": eff_batch,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": steps_per_epoch * args.epochs,
            "heads": [
                {
                    **asdict(s),
                    "peak_lr": round(s.blr * eff_batch / 256.0, 8),
                }
                for s in head_specs
            ],
        }
        print(json.dumps(report, indent=2), flush=True)
        del backbone
        return 0

    is_dist, rank, world_size, local_rank, device = setup_distributed(args.backend)
    is_rank0 = rank == 0

    try:
        eff_batch = world_size * args.per_gpu_batch_size * args.grad_accum_steps
        if args.expected_world_size > 0 and world_size != args.expected_world_size:
            raise ValueError(
                f"world_size={world_size} != expected_world_size={args.expected_world_size}"
            )
        if args.expected_effective_batch_size > 0 and eff_batch != args.expected_effective_batch_size:
            raise ValueError(
                f"effective_batch_size={eff_batch} != expected={args.expected_effective_batch_size}"
            )

        completion_path = outdir / "completion.json"
        if args.auto_resume and completion_path.is_file():
            if is_rank0:
                print(
                    f"[linprobe:{args.variant}] Already completed ({completion_path}); skipping.",
                    flush=True,
                )
                update_suite_summary(suite_root)
            barrier_if_distributed(is_dist)
            return 0

        if is_rank0:
            outdir.mkdir(parents=True, exist_ok=True)
        barrier_if_distributed(is_dist)

        seed_everything(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        index_payload = build_or_load_imagenet_index(
            args.data_root,
            args.index_cache,
            strict_imagenet1k=args.strict_imagenet1k,
            is_rank0=is_rank0,
            barrier_fn=(lambda: barrier_if_distributed(is_dist)),
        )
        train_rows = select_stratified_subset(index_payload["train"], args.train_samples_limit)
        val_rows = select_stratified_subset(index_payload["val"], args.val_samples_limit)

        backbone, backbone_meta = load_frozen_backbone(args.variant, ckpt_path, device)
        ckpt_sha = sha256_file(ckpt_path) if is_rank0 else ""
        if is_dist:
            sha_box = [ckpt_sha]
            dist.broadcast_object_list(sha_box, src=0)
            ckpt_sha = sha_box[0]
        backbone_meta["checkpoint_sha256"] = ckpt_sha

        image_size = int(backbone_meta["image_size"][0])
        train_ds = ImageNetPretrainDataset(
            args.data_root,
            train_rows,
            build_linprobe_train_transform(
                image_size=image_size, crop_scale=(args.crop_scale_min, 1.0)
            ),
        )
        val_ds_full = ImageNetPretrainDataset(
            args.data_root,
            val_rows,
            build_eval_transform(image_size=image_size),
        )
        val_indices = shard_validation_indices(len(val_ds_full), world_size, rank)
        val_ds = Subset(val_ds_full, val_indices)

        train_sampler = ExactStepDistributedSampler(
            len(train_ds),
            world_size=world_size,
            rank=rank,
            per_gpu_batch_size=args.per_gpu_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            seed=args.seed,
        )

        use_persistent = args.workers > 0
        train_loader_kwargs: dict[str, Any] = dict(
            batch_size=args.per_gpu_batch_size,
            sampler=train_sampler,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            worker_init_fn=make_worker_init_fn(args.seed, rank),
        )
        val_loader_kwargs: dict[str, Any] = dict(
            batch_size=args.val_batch_size,
            shuffle=False,
            num_workers=max(0, min(args.workers, 6)),
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        if use_persistent:
            train_loader_kwargs["persistent_workers"] = True
            train_loader_kwargs["prefetch_factor"] = 2
            if val_loader_kwargs["num_workers"] > 0:
                val_loader_kwargs["persistent_workers"] = True
                val_loader_kwargs["prefetch_factor"] = 2

        train_loader = DataLoader(train_ds, **train_loader_kwargs)
        val_loader = DataLoader(val_ds, **val_loader_kwargs)

        head_specs = build_head_specs(backbone_meta["encoder_dim"])
        probe_raw = MultiHeadLinearProbe(head_specs, num_classes=args.num_classes).to(device)
        optimizers, peak_lrs = build_head_optimizers(probe_raw, effective_batch_size=eff_batch)

        steps_per_epoch = train_sampler.steps_per_epoch
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = steps_per_epoch * args.warmup_epochs
        use_bf16 = args.precision == "bf16" and device.type == "cuda"

        start_epoch = 0
        global_step = 0
        best_val: dict[str, dict[str, Any]] = {
            spec.name: {"val_top1": -1.0, "val_top5": -1.0, "val_loss": float("inf"), "epoch": 0}
            for spec in head_specs
        }
        prior_elapsed_sec = 0.0

        last_ckpt_path = outdir / "last.pt"
        if args.auto_resume and last_ckpt_path.is_file():
            state = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
            if state.get("backbone_sha256") != ckpt_sha:
                raise RuntimeError(
                    f"Resume backbone SHA mismatch: ckpt={state.get('backbone_sha256')} != current={ckpt_sha}"
                )
            probe_raw.load_state_dict(state["probe_state_dict"], strict=True)
            for spec in head_specs:
                optimizers[spec.name].load_state_dict(state["optimizers"][spec.name])
            start_epoch = int(state["epoch"])
            global_step = int(state["global_step"])
            best_val = state["best_val"]
            prior_elapsed_sec = float(state.get("elapsed_sec", 0.0))
            if is_rank0:
                print(
                    f"[linprobe:{args.variant}] Resumed from {last_ckpt_path} at epoch={start_epoch}/{args.epochs} step={global_step}",
                    flush=True,
                )

        if is_dist:
            ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
            probe_ddp: nn.Module = DDP(probe_raw, **ddp_kwargs)
        else:
            probe_ddp = probe_raw

        if is_rank0:
            manifest = {
                "created_at": utc_now(),
                "variant": args.variant,
                "backbone": backbone_meta,
                "protocol": {
                    "epochs": args.epochs,
                    "warmup_epochs": args.warmup_epochs,
                    "per_gpu_batch_size": args.per_gpu_batch_size,
                    "grad_accum_steps": args.grad_accum_steps,
                    "world_size": world_size,
                    "effective_batch_size": eff_batch,
                    "steps_per_epoch": steps_per_epoch,
                    "total_steps": total_steps,
                    "crop_scale": [args.crop_scale_min, 1.0],
                    "input_range": "[0, 1] RGB (no ImageNet mean/std normalization, matching GMAE pretraining)",
                    "precision": args.precision,
                    "seed": args.seed,
                    "train_samples": len(train_ds),
                    "val_samples": len(val_ds_full),
                    "heads": [
                        {**asdict(s), "peak_lr": peak_lrs[s.name]} for s in head_specs
                    ],
                },
            }
            atomic_write_json(outdir / "run_manifest.json", manifest)
            print(
                f"[linprobe:{args.variant}] Start training: epochs={args.epochs} (from {start_epoch}), "
                f"world={world_size}, eff_batch={eff_batch}, steps/ep={steps_per_epoch}, "
                f"train={len(train_ds)}, val={len(val_ds_full)}, device={device}",
                flush=True,
            )

        t_session_start = time.monotonic()
        last_val_metrics: dict[str, dict[str, float]] = {}

        for epoch in range(start_epoch, args.epochs):
            ep_t0 = time.monotonic()
            train_sampler.set_epoch(epoch, skip_micro_batches=0)
            backbone.eval()
            probe_ddp.train()

            num_heads = len(head_specs)
            ep_acc = torch.zeros((num_heads, 2), device=device, dtype=torch.float64)  # loss_sum, top1_hits
            ep_samples = torch.zeros((1,), device=device, dtype=torch.float64)
            current_lrs: dict[str, float] = {}

            for opt in optimizers.values():
                opt.zero_grad(set_to_none=True)

            micro_in_step = 0
            for imgs, targets, _ in train_loader:
                if micro_in_step == 0:
                    for spec in head_specs:
                        lr = compute_cosine_lr(
                            global_step,
                            total_steps=total_steps,
                            warmup_steps=warmup_steps,
                            peak_lr=peak_lrs[spec.name],
                        )
                        current_lrs[spec.name] = lr
                        for pg in optimizers[spec.name].param_groups:
                            pg["lr"] = lr

                imgs = imgs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                bsz = imgs.shape[0]
                feats = extract_frozen_features(
                    backbone, imgs, device_type=device.type, use_bf16=use_bf16
                )

                is_last_micro = (micro_in_step + 1) == args.grad_accum_steps
                sync_ctx = (
                    probe_ddp.no_sync()
                    if (is_dist and not is_last_micro and hasattr(probe_ddp, "no_sync"))
                    else _nullcontext()
                )
                with sync_ctx:
                    total_loss, losses_map, logits_map = probe_ddp(feats, targets)
                    assert total_loss is not None
                    (total_loss / float(args.grad_accum_steps)).backward()

                with torch.no_grad():
                    ep_samples[0] += float(bsz)
                    for i, spec in enumerate(head_specs):
                        h = spec.name
                        t1, _ = batch_topk_hits(logits_map[h], targets)
                        ep_acc[i, 0] += float(losses_map[h].item()) * float(bsz)
                        ep_acc[i, 1] += float(t1)

                micro_in_step += 1
                if is_last_micro:
                    for opt in optimizers.values():
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                    global_step += 1
                    micro_in_step = 0

            if is_dist and dist.is_initialized():
                dist.all_reduce(ep_acc, op=dist.ReduceOp.SUM)
                dist.all_reduce(ep_samples, op=dist.ReduceOp.SUM)

            ep_train_sec = max(1e-6, time.monotonic() - ep_t0)
            n_seen = max(1.0, float(ep_samples[0].item()))
            img_per_sec = n_seen / ep_train_sec

            train_metrics = {
                spec.name: {
                    "train_loss": round(float(ep_acc[i, 0].item() / n_seen), 6),
                    "train_top1": round(100.0 * float(ep_acc[i, 1].item() / n_seen), 4),
                }
                for i, spec in enumerate(head_specs)
            }

            val_metrics = evaluate_probe(
                backbone,
                probe_raw,
                val_loader,
                device=device,
                use_bf16=use_bf16,
                is_dist=is_dist,
            )
            last_val_metrics = val_metrics

            ep_num = epoch + 1
            total_elapsed = prior_elapsed_sec + (time.monotonic() - t_session_start)

            if is_rank0:
                for spec in head_specs:
                    h = spec.name
                    v_top1 = val_metrics[h]["val_top1"]
                    if v_top1 > best_val[h]["val_top1"]:
                        best_val[h] = {
                            "val_top1": v_top1,
                            "val_top5": val_metrics[h]["val_top5"],
                            "val_loss": val_metrics[h]["val_loss"],
                            "epoch": ep_num,
                        }
                        if h in ("lars_mean", "lars_cls", "adamw_mean"):
                            atomic_torch_save(
                                {
                                    "variant": args.variant,
                                    "head": h,
                                    "epoch": ep_num,
                                    "val_metrics": val_metrics[h],
                                    "head_state_dict": probe_raw.heads[h].state_dict(),
                                    "backbone_sha256": ckpt_sha,
                                },
                                outdir / f"best_{h}.pt",
                            )

                atomic_torch_save(
                    {
                        "variant": args.variant,
                        "epoch": ep_num,
                        "global_step": global_step,
                        "elapsed_sec": total_elapsed,
                        "backbone_sha256": ckpt_sha,
                        "probe_state_dict": probe_raw.state_dict(),
                        "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
                        "best_val": best_val,
                        "last_val": val_metrics,
                    },
                    last_ckpt_path,
                )

                append_metrics_csv(
                    outdir / "metrics.csv",
                    epoch=ep_num,
                    step=global_step,
                    elapsed_sec=total_elapsed,
                    img_per_sec=img_per_sec,
                    head_specs=head_specs,
                    train_metrics=train_metrics,
                    val_metrics=val_metrics,
                    lrs=current_lrs,
                )

                eta_sec = (total_elapsed / max(1, ep_num)) * max(0, args.epochs - ep_num)
                progress_payload = {
                    "status": "running",
                    "variant": args.variant,
                    "epoch": ep_num,
                    "total_epochs": args.epochs,
                    "global_step": global_step,
                    "total_steps": total_steps,
                    "img_per_sec": round(img_per_sec, 1),
                    "elapsed_sec": round(total_elapsed, 1),
                    "eta_sec": round(eta_sec, 1),
                    "last_train": train_metrics,
                    "last_val": val_metrics,
                    "best_val": best_val,
                    "updated_at": utc_now(),
                }
                atomic_write_json(outdir / "progress.json", progress_payload)
                update_suite_summary(suite_root)

                print(
                    f"[linprobe:{args.variant}] ep {ep_num:02d}/{args.epochs} "
                    f"({img_per_sec:7.0f} img/s, elapsed {total_elapsed/60:.1f}m, eta {eta_sec/60:.1f}m) | "
                    f"LARS Mean={val_metrics['lars_mean']['val_top1']:.2f}% (best {best_val['lars_mean']['val_top1']:.2f}%) | "
                    f"CLS={val_metrics['lars_cls']['val_top1']:.2f}% (best {best_val['lars_cls']['val_top1']:.2f}%) | "
                    f"M+C={val_metrics['lars_mean_cls']['val_top1']:.2f}% | "
                    f"AdamW Mean={val_metrics['adamw_mean']['val_top1']:.2f}% CLS={val_metrics['adamw_cls']['val_top1']:.2f}%",
                    flush=True,
                )

            barrier_if_distributed(is_dist)

        total_elapsed = prior_elapsed_sec + (time.monotonic() - t_session_start)
        if is_rank0:
            completion = {
                "status": "completed",
                "completed_at": utc_now(),
                "variant": args.variant,
                "epochs_completed": args.epochs,
                "global_step": global_step,
                "total_elapsed_sec": round(total_elapsed, 1),
                "backbone": backbone_meta,
                "best_val": best_val,
                "final_val": last_val_metrics,
            }
            atomic_write_json(completion_path, completion)
            atomic_write_json(
                outdir / "progress.json",
                {
                    "status": "completed",
                    "variant": args.variant,
                    "epoch": args.epochs,
                    "total_epochs": args.epochs,
                    "global_step": global_step,
                    "total_steps": total_steps,
                    "elapsed_sec": round(total_elapsed, 1),
                    "best_val": best_val,
                    "last_val": last_val_metrics,
                    "updated_at": utc_now(),
                },
            )
            update_suite_summary(suite_root)
            print(
                f"[linprobe:{args.variant}] COMPLETED 90ep in {total_elapsed/60:.1f}m | "
                f"Best LARS Mean={best_val['lars_mean']['val_top1']:.2f}% "
                f"CLS={best_val['lars_cls']['val_top1']:.2f}% "
                f"Mean+CLS={best_val['lars_mean_cls']['val_top1']:.2f}% | "
                f"Best AdamW Mean={best_val['adamw_mean']['val_top1']:.2f}% "
                f"CLS={best_val['adamw_cls']['val_top1']:.2f}%",
                flush=True,
            )
        barrier_if_distributed(is_dist)
        return 0
    except Exception as exc:
        if is_rank0:
            atomic_write_json(
                outdir / "failure.json",
                {
                    "status": "failed",
                    "variant": args.variant,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                    "failed_at": utc_now(),
                },
            )
        raise
    finally:
        if is_dist and dist.is_initialized():
            dist.destroy_process_group()


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


if __name__ == "__main__":
    raise SystemExit(main())

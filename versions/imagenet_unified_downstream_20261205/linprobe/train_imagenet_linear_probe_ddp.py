#!/usr/bin/env python3
"""Frozen ImageNet probes: one manifest model, four GPUs, global feature batch4096.

Adapted from imagenet_linear_probe_ddp_20261202. Frozen encoder microbatches
are concatenated BEFORE GlobalBatchNorm, head forward and optimizer update.
Thus encoder batch512 x2 x4 ranks has global BN batch4096, not batch2048.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
import types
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

DEFAULT_DATA_ROOT = Path('/projects/xts0030/public/datasets/imagenet')
DEFAULT_INDEX_CACHE = Path('/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz')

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


def load_manifest_model(manifest_path: Path, model_id: str) -> dict:
    payload = json.loads(manifest_path.read_text())
    rows = payload['models']
    matches = [row for row in rows if row['id'] == model_id]
    if len(matches) != 1:
        raise ValueError(f'Expected one manifest entry for {model_id}, got {len(matches)}')
    entry = dict(matches[0])
    required = ('id', 'family', 'variant', 'checkpoint', 'checkpoint_sha256',
                'source_root', 'source_sha256', 'checkpoint_epoch', 'run_dir')
    for key in required:
        if key not in entry:
            raise ValueError(f'Manifest entry missing {key}')
    if Path(model_id).name != model_id or model_id in ('.', '..'):
        raise ValueError('model-id must be a single safe path component')
    if entry['family'] not in ('count', 'symbreak', 'v1', 'v2'):
        raise ValueError(f"Unsupported family {entry['family']}")
    return entry


def import_sealed_modules(entry: dict):
    root = Path(entry['source_root']).resolve(strict=True)
    source_hashes = entry['source_sha256']
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise ValueError('source_sha256 must be a nonempty mapping of relative paths to hashes')
    for rel, expected in source_hashes.items():
        path = (root / rel).resolve(strict=True)
        if not path.is_relative_to(root) or sha256_file(path) != expected:
            raise RuntimeError(f'Sealed source hash/path mismatch: {rel}')
    # A separate namespace prevents pre-existing src/training modules from
    # silently supplying a different model implementation.
    namespace = '_gmae_sealed_' + hashlib.sha256(
        (str(root) + json.dumps(source_hashes, sort_keys=True)).encode()).hexdigest()[:20]
    if namespace not in sys.modules:
        pkg = types.ModuleType(namespace)
        pkg.__path__ = [str(root)]
        sys.modules[namespace] = pkg
    modules = {'count': ('imagenet_count_only_camera_gmae', 'build_imagenet_count_only_camera_model'),
               'symbreak': ('paper_exact_gmae', 'build_paper_exact_gmae_model'),
               'v2': ('paper_exact_gmae', 'build_paper_exact_gmae_model'),
               'v1': ('imagenet_camera_gmae', 'build_imagenet_camera_model')}
    module_name, builder_name = modules[entry['family']]
    for rel in (f'src/{module_name}.py', 'training/imagenet_data.py'):
        if rel not in source_hashes:
            raise RuntimeError(f'Imported source missing seal: {rel}')
    model_module = importlib.import_module(f'{namespace}.src.{module_name}')
    data_module = importlib.import_module(f'{namespace}.training.imagenet_data')
    return getattr(model_module, builder_name), data_module


def load_frozen_backbone(entry: dict, device: torch.device, *, verify_checkpoint: bool = True):
    path = Path(entry['checkpoint'])
    if verify_checkpoint and sha256_file(path) != entry['checkpoint_sha256']:
        raise RuntimeError(f'Checkpoint SHA256 mismatch: {path}')
    builder, data_module = import_sealed_modules(entry)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if int(ckpt['epoch']) != int(entry['checkpoint_epoch']):
        raise RuntimeError('Checkpoint epoch differs from frozen manifest')
    cfg = ckpt['config']
    if cfg.get('variant', entry['variant']) != entry['variant']:
        raise RuntimeError('Checkpoint variant differs from manifest')
    model = builder(entry['variant'], dict(cfg['model_config']), cfg.get('camera_config'))
    model.load_state_dict(ckpt['model'], strict=True)
    if model.pool != 'cls':
        raise ValueError('Mean/CLS probing requires a CLS-token encoder')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.to(device).eval()
    metadata = {
        'checkpoint_path': str(path), 'checkpoint_sha256': entry['checkpoint_sha256'],
        'checkpoint_epoch': int(ckpt['epoch']), 'checkpoint_step': ckpt.get('step'),
        'source_root': entry['source_root'], 'source_sha256': entry['source_sha256'],
        'model_id': entry['id'], 'family': entry['family'], 'variant': entry['variant'],
        'encoder_dim': int(model.encoder_dim), 'image_size': list(model.image_size),
        'patch_size': list(model.patch_size), 'pool': model.pool,
        'num_patches': int(model.num_patches),
        'pretraining_status': 'stopped_partial_checkpoint',
    }
    del ckpt
    return model, metadata, data_module


def concatenate_feature_batches(feature_batches: list[dict[str, torch.Tensor]],
                                target_batches: list[torch.Tensor]):
    if not feature_batches or len(feature_batches) != len(target_batches):
        raise ValueError('Need equal nonzero feature and target microbatch counts')
    names = set(feature_batches[0])
    if names != {'mean', 'cls', 'mean_cls'}:
        raise ValueError('Unexpected frozen readout names')
    for features, targets in zip(feature_batches, target_batches):
        if set(features) != names or any(x.requires_grad for x in features.values()):
            raise ValueError('Features must be detached and have identical names')
        if any(x.shape[0] != targets.shape[0] for x in features.values()):
            raise ValueError('Feature and target microbatch size mismatch')
    return ({name: torch.cat([batch[name] for batch in feature_batches], dim=0) for name in names},
            torch.cat(target_batches, dim=0))


@torch.no_grad()
def evaluate_probe(backbone, probe, loader, *, device, use_bf16, is_dist,
                   prediction_path: Path | None = None):
    backbone.eval()
    probe.eval()
    specs = probe.head_specs
    counts = torch.zeros((len(specs), 3), device=device, dtype=torch.float64)
    sample_count = torch.zeros(1, device=device, dtype=torch.float64)
    stored = {'sample_index': [], 'target': []}
    if prediction_path:
        for spec in specs:
            for suffix in ('top5', 'top5_probability', 'loss'):
                stored[f'{spec.name}_{suffix}'] = []
    for images, targets, indices in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        features = extract_frozen_features(backbone, images,
                                           device_type=device.type, use_bf16=use_bf16)
        _, losses, logits = probe(features, targets)
        n = targets.shape[0]
        sample_count += n
        if prediction_path:
            stored['sample_index'].append(indices.numpy())
            stored['target'].append(targets.cpu().numpy())
        for i, spec in enumerate(specs):
            top1, top5 = batch_topk_hits(logits[spec.name], targets)
            counts[i, 0] += losses[spec.name].item() * n
            counts[i, 1] += top1
            counts[i, 2] += top5
            if prediction_path:
                values, positions = logits[spec.name].softmax(dim=-1).topk(
                    min(5, logits[spec.name].shape[-1]), dim=-1)
                stored[f'{spec.name}_top5'].append(positions.cpu().numpy().astype(np.int16))
                stored[f'{spec.name}_top5_probability'].append(values.cpu().numpy())
                stored[f'{spec.name}_loss'].append(
                    F.cross_entropy(logits[spec.name], targets, reduction='none').cpu().numpy())
    if is_dist:
        dist.all_reduce(counts)
        dist.all_reduce(sample_count)
    if prediction_path:
        if not stored['sample_index']:
            raise RuntimeError('Empty validation rank')
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        with prediction_path.with_suffix('.tmp').open('wb') as handle:
            np.savez_compressed(handle, **{key: np.concatenate(value) for key, value in stored.items()})
        os.replace(prediction_path.with_suffix('.tmp'), prediction_path)
    n = int(sample_count.item())
    if n == 0:
        raise RuntimeError('Empty validation dataset')
    return {spec.name: {'val_loss': round(float(counts[i, 0].item()) / n, 6),
                        'val_top1': round(100 * float(counts[i, 1].item()) / n, 4),
                        'val_top5': round(100 * float(counts[i, 2].item()) / n, 4),
                        'val_samples': n}
            for i, spec in enumerate(specs)}


def merge_prediction_shards(outdir: Path, world_size: int, val_rows: list, metrics: dict):
    shards = []
    for rank in range(world_size):
        with np.load(outdir / f'final_predictions.rank{rank:03d}.npz') as data:
            shards.append({key: data[key] for key in data.files})
    merged = {key: np.concatenate([shard[key] for shard in shards]) for key in shards[0]}
    order = np.argsort(merged['sample_index'])
    merged = {key: value[order] for key, value in merged.items()}
    if not np.array_equal(merged['sample_index'], np.arange(len(val_rows))):
        raise RuntimeError('Final predictions have missing or repeated validation examples')
    if not np.array_equal(merged['target'], np.asarray([row[1] for row in val_rows])):
        raise RuntimeError('Final prediction labels differ from validation index')
    for name, expected in metrics.items():
        prediction = merged[f'{name}_top5']
        top1 = round(100 * float((prediction[:, 0] == merged['target']).mean()), 4)
        top5 = round(100 * float((prediction == merged['target'][:, None]).any(axis=1).mean()), 4)
        if top1 != expected['val_top1'] or top5 != expected['val_top5']:
            raise RuntimeError(f'Final predictions disagree with reported metrics: {name}')
    merged['sample_path'] = np.asarray([row[0] for row in val_rows])
    path = outdir / 'final_predictions.npz'
    with path.with_suffix('.tmp').open('wb') as handle:
        np.savez_compressed(handle, **merged)
    os.replace(path.with_suffix('.tmp'), path)
    return {'path': str(path), 'sha256': sha256_file(path), 'samples': len(val_rows),
            'fields': list(merged), 'head_checkpoint_selection': 'final_epoch'}


def write_history(outdir: Path, history: list[dict]):
    atomic_write_json(outdir / 'metrics.json', {'epochs': history})
    rows = []
    for record in history:
        row = {key: record[key] for key in ('epoch', 'step', 'elapsed_sec', 'img_per_sec')}
        for name, values in record['train'].items():
            row.update({f'{name}_{key}': value for key, value in values.items()})
        for name, values in record['val'].items():
            row.update({f'{name}_{key}': value for key, value in values.items()})
        row.update({f'{name}_lr': value for name, value in record['lr'].items()})
        rows.append(row)
    if rows:
        temp = outdir / 'metrics.csv.tmp'
        with temp.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, outdir / 'metrics.csv')


def plot_history(outdir: Path, history: list[dict]):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = [row['epoch'] for row in history]
    for name in history[-1]['val']:
        axes[0].plot(epochs, [row['train'][name]['train_loss'] for row in history], label=name)
        axes[1].plot(epochs, [row['val'][name]['val_top1'] for row in history], label=name)
    for ax in axes:
        ax.set_xlabel('Probe epoch')
        ax.grid(alpha=0.25)
    axes[0].set_ylabel('Train cross entropy')
    axes[1].set_ylabel('Validation top-1 (%)')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / 'training_curves.pdf')
    fig.savefig(outdir / 'training_curves.png', dpi=160)
    plt.close(fig)


def verify_completion(entry: dict, outdir: Path, *, expected_epochs: int = 90,
                      expected_steps_per_epoch: int = 312, expected_val_samples: int = 50000,
                      expected_protocol_sha256: str | None = None, smoke: bool = False) -> dict:
    """Validate scientific completion, immutable inputs, artifact hashes and per-image metrics."""
    outdir = Path(outdir)
    path = outdir / ('smoke_completion.json' if smoke else 'completion.json')
    result = json.loads(path.read_text())
    expected_status = 'smoke_passed' if smoke else 'completed'
    if result.get('status') != expected_status or result.get('model_id') != entry['id']:
        raise RuntimeError('Completion status/model identity mismatch')
    backbone = result.get('backbone', {})
    for field, expected in [('checkpoint_sha256', entry['checkpoint_sha256']),
                            ('checkpoint_epoch', entry['checkpoint_epoch']),
                            ('source_sha256', entry['source_sha256'])]:
        if backbone.get(field) != expected:
            raise RuntimeError(f'Completion backbone mismatch: {field}')
    if result.get('epochs_completed') != expected_epochs or result.get('global_step') != expected_epochs * expected_steps_per_epoch:
        raise RuntimeError('Completion training epoch/step mismatch')
    protocol = result.get('protocol', {})
    if result.get('protocol_sha256') != json_digest(protocol):
        raise RuntimeError('Completion protocol digest mismatch')
    if expected_protocol_sha256 is not None and result['protocol_sha256'] != expected_protocol_sha256:
        raise RuntimeError('Completion does not match requested protocol')
    if protocol.get('steps_per_epoch') != expected_steps_per_epoch or protocol.get('val_samples') != expected_val_samples:
        raise RuntimeError('Completion data/step protocol mismatch')
    if not smoke and expected_epochs == 90:
        for field, expected in [('warmup_epochs', 10), ('effective_batch_size', 4096),
                                ('global_bn_batch', 4096), ('masking_ratio', 0.0), ('num_classes', 1000)]:
            if protocol.get(field) != expected:
                raise RuntimeError(f'Formal protocol mismatch: {field}')
    required = ('last.pt', 'metrics.csv', 'metrics.json', 'training_curves.pdf',
                'training_curves.png', 'final_predictions.npz')
    for name in required:
        artifact = result.get('artifacts', {}).get(name, {})
        artifact_path = outdir / name
        if not artifact_path.is_file() or artifact_path.stat().st_size == 0:
            raise RuntimeError(f'Missing completion artifact: {name}')
        if artifact.get('sha256') != sha256_file(artifact_path) or artifact.get('bytes') != artifact_path.stat().st_size:
            raise RuntimeError(f'Completion artifact changed: {name}')
    names = {s.name for s in build_head_specs(int(backbone['encoder_dim']))}
    if set(result.get('final_val', {})) != names or set(result.get('best_val', {})) != names:
        raise RuntimeError('Completion head coverage mismatch')
    history = json.loads((outdir / 'metrics.json').read_text())['epochs']
    if [x['epoch'] for x in history] != list(range(1, expected_epochs + 1)):
        raise RuntimeError('Completion training curve epochs missing/repeated')
    if history[-1]['step'] != expected_epochs * expected_steps_per_epoch:
        raise RuntimeError('Completion final curve step mismatch')
    prediction = result.get('final_predictions', {})
    if prediction.get('sha256') != result['artifacts']['final_predictions.npz']['sha256']:
        raise RuntimeError('Prediction receipt hash mismatch')
    with np.load(outdir / 'final_predictions.npz', allow_pickle=False) as data:
        if not np.array_equal(data['sample_index'], np.arange(expected_val_samples)):
            raise RuntimeError('Missing/duplicate/out-of-order validation predictions')
        targets = data['target']
        if len(targets) != expected_val_samples or not np.isfinite(targets).all():
            raise RuntimeError('Invalid final prediction labels')
        for name in names:
            values = result['final_val'][name]
            predictions = data[name + '_top5']
            losses = data[name + '_loss']
            probabilities = data[name + '_top5_probability']
            if predictions.shape != (expected_val_samples, min(5, protocol['num_classes'])):
                raise RuntimeError('Invalid final top5 shape')
            if not np.isfinite(losses).all() or not np.isfinite(probabilities).all():
                raise RuntimeError('Non-finite final prediction values')
            top1 = round(100 * float((predictions[:, 0] == targets).mean()), 4)
            top5 = round(100 * float((predictions == targets[:, None]).any(axis=1).mean()), 4)
            if values['val_samples'] != expected_val_samples or values['val_top1'] != top1 or values['val_top5'] != top5:
                raise RuntimeError(f'Final per-image metrics disagree: {name}')
            if abs(float(losses.mean()) - values['val_loss']) > 1e-5:
                raise RuntimeError(f'Final per-image loss disagrees: {name}')
    return result


def protocol_payload(args, *, entry, world_size, steps_per_epoch, train_samples, val_samples):
    return {'model_id': entry['id'], 'backbone_sha256': entry['checkpoint_sha256'],
            'source_sha256': entry['source_sha256'], 'epochs': args.epochs,
            'warmup_epochs': args.warmup_epochs, 'encoder_microbatch_per_gpu': args.batch_size,
            'feature_accumulation_steps': args.feature_accumulation_steps,
            'head_batch_per_gpu': args.batch_size * args.feature_accumulation_steps,
            'world_size': world_size,
            'effective_batch_size': args.batch_size * args.feature_accumulation_steps * world_size,
            'steps_per_epoch': steps_per_epoch, 'total_steps': steps_per_epoch * args.epochs,
            'train_samples': train_samples, 'val_samples': val_samples,
            'num_classes': args.num_classes, 'seed': args.seed, 'head_initialization_seed': args.seed,
            'precision': args.precision,
            'crop_scale': [0.08, 1.0], 'masking_ratio': 0.0,
            'input_range': 'RGB [0,1]; normalization remains inside the sealed model implementation',
            'augmentation_rng': 'epoch-and-rank deterministic; workers recreated each epoch',
            'global_bn_batch': args.batch_size * args.feature_accumulation_steps * world_size,
            'metric_selection': 'final_epoch_primary; best_validation_secondary',
            'smoke_test': args.smoke_test, 'workers': args.workers}


def json_digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--index-cache', type=Path, default=DEFAULT_INDEX_CACHE)
    parser.add_argument('--epochs', type=int, default=90)
    parser.add_argument('--warmup-epochs', type=int, default=10)
    parser.add_argument('--batch-size', '--per-gpu-batch-size', dest='batch_size', type=int, default=512)
    parser.add_argument('--feature-accumulation-steps', type=int, default=2)
    parser.add_argument('--val-batch-size', type=int, default=512)
    parser.add_argument('--expected-world-size', type=int, default=4)
    parser.add_argument('--expected-effective-batch-size', type=int, default=4096)
    parser.add_argument('--num-classes', type=int, default=1000)
    parser.add_argument('--precision', choices=('bf16', 'fp32'), default='bf16')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=44)
    parser.add_argument('--backend', choices=('nccl', 'gloo'), default=None)
    parser.add_argument('--auto-resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--no-strict-imagenet1k', dest='strict_imagenet1k', action='store_false')
    parser.add_argument('--stop-after-epoch', type=int, default=None,
                        help='Save a resumable checkpoint then exit, without changing total schedule')
    args = parser.parse_args(argv)
    if args.smoke_test:
        args.epochs = 1
        args.warmup_epochs = 1
    if min(args.epochs, args.batch_size, args.feature_accumulation_steps, args.val_batch_size) < 1:
        parser.error('Epochs and batches must be positive')
    if args.strict_imagenet1k and not args.smoke_test:
        if args.epochs != 90 or args.warmup_epochs != 10 or args.num_classes != 1000:
            parser.error('Formal ImageNet protocol is 90 epochs, 10 warmup, 1000 classes')
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    entry = load_manifest_model(args.manifest, args.model_id)
    stage = 'online_linear_probe_90ep_smoke' if args.smoke_test else 'online_linear_probe_90ep'
    outdir = args.output_root / args.model_id / stage
    is_dist, rank, world_size, local_rank, device = (False, 0, args.expected_world_size, 0, torch.device('cpu')) if args.check_only else setup_distributed(args.backend)
    is_rank0 = rank == 0
    try:
        if world_size != args.expected_world_size:
            raise ValueError(f'Expected {args.expected_world_size} ranks, got {world_size}')
        eff_batch = world_size * args.batch_size * args.feature_accumulation_steps
        if eff_batch != args.expected_effective_batch_size:
            raise ValueError(f'Expected effective batch {args.expected_effective_batch_size}, got {eff_batch}')
        if args.strict_imagenet1k and not args.check_only and device.type != 'cuda':
            raise RuntimeError('Formal ImageNet probe and smoke must run on the allocated GPUs')
        if is_rank0:
            outdir.mkdir(parents=True, exist_ok=True)
        barrier_if_distributed(is_dist)
        seed_everything(args.seed)
        if device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        # Each rank verifies its own input; no mutable current-run source imports.
        backbone, backbone_meta, data = load_frozen_backbone(entry, device)
        index = data.build_or_load_imagenet_index(
            args.data_root, args.index_cache, strict_imagenet1k=args.strict_imagenet1k,
            is_rank0=is_rank0, barrier_fn=lambda: barrier_if_distributed(is_dist))
        train_rows = data.select_stratified_subset(index['train'], eff_batch * 2 if args.smoke_test else None)
        val_rows = data.select_stratified_subset(index['val'], max(512, world_size) if args.smoke_test else None)
        size = int(backbone_meta['image_size'][0])
        train_ds = data.ImageNetPretrainDataset(args.data_root, train_rows, build_linprobe_train_transform(size))
        val_ds = data.ImageNetPretrainDataset(args.data_root, val_rows, data.build_eval_transform(size))
        sampler = data.ExactStepDistributedSampler(
            len(train_ds), world_size=world_size, rank=rank, per_gpu_batch_size=args.batch_size,
            grad_accum_steps=args.feature_accumulation_steps, seed=args.seed)
        steps_per_epoch = sampler.steps_per_epoch
        if args.strict_imagenet1k and not args.smoke_test and steps_per_epoch != 312:
            raise RuntimeError(f'Formal protocol expects 312 steps/epoch, got {steps_per_epoch}')
        protocol = protocol_payload(args, entry=entry, world_size=world_size,
                                    steps_per_epoch=steps_per_epoch, train_samples=len(train_ds), val_samples=len(val_ds))
        protocol['dataset_index_summary'] = index['summary']
        protocol['dataset_index_sha256'] = sha256_file(args.index_cache)
        protocol_hash = json_digest(protocol)
        if args.check_only:
            print(json.dumps({'status': 'check_ok', 'backbone': backbone_meta, 'protocol': protocol}, indent=2), flush=True)
            return 0
        completion_path = outdir / ('smoke_completion.json' if args.smoke_test else 'completion.json')
        if completion_path.exists():
            completed = json.loads(completion_path.read_text())
            if not args.auto_resume or completed.get('protocol_sha256') != protocol_hash:
                raise RuntimeError('Existing completion requires --auto-resume and exact matching protocol')
            verify_completion(entry, outdir, expected_epochs=args.epochs,
                              expected_steps_per_epoch=steps_per_epoch,
                              expected_val_samples=len(val_ds),
                              expected_protocol_sha256=protocol_hash, smoke=args.smoke_test)
            if is_rank0:
                print(f'[{args.model_id}] Already completed; skipping.', flush=True)
            return 0
        # Keep head initialization independent of model-construction RNG consumption.
        seed_everything(args.seed)
        specs = build_head_specs(backbone_meta['encoder_dim'])
        probe = MultiHeadLinearProbe(specs, num_classes=args.num_classes).to(device)
        optimizers, peak_lrs = build_head_optimizers(probe, effective_batch_size=eff_batch)
        history, start_epoch, global_step, prior_elapsed = [], 0, 0, 0.0
        best_val = {s.name: {'epoch': 0, 'val_top1': -1.0} for s in specs}
        checkpoint_path = outdir / 'last.pt'
        if checkpoint_path.exists():
            if not args.auto_resume:
                raise RuntimeError('Existing checkpoint requires --auto-resume')
            state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if state.get('protocol_sha256') != protocol_hash:
                raise RuntimeError('Resume protocol or checkpoint identity mismatch')
            probe.load_state_dict(state['probe_state_dict'], strict=True)
            for name, optimizer in optimizers.items():
                optimizer.load_state_dict(state['optimizers'][name])
            start_epoch, global_step = int(state['epoch']), int(state['global_step'])
            history, best_val, prior_elapsed = state['history'], state['best_val'], state['elapsed_sec']
            if global_step != start_epoch * steps_per_epoch or len(history) != start_epoch:
                raise RuntimeError('Resume step/history accounting mismatch')
            del state
            if is_rank0:
                write_history(outdir, history)
                print(f'[{args.model_id}] Resumed epoch={start_epoch}, step={global_step}', flush=True)
        if is_dist:
            ddp = DDP(probe, **({'device_ids': [local_rank], 'output_device': local_rank} if device.type == 'cuda' else {}))
        else:
            ddp = probe
        if is_rank0:
            atomic_write_json(outdir / 'run_manifest.json', {
                'created_at': utc_now(), 'backbone': backbone_meta, 'protocol': protocol,
                'protocol_sha256': protocol_hash, 'heads': [{**asdict(s), 'peak_lr': peak_lrs[s.name]} for s in specs]})
        # No persistent workers: epoch-level seeds reproduce crops exactly after resume.
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                  num_workers=args.workers, pin_memory=device.type == 'cuda',
                                  drop_last=False, persistent_workers=False)
        val_loader = DataLoader(Subset(val_ds, data.shard_validation_indices(len(val_ds), world_size, rank)),
                                batch_size=args.val_batch_size, shuffle=False,
                                num_workers=min(args.workers, 6), pin_memory=device.type == 'cuda',
                                drop_last=False, persistent_workers=False)
        use_bf16 = args.precision == 'bf16' and device.type == 'cuda'
        session_start = time.monotonic()
        final_metrics = history[-1]['val'] if history else {}
        for epoch in range(start_epoch, args.epochs):
            seed_everything(args.seed + epoch * 100003 + rank * 1009)
            sampler.set_epoch(epoch)
            backbone.eval()
            ddp.train()
            train_start = time.monotonic()
            accum = torch.zeros((len(specs), 2), dtype=torch.float64, device=device)
            samples = torch.zeros(1, dtype=torch.float64, device=device)
            feature_batches, target_batches = [], []
            lr_values = {}
            steps_this_epoch = 0
            for images, targets, _ in train_loader:
                if images.shape[0] != args.batch_size:
                    raise RuntimeError('Exact-step sampler returned a partial microbatch')
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                feature_batches.append(extract_frozen_features(backbone, images, device_type=device.type, use_bf16=use_bf16))
                target_batches.append(targets)
                if len(feature_batches) < args.feature_accumulation_steps:
                    continue
                features, step_targets = concatenate_feature_batches(feature_batches, target_batches)
                feature_batches, target_batches = [], []
                for spec in specs:
                    lr = compute_cosine_lr(global_step, total_steps=steps_per_epoch * args.epochs,
                                           warmup_steps=steps_per_epoch * args.warmup_epochs, peak_lr=peak_lrs[spec.name])
                    lr_values[spec.name] = lr
                    for group in optimizers[spec.name].param_groups:
                        group['lr'] = lr
                    optimizers[spec.name].zero_grad(set_to_none=True)
                total_loss, losses, logits = ddp(features, step_targets)
                total_loss.backward()
                for optimizer in optimizers.values():
                    optimizer.step()
                n = step_targets.shape[0]
                samples += n
                for i, spec in enumerate(specs):
                    hits, _ = batch_topk_hits(logits[spec.name], step_targets)
                    accum[i, 0] += losses[spec.name].item() * n
                    accum[i, 1] += hits
                global_step += 1
                steps_this_epoch += 1
                if is_rank0 and steps_this_epoch % 20 == 0:
                    print(f'[{args.model_id}] epoch={epoch+1} step={steps_this_epoch}/{steps_per_epoch} global_step={global_step}', flush=True)
            if feature_batches or steps_this_epoch != steps_per_epoch:
                raise RuntimeError('Incomplete feature batch or wrong optimizer step count')
            if is_dist:
                dist.all_reduce(accum)
                dist.all_reduce(samples)
            seen = int(samples.item())
            if seen != steps_per_epoch * eff_batch:
                raise RuntimeError('Training example accounting mismatch')
            throughput = seen / max(1e-6, time.monotonic() - train_start)
            train_metrics = {spec.name: {'train_loss': float(accum[i, 0].item()) / seen,
                                        'train_top1': 100 * float(accum[i, 1].item()) / seen} for i, spec in enumerate(specs)}
            final_metrics = evaluate_probe(backbone, probe, val_loader, device=device,
                                           use_bf16=use_bf16, is_dist=is_dist)
            elapsed = prior_elapsed + time.monotonic() - session_start
            for spec in specs:
                name = spec.name
                if final_metrics[name]['val_top1'] > best_val[name]['val_top1']:
                    best_val[name] = {'epoch': epoch + 1, **final_metrics[name]}
                    if is_rank0:
                        atomic_torch_save({'epoch': epoch + 1, 'head': name,
                                           'head_state_dict': probe.heads[name].state_dict(),
                                           'val_metrics': final_metrics[name], 'protocol_sha256': protocol_hash},
                                          outdir / f'best_{name}.pt')
            history.append({'epoch': epoch + 1, 'step': global_step, 'elapsed_sec': elapsed,
                            'img_per_sec': throughput, 'train': train_metrics, 'val': final_metrics, 'lr': lr_values})
            if is_rank0:
                atomic_torch_save({'epoch': epoch + 1, 'global_step': global_step,
                                   'elapsed_sec': elapsed, 'backbone_sha256': entry['checkpoint_sha256'],
                                   'protocol_sha256': protocol_hash, 'probe_state_dict': probe.state_dict(),
                                   'optimizers': {k: opt.state_dict() for k, opt in optimizers.items()},
                                   'history': history, 'best_val': best_val}, checkpoint_path)
                write_history(outdir, history)
                atomic_write_json(outdir / 'progress.json', {'status': 'running', 'model_id': args.model_id,
                                  'epoch': epoch + 1, 'total_epochs': args.epochs, 'global_step': global_step,
                                  'total_steps': steps_per_epoch * args.epochs, 'elapsed_sec': elapsed,
                                  'last_train': train_metrics, 'last_val': final_metrics, 'best_val': best_val,
                                  'updated_at': utc_now()})
                print(f'[{args.model_id}] epoch={epoch+1}/{args.epochs} ' + ' '.join(f'{n}={v["val_top1"]:.3f}' for n, v in final_metrics.items()), flush=True)
            barrier_if_distributed(is_dist)
            if args.stop_after_epoch is not None and epoch + 1 >= args.stop_after_epoch:
                return 0
        if global_step != steps_per_epoch * args.epochs:
            raise RuntimeError('Final optimizer step count mismatch')
        # A separate final pass guarantees predictions are also produced after
        # interruption between the final checkpoint and the completion receipt.
        final_metrics = evaluate_probe(backbone, probe, val_loader, device=device,
                                       use_bf16=use_bf16, is_dist=is_dist,
                                       prediction_path=outdir / f'final_predictions.rank{rank:03d}.npz')
        if any(value['val_samples'] != len(val_ds) for value in final_metrics.values()):
            raise RuntimeError('Final validation sample count mismatch')
        barrier_if_distributed(is_dist)
        if is_rank0:
            prediction_receipt = merge_prediction_shards(outdir, world_size, val_rows, final_metrics)
            plot_history(outdir, history)
            elapsed = prior_elapsed + time.monotonic() - session_start
            completion = {'status': 'smoke_passed' if args.smoke_test else 'completed',
                          'completed_at': utc_now(), 'model_id': args.model_id,
                          'epochs_completed': args.epochs, 'global_step': global_step,
                          'total_elapsed_sec': elapsed, 'backbone': backbone_meta,
                          'protocol_sha256': protocol_hash, 'protocol': protocol,
                          'best_val': best_val, 'final_val': final_metrics,
                          'final_predictions': prediction_receipt,
                          'artifacts': {name: {'sha256': sha256_file(outdir / name), 'bytes': (outdir / name).stat().st_size}
                                        for name in ('last.pt', 'metrics.csv', 'metrics.json', 'training_curves.pdf',
                                                     'training_curves.png', 'final_predictions.npz')},
                          'max_memory_allocated_bytes_rank0': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0}
            atomic_write_json(completion_path, completion)
            atomic_write_json(outdir / 'progress.json', completion)
            if (outdir / 'failure.json').exists():
                (outdir / 'failure.json').unlink()
            print(f'[{args.model_id}] {completion["status"]}: {completion_path}', flush=True)
        barrier_if_distributed(is_dist)
        return 0
    except Exception as exc:
        if is_rank0:
            atomic_write_json(outdir / 'failure.json', {'status': 'failed', 'model_id': args.model_id,
                              'error': repr(exc), 'traceback': traceback.format_exc(), 'failed_at': utc_now()})
        raise
    finally:
        if is_dist and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    raise SystemExit(main())

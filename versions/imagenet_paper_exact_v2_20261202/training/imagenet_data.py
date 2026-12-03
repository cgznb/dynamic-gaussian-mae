"""Deterministic ImageNet-1K indexing, RandAug(9, 0.5) transforms, and DDP samplers."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
from typing import Sequence

from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset, Sampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ImageFile.LOAD_TRUNCATED_IMAGES = False

IMAGENET1K_EXPECTED = {
    "train_images": 1_281_167,
    "val_images": 50_000,
    "num_classes": 1_000,
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_FILL_RGB = [124, 116, 104]  # round(mean * 255) matching timm RandAug


class TimmStyleRandAugment(transforms.RandAugment):
    """timm-compatible RandAug(m=9, mstd=0.5) on a 0..10 magnitude scale with zero extra deps.

    Samples continuous magnitude ~ Normal(magnitude, magnitude_std) clamped to [0, 10]
    and maps it onto 101 fine bins of torchvision's exact RandAugment op space, using
    ImageNet mean RGB fill [124, 116, 104] matching timm's `rand-m9-mstd0.5`.
    """

    def __init__(
        self,
        num_ops: int = 2,
        magnitude: float = 9.0,
        magnitude_std: float = 0.5,
        interpolation: InterpolationMode = InterpolationMode.BICUBIC,
        fill: list[int] | None = None,
    ):
        super().__init__(
            num_ops=int(num_ops),
            magnitude=int(round(max(0.0, min(10.0, float(magnitude))) * 10.0)),
            num_magnitude_bins=101,
            interpolation=interpolation,
            fill=IMAGENET_FILL_RGB if fill is None else fill,
        )
        self.base_magnitude = float(magnitude)
        self.magnitude_std = float(magnitude_std)

    def forward(self, img):
        fill = self.fill
        channels, height, width = TF.get_dimensions(img)
        if isinstance(img, torch.Tensor) and isinstance(fill, (int, float)):
            fill = [float(fill)] * channels
        elif isinstance(img, torch.Tensor) and fill is not None:
            fill = [float(f) for f in fill]

        op_meta = self._augmentation_space(self.num_magnitude_bins, (height, width))
        op_names = list(op_meta.keys())
        for _ in range(self.num_ops):
            op_name = op_names[int(torch.randint(len(op_names), (1,)).item())]
            magnitudes, signed = op_meta[op_name]
            if magnitudes.ndim > 0:
                sampled = random.gauss(self.base_magnitude, self.magnitude_std)
                bin_idx = int(round(max(0.0, min(10.0, sampled)) * 10.0))
                magnitude = float(magnitudes[bin_idx].item())
            else:
                magnitude = 0.0
            if signed and torch.randint(2, (1,)).item():
                magnitude *= -1.0
            img = transforms.autoaugment._apply_op(
                img,
                op_name,
                magnitude,
                interpolation=self.interpolation,
                fill=fill,
            )
        return img


def _sha256_lines(lines: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _scan_split_sqlite(data_root: Path) -> tuple[list[tuple[str, int]], list[tuple[str, int]]] | None:
    sqlite_path = data_root / ".extraction" / "images.sqlite3"
    if not sqlite_path.is_file():
        return None
    uri = f"file:{sqlite_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        train_rows = conn.execute(
            "SELECT output_path, label FROM images "
            "WHERE split = 'train' AND header_error IS NULL "
            "ORDER BY output_path"
        ).fetchall()
        val_rows = conn.execute(
            "SELECT output_path, label FROM images "
            "WHERE split IN ('validation', 'val') AND header_error IS NULL "
            "ORDER BY output_path"
        ).fetchall()
    if not train_rows or not val_rows:
        return None
    return (
        [(str(rel), int(label)) for rel, label in train_rows],
        [(str(rel), int(label)) for rel, label in val_rows],
    )


def _scan_split_filesystem(data_root: Path, split_subdir: str) -> list[tuple[str, int]]:
    split_dir = data_root / split_subdir
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing ImageNet split directory: {split_dir}")
    class_names = sorted(entry.name for entry in os.scandir(split_dir) if entry.is_dir())
    if not class_names:
        raise ValueError(f"No class subdirectories found under {split_dir}")
    rows: list[tuple[str, int]] = []
    for class_idx, class_name in enumerate(class_names):
        class_dir = split_dir / class_name
        filenames = sorted(
            entry.name
            for entry in os.scandir(class_dir)
            if entry.is_file() and Path(entry.name).suffix.lower() in IMAGE_EXTENSIONS
        )
        for filename in filenames:
            rows.append((f"{split_subdir}/{class_name}/{filename}", class_idx))
    if not rows:
        raise ValueError(f"No images found under {split_dir}")
    return rows


def build_or_load_imagenet_index(
    data_root: Path,
    cache_path: Path | None = None,
    *,
    strict_imagenet1k: bool = True,
    is_rank0: bool = True,
    barrier_fn=None,
) -> dict:
    data_root = Path(data_root).resolve()
    if cache_path is not None:
        cache_path = Path(cache_path)
        if is_rank0 and not cache_path.is_file():
            payload = _compute_index_payload(data_root, strict_imagenet1k=strict_imagenet1k)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
            with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as handle:
                json.dump(payload, handle)
            os.replace(tmp, cache_path)
        if barrier_fn is not None:
            barrier_fn()
        with gzip.open(cache_path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = _compute_index_payload(data_root, strict_imagenet1k=strict_imagenet1k)

    if Path(payload["data_root"]).resolve() != data_root:
        raise ValueError(
            f"Cached index data_root {payload['data_root']} != requested {data_root}"
        )
    if strict_imagenet1k:
        _verify_imagenet1k_counts(payload["summary"])
    return payload


def _compute_index_payload(data_root: Path, *, strict_imagenet1k: bool) -> dict:
    sqlite_result = _scan_split_sqlite(data_root)
    index_source = "sqlite_extraction_manifest"
    if sqlite_result is None:
        index_source = "filesystem_imagefolder_scan"
        train_rows = _scan_split_filesystem(data_root, "train")
        val_rows = _scan_split_filesystem(data_root, "val")
    else:
        train_rows, val_rows = sqlite_result

    train_classes = len({label for _, label in train_rows})
    val_classes = len({label for _, label in val_rows})
    summary = {
        "index_source": index_source,
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "train_classes": train_classes,
        "val_classes": val_classes,
        "train_paths_sha256": _sha256_lines([f"{p}\t{y}" for p, y in train_rows]),
        "val_paths_sha256": _sha256_lines([f"{p}\t{y}" for p, y in val_rows]),
    }
    if strict_imagenet1k:
        _verify_imagenet1k_counts(summary)
    return {
        "format_version": 1,
        "data_root": str(data_root),
        "summary": summary,
        "train": train_rows,
        "val": val_rows,
    }


def _verify_imagenet1k_counts(summary: dict) -> None:
    if (
        summary["train_images"] != IMAGENET1K_EXPECTED["train_images"]
        or summary["val_images"] != IMAGENET1K_EXPECTED["val_images"]
        or summary["train_classes"] != IMAGENET1K_EXPECTED["num_classes"]
        or summary["val_classes"] != IMAGENET1K_EXPECTED["num_classes"]
    ):
        raise ValueError(
            f"Expected official ImageNet-1K 1,281,167/50,000 across 1,000 classes; got {summary}"
        )


def select_stratified_subset(
    rows: Sequence[tuple[str, int]], limit: int | None
) -> list[tuple[str, int]]:
    if limit is None or limit >= len(rows):
        return [(str(p), int(y)) for p, y in rows]
    if limit <= 0:
        raise ValueError("Subset limit must be positive")
    ordered = sorted(((int(y), str(p)) for p, y in rows))
    total = len(ordered)
    selected_indices = [int(i * total // limit) for i in range(limit)]
    return [(ordered[idx][1], ordered[idx][0]) for idx in selected_indices]


def build_pretrain_transform(
    image_size: int = 224,
    *,
    crop_scale: tuple[float, float] = (0.2, 1.0),
    randaugment: bool = True,
    randaugment_num_ops: int = 2,
    randaugment_magnitude: float = 9.0,
    randaugment_mstd: float = 0.5,
) -> transforms.Compose:
    """Returns [0, 1] RGB tensor; encoder internally applies ImageNet mean/std normalization."""
    ops = [
        transforms.RandomResizedCrop(
            image_size,
            scale=crop_scale,
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ),
        transforms.RandomHorizontalFlip(),
    ]
    if randaugment:
        ops.append(
            TimmStyleRandAugment(
                num_ops=randaugment_num_ops,
                magnitude=randaugment_magnitude,
                magnitude_std=randaugment_mstd,
                interpolation=InterpolationMode.BICUBIC,
            )
        )
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


def build_eval_transform(image_size: int = 224) -> transforms.Compose:
    resize_edge = int(round(image_size * 256.0 / 224.0))
    return transforms.Compose(
        [
            transforms.Resize(
                resize_edge,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ]
    )


class ImageNetPretrainDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        rows: Sequence[tuple[str, int]],
        transform: transforms.Compose,
    ):
        self.data_root = Path(data_root)
        self.paths = [str(p) for p, _ in rows]
        self.labels = [int(y) for _, y in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        full_path = self.data_root / self.paths[index]
        with Image.open(full_path) as raw:
            rgb = raw.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, self.labels[index], int(index)


def deterministic_patch_perm(
    val_seed: int, sample_indices: torch.Tensor, num_patches: int
) -> torch.Tensor:
    perms = []
    base = int(val_seed) * 1_000_003
    for idx in sample_indices.tolist():
        gen = torch.Generator(device="cpu")
        gen.manual_seed((base + int(idx) * 97_531) % (2**63 - 1))
        perms.append(torch.rand(num_patches, generator=gen).argsort(dim=-1))
    return torch.stack(perms, dim=0)


class ExactStepDistributedSampler(Sampler[int]):
    def __init__(
        self,
        dataset_len: int,
        *,
        world_size: int,
        rank: int,
        per_gpu_batch_size: int,
        grad_accum_steps: int,
        seed: int,
    ):
        if dataset_len <= 0:
            raise ValueError("dataset_len must be positive")
        self.dataset_len = int(dataset_len)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.per_gpu_batch_size = int(per_gpu_batch_size)
        self.grad_accum_steps = int(grad_accum_steps)
        self.seed = int(seed)

        self.effective_batch_size = (
            self.world_size * self.per_gpu_batch_size * self.grad_accum_steps
        )
        if self.dataset_len < self.effective_batch_size:
            raise ValueError(
                f"Dataset size ({self.dataset_len}) is smaller than effective_batch_size "
                f"({self.effective_batch_size})"
            )
        self.steps_per_epoch = self.dataset_len // self.effective_batch_size
        self.micro_batches_per_epoch = self.steps_per_epoch * self.grad_accum_steps
        self.samples_per_rank = self.micro_batches_per_epoch * self.per_gpu_batch_size
        self.total_used_samples = self.steps_per_epoch * self.effective_batch_size

        self.epoch = 0
        self.skip_micro_batches = 0

    def set_epoch(self, epoch: int, skip_micro_batches: int = 0) -> None:
        if skip_micro_batches < 0 or skip_micro_batches > self.micro_batches_per_epoch:
            raise ValueError("Invalid skip_micro_batches")
        self.epoch = int(epoch)
        self.skip_micro_batches = int(skip_micro_batches)

    def __iter__(self):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + self.epoch * 100_003)
        perm = torch.randperm(self.dataset_len, generator=gen)[
            : self.total_used_samples
        ].tolist()
        rank_slice = perm[self.rank : self.total_used_samples : self.world_size]
        start = self.skip_micro_batches * self.per_gpu_batch_size
        return iter(rank_slice[start:])

    def __len__(self) -> int:
        return max(
            0, self.samples_per_rank - self.skip_micro_batches * self.per_gpu_batch_size
        )


def shard_validation_indices(total_val: int, world_size: int, rank: int) -> list[int]:
    return list(range(rank, total_val, world_size))

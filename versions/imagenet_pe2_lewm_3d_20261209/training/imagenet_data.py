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


# Camera symmetry-breaking extensions. The original v2 pipeline above is unchanged.
import math
from contextlib import contextmanager
import numpy as np


class PhotometricRandAugment(TimmStyleRandAugment):
    """RandAug(9, .5) without changes to pixel geometry."""
    def _augmentation_space(self, num_bins, image_size):
        space = super()._augmentation_space(num_bins, image_size)
        names = ("Identity", "AutoContrast", "Equalize", "Solarize", "Color",
                 "Posterize", "Contrast", "Brightness", "Sharpness")
        # torchvision calls the color/saturation operation Color.
        return {name: space[name] for name in names}


def _camera_randaug(mode, num_ops=2, magnitude=9.0, mstd=0.5):
    if mode == "none":
        return None
    if mode not in ("photometric", "full"):
        raise ValueError(f"Unknown camera RandAug mode: {mode}")
    cls = PhotometricRandAugment if mode == "photometric" else TimmStyleRandAugment
    return cls(num_ops=num_ops, magnitude=magnitude, magnitude_std=mstd)


@contextmanager
def _local_augmentation_seed(seed):
    """Deterministic diagnostic crops without changing training RNG streams."""
    if seed is None:
        yield
        return
    py_state, torch_state = random.getstate(), torch.random.get_rng_state()
    try:
        random.seed(int(seed))
        # CPU RNG only: data loader workers must not initialize CUDA.
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        torch.random.set_rng_state(generator.get_state())
        yield
    finally:
        random.setstate(py_state)
        torch.random.set_rng_state(torch_state)


def crop_camera_intrinsics(orig_wh, crop, image_size, focal_px_orig,
                           valid=True, conf=1.0, hflipped=False):
    """Pixel-edge coordinates; f_eff is the area-equivalent isotropic focal."""
    orig_w, orig_h = map(float, orig_wh)
    top, left, crop_h, crop_w = map(float, crop)
    if min(crop_h, crop_w) <= 0:
        raise ValueError("Crop dimensions must be positive")
    px = (orig_w - 2.0 * left - crop_w) / crop_w
    py = (orig_h - 2.0 * top - crop_h) / crop_h
    if hflipped:
        px = -px
    f_valid = bool(valid) and math.isfinite(float(focal_px_orig)) and float(focal_px_orig) > 0
    focal = float(focal_px_orig) * float(image_size) / math.sqrt(crop_w * crop_h) if f_valid else 0.0
    return focal, px, py, float(f_valid), float(conf)


class PairedDualCropTransform:
    """Overlapping square crops in one shared, optionally flipped source frame."""
    def __init__(self, image_size=224, *, sampling="nested", min_overlap=0.30,
                 randaug_mode="photometric", randaugment_num_ops=2,
                 randaugment_magnitude=9.0, randaugment_mstd=0.5,
                 deterministic_seed=None):
        if sampling not in ("nested", "overlap"):
            raise ValueError("sampling must be nested or overlap")
        if not 0.0 < min_overlap <= 1.0:
            raise ValueError("min_overlap must lie in (0, 1]")
        if randaug_mode not in ("photometric", "photometric_shared", "none"):
            raise ValueError("Dual crop permits only photometric, photometric_shared or none RandAug")
        self.image_size, self.sampling = int(image_size), sampling
        self.min_overlap, self.deterministic_seed = float(min_overlap), deterministic_seed
        # photometric_shared applies one photometric RandAug draw to the shared
        # source frame before cropping, so both views see identical photometry
        # and the cross-view reprojection target has zero appearance conflict.
        self.randaug_mode = randaug_mode
        base_mode = "photometric" if randaug_mode == "photometric_shared" else randaug_mode
        self.randaug = _camera_randaug(base_mode, randaugment_num_ops,
                                      randaugment_magnitude, randaugment_mstd)

    @staticmethod
    def _square(width, height, area_min):
        side = max(1, min(min(width, height), round(min(width, height) * math.sqrt(random.uniform(area_min, 1.0)))))
        return (random.randint(0, height - side), random.randint(0, width - side), side, side)

    def _nested(self, width, height):
        a = self._square(width, height, 0.45)
        top, left, side, _ = a
        child = max(1, min(side, round(side * random.uniform(0.50, 0.85))))
        b = (random.randint(top, top + side - child), random.randint(left, left + side - child), child, child)
        return (b, a) if random.random() < 0.5 else (a, b)

    def sample_boxes(self, width, height):
        if self.sampling == "overlap":
            for _ in range(20):
                a, b = self._square(width, height, 0.25), self._square(width, height, 0.25)
                intersection = max(0, min(a[1]+a[3], b[1]+b[3])-max(a[1], b[1])) * max(0, min(a[0]+a[2], b[0]+b[2])-max(a[0], b[0]))
                if intersection / max(a[2]*a[3], b[2]*b[3]) >= self.min_overlap:
                    return a, b
        return self._nested(width, height)

    @staticmethod
    def geometry(a, b, image_size, margin_px=2):
        ta, la, ha, wa = map(float, a)
        tb, lb, hb, wb = map(float, b)
        if ha != wa or hb != wb:
            raise ValueError("Dual-crop focal equivariance requires square crops")
        alpha = wa / wb
        bx, by = 2.0 * (la+wa/2-lb-wb/2)/wb, 2.0 * (ta+ha/2-tb-hb/2)/hb
        ox0, oy0, ox1, oy1 = max(la, lb), max(ta, tb), min(la+wa, lb+wb), min(ta+ha, tb+hb)
        def box(top, left, side):
            x0 = max(0, min(image_size, math.ceil((ox0-left)/side*image_size + margin_px)))
            x1 = max(x0, min(image_size, math.floor((ox1-left)/side*image_size - margin_px)))
            y0 = max(0, min(image_size, math.ceil((oy0-top)/side*image_size + margin_px)))
            y1 = max(y0, min(image_size, math.floor((oy1-top)/side*image_size - margin_px)))
            return torch.tensor([y0, x0, y1, x1], dtype=torch.long)
        return {
            "alpha_a2b": torch.tensor(alpha, dtype=torch.float32),
            "beta_x_a2b": torch.tensor(bx, dtype=torch.float32),
            "beta_y_a2b": torch.tensor(by, dtype=torch.float32),
            "alpha_b2a": torch.tensor(1.0/alpha, dtype=torch.float32),
            "beta_x_b2a": torch.tensor(-bx/alpha, dtype=torch.float32),
            "beta_y_b2a": torch.tensor(-by/alpha, dtype=torch.float32),
            "box_in_a": box(ta, la, wa), "box_in_b": box(tb, lb, wb),
            "crop_a": torch.tensor(a, dtype=torch.long),
            "crop_b": torch.tensor(b, dtype=torch.long),
        }

    def __call__(self, img, *, seed=None, boxes=None, hflipped=None):
        with _local_augmentation_seed(self.deterministic_seed if seed is None else seed):
            flipped = random.random() < 0.5 if hflipped is None else bool(hflipped)
            source = TF.hflip(img) if flipped else img
            if self.randaug is not None and self.randaug_mode == "photometric_shared":
                source = self.randaug(source)
            a, b = self.sample_boxes(*img.size) if boxes is None else boxes
            meta = self.geometry(a, b, self.image_size)
            meta.update(orig_wh=torch.tensor(img.size, dtype=torch.long),
                        hflipped=torch.tensor(flipped, dtype=torch.bool))
            tensors = []
            for crop in (a, b):
                view = TF.resized_crop(source, *crop, [self.image_size, self.image_size],
                                       InterpolationMode.BICUBIC, antialias=True)
                if self.randaug is not None and self.randaug_mode != "photometric_shared":
                    view = self.randaug(view)
                tensors.append(TF.to_tensor(view))
            return tensors[0], tensors[1], meta


class DualCropImageNetDataset(ImageNetPretrainDataset):
    def __init__(self, data_root, rows, transform, *, index_map=None, deterministic_seed=None):
        super().__init__(data_root, rows, transform)
        self.index_map = list(range(len(rows))) if index_map is None else list(index_map)
        if len(self.index_map) != len(rows):
            raise ValueError("index_map length differs from rows")
        self.deterministic_seed = deterministic_seed

    def __getitem__(self, index):
        original_index = self.index_map[index]
        seed = None if self.deterministic_seed is None else int(self.deterministic_seed) + original_index * 97531
        with Image.open(self.data_root / self.paths[index]) as raw:
            a, b, meta = self.transform(raw.convert("RGB"), seed=seed)
        return a, b, meta, self.labels[index], int(index)


class CameraLabelCache:
    """Validated, index-aligned in-memory cache. No pickle or online teacher."""
    def __init__(self, path, index_payload=None, *, strict=True, image_size=224):
        self.path = Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with np.load(self.path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data["metadata_json"].item()))
            self.arrays = {key: data[key].copy() for key in data.files if key != "metadata_json"}
        if self.metadata.get("format_version") != 1:
            raise ValueError("Unsupported camera cache format_version")
        if strict and index_payload is None:
            raise ValueError("Strict CameraLabelCache requires index_payload")
        if strict and self.metadata.get("num_shards", 1) != 1:
            raise ValueError("Training requires merged camera cache, not an extraction shard")
        for split in ("train", "val"):
            if index_payload is not None:
                expected = _sha256_lines([f"{p}\t{y}" for p, y in index_payload[split]])
                if strict and self.metadata.get(f"{split}_paths_sha256") != expected:
                    raise ValueError(f"Camera cache {split}_paths_sha256 does not match index rows")
            n = len(self.arrays[f"{split}_focal_px"])
            if index_payload is not None and n != len(index_payload[split]):
                raise ValueError(f"Camera cache {split} row count mismatch")
            for suffix, shape, dtype in (("focal_px", (n,), np.float32), ("orig_wh", (n,2), np.uint16),
                                         ("conf", (n,), np.float32), ("valid", (n,), np.uint8)):
                value = self.arrays[f"{split}_{suffix}"]
                if value.shape != shape or value.dtype != dtype:
                    raise ValueError(f"Invalid {split}_{suffix} shape/dtype: {value.shape}/{value.dtype}")
            conf, valid = self.arrays[f"{split}_conf"], self.arrays[f"{split}_valid"]
            focal, wh = self.arrays[f"{split}_focal_px"], self.arrays[f"{split}_orig_wh"]
            if strict and np.any(wh == 0):
                raise ValueError(f"Camera cache {split} contains unreadable or unprocessed image dimensions")
            if not np.isfinite(conf).all() or np.any((conf < 0) | (conf > 1)) or np.any((valid != 0) & (valid != 1)):
                raise ValueError(f"Invalid {split} confidence/valid flags")
            good = valid.astype(bool)
            if np.any(~np.isfinite(focal[good])) or np.any(focal[good] <= 0) or np.any(wh[good] == 0):
                raise ValueError(f"Invalid {split} valid focal/dimensions")
            if self.metadata.get(f"{split}_valid_count") != int(good.sum()):
                raise ValueError(f"Invalid {split}_valid_count metadata")
        median = self.metadata.get("train_median_norm_focal")
        self.recommended_focal_ref = float(median) * int(image_size) / math.sqrt(0.55) if median is not None and math.isfinite(float(median)) and float(median) > 0 else 0.0

    def get(self, split, index):
        return {"focal_px": float(self.arrays[f"{split}_focal_px"][index]),
                "orig_wh": tuple(map(int, self.arrays[f"{split}_orig_wh"][index])),
                "conf": float(self.arrays[f"{split}_conf"][index]),
                "valid": bool(self.arrays[f"{split}_valid"][index])}

    def get_train(self, index):
        return self.get("train", index)

    def get_val(self, index):
        return self.get("val", index)


class TrackedPretrainTransform:
    def __init__(self, image_size=224, crop_scale=(0.2, 1.0), crop_ratio=(3.0/4.0, 4.0/3.0),
                 randaug_mode="photometric", randaugment_num_ops=2,
                 randaugment_magnitude=9.0, randaugment_mstd=0.5):
        self.image_size, self.crop_scale, self.crop_ratio = int(image_size), crop_scale, crop_ratio
        self.randaug_mode = randaug_mode
        self.randaug = _camera_randaug(randaug_mode, randaugment_num_ops,
                                      randaugment_magnitude, randaugment_mstd)

    def __call__(self, img, focal_px_orig, valid=True, conf=1.0, *, crop=None, hflipped=None):
        crop = transforms.RandomResizedCrop.get_params(img, self.crop_scale, self.crop_ratio) if crop is None else crop
        cropped = TF.resized_crop(img, *crop, [self.image_size, self.image_size],
                                  InterpolationMode.BICUBIC, antialias=True)
        flipped = random.random() < 0.5 if hflipped is None else bool(hflipped)
        if flipped:
            cropped = TF.hflip(cropped)
        if self.randaug is not None:
            cropped = self.randaug(cropped)
        camera = crop_camera_intrinsics(img.size, crop, self.image_size,
                                        focal_px_orig, valid, conf, flipped)
        return TF.to_tensor(cropped), camera


class TrackedEvalTransform:
    def __init__(self, image_size=224):
        self.image_size = int(image_size)
        self.resize_edge = int(round(image_size * 256.0 / 224.0))
        self.randaug_mode = "none"

    def __call__(self, img, focal_px_orig, valid=True, conf=1.0):
        # Use actual integer resize and crop offsets, including half-pixel center
        # offsets on odd-size images. This exactly tracks torchvision, whose
        # long edge is truncated and center crop offset is round(... / 2).
        resized = TF.resize(img, self.resize_edge, InterpolationMode.BICUBIC, antialias=True)
        width, height = resized.size
        top, left = int(round((height-self.image_size)/2.0)), int(round((width-self.image_size)/2.0))
        cropped = TF.center_crop(resized, [self.image_size, self.image_size])
        scale = math.sqrt((width/img.width) * (height/img.height))
        good = bool(valid) and math.isfinite(float(focal_px_orig)) and float(focal_px_orig) > 0
        camera = (float(focal_px_orig)*scale if good else 0.0,
                  (width - 2*left - self.image_size)/self.image_size,
                  (height - 2*top - self.image_size)/self.image_size,
                  float(good), float(conf))
        return TF.to_tensor(cropped), camera


def camera_supervision_tensors(camera, focal_ref, max_log_focal_delta=0.0, supervise_shift=True):
    focal, px, py, valid, conf = camera
    if focal_ref <= 0 or not math.isfinite(focal_ref):
        raise ValueError("A finite positive focal_ref is required for camera targets")
    log_f = math.log(focal / focal_ref) if valid and focal > 0 else 0.0
    if max_log_focal_delta > 0:
        log_f = max(-max_log_focal_delta, min(max_log_focal_delta, log_f))
    # confidence is per image by schema. For missing focal labels but exact crop
    # shifts, retain confidence 1 and mask the unavailable focal channel.
    confidence = conf if valid else (1.0 if supervise_shift else 0.0)
    return (torch.tensor([log_f, px, py], dtype=torch.float32),
            torch.tensor([valid, float(supervise_shift), float(supervise_shift)], dtype=torch.float32),
            torch.tensor(confidence, dtype=torch.float32))


class CameraSupervisedImageNetDataset(ImageNetPretrainDataset):
    def __init__(self, data_root, rows, transform, cache, *, split="train", index_map=None,
                 focal_ref=0.0, max_log_focal_delta=0.0, supervise_shift=True):
        super().__init__(data_root, rows, transform)
        self.cache, self.split = cache, split
        self.index_map = list(range(len(rows))) if index_map is None else list(index_map)
        if len(self.index_map) != len(rows):
            raise ValueError("index_map length differs from rows")
        self.focal_ref = float(focal_ref or cache.recommended_focal_ref)
        if not math.isfinite(self.focal_ref) or self.focal_ref <= 0:
            raise ValueError("Cache has no valid train focal: provide --cam-sup-focal-ref")
        self.max_log_focal_delta = float(max_log_focal_delta)
        self.supervise_shift = bool(supervise_shift)
        if getattr(transform, "randaug_mode", "none") == "full" and self.supervise_shift:
            raise ValueError("Full RandAug invalidates shift labels; use photometric or disable shift supervision")

    def _label(self, index, size):
        label = self.cache.get(self.split, self.index_map[index])
        if tuple(size) != label["orig_wh"]:
            raise ValueError(f"Camera cache/PIL dimensions mismatch for {self.paths[index]}: {label['orig_wh']} != {size}")
        return label

    def __getitem__(self, index):
        with Image.open(self.data_root / self.paths[index]) as raw:
            label = self._label(index, raw.size)
            image, camera = self.transform(raw.convert("RGB"), label["focal_px"], label["valid"], label["conf"])
        target, valid, conf = camera_supervision_tensors(camera, self.focal_ref,
                                                       self.max_log_focal_delta, self.supervise_shift)
        return image, target, valid, conf, self.labels[index], int(index)


class DualCropCameraSupervisedDataset(CameraSupervisedImageNetDataset):
    def __init__(self, *args, deterministic_seed=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.deterministic_seed = deterministic_seed

    def __getitem__(self, index):
        original_index = self.index_map[index]
        seed = None if self.deterministic_seed is None else int(self.deterministic_seed) + original_index * 97531
        with Image.open(self.data_root / self.paths[index]) as raw:
            label = self._label(index, raw.size)
            a, b, meta = self.transform(raw.convert("RGB"), seed=seed)
            # The shared original-image flip is already represented in the crop
            # coordinate frame. A centered original principal point is invariant.
            camera_a = crop_camera_intrinsics(raw.size, meta["crop_a"].tolist(), self.transform.image_size,
                                              label["focal_px"], label["valid"], label["conf"])
            camera_b = crop_camera_intrinsics(raw.size, meta["crop_b"].tolist(), self.transform.image_size,
                                              label["focal_px"], label["valid"], label["conf"])
        target_a, valid_a, conf_a = camera_supervision_tensors(camera_a, self.focal_ref, self.max_log_focal_delta, self.supervise_shift)
        target_b, valid_b, conf_b = camera_supervision_tensors(camera_b, self.focal_ref, self.max_log_focal_delta, self.supervise_shift)
        return a, b, meta, target_a, valid_a, conf_a, target_b, valid_b, conf_b, self.labels[index], int(index)

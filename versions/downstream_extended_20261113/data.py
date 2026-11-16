"""Verified CelebA annotations and the existing GMAE center-crop input contract."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


DEFAULT_DATA_ROOT = Path("/projects/xts0030/public/cxx/gaussian_mae/celeba")
IMAGE_SIZE = (178, 218)  # PIL width, height: original aligned CelebA JPEGs.
CROP_SIZE = (176, 208)
OFFICIAL_MD5 = {
    "list_attr_celeba.txt": "75e246fa4810816ffd6ee81facbd244c",
    "list_landmarks_align_celeba.txt": "cc24ecafdb5b50baae59b03474781f8c",
    "list_eval_partition.txt": "d32c9cbf5e040fd4025c592c306e6668",
}
OFFICIAL_SPLIT_COUNTS = {0: 162770, 1: 19867, 2: 19962}
LANDMARK_NAMES = (
    "lefteye_x", "lefteye_y", "righteye_x", "righteye_y", "nose_x", "nose_y",
    "leftmouth_x", "leftmouth_y", "rightmouth_x", "rightmouth_y",
)


def file_hashes(path):
    path = Path(path)
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    return {"md5": md5.hexdigest(), "sha256": sha256.hexdigest(),
            "bytes": path.stat().st_size}


def _filename(name, source):
    if not re.fullmatch(r"[0-9]{6}\.jpg", name):
        raise ValueError(f"Invalid CelebA filename {name!r} in {source}")
    return name


def _read_label_table(path, width, *, attributes=False):
    rows = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        try:
            expected_count = int(next(stream).strip())
            header = next(stream).split()
        except (StopIteration, ValueError) as exc:
            raise ValueError(f"Invalid annotation header: {path}") from exc
        if expected_count < 1 or len(header) != width or len(set(header)) != width:
            raise ValueError(f"Invalid annotation count/columns: {path}")
        if not attributes and tuple(header) != LANDMARK_NAMES:
            raise ValueError(f"Unexpected aligned landmark column order: {path}")
        for line_number, line in enumerate(stream, 3):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != width + 1:
                raise ValueError(f"Wrong annotation width at {path}:{line_number}")
            name = _filename(fields[0], path)
            if name in rows:
                raise ValueError(f"Duplicate annotation for {name}: {path}")
            try:
                values = [int(value) for value in fields[1:]]
            except ValueError as exc:
                raise ValueError(f"Noninteger annotation at {path}:{line_number}") from exc
            if attributes and any(value not in (-1, 1) for value in values):
                raise ValueError(f"Attribute labels must be -1 or +1: {path}:{line_number}")
            rows[name] = values
    if len(rows) != expected_count:
        raise ValueError(f"Annotation row count mismatch in {path}: {len(rows)} != {expected_count}")
    return header, rows


def _read_partitions(path):
    rows = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 2 or fields[1] not in ("0", "1", "2"):
                raise ValueError(f"Invalid partition at {path}:{line_number}")
            name = _filename(fields[0], path)
            if name in rows:
                raise ValueError(f"Duplicate partition for {name}: {path}")
            rows[name] = int(fields[1])
    if not rows:
        raise ValueError(f"Empty partition file: {path}")
    return rows


def crop_box(image_size):
    """Match repro/train_celeba.py's Python-round center crop exactly."""
    width, height = image_size
    if (width, height) != IMAGE_SIZE:
        raise ValueError(f"Expected original aligned image geometry {IMAGE_SIZE}, got {image_size}")
    left = int(round((width - CROP_SIZE[0]) / 2.0))
    top = int(round((height - CROP_SIZE[1]) / 2.0))
    return left, top, left + CROP_SIZE[0], top + CROP_SIZE[1]


def load_metadata(data_root=DEFAULT_DATA_ROOT, strict=True):
    """Load aligned original-image labels; strict mode verifies official bytes.

    `strict=False` supports small test fixtures, while still rejecting malformed,
    duplicate, missing, or mismatched labels. Landmarks remain original aligned
    pixel coordinates; use `task_targets` for cropped normalized coordinates.
    """
    root = Path(data_root)
    hashes = {}
    for name, expected_md5 in OFFICIAL_MD5.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing annotation: {path}; run prepare_data.py --download-annotations")
        hashes[name] = file_hashes(path)
        if strict and hashes[name]["md5"] != expected_md5:
            raise ValueError(f"Official MD5 mismatch for {path}; existing file was preserved")
    partitions = _read_partitions(root / "list_eval_partition.txt")
    attribute_names, attrs = _read_label_table(root / "list_attr_celeba.txt", 40, attributes=True)
    _, points = _read_label_table(root / "list_landmarks_align_celeba.txt", 10)
    required = set(partitions)
    for kind, rows in (("attributes", attrs), ("landmarks", points)):
        missing, extra = required - set(rows), set(rows) - required
        if missing or extra:
            raise ValueError(f"{kind} filename set mismatch: missing={len(missing)}, extra={len(extra)}")
    names = sorted(partitions)
    splits = np.asarray([partitions[name] for name in names], dtype=np.int8)
    counts = {split: int((splits == split).sum()) for split in (0, 1, 2)}
    if strict and counts != OFFICIAL_SPLIT_COUNTS:
        raise ValueError(f"Official partition counts differ: {counts}")
    attributes = (np.asarray([attrs[name] for name in names], dtype=np.float32) + 1.0) / 2.0
    landmarks = np.asarray([points[name] for name in names], dtype=np.float32).reshape(-1, 5, 2)
    if not np.isfinite(landmarks).all():
        raise ValueError("Nonfinite landmark coordinates")
    # Validate real input geometry now, and every image when Dataset loads it.
    first_path = root / "img_align_celeba" / names[0]
    with Image.open(first_path) as image:
        crop_box(image.size)
        image_size = tuple(image.size)
    return dict(names=names, splits=splits, attributes=attributes, landmarks=landmarks,
                attribute_names=attribute_names, hashes=hashes,
                name_to_index={name: i for i, name in enumerate(names)},
                image_size=image_size, crop_box=crop_box(image_size), data_root=str(root.resolve()))


def _indices(metadata, names):
    if names is None:
        return np.arange(len(metadata["names"]), dtype=np.int64)
    index = metadata.get("name_to_index")
    if index is None:
        index = {name: i for i, name in enumerate(metadata["names"])}
    try:
        return np.asarray([index[name] for name in names], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Filename is absent from verified metadata: {exc.args[0]}") from exc


def cropped_landmarks(metadata, names=None):
    """Return [N,5,2] in crop-normalized x/176,y/208 coordinates.

    Do not clamp coordinates: a point outside the crop remains a valid geometric
    target. For pixel-space NME, multiply x/y by 176/208 before measuring both
    point errors and the interocular distance.
    """
    left, top, _, _ = crop_box(tuple(metadata.get("image_size", IMAGE_SIZE)))
    points = metadata["landmarks"][_indices(metadata, names)].astype(np.float32, copy=True)
    points -= np.asarray([left, top], dtype=np.float32)
    points /= np.asarray(CROP_SIZE, dtype=np.float32)
    return points


def task_targets(metadata, names, task):
    if task in {"attributes", "attribute", "attr"}:
        return metadata["attributes"][_indices(metadata, names)].astype(np.float32, copy=True)
    if task in {"landmarks", "landmark"}:
        return cropped_landmarks(metadata, names).reshape(-1, 10)
    raise ValueError(f"Unknown downstream task: {task!r}")


class CelebADataset(Dataset):
    """Return (float RGB image [3,208,176] in [0,1], original filename)."""

    def __init__(self, data_root, names, metadata=None):
        self.image_dir = Path(data_root) / "img_align_celeba"
        self.names = list(names)
        for name in self.names:
            _filename(name, self.image_dir)
        if metadata is not None:
            _indices(metadata, self.names)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        with Image.open(self.image_dir / name) as source:
            box = crop_box(source.size)
            pixels = np.array(source.convert("RGB").crop(box), dtype=np.uint8, copy=True)
        return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0), name

#!/usr/bin/env python3
"""Offline EXIF focal extraction using PIL only, in immutable index row order."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
import math
from pathlib import Path
import sys
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.camera_cache_io import (load_index, empty_arrays, filter_focal,
                                   cache_metadata, atomic_save_cache, merge_shards, package_versions)

# Keys are normalized Make + Model. External JSON extends/replaces exact keys.
SENSOR_WIDTH_MM = {
    "canon canon eos 5d": 35.8, "canon canon eos 5d mark ii": 36.0,
    "canon canon eos 5d mark iii": 36.0, "canon canon eos 7d": 22.3,
    "canon canon eos 20d": 22.5, "canon canon eos 30d": 22.5,
    "canon canon eos 40d": 22.2, "canon canon eos 50d": 22.3,
    "canon canon eos 350d digital": 22.2, "canon canon eos 400d digital": 22.2,
    "nikon corporation nikon d90": 23.6, "nikon corporation nikon d80": 23.6,
    "nikon corporation nikon d70": 23.7, "nikon corporation nikon d700": 36.0,
    "nikon corporation nikon d300": 23.6, "nikon corporation nikon d200": 23.6,
    "sony dsc-rx100": 13.2,
}


def _number(value, default=float("nan")):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return default


def read_exif_tags(image):
    exif = image.getexif()
    tags = dict(exif)
    # Modern Pillow leaves EXIF sub-IFD tags behind pointer 34665.
    try:
        tags.update(exif.get_ifd(34665))
    except (KeyError, AttributeError, TypeError, ValueError, SyntaxError):
        pass
    return tags


def focal_from_exif(tags, width, height, sensor_db=None):
    """Returns focal_px, confidence, method before FoV filtering."""
    f35 = _number(tags.get(41989))
    if f35 > 0:
        return f35 / 36.0 * max(width, height), 1.0, "focal35mm"
    focal_mm, resolution = _number(tags.get(37386)), _number(tags.get(41486))
    unit_mm = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}.get(_number(tags.get(41488)))
    # PixelXDimension refers to the sensor-original image, unlike resized PIL
    # width. Falling back to ImageWidth/PIL is unavoidable if EXIF omits it.
    exif_width = _number(tags.get(40962, tags.get(256, width)), width)
    if focal_mm > 0 and resolution > 0 and unit_mm is not None and exif_width > 0:
        sensor_width = exif_width * unit_mm / resolution
        return width * focal_mm / sensor_width, 0.8, "focal_plane"
    if focal_mm > 0:
        key = f"{tags.get(271, '')} {tags.get(272, '')}".strip().lower()
        key = " ".join(key.split())
        db = SENSOR_WIDTH_MM if sensor_db is None else sensor_db
        sensor_width = _number(db.get(key))
        if sensor_width > 0:
            return width * focal_mm / sensor_width, 0.5, "sensor_db"
    return float("nan"), 0.0, "missing"


def extract_one(job):
    path, sensor_db = job
    try:
        with Image.open(path) as img:
            width, height = img.size
            if max(width, height) > 65535:
                raise ValueError("Image exceeds cache uint16 dimension range")
            focal, confidence, method = focal_from_exif(read_exif_tags(img), width, height, sensor_db)
            focal, confidence, valid = filter_focal(focal, confidence, width, height)
            return focal, confidence, valid, width, height, method if valid else ("filtered" if method != "missing" else method), None
    except (OSError, ValueError, SyntaxError) as error:
        return float("nan"), 0.0, 0, 0, 0, "read_error", str(error)


def extract_index(index, output, *, workers=8, sensor_db=None, shard_rank=0, num_shards=1):
    if not 0 <= shard_rank < num_shards:
        raise ValueError("Expected 0 <= shard-rank < num-shards")
    root, arrays, counts, errors = Path(index["data_root"]), empty_arrays(index), Counter(), []
    db = dict(SENSOR_WIDTH_MM)
    if sensor_db:
        db.update({" ".join(str(key).lower().split()): float(value) for key, value in sensor_db.items()})
    if any(not math.isfinite(value) or value <= 0 for value in db.values()):
        raise ValueError("Sensor database widths must be positive finite millimeters")
    provenance = {
        "extractor": "exif_v1", "sensor_db_builtin_version": 1,
        "sensor_db_sha256": hashlib.sha256(json.dumps(db, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
        "packages": package_versions(("Pillow", "numpy")),
    }
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for split in ("train", "val"):
            indices = list(range(shard_rank, len(index[split]), num_shards))
            jobs = ((str(root / index[split][i][0]), db) for i in indices)
            outputs = executor.map(extract_one, jobs, chunksize=64) if executor else map(extract_one, jobs)
            for i, result in zip(indices, outputs):
                focal, conf, valid, width, height, method, error = result
                arrays[f"{split}_focal_px"][i] = focal
                arrays[f"{split}_conf"][i] = conf
                arrays[f"{split}_valid"][i] = valid
                arrays[f"{split}_orig_wh"][i] = width, height
                arrays[f"{split}_processed"][i] = 1
                counts[f"{split}_{method}"] += 1
                if error and len(errors) < 100:
                    errors.append({"path": index[split][i][0], "error": error})
    finally:
        if executor:
            executor.shutdown()
    if errors:
        # An unreadable image cannot safely enter training; keep the diagnostic
        # in metadata and let strict dataset dimensions fail closed for that row.
        counts["read_errors_recorded"] = len(errors)
    metadata = cache_metadata(index, arrays, "exif", shard_rank=shard_rank, num_shards=num_shards,
                              method_counts=dict(counts), errors=errors, provenance=provenance,
                              extraction_device="cpu")
    atomic_save_cache(output, arrays, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-cache", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sensor-db", type=Path)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", nargs="+", type=Path)
    args = parser.parse_args()
    index = load_index(args.index_cache, args.data_root)
    if args.merge_shards:
        metadata = merge_shards(args.merge_shards, index, args.output)
    else:
        db = json.loads(args.sensor_db.read_text()) if args.sensor_db else None
        metadata = extract_index(index, args.output, workers=args.workers, sensor_db=db,
                                 shard_rank=args.shard_rank, num_shards=args.num_shards)
    print(json.dumps(metadata, indent=2))

if __name__ == "__main__":
    main()

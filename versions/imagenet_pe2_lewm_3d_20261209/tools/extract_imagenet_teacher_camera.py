#!/usr/bin/env python3
"""Offline GeoCalib/MoGe/mock extraction, sharding and EXIF hybrid merging.

Real teachers are imported lazily and belong in a separate sidecar environment.
Mock labels are deterministic test fixtures, never physical camera estimates.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.camera_cache_io import (load_index, empty_arrays, filter_focal, cache_metadata,
                                   atomic_save_cache, merge_shards, read_cache, paths_sha256, package_versions)


class BaseCameraTeacherAdapter(ABC):
    def provenance(self):
        return {"adapter": type(self).__name__, "adapter_version": 1,
                "weights": getattr(self, "weights", None),
                "packages": package_versions(("numpy", "Pillow"))}

    @abstractmethod
    def predict_batch(self, pil_images):
        """Return focal_px[N], conf[N], valid[N], optional gravity[N,2]."""
        raise NotImplementedError


class SyntheticMockAdapter(BaseCameraTeacherAdapter):
    """Deterministic image-gradient/size signal for offline integration tests."""
    weights = "deterministic-image-gradient-v1"
    def predict_batch(self, pil_images):
        focal, conf = [], []
        for image in pil_images:
            gray = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32) / 255.0
            gradient = float(np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean())
            focal.append(math.sqrt(image.width * image.height) * (0.8 + 1.5 * gradient))
            conf.append(0.9)
        return np.asarray(focal, np.float32), np.asarray(conf, np.float32), np.ones(len(focal), np.uint8), None


def _image_tensor(image, device):
    import torch
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).to(device)


class GeoCalibAdapter(BaseCameraTeacherAdapter):
    def __init__(self, device="cuda", weights=None):
        try:
            from geocalib import GeoCalib
        except ImportError as error:
            raise RuntimeError("GeoCalib must be installed in an offline teacher sidecar environment; training needs no new dependency") from error
        self.device = device
        self.weights = weights or "GeoCalib-constructor-default"
        self.model = (GeoCalib(weights=weights) if weights else GeoCalib()).to(device).eval()

    def provenance(self):
        result = super().provenance()
        result["packages"].update(package_versions(("torch", "geocalib")))
        result["inference"] = "calibrate_native_resolution"
        return result

    def predict_batch(self, pil_images):
        import torch
        focals, confidences, gravity = [], [], []
        # Original ImageNet sizes differ. Native resolution prediction is kept
        # exact; the adapter accepts arbitrary-size batches without image padding.
        with torch.inference_mode():
            for image in pil_images:
                result = self.model.calibrate(_image_tensor(image, self.device))
                f = result["camera"].f.detach().float().reshape(-1)
                focal = float(torch.sqrt(f.prod()) if f.numel() == 2 else f[0])
                uncertainty = result.get("focal_uncertainty")
                conf = 1.0 if uncertainty is None else 1.0 / (1.0 + float(torch.as_tensor(uncertainty).abs().mean()) / max(focal, 1e-6))
                focals.append(focal)
                confidences.append(conf)
                g = result.get("gravity")
                if g is not None and hasattr(g, "pitch") and hasattr(g, "roll"):
                    gravity.append([float(g.pitch.reshape(-1)[0]), float(g.roll.reshape(-1)[0])])
                else:
                    gravity.append([float("nan"), float("nan")])
        return np.asarray(focals, np.float32), np.asarray(confidences, np.float32), np.ones(len(focals), np.uint8), np.asarray(gravity, np.float32)


class MoGeAdapter(BaseCameraTeacherAdapter):
    def __init__(self, device="cuda", weights="Ruicheng/moge-vitl"):
        try:
            try:
                from moge.model.v1 import MoGeModel
            except ImportError:
                from moge.model import MoGeModel
        except ImportError as error:
            raise RuntimeError("MoGe must be installed in an offline teacher sidecar environment; training needs no new dependency") from error
        self.device = device
        self.weights = weights
        self.model = MoGeModel.from_pretrained(weights).to(device).eval()

    def provenance(self):
        result = super().provenance()
        result["packages"].update(package_versions(("torch", "moge")))
        result["inference"] = "infer_native_resolution_normalized_intrinsics"
        return result

    def predict_batch(self, pil_images):
        import torch
        focals, confidences = [], []
        with torch.inference_mode():
            for image in pil_images:
                result = self.model.infer(_image_tensor(image, self.device))
                intrinsics = result["intrinsics"].detach().float().reshape(-1, 3, 3)[0]
                # MoGe intrinsics use normalized [0,1] coordinates.
                focal = torch.sqrt(intrinsics[0,0] * image.width * intrinsics[1,1] * image.height)
                focals.append(float(focal))
                mask = result.get("mask")
                confidences.append(float(mask.float().mean()) if mask is not None else 1.0)
        return np.asarray(focals, np.float32), np.asarray(confidences, np.float32), np.ones(len(focals), np.uint8), None


class HybridMergeTool:
    @staticmethod
    def merge(exif_path, teacher_path, index, output):
        exif, emeta = read_cache(exif_path)
        teacher, tmeta = read_cache(teacher_path)
        if emeta.get("provider") != "exif":
            raise ValueError("--exif-cache must be an EXIF provider cache")
        if emeta.get("num_shards", 1) != 1 or tmeta.get("num_shards", 1) != 1:
            raise ValueError("Merge each provider's shards before hybrid merge")
        counts = {}
        for split in ("train", "val"):
            sha = paths_sha256(index[split])
            if emeta.get(f"{split}_paths_sha256") != sha or tmeta.get(f"{split}_paths_sha256") != sha:
                raise ValueError(f"Hybrid {split} cache index mismatch")
            if not np.array_equal(exif[f"{split}_orig_wh"], teacher[f"{split}_orig_wh"]):
                raise ValueError(f"Hybrid {split} dimensions mismatch")
            # Only exact 35mm labels (confidence 1) override teacher; weaker EXIF
            # can fill teacher failures but never replace valid teacher estimates.
            take = exif[f"{split}_valid"].astype(bool) & ((exif[f"{split}_conf"] >= 0.999) | ~teacher[f"{split}_valid"].astype(bool))
            for suffix in ("focal_px", "conf", "valid"):
                teacher[f"{split}_{suffix}"][take] = exif[f"{split}_{suffix}"][take]
            counts[f"{split}_exif_selected"] = int(take.sum())
        metadata = cache_metadata(index, teacher, f"hybrid_exif_{tmeta['provider']}",
                                  hybrid_counts=counts, inputs=[str(exif_path), str(teacher_path)],
                                  provenance={"merger": "hybrid_v1", "exif": emeta.get("provenance"),
                                              "teacher": tmeta.get("provenance")})
        atomic_save_cache(output, teacher, metadata)
        return metadata


def extract_index(index, output, adapter, *, provider, batch_size=16, shard_rank=0, num_shards=1):
    if not 0 <= shard_rank < num_shards or batch_size <= 0:
        raise ValueError("Invalid shard rank/count or batch size")
    arrays, root = empty_arrays(index), Path(index["data_root"])
    for split in ("train", "val"):
        indices = list(range(shard_rank, len(index[split]), num_shards))
        for start in range(0, len(indices), batch_size):
            ids = indices[start:start+batch_size]
            images = []
            for i in ids:
                with Image.open(root / index[split][i][0]) as raw:
                    if max(raw.size) > 65535:
                        raise ValueError("Image exceeds cache uint16 dimension range")
                    images.append(raw.convert("RGB"))
            focal, confidence, valid, gravity = adapter.predict_batch(images)
            for name, value in (("focal", focal), ("confidence", confidence), ("valid", valid)):
                if np.asarray(value).shape != (len(ids),):
                    raise ValueError(f"Teacher {name} output shape mismatch")
            if gravity is not None:
                if np.asarray(gravity).shape != (len(ids), 2):
                    raise ValueError("Teacher gravity output shape mismatch")
                arrays.setdefault(f"{split}_gravity_pr", np.full((len(index[split]), 2), np.nan, np.float32))
                arrays[f"{split}_gravity_pr"][ids] = gravity
            for j, (i, image) in enumerate(zip(ids, images)):
                f, c, v = filter_focal(focal[j], confidence[j] if valid[j] else 0.0, *image.size)
                arrays[f"{split}_focal_px"][i] = f
                arrays[f"{split}_conf"][i] = c
                arrays[f"{split}_valid"][i] = v
                arrays[f"{split}_orig_wh"][i] = image.size
                arrays[f"{split}_processed"][i] = 1
    metadata = cache_metadata(index, arrays, provider, shard_rank=shard_rank, num_shards=num_shards,
                              synthetic_test_labels=(provider == "mock"), provenance=adapter.provenance(),
                              extraction_device=str(getattr(adapter, "device", "cpu")))
    atomic_save_cache(output, arrays, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-cache", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--teacher", choices=("geocalib", "moge", "mock", "hybrid"), default="geocalib")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", nargs="+", type=Path)
    parser.add_argument("--exif-cache", type=Path)
    parser.add_argument("--teacher-cache", type=Path)
    args = parser.parse_args()
    index = load_index(args.index_cache, args.data_root)
    if args.merge_shards:
        metadata = merge_shards(args.merge_shards, index, args.output)
    elif args.teacher == "hybrid":
        if not args.exif_cache or not args.teacher_cache:
            parser.error("hybrid requires --exif-cache and --teacher-cache")
        metadata = HybridMergeTool.merge(args.exif_cache, args.teacher_cache, index, args.output)
    else:
        if args.teacher == "mock":
            adapter = SyntheticMockAdapter()
        elif args.teacher == "geocalib":
            adapter = GeoCalibAdapter(args.device, args.weights)
        else:
            adapter = MoGeAdapter(args.device, args.weights or "Ruicheng/moge-vitl")
        metadata = extract_index(index, args.output, adapter, provider=args.teacher,
                                 batch_size=args.batch_size, shard_rank=args.shard_rank, num_shards=args.num_shards)
    print(json.dumps(metadata, indent=2))

if __name__ == "__main__":
    main()

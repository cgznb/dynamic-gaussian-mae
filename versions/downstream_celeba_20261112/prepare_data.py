#!/usr/bin/env python3
"""Add the two verified annotation files without modifying existing CelebA images."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.request

from data import DEFAULT_DATA_ROOT, OFFICIAL_MD5, file_hashes, load_metadata


MIRROR_REVISION = "b1821f301b95ef8a69fbae20c73a068a19d2d21d"
MIRROR_BASE = f"https://huggingface.co/datasets/jwhogg1/celeba/resolve/{MIRROR_REVISION}"
ANNOTATIONS = ("list_attr_celeba.txt", "list_landmarks_align_celeba.txt")
EXPECTED_SHA256 = {
    "list_attr_celeba.txt": "f0e5da289d5ccf75ffe8811132694922b60f2af59256ed362afa03fefba324d0",
    "list_landmarks_align_celeba.txt": "6c02a87569907f6db2ba99019085697596730e8129f67a3d61659f198c48d43b",
}


def fetch_annotation(root, filename):
    if filename not in ANNOTATIONS:
        raise ValueError("Only the two downstream annotation files may be downloaded")
    path = root / filename
    if path.exists():
        info = file_hashes(path)
        if info["md5"] != OFFICIAL_MD5[filename] or info["sha256"] != EXPECTED_SHA256[filename]:
            raise ValueError(f"Existing annotation hash mismatch; preserved: {path}")
        return {**info, "downloaded_now": False, "url": f"{MIRROR_BASE}/{filename}"}
    temporary = None
    url = f"{MIRROR_BASE}/{filename}?download=true"
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=f".{filename}.", suffix=".download", dir=root)
        os.close(descriptor)
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "GMAE-downstream/1.0"})
                with urllib.request.urlopen(request, timeout=45) as response, open(temporary, "wb") as out:
                    if "html" in response.headers.get("Content-Type", "").lower():
                        raise ValueError("Annotation mirror returned HTML")
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        out.write(block)
                    out.flush()
                    os.fsync(out.fileno())
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1)
        info = file_hashes(temporary)
        if info["md5"] != OFFICIAL_MD5[filename] or info["sha256"] != EXPECTED_SHA256[filename]:
            raise ValueError(f"Downloaded annotation failed official MD5 / pinned SHA256: {filename}: {info}")
        # Hard-link publishes an already verified file without overwriting a
        # concurrently created destination; the temporary lives on this mount.
        try:
            os.link(temporary, path)
        except FileExistsError:
            existing = file_hashes(path)
            if existing != info:
                raise ValueError(f"Concurrent destination differs; preserved: {path}")
        return {**info, "downloaded_now": True, "url": url}
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def prepare(data_root, download_annotations=False):
    root = Path(data_root).resolve()
    if not (root / "img_align_celeba").is_dir():
        raise FileNotFoundError(f"Existing original aligned images are required: {root / 'img_align_celeba'}")
    downloads = {}
    if download_annotations:
        for filename in ANNOTATIONS:
            print(f"Checking {filename}", flush=True)
            downloads[filename] = fetch_annotation(root, filename)
    metadata = load_metadata(root, strict=True)
    image_names = {entry.name for entry in os.scandir(root / "img_align_celeba") if entry.name.endswith(".jpg")}
    expected = set(metadata["names"])
    if image_names != expected:
        raise ValueError(f"Image filename set mismatch: missing={len(expected-image_names)}, extra={len(image_names-expected)}")
    receipt = {
        "status": "complete", "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(root), "dataset": "CelebA original aligned JPEG images",
        "official_homepage": "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html",
        "hash_reference": "torchvision.datasets.CelebA.file_list official MD5 values",
        "annotation_mirror": "jwhogg1/celeba", "annotation_mirror_revision": MIRROR_REVISION,
        "hashes": metadata["hashes"], "downloads": downloads,
        "filename_count": len(metadata["names"]), "all_annotation_and_image_names_match": True,
        "split_counts": {label: int((metadata["splits"] == number).sum())
                         for number, label in enumerate(("train", "val", "test"))},
        "attribute_names": metadata["attribute_names"],
        "original_image_size_wh": list(metadata["image_size"]),
        "crop_box_ltrb": list(metadata["crop_box"]),
        "landmark_targets": "aligned coordinates minus crop left/top, divided by [176,208]; no clipping",
        "geometry_validation": "First actual image verified here; every image geometry verified on dataset access",
        "image_payloads_modified": False, "test_usage": "Reserved for final evaluation; no test-driven selection",
    }
    receipt_path = root / "downstream_annotations_receipt.json"
    descriptor, temporary = tempfile.mkstemp(prefix=".downstream_annotations_receipt.", suffix=".json", dir=root)
    try:
        with os.fdopen(descriptor, "w") as out:
            json.dump(receipt, out, indent=2, sort_keys=True)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, receipt_path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(json.dumps({"receipt": str(receipt_path), "status": "complete",
                      "filename_count": len(metadata["names"]), "split_counts": receipt["split_counts"]}, indent=2))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--download-annotations", action="store_true")
    args = parser.parse_args()
    prepare(args.data_root, args.download_annotations)


if __name__ == "__main__":
    main()

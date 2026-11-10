#!/usr/bin/env python3
"""Fetch original CelebA aligned JPEGs and official partitions with fixed hashes."""
import argparse
import collections
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import zipfile


ARCHIVE_URL = (
    "https://huggingface.co/datasets/sathvik333/celeba/resolve/"
    "e98cb3232157939516ae2d13af1a77c0939342cf/img_align_celeba.zip?download=true"
)
PARTITION_URL = (
    "https://huggingface.co/datasets/jwhogg1/celeba/resolve/"
    "b1821f301b95ef8a69fbae20c73a068a19d2d21d/list_eval_partition.txt"
)
ARCHIVE_MD5 = "00d2c5bc6d35e252742224ab0c1e8fcb"
ARCHIVE_SHA256 = "46fb89443c578308acf364d7d379fe1b9efb793042c0af734b6112e4fd3a8c74"
PARTITION_MD5 = "d32c9cbf5e040fd4025c592c306e6668"
ARCHIVE_SIZE = 1443490838
SPLIT_COUNTS = {"train": 162770, "val": 19867, "test": 19962}


def hashes(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            md5.update(data)
            sha.update(data)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest(), "bytes": path.stat().st_size}


def fetch(url, destination, expected_md5, expected_size=None):
    if destination.exists():
        info = hashes(destination)
        if info["md5"] != expected_md5:
            raise RuntimeError(f"Existing file has wrong MD5; preserved: {destination}")
        return info
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(5):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if expected_size and offset == expected_size:
                break
            headers = {"User-Agent": "GMAE-reproduction/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                if offset and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                    raise RuntimeError("Server did not honor requested resume offset")
                if "html" in response.headers.get("Content-Type", ""):
                    raise RuntimeError("Download returned HTML rather than the dataset")
                last_report = time.monotonic()
                with partial.open("ab" if offset else "wb") as output:
                    while True:
                        data = response.read(8 * 1024 * 1024)
                        if not data:
                            break
                        output.write(data)
                        offset += len(data)
                        if time.monotonic() - last_report >= 15:
                            print(f"download {destination.name}: {offset:,}/{expected_size or '?'} bytes", flush=True)
                            last_report = time.monotonic()
            if expected_size and partial.stat().st_size != expected_size:
                raise RuntimeError(f"Unexpected download length: {partial.stat().st_size}")
            break
        except Exception as exc:
            print(f"Download attempt {attempt + 1}: {exc}", flush=True)
            if attempt == 4:
                raise
            time.sleep(2)
    info = hashes(partial)
    if info["md5"] != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {partial}: {info}")
    partial.rename(destination)
    print(f"Verified {destination.name}: {info}", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/projects/xts0030/public/cxx/gaussian_mae/celeba"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "img_align_celeba.zip"
    partition = root / "list_eval_partition.txt"
    partition_info = fetch(PARTITION_URL, partition, PARTITION_MD5, 2836386)
    splits = collections.defaultdict(list)
    all_names = set()
    for row in partition.read_text().splitlines():
        name, number = row.split()
        split = {"0": "train", "1": "val", "2": "test"}[number]
        if name in all_names or name != f"{int(name[:-4]):06d}.jpg":
            raise RuntimeError(f"Duplicate or invalid partition filename: {name}")
        all_names.add(name)
        splits[split].append(name)
    counts = {key: len(value) for key, value in splits.items()}
    if counts != SPLIT_COUNTS or all_names != {f"{i:06d}.jpg" for i in range(1, 202600)}:
        raise RuntimeError(f"Official partition mismatch: {counts}")
    archive_info = fetch(ARCHIVE_URL, archive, ARCHIVE_MD5, ARCHIVE_SIZE)
    if archive_info["sha256"] != ARCHIVE_SHA256:
        raise RuntimeError("Archive SHA256 disagrees with pinned Hugging Face LFS object")
    images = root / "img_align_celeba"
    images.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        entries = [item for item in zipped.infolist() if not item.is_dir()]
        indexed = {Path(item.filename).name: item for item in entries}
        if len(entries) != 202599 or set(indexed) != all_names:
            raise RuntimeError("Archive does not contain all original 202599 JPEGs exactly once")

        def extract(name):
            item = indexed[name]
            destination = images / name
            # Reading verifies the ZIP CRC even when resuming extraction.
            data = zipped.read(item)
            if not destination.exists() or destination.read_bytes() != data:
                destination.write_bytes(data)
            return len(data)

        total_bytes = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, size in enumerate(pool.map(extract, sorted(all_names)), 1):
                total_bytes += size
                if index % 10000 == 0:
                    print(f"extracted+CRC verified {index}/202599 images", flush=True)
    actual = {item.name for item in images.iterdir() if item.is_file()}
    if actual != all_names:
        raise RuntimeError("Extracted filenames do not equal official partition filenames")
    manifests = root / "splits"
    manifests.mkdir(exist_ok=True)
    for split, names in splits.items():
        (manifests / f"{split}.txt").write_text("\n".join(names) + "\n")
    receipt = {
        "status": "complete",
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset": "CelebA original aligned JPEG images (not CelebA-HQ)",
        "official_homepage": "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html",
        "hash_reference": "https://raw.githubusercontent.com/pytorch/vision/main/torchvision/datasets/celeba.py",
        "archive": {"path": str(archive), "url": ARCHIVE_URL, **archive_info},
        "official_partition": {"path": str(partition), "url": PARTITION_URL, **partition_info},
        "image_dir": str(images),
        "image_count": len(actual),
        "extracted_image_bytes": total_bytes,
        "all_zip_entry_crcs_verified": True,
        "all_original_filenames_verified": True,
        "split_counts": counts,
        "splits_dir": str(manifests),
        "training_usage": "Downloader performs no training or evaluation; train/val/test are kept separate.",
        "test_split_policy": "Reserved; exclude test images from training and validation.",
    }
    temporary_receipt = root / "download_receipt.json.part"
    temporary_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(temporary_receipt, root / "download_receipt.json")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()

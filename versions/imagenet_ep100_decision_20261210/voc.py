"""Official VOC2012 frozen patch-token segmentation probe for the epoch-100 study."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import os
import tempfile
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


SIDE, GRID, DIM, NCLASS = 224, 14, 768, 21
BATCH, EPOCHS = 16, 50
CLASSES = ("background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
           "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
           "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor")


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def write_json(path, obj):
    atomic(path, lambda f: f.write((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()))


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


class VOC(Dataset):
    def __init__(self, root, split):
        self.root = root
        self.ids = (root / "ImageSets" / "Segmentation" / f"{split}.txt").read_text().split()
        if len(self.ids) != {"train": 1464, "val": 1449}[split] or len(set(self.ids)) != len(self.ids):
            raise ValueError(f"Unexpected official VOC2012 {split} split")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = self.ids[i]
        with Image.open(self.root / "JPEGImages" / f"{name}.jpg") as im:
            w, h = im.size
            rw, rh = (max(1, round(a * SIDE / max(w, h))) for a in (w, h))
            x, y = (SIDE - rw) // 2, (SIDE - rh) // 2
            rgb = Image.new("RGB", (SIDE, SIDE), (124, 116, 104))
            rgb.paste(im.convert("RGB").resize((rw, rh), Image.Resampling.BICUBIC), (x, y))
        with Image.open(self.root / "SegmentationClass" / f"{name}.png") as mask:
            if mask.size != (w, h) or mask.mode not in ("L", "P"):
                raise ValueError(f"Invalid VOC annotation for {name}")
            label = np.full((SIDE, SIDE), 255, dtype=np.uint8)
            label[y:y+rh, x:x+rw] = np.asarray(mask.resize((rw, rh), Image.Resampling.NEAREST))
        return (torch.from_numpy(np.array(rgb)).permute(2, 0, 1), torch.from_numpy(label),
                torch.tensor((x, y, rw, rh, w, h), dtype=torch.int32))


def encode_split(adapter, dataset, folder, identity, split):
    """A cache becomes visible only after every ordered example has been written."""
    path = folder / f"{split}.pt"
    info = folder / f"{split}.json"
    if info.exists():
        receipt = json.loads(info.read_text())
        if receipt["identity"] != identity or digest(path) != receipt["sha256"]:
            raise ValueError(f"VOC feature cache identity or digest mismatch in {path}")
        return torch.load(path, map_location="cpu", weights_only=True)
    start = time.monotonic()
    features = torch.empty((len(dataset), DIM, GRID, GRID), dtype=torch.float16)
    labels = torch.empty((len(dataset), SIDE, SIDE), dtype=torch.uint8) if split == "train" else None
    geometry = torch.empty((len(dataset), 6), dtype=torch.int32)
    device = torch.device(adapter.device)
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, num_workers=2, pin_memory=device.type == "cuda")
    offset = 0
    with torch.inference_mode():
        for images, masks, geom in loader:
            images = images.to(device, dtype=torch.float32, non_blocking=True).div_(255)
            with adapter.autocast():
                tokens, _, _, indices = adapter.model.encode_visible(images, masking_ratio=0.)
            end = offset + len(images)
            expected = torch.arange(GRID * GRID, device=device).expand(len(images), -1)
            if tuple(tokens.shape[1:]) != (1 + GRID*GRID, DIM) or not torch.equal(indices, expected):
                raise ValueError("Expected a CLS token and 196 raster-ordered ViT-B patch tokens")
            feat = tokens[:, 1:].transpose(1, 2).reshape(-1, DIM, GRID, GRID).half()
            if not torch.isfinite(feat).all():
                raise ValueError("Nonfinite cached VOC features")
            features[offset:end].copy_(feat)
            if labels is not None:
                labels[offset:end].copy_(masks)
            geometry[offset:end].copy_(geom)
            offset = end
    if offset != len(dataset):
        raise RuntimeError("Incomplete cache")
    cache = dict(features=features, labels=labels, geometry=geometry)
    atomic(path, lambda f: torch.save(cache, f))
    write_json(info, dict(identity=identity, sha256=digest(path), elapsed_seconds=time.monotonic()-start))
    return cache


def interpolation_matrix(device):
    # Separable PyTorch bilinear interpolation avoids the CUDA atomic-add
    # gradient of upsample_bilinear2d. Each row maps 14 input positions to one output.
    basis = torch.eye(GRID, device=device).unsqueeze(0)
    return F.interpolate(basis, size=SIDE, mode="linear", align_corners=False)[0].T.contiguous()


def train_head(train_features, labels, seed):
    device = train_features.device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = nn.Conv2d(DIM, NCLASS, 1)
    head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    interp = interpolation_matrix(device)
    for _ in range(EPOCHS):
        order = torch.randperm(len(labels), generator=rng).to(device)
        for idx in order.split(BATCH):
            grid = head(train_features[idx].float())
            logits = (interp @ grid) @ interp.T
            loss = F.cross_entropy(logits, labels[idx].long(), ignore_index=255)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return head.eval()


@torch.inference_mode()
def validate(head, cache, dataset):
    device = next(head.parameters()).device
    out = np.zeros((len(dataset), NCLASS, NCLASS), np.int64)
    for first in range(0, len(dataset), BATCH):
        feat = cache["features"][first:first+BATCH].to(device).float()
        logits = F.interpolate(head(feat), (SIDE, SIDE), mode="bilinear", align_corners=False)
        for j in range(len(feat)):
            i = first + j
            x, y, rw, rh, w, h = cache["geometry"][i].tolist()
            cropped = logits[j:j+1, :, y:y+rh, x:x+rw]
            pred = F.interpolate(cropped, (h, w), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
            with Image.open(dataset.root / "SegmentationClass" / f"{dataset.ids[i]}.png") as im:
                labels = np.array(im)
            valid = labels != 255
            target = labels[valid].astype(np.int64)
            if target.size and target.max() >= NCLASS:
                raise ValueError(f"Unknown class index in {dataset.ids[i]}")
            out[i] = np.bincount(target * NCLASS + pred[valid], minlength=NCLASS**2).reshape(NCLASS, NCLASS)
    return out


def run_voc(adapter, out: Path, voc_root: Path, seed_list=(17, 44, 71)):
    """Fit and score final-epoch heads, resuming complete seeds on independent invocations."""
    out, root = Path(out), Path(voc_root).resolve()
    seeds = tuple(map(int, seed_list))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("VOC probe seeds must be nonempty and distinct")
    train, val = VOC(root, "train"), VOC(root, "val")
    if set(train.ids) & set(val.ids):
        raise ValueError("VOC training and validation IDs overlap")
    device = torch.device(adapter.device)
    identity = dict(checkpoint_sha256=adapter.entry["checkpoint_sha256"], root=str(root),
                    train_ids=sha256("\n".join(train.ids).encode()).hexdigest(),
                    val_ids=sha256("\n".join(val.ids).encode()).hexdigest(),
                    protocol="voc2012_ep100_v1", classes=list(CLASSES), epochs=EPOCHS,
                    source_sha256=adapter.entry.get("source_sha256", {}), batch_size=BATCH)
    contract = out / "contract.json"
    if contract.exists() and json.loads(contract.read_text()) != identity:
        raise ValueError(f"Different VOC contract already exists in {out}")
    write_json(contract, identity)
    data, results = None, []
    for seed in seeds:
        stage = out / f"seed_{seed}"
        done = stage / "completion.json"
        per_image = stage / "per_image_confusion.npz"
        if done.exists():
            result = json.loads(done.read_text())
            if (result["identity"] != identity or result["seed"] != seed
                    or digest(per_image) != result["confusion_sha256"]
                    or digest(stage / "head.pt") != result["head_sha256"]):
                raise ValueError(f"Inconsistent completed VOC seed in {stage}")
        else:
            if data is None:
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
                adapter.model.eval().requires_grad_(False)
                training = encode_split(adapter, train, out / "cache", identity, "train")
                validation = encode_split(adapter, val, out / "cache", identity, "val")
                data = training["features"].to(device), training["labels"].to(device), validation
                del training
            start = time.monotonic()
            head = train_head(data[0], data[1], seed)
            fit_time = time.monotonic() - start
            confusion = validate(head, data[2], val)
            total = confusion.sum(axis=0)
            union = total.sum(axis=0) + total.sum(axis=1) - total.diagonal()
            if (union == 0).any():
                raise ValueError("Undefined VOC class IoU on the complete validation split")
            iou = total.diagonal() / union
            atomic(per_image, lambda f: np.savez_compressed(f, image_ids=np.array(val.ids), confusion=confusion))
            atomic(stage / "head.pt", lambda f: torch.save({k:v.cpu() for k,v in head.state_dict().items()}, f))
            result = dict(identity=identity, seed=seed, status="completed", epochs_completed=EPOCHS,
                          miou=float(iou.mean()), per_class_iou=iou.tolist(), confusion=total.tolist(),
                          head_sha256=digest(stage / "head.pt"), confusion_sha256=digest(per_image),
                          train_seconds=fit_time, total_seconds=time.monotonic()-start)
            write_json(done, result)
        results.append(result)
    scores = [r["miou"] for r in results]
    summary = dict(status="completed", identity=identity, seeds=list(seeds), seed_mious=scores,
                   miou=float(np.mean(scores)), seed_sd=float(np.std(scores, ddof=1)) if len(scores)>1 else None,
                   per_class_iou=np.mean([r["per_class_iou"] for r in results], axis=0).tolist(),
                   train_images=len(train), val_images=len(val), seed_sd_ddof=1)
    write_json(out / "summary.json", summary)
    write_json(out / "completion.json", summary)
    return summary

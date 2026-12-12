"""Mask-free paired crop-camera evaluation for the sealed five-model epoch-100 design."""
import csv
import gzip
import hashlib
import json
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as T


CASES = ("identity", "center_zoom_1.25", "center_zoom_1.5", "shift_left",
         "shift_right", "shift_up", "shift_down", "zoom_shift")
FOCAL_CASES = [1, 2, 7]
SHIFT_CASES = [3, 4, 5, 6, 7]
CROP_SHA = "711225219ffdcfdcbb9f32e8b26ba68b57dab1b430d604840b1011c2758c1cc8"


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


@contextmanager
def _temporary(target):
    fd, name = tempfile.mkstemp(dir=target.parent, prefix="." + target.name + ".")
    os.close(fd)
    try:
        yield Path(name)
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)


def _write_json(target, data):
    with _temporary(target) as path:
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _write_rows(path, rows):
    with _temporary(path) as temp, gzip.open(temp, "wt", encoding="utf-8", newline="") as stream:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


def _load_groups(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = [rows[i:i + len(CASES)] for i in range(0, len(rows), len(CASES))]
    for group in groups:
        if tuple(row["case"] for row in group) != CASES or len({r["val_index"] for r in group}) != 1:
            raise ValueError("A source must have the eight ordered manifest cases")
    ids = {g[0]["val_index"] for g in groups}
    labels = Counter(g[0]["label"] for g in groups)
    if len(groups) != len(ids) or len(ids) != 5000 or len(labels) != 1000 or set(labels.values()) != {5}:
        raise ValueError("The locked geometry design requires five sources from each ImageNet class")
    return groups


def _view(image, row, prefix):
    top, left, height, width = [int(row[prefix + key]) for key in ("_top", "_left", "_height", "_width")]
    resized = T.resized_crop(image, top, left, height, width, (224, 224),
                             InterpolationMode.BICUBIC, antialias=True)
    return T.to_tensor(resized)


@torch.inference_mode()
def _infer_sources(adapter, groups, data_root):
    """Reuse common crop A, but evaluate the identity B again to check the raw outputs."""
    model = adapter.model
    if model.camera_variant == "fixed":
        if model._predict_camera_parameters(None, None, 197) is not None:
            raise ValueError("Frozen Fixed source unexpectedly reports a learned camera")
        # This is the native camera used by the model's single-image forward.
        constant = torch.zeros((1, 3), device=adapter.device)
        camera = model._camera_from_parameters(constant, adapter.focal)
        return np.broadcast_to(camera.float().cpu().numpy(), (len(groups), 9, 3)).copy()
    if model.camera_variant != "camera_head":
        raise ValueError(f"Unsupported camera readout for the epoch-100 design: {model.camera_variant}")

    all_cameras = []
    for offset in range(0, len(groups), 4):
        views = []
        for group in groups[offset:offset + 4]:
            source = group[0]
            with Image.open(data_root / source["relative_path"]) as image:
                if image.size != (int(source["width"]), int(source["height"])):
                    raise ValueError("Image dimensions differ from the crop manifest")
                rgb = image.convert("RGB")
                views.append(_view(rgb, source, "a"))
                views.extend(_view(rgb, row, "b") for row in group)
        images = torch.stack(views).to(adapter.device)
        with adapter.autocast():
            encoded, _, _, visible = model.encode_visible(images, masking_ratio=0.0)
            # Both sealed Head implementations read encoder CLS exclusively.
            raw = model._predict_camera_parameters(encoded, None, visible.shape[1] + 1)
            cameras = model._camera_from_parameters(raw, adapter.focal)
        all_cameras.append(cameras.float().cpu().numpy().reshape(-1, 9, 3))
    return np.concatenate(all_cameras)


def _errors(fa, fb, ua, ub, alpha, beta):
    """Both directions included in the pair mean. Offsets and beta have a final XY axis."""
    log_ratio = np.log(fb / fa)
    focal_error = np.abs(log_ratio - np.log(alpha))
    forward = ub - alpha[..., None] * ua - 112 * beta
    backward = ua - ub / alpha[..., None] + 112 * beta / alpha[..., None]
    axis_error = (np.abs(forward) + np.abs(backward)) / 2
    return log_ratio, focal_error, forward, backward, axis_error


def _projection(cameras, mode, z):
    if mode == "principal_point":
        return 112 * cameras[..., 1:]
    if mode == "world_xy":
        return cameras[..., :1] * cameras[..., 1:] / (5.0 + z)
    raise ValueError(f"Unsupported shift convention: {mode}")


def _corr(prediction, truth):
    if np.ptp(prediction) == 0 or np.ptp(truth) == 0:
        return None
    return float(np.corrcoef(prediction.reshape(-1), truth.reshape(-1))[0, 1])


def _report(groups, cameras, mode, out):
    cameras = np.asarray(cameras, dtype=np.float64)
    if cameras.shape != (len(groups), 9, 3) or not np.isfinite(cameras).all() or (cameras[..., 0] <= 0).any():
        raise ValueError("Invalid native camera outputs")
    alpha = np.array([[float(r["alpha_a2b"]) for r in g] for g in groups])
    beta = np.array([[[float(r["beta_x_a2b"]), float(r["beta_y_a2b"])] for r in g] for g in groups])
    log_alpha = np.log(alpha)
    a, b = cameras[:, :1], cameras[:, 1:]
    ua, ub = _projection(a, mode, 0), _projection(b, mode, 0)
    ratio, focal, fwd, rev, axes = _errors(a[..., 0], b[..., 0], ua, ub, alpha, beta)
    depths = {}
    if mode == "world_xy":
        for z in (-1, 1):
            axis_error = _errors(a[..., 0], b[..., 0], _projection(a, mode, z),
                                 _projection(b, mode, z), alpha, beta)[-1]
            depths[z] = axis_error.mean(-1)

    # An analytic camera follows the crop action from an arbitrary nonzero source offset.
    ref = np.array([5.0, -7.0])
    oracle = _errors(560.0, 560 * alpha, ref, alpha[..., None] * ref + 112 * beta, alpha, beta)
    oracle_max = float(max(oracle[1].max(), np.abs(oracle[2]).max(), np.abs(oracle[3]).max()))
    zero = np.zeros_like(beta)
    baseline = _errors(560.0, 560 * np.ones_like(alpha), zero, zero, alpha, beta)
    base_focal = float(baseline[1][:, FOCAL_CASES].mean())
    base_shift = float(baseline[-1][:, SHIFT_CASES].mean())
    if oracle_max > 1e-10 or abs(base_focal - .34718) > .000005 or abs(base_shift - 15.893) > .0005:
        raise ValueError(f"Crop analytical baselines differ from locked design: {oracle_max}, {base_focal}, {base_shift}")

    focal_image = focal[:, FOCAL_CASES].mean(1)
    axis_image = axes[:, SHIFT_CASES].mean(1)
    source_rows = (dict(val_index=int(g[0]["val_index"]), label=int(g[0]["label"]),
                        relative_path=g[0]["relative_path"], focal_mae=focal_image[i],
                        shift_mae_px=axis_image[i].mean(), shift_x_mae_px=axis_image[i, 0],
                        shift_y_mae_px=axis_image[i, 1]) for i, g in enumerate(groups))
    _write_rows(out / "per_source.csv.gz", source_rows)

    def case_rows():
        for i, group in enumerate(groups):
            for j, row in enumerate(group):
                record = dict(val_index=int(row["val_index"]), label=int(row["label"]), case=CASES[j],
                              alpha=alpha[i, j], beta_x=beta[i, j, 0], beta_y=beta[i, j, 1],
                              focal_a=a[i, 0, 0], focal_b=b[i, j, 0],
                              tx_a=a[i, 0, 1], ty_a=a[i, 0, 2], tx_b=b[i, j, 1], ty_b=b[i, j, 2],
                              log_focal_ratio=ratio[i, j], focal_mae=focal[i, j],
                              forward_x_residual_px=fwd[i, j, 0], forward_y_residual_px=fwd[i, j, 1],
                              reverse_x_residual_px=rev[i, j, 0], reverse_y_residual_px=rev[i, j, 1],
                              shift_x_mae_px=axes[i, j, 0], shift_y_mae_px=axes[i, j, 1],
                              shift_mae_px=axes[i, j].mean())
                for z, values in depths.items():
                    record[f"shift_mae_px_z{z:+d}"] = values[i, j]
                yield record
    _write_rows(out / "cases.csv.gz", case_rows())
    return dict(n_sources=len(groups), n_pairs=int(focal.size), focal_mae=float(focal_image.mean()),
                shift_mae_px=float(axis_image.mean()), shift_x_mae_px=float(axis_image[:, 0].mean()),
                shift_y_mae_px=float(axis_image[:, 1].mean()),
                focal_pearson_r=_corr(ratio[:, FOCAL_CASES], log_alpha[:, FOCAL_CASES]),
                analytic_oracle_max_residual=oracle_max, analytic_constant_focal_mae=base_focal,
                analytic_constant_shift_mae_px=base_shift,
                identity_max_focal_mae=float(focal[:, 0].max()), identity_max_shift_mae_px=float(axes[:, 0].max()),
                shift_mode=mode, depth_sensitivity_px={str(z): float(v[:, SHIFT_CASES].mean()) for z, v in depths.items()},
                by_case={case: dict(focal_mae=float(focal[:, j].mean()), shift_mae_px=float(axes[:, j].mean()),
                                    shift_x_mae_px=float(axes[:, j, 0].mean()), shift_y_mae_px=float(axes[:, j, 1].mean()),
                                    focal_pearson_r=_corr(ratio[:, j], log_alpha[:, j])) for j, case in enumerate(CASES)})


def run_geometry(adapter, out: Path, crop_csv: Path, data_root: Path):
    out, crop_csv, data_root = Path(out), Path(crop_csv), Path(data_root)
    if _sha(crop_csv) != CROP_SHA:
        raise ValueError("Crop manifest SHA256 differs from the locked epoch-100 design")
    model = adapter.model
    mode = getattr(model, "camera_shift_mode", "world_xy")
    if model.training or getattr(model, "camera_model", "") != "pinhole" or float(model.camera_z) != 5.0:
        raise ValueError("Expected a frozen evaluation-mode pinhole model with camera_z=5")
    identity = dict(model_id=adapter.entry["id"], checkpoint_sha256=adapter.entry["checkpoint_sha256"],
                    crop_sha256=CROP_SHA, evaluator_sha256=_sha(__file__),
                    data_root=str(data_root.resolve()), shift_mode=mode)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError(f"Existing geometric results have different inputs: {out}")
    _write_json(manifest, identity)
    complete = out / "completion.json"
    if complete.exists():
        receipt = json.loads(complete.read_text())
        if receipt["inputs"] == identity and all(_sha(out / k) == v for k, v in receipt["files"].items()):
            return json.loads((out / "summary.json").read_text())
        raise ValueError(f"Completed geometry receipt does not match its outputs: {out}")

    groups = _load_groups(crop_csv)
    shards = out / "native_cameras"
    shards.mkdir(exist_ok=True)
    arrays = []
    for start in range(0, len(groups), 50):
        block = groups[start:start + 50]
        path = shards / f"sources_{start:05d}.npz"
        ids = np.array([int(g[0]["val_index"]) for g in block], dtype=np.int32)
        if not path.exists():
            values = _infer_sources(adapter, block, data_root)
            with _temporary(path) as temp, temp.open("wb") as stream:
                np.savez_compressed(stream, val_indices=ids, cameras=values)
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved["val_indices"], ids) or saved["cameras"].shape != (len(block), 9, 3):
                raise ValueError(f"Incompatible resume shard: {path}")
            arrays.append(saved["cameras"])
    summary = _report(groups, np.concatenate(arrays), mode, out)
    summary["inputs"] = identity
    _write_json(out / "summary.json", summary)
    files = {name: _sha(out / name) for name in ("per_source.csv.gz", "cases.csv.gz", "summary.json")}
    _write_json(complete, {"status": "completed", "inputs": identity, "files": files, "n_sources": len(groups)})
    return summary

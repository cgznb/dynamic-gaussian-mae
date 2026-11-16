#!/usr/bin/env python3
"""Plot paired, identically masked GMAE evaluation artifacts without using a GPU.

The first four validation images are shown without selection.  A separate panel
uses explicitly disclosed, post-hoc MSE-difference quantiles from each sign.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
import numpy as np


DEFAULT_ROOT = Path(
    "/projects/xts0030/public/cxx/gaussian_mae/experiments/"
    "intensity_poisson_20261105/comparison_matched_50ep_20261106"
)
BLUE = "#3569a6"
ORANGE = "#d87528"


def configure_style():
    chinese_font = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    if chinese_font.exists():
        font_manager.fontManager.addfont(str(chinese_font))
        plt.rcParams["font.family"] = [
            font_manager.FontProperties(fname=str(chinese_font)).get_name(),
            "DejaVu Sans",
        ]
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(directory):
    with (directory / "per_image.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("No paired evaluation rows")
    number_keys = (
        "baseline_mse", "dynamic_mse", "baseline_psnr", "dynamic_psnr",
        "baseline_masked_mse", "dynamic_masked_mse", "expected_count", "mse_delta",
    )
    for row in rows:
        for key in number_keys:
            row[key] = float(row[key])
        row["gaussian_count"] = int(row["gaussian_count"])
    if not np.isfinite([[row[key] for key in number_keys] for row in rows]).all():
        raise ValueError("Nonfinite evaluation metric")
    with np.load(directory / "visual_data.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    required = {
        "images", "masks", "baseline", "dynamic", "intensity", "counts",
        "positions", "dynamic_centers", "baseline_centers", "filenames",
    }
    if not required.issubset(data):
        raise ValueError(f"Missing visual data: {sorted(required - set(data))}")
    filenames = [x.decode() if isinstance(x, bytes) else str(x) for x in data["filenames"]]
    if len(set(filenames)) != len(filenames):
        raise ValueError("Duplicate visual filenames")
    row_map = {row["filename"]: row for row in rows}
    visual_rows = [row_map[name] for name in filenames]
    if any(int(data["counts"][i]) != row["gaussian_count"] for i, row in enumerate(visual_rows)):
        raise ValueError("CSV and visual Gaussian counts disagree")
    data["filenames"] = filenames
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    return rows, visual_rows, data, summary


def rgb(array):
    return np.clip(np.asarray(array, dtype=np.float32).transpose(1, 2, 0), 0, 1)


def target_image(data, index):
    return data["images"][index].astype(np.float32) / 255.0


def clean_image_axes(axis):
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def save_figure(figure, path):
    figure.savefig(path, dpi=155, bbox_inches="tight", pad_inches=.16)
    plt.close(figure)


def reconstruction_panel(data, rows, indices, output, title, note, groups=None):
    if not indices:
        return
    errors = []
    for index in indices:
        target = target_image(data, index)
        errors.append([
            np.abs(data[method][index].astype(np.float32) - target).mean(0)
            for method in ("baseline", "dynamic")
        ])
    vmax = max(float(np.max(error)) for pair in errors for error in pair)
    vmax = max(vmax, 1e-6)
    figure, axes = plt.subplots(
        len(indices), 6, figsize=(13.6, 2.9 * len(indices) + .8), squeeze=False,
        layout="constrained",
    )
    for rank, index in enumerate(indices):
        row = rows[index]
        original = target_image(data, index)
        masked = np.where(data["masks"][index], .5, original)
        panels = [original, masked, data["baseline"][index], data["dynamic"][index]]
        titles = [
            f"原图 · {row['filename']}", "输入（75% patch 遮挡）",
            f"原版 · K=512\nMSE={row['baseline_mse']:.5f}",
            f"动态版 · K={row['gaussian_count']}\nMSE={row['dynamic_mse']:.5f}",
            "原版绝对误差", "动态版绝对误差",
        ]
        if groups is not None:
            titles[0] = f"{groups[rank]}\n{titles[0]}"
        for column, panel in enumerate(panels):
            axes[rank, column].imshow(rgb(panel))
        for column, error in enumerate(errors[rank], start=4):
            heat = axes[rank, column].imshow(error, cmap="magma", vmin=0, vmax=vmax)
        for column, axis in enumerate(axes[rank]):
            axis.set_title(titles[column], pad=5)
            clean_image_axes(axis)
    figure.colorbar(
        heat, ax=axes[:, 4:].ravel().tolist(), shrink=.65, pad=.02,
        label="平均通道绝对误差 |预测−原图|（共享色标；越亮误差越大）",
    )
    figure.suptitle(title, fontsize=14)
    figure.supxlabel(note, fontsize=9)
    save_figure(figure, output)


def intensity_panel(data, rows, indices, output, pair):
    rates = data["intensity"][indices]
    vmin, vmax = float(rates.min()), float(rates.max())
    if vmax <= vmin:
        vmax = vmin + 1e-6
    height, width = data["images"].shape[-2:]
    figure, axes = plt.subplots(
        len(indices), 4, figsize=(10.5, 2.9 * len(indices) + .8),
        squeeze=False, layout="constrained",
    )
    for rank, index in enumerate(indices):
        row = rows[index]
        image = rgb(target_image(data, index))
        axes[rank, 0].imshow(image)
        heat = axes[rank, 1].imshow(
            data["intensity"][index], cmap="viridis", vmin=vmin, vmax=vmax,
            interpolation="nearest", extent=(0, width, height, 0), aspect="equal",
        )
        dynamic = data["dynamic_centers"][index, :row["gaussian_count"]]
        baseline = data["baseline_centers"][index]
        for column, centers, color in [(2, dynamic, ORANGE), (3, baseline, BLUE)]:
            axes[rank, column].imshow(image)
            valid = np.isfinite(centers).all(1)
            axes[rank, column].scatter(
                centers[valid, 0], centers[valid, 1], s=5, c=color, alpha=.78,
                linewidths=.25, edgecolors="white",
            )
            axes[rank, column].set_xlim(0, width)
            axes[rank, column].set_ylim(height, 0)
        titles = [
            f"原图 · {row['filename']}", "生成强度 λ（8×8 单元）",
            f"动态版最终中心 · K={row['gaussian_count']}", "原版最终中心 · K=512",
        ]
        for column, axis in enumerate(axes[rank]):
            clean_image_axes(axis)
            axis.set_title(titles[column])
    figure.colorbar(
        heat, ax=axes[:, 1].ravel().tolist(), shrink=.65, pad=.02,
        label="单元积分生成率 λ（所有样本共享绝对色标）",
    )
    figure.suptitle(f"空间生成行为 · {pair} · 固定前 {len(indices)} 张验证图", fontsize=14)
    figure.supxlabel(
        "λ 描述 anchor 生成强度；中心图显示渲染前预测的最终位置。点不表示覆盖面积或不透明度；画幅外中心不显示。",
        fontsize=9,
    )
    save_figure(figure, output)


def metric_summary(rows):
    values = {key: np.array([row[key] for row in rows]) for key in (
        "baseline_mse", "dynamic_mse", "baseline_psnr", "dynamic_psnr",
        "baseline_masked_mse", "dynamic_masked_mse", "mse_delta", "gaussian_count",
    )}
    return values, {
        "samples": len(rows),
        "baseline_mse": float(values["baseline_mse"].mean()),
        "dynamic_mse": float(values["dynamic_mse"].mean()),
        "baseline_mean_per_image_psnr": float(values["baseline_psnr"].mean()),
        "dynamic_mean_per_image_psnr": float(values["dynamic_psnr"].mean()),
        "mean_gaussian_count": float(values["gaussian_count"].mean()),
        "count_reduction_percent_vs_512": float((1 - values["gaussian_count"].mean() / 512) * 100),
        "dynamic_better_images": int((values["mse_delta"] < 0).sum()),
        "baseline_better_images": int((values["mse_delta"] > 0).sum()),
        "equal_images": int((values["mse_delta"] == 0).sum()),
    }


def summary_panel(rows, output, pair):
    values, stats = metric_summary(rows)
    baseline, dynamic = values["baseline_mse"], values["dynamic_mse"]
    delta, count = values["mse_delta"], values["gaussian_count"]
    figure, axes = plt.subplots(2, 2, figsize=(11.3, 8.1), layout="constrained")
    point = axes[0, 0].scatter(baseline, dynamic, c=count, cmap="viridis", s=18, alpha=.72)
    upper = max(float(baseline.max()), float(dynamic.max())) * 1.04
    axes[0, 0].plot([0, upper], [0, upper], color=".45", linestyle="--", linewidth=1)
    axes[0, 0].set(xlim=(0, upper), ylim=(0, upper), xlabel="原版逐图 MSE", ylabel="动态版逐图 MSE",
                   title="同图、同掩码配对比较（虚线下方：动态版更好）")
    figure.colorbar(point, ax=axes[0, 0], label="动态版 Gaussian 数量 K", shrink=.8)
    axes[0, 1].hist(delta, bins=26, color=ORANGE, alpha=.8, edgecolor="white", linewidth=.5)
    axes[0, 1].axvline(0, color=".35", linestyle="--", linewidth=1)
    axes[0, 1].axvline(float(delta.mean()), color=BLUE, linewidth=1.5,
                       label=f"均值 {delta.mean():+.5f}")
    axes[0, 1].set(xlabel="ΔMSE = 动态版 − 原版（负值：动态版更好）", ylabel="图片数",
                   title=f"动态版更好 {stats['dynamic_better_images']}/{len(rows)} 张；原版更好 {stats['baseline_better_images']}/{len(rows)} 张")
    axes[0, 1].legend(frameon=False)
    axes[1, 0].hist(count, bins=22, color=ORANGE, alpha=.8, edgecolor="white", linewidth=.5)
    axes[1, 0].axvline(512, color=BLUE, linewidth=1.6, linestyle="--", label="原版固定 K=512")
    axes[1, 0].axvline(float(count.mean()), color=ORANGE, linewidth=1.6,
                       label=f"动态版均值 {count.mean():.1f}")
    axes[1, 0].set(xlabel="每张图的 Gaussian 数量 K", ylabel="图片数", title="动态生成数量的验证集分布")
    axes[1, 0].legend(frameon=False)
    magnitude = max(float(np.abs(delta).max()), 1e-7)
    point = axes[1, 1].scatter(
        count, dynamic, c=delta, cmap="coolwarm", s=20, alpha=.75,
        norm=colors.Normalize(vmin=-magnitude, vmax=magnitude),
    )
    axes[1, 1].set(xlabel="动态版 Gaussian 数量 K", ylabel="动态版逐图 MSE",
                   title="数量与重建误差（相关不代表数量的因果作用）")
    figure.colorbar(point, ax=axes[1, 1], label="ΔMSE（红：动态版误差更大）", shrink=.8)
    for axis in axes.ravel():
        axis.grid(alpha=.15)
        axis.tick_params(labelsize=8)
    figure.suptitle(
        f"原版与动态版 · {pair} · {len(rows)} 张配对验证图\n"
        f"MSE {baseline.mean():.6f} / {dynamic.mean():.6f}；动态版平均 K={count.mean():.1f}"
        f"（较 512 减少 {stats['count_reduction_percent_vs_512']:.1f}%）",
        fontsize=13,
    )
    figure.supxlabel(
        "验证集探索性比较，非独立测试集结论；动态版由原版两轮权重初始化，训练经历不同。",
        fontsize=9,
    )
    save_figure(figure, output)
    return stats


def balanced_indices(rows):
    selected, labels, selection = [], [], []
    for sign, label in [(-1, "动态版较好"), (1, "原版较好")]:
        candidates = [i for i, row in enumerate(rows) if row["mse_delta"] * sign > 0]
        candidates.sort(key=lambda index: rows[index]["mse_delta"])
        if len(candidates) <= 2:
            chosen = candidates
            quantiles = [None] * len(chosen)
        else:
            quantiles = [.25, .75]
            chosen = [candidates[int(round(q * (len(candidates) - 1)))] for q in quantiles]
        for index, quantile in zip(chosen, quantiles):
            selected.append(index)
            labels.append(f"{label} · Δ={rows[index]['mse_delta']:+.5f}")
            selection.append({
                "filename": rows[index]["filename"], "index": index,
                "side": label, "within_side_quantile": quantile,
                "mse_delta": rows[index]["mse_delta"],
            })
    return selected, labels, selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_ROOT / "last")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT / "figures")
    parser.add_argument("--pair", choices=("last", "best"), default="last")
    args = parser.parse_args()
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, visual_rows, data, summary = load_inputs(args.input_dir)
    if not visual_rows:
        raise ValueError("No visual samples")
    label = "50轮最终权重" if args.pair == "last" else "各自验证最优权重"
    fixed = list(range(min(4, len(visual_rows))))
    artifacts = {name: args.output_dir / f"{args.pair}_{name}.png" for name in (
        "reconstructions", "intensity_and_centers", "summary", "balanced_examples",
    )}
    reconstruction_panel(
        data, visual_rows, fixed, artifacts["reconstructions"],
        f"原版与动态版 · {label} · 固定前 {len(fixed)} 张验证图",
        "相同图片、相同输入掩码；MSE 越低越好。前4张按验证集顺序固定展示，未按效果挑选。",
    )
    intensity_panel(data, visual_rows, fixed, artifacts["intensity_and_centers"], label)
    stats = summary_panel(rows, artifacts["summary"], label)
    selected, labels, selection = balanced_indices(visual_rows)
    if selected:
        reconstruction_panel(
            data, visual_rows, selected, artifacts["balanced_examples"],
            f"补充样例 · {label} · 事后探索性选择",
            "按正负 ΔMSE 两组分别取组内25%与75%分位代表；不足2张则全部展示。非随机样例，不用于总体结论。",
            groups=labels,
        )
    manifest = {
        "pair": args.pair, "input_directory": str(args.input_dir.resolve()),
        "source_sha256": sha256(Path(__file__)),
        "inputs": {name: sha256(args.input_dir / name) for name in ("per_image.csv", "visual_data.npz")},
        "fixed_samples": [visual_rows[i]["filename"] for i in fixed],
        "balanced_selection_posthoc": selection,
        "balanced_selection_population": "visual_data.npz samples",
        "statistics_from_csv": stats,
        "evaluation_summary": summary,
        "notes": [
            "Displayed predictions are clipped to [0,1]; CSV metrics are evaluated before display clipping.",
            "Each reconstruction panel shares a common unclipped absolute-error color scale.",
            "Intensity panels share an absolute rate color scale, not per-image normalization.",
            "Gaussian center points do not describe opacity, scale, or footprint; out-of-frame centers are omitted.",
            "Variable-count warmstart history prevents interpreting this as a matched initialization ablation.",
        ],
        "artifacts": {key: str(path.resolve()) for key, path in artifacts.items() if path.exists()},
    }
    manifest_path = args.output_dir / f"{args.pair}_visualization_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"manifest": str(manifest_path), "statistics": stats, "artifacts": manifest["artifacts"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

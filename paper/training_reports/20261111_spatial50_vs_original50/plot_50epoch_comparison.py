#!/usr/bin/env python3
"""Freeze historical CSVs and compare the completed original/S1 50-epoch recipes.

This script uses CPU plotting only. It does not load models or reevaluate masks.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parent
STORE = Path("/projects/xts0030/public/cxx/gaussian_mae")
BASE = STORE / "runs/celeba_50ep_seed44_b32_v1"
SPATIAL = STORE / "experiments/spatial_s1_fixedlr1e4_20261109T121013114775955Z"
INITIAL = Path("/personal_fast_storage/GMAE/runs/celeba_2ep_seed44_b32_v1")
STEPS_PER_EPOCH = 5087
TERMINAL_STEP = 50 * STEPS_PER_EPOCH
TZ = timezone(timedelta(hours=8))
COLORS = {"original": "#2563a6", "spatial": "#dc7229"}
LABELS = {"original": "原始复现50轮", "spatial": "空间注意力S1 · 固定LR50轮"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def capture_csv(path, name):
    raw = path.read_bytes()
    raw = raw[:raw.rfind(b"\n") + 1]
    target = OUT / "data/comparison_snapshots" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    return rows, dict(source=str(path), snapshot=str(target.relative_to(OUT)),
        bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), rows=len(rows))


def number(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else None


def normalize(rows):
    groups = {"train": {}, "validation": {}}
    for row in rows:
        step = int(row["step"])
        if not 0 <= step <= TERMINAL_STEP:
            continue
        for kind, key in [("train", "train_mse"), ("validation", "val_mse")]:
            val = number(row, key)
            if val is not None:
                if not np.isfinite(val) or val < 0:
                    raise ValueError(f"Invalid {kind} MSE at {step}")
                count_key = "val_generated_count_mean" if kind == "validation" else "expected_count"
                groups[kind][step] = dict(step=step, epoch=step / STEPS_PER_EPOCH, mse=val,
                    learning_rate=number(row, "learning_rate"),
                    gaussian_count=number(row, count_key), timestamp=row.get("time"))
    return {key: [group[s] for s in sorted(group)] for key, group in groups.items()}


def smooth_by_steps(x, y, window=.5 * STEPS_PER_EPOCH):
    """Trailing piecewise-constant, interval-weighted mean of logged train MSE."""
    edges = np.r_[0., x]
    integrals = np.r_[0., np.cumsum(y * np.diff(edges))]
    left = np.maximum(0., x - window)
    before = np.interp(left, edges, integrals)
    return (integrals[1:] - before) / np.maximum(x - left, 1.)


def main():
    created = datetime.now(TZ)
    (OUT / "data").mkdir(exist_ok=True)
    early, meta_early = capture_csv(INITIAL / "metrics.csv", "original_0_to_2_epochs.csv")
    late, meta_late = capture_csv(BASE / "metrics.csv", "original_2_to_50_epochs.csv")
    spatial, meta_spatial = capture_csv(SPATIAL / "metrics.csv", "spatial_s1_0_to_50_epochs.csv")
    assert max(int(r["step"]) for r in early) == 2 * STEPS_PER_EPOCH
    assert min(int(r["step"]) for r in late) >= 2 * STEPS_PER_EPOCH
    series = {"original": normalize(early + late), "spatial": normalize(spatial)}
    receipts = {}
    stats = {}
    for key, run in [("original", BASE), ("spatial", SPATIAL)]:
        receipt = json.loads((run / "completion.json").read_text())
        assert receipt["status"] == "completed" and receipt["full_epochs_completed"] == 50
        assert receipt["step"] == TERMINAL_STEP and receipt["next_batch"] == 0
        assert digest(run / "last.pt") == receipt["checkpoint_sha256"]
        receipts[key] = receipt
        data = series[key]
        best = min(data["validation"], key=lambda r: r["mse"])
        final = data["validation"][-1]
        assert final["step"] == TERMINAL_STEP
        assert np.isclose(best["mse"], receipt["best_val_mse"], rtol=0, atol=1e-12)
        assert np.isclose(final["mse"], receipt["last_validation"]["full_image_mse"], rtol=0, atol=1e-12)
        stats[key] = dict(label=LABELS[key], best=best, final=final,
            training_points=len(data["train"]), validation_points=len(data["validation"]),
            completed_epochs=50, checkpoint_hash_verified=True,
            gaussian_count_at_best=512 if key == "original" else best["gaussian_count"])

    manifests = [json.loads((p / "manifest.json").read_text()) for p in [BASE, SPATIAL]]
    for name in ["partition_sha256", "train_names_sha256", "val_names_sha256", "train_count", "val_count"]:
        assert manifests[0][name] == manifests[1][name]
    deltas = {name: dict(absolute=stats["spatial"][name]["mse"] - stats["original"][name]["mse"],
        percent=(stats["spatial"][name]["mse"] / stats["original"][name]["mse"] - 1) * 100)
        for name in ["best", "final"]}
    fields = ["series", "kind", "step", "epoch", "mse", "learning_rate", "gaussian_count", "timestamp"]
    with (OUT / "data/comparison_50epoch_points.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key, groups in series.items():
            for kind, rows in groups.items():
                for row in rows:
                    value = dict(row, series=key, kind=kind)
                    if key == "original":
                        value.update(learning_rate=1e-4, gaussian_count=512)
                    w.writerow(value)
    summary = dict(created_at=created.isoformat(), metric="historical full-image RGB validation MSE",
        comparison_kind="historical_recipe_comparison_not_common_mask_reevaluation",
        stats=stats, spatial_minus_original=deltas, inputs=[meta_early, meta_late, meta_spatial],
        dataset=dict(train_count=162770, validation_count=256, test_used=False,
            identical_train_and_validation_filename_hashes=True, same_val_seed=1044),
        validation_masks="Per-image identity has not been verified across physical batch sizes; no models reevaluated.",
        smoothing="Training: trailing 0.5 epoch, interval weighted. Validation: original points, no smoothing.",
        config_differences=dict(original=dict(lr=1e-4, warmup=0, physical_batch=32, accumulation=1,
            adamw_betas=[.9,.999], weight_decay=.01, gaussians=512, loss="full-image reconstruction MSE"),
            spatial=dict(lr=1e-4, warmup=0, physical_batch=4, accumulation=8,
                adamw_betas=[.9,.95], weight_decay=.05, gaussians="dynamic, max 1024",
                loss="full-image MSE + count REINFORCE + expected count cost")))
    (OUT / "comparison_50epoch_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    font = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": ["DejaVu Sans", font_manager.FontProperties(fname=str(font)).get_name()],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False, "font.size": 10, "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2))
    fig.subplots_adjust(left=.08, right=.975, bottom=.17, top=.84, hspace=.34, wspace=.23)
    fig.suptitle("50轮训练对比：原始复现与空间注意力S1", fontsize=18, x=.08, ha="left", y=.974)
    fig.text(.08, .928, "相同训练与验证名单 · 历史验证日志 · 两者固定学习率 1e-4 · 未统一逐图遮挡重新评估", color="#475569", fontsize=11)
    fig.text(.08, .885, f"最佳MSE：原始 {stats['original']['best']['mse']:.6f}  |  空间S1 {stats['spatial']['best']['mse']:.6f}"
        f"（空间版高 {deltas['best']['percent']:.2f}%）", color="#25364b", fontsize=12)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.22, linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("累计训练轮数（step / 5087）")
        ax.set_xlim(0, 50)
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    for key, groups in series.items():
        color = COLORS[key]
        label = LABELS[key]
        vx = np.array([r["epoch"] for r in groups["validation"]])
        vy = np.array([r["mse"] for r in groups["validation"]])
        for ax in axes[0]:
            ax.plot(vx, vy, color=color, lw=1.45, marker=".", ms=2.2, label=label)
            best = stats[key]["best"]
            ax.scatter(best["epoch"], best["mse"], marker="*", s=105, color=color, edgecolor="white", linewidth=.5, zorder=5)
        tx = np.array([r["step"] for r in groups["train"]], dtype=float)
        ty = np.array([r["mse"] for r in groups["train"]])
        axes[1, 0].plot(tx / STEPS_PER_EPOCH, ty, color=color, alpha=.12, lw=.5, rasterized=True)
        axes[1, 0].plot(tx / STEPS_PER_EPOCH, smooth_by_steps(tx, ty), color=color, lw=1.8, label=label)
        counts = np.array([512 if key == "original" else r["gaussian_count"] for r in groups["validation"]])
        axes[1, 1].plot(vx, counts, color=color, lw=1.5,
            label="原始：固定512个（配置值）" if key == "original" else "空间S1：验证集平均生成数量")
    axes[0, 0].set(title="① 验证MSE：完整0—50轮", ylabel="全图RGB MSE（对数轴；越低越好）", yscale="log")
    axes[0, 1].set(title="② 验证MSE：后40轮放大", ylabel="全图RGB MSE（越低越好）", xlim=(10, 50))
    zoom = [r["mse"] for g in series.values() for r in g["validation"] if r["epoch"] >= 10]
    axes[0, 1].set_ylim(min(zoom) * .95, max(zoom) * 1.04)
    axes[1, 0].set(title="③ 训练重建MSE：原值与0.5轮平滑", ylabel="训练重建MSE（对数轴）", yscale="log")
    axes[1, 1].set(title="④ 验证时每图生成高斯数量", ylabel="高斯数 / 图")
    for ax in axes.flat:
        ax.legend(fontsize=8.8, frameon=False, loc="best")
    fig.text(.08, .105, "原始复现：batch32，AdamW(0.9, 0.999)，weight decay 0.01，固定512个高斯。", fontsize=10, color="#475569")
    fig.text(.08, .073, "空间S1：batch4 × 累积8，AdamW(0.9, 0.95)，weight decay 0.05，动态数量与额外数量损失。", fontsize=10, color="#475569")
    fig.text(.08, .035, "原始前2轮与后48轮按真实日志拼接；验证点未平滑；星号为各自历史最佳。图为训练配方比较，不能单独归因于空间注意力。", fontsize=9, color="#64748b")
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"spatial50_vs_original50_comparison.{extension}", dpi=180)
    plt.close(fig)
    print(json.dumps(dict(output=str(OUT), best_mse={k:v["best"]["mse"] for k,v in stats.items()},
        spatial_higher_percent=deltas["best"]["percent"], checkpoint_hashes_verified=True), ensure_ascii=False))


if __name__ == "__main__":
    main()

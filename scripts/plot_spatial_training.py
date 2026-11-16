#!/usr/bin/env python3
"""Export a frozen view of an active spatial-stage log without importing CUDA."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


def trailing(values, width):
    values = np.asarray(values, dtype=float)
    total = np.r_[0., np.cumsum(values)]
    indices = np.arange(len(values))
    first = np.maximum(0, indices + 1 - width)
    return (total[indices + 1] - total[first]) / (indices + 1 - first)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--stage", choices=["s1", "s2"], default="s1")
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    session = args.session.resolve()
    stage = session / args.stage
    config = json.loads((stage / "config.json").read_text())
    # Read once and exclude only an incomplete final line from a concurrent append.
    raw = (stage / "events.jsonl").read_bytes()
    end = raw.rfind(b"\n") + 1
    raw = raw[:end]
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    training = [row for row in events if row.get("event") == "train"]
    validation = [row for row in events if row.get("event") == "validation"]
    if not training or not validation:
        raise SystemExit("Training and validation events are both required")
    for group in [training, validation]:
        if any(b["step"] <= a["step"] for a, b in zip(group, group[1:])):
            raise ValueError("Expected strictly increasing step histories")
    args.outdir.mkdir(parents=True, exist_ok=False)
    (args.outdir / "events_snapshot.jsonl").write_bytes(raw)
    fields = sorted(set().union(*(row.keys() for row in training + validation)))
    with (args.outdir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(training + validation, key=lambda row: (row["step"], row["event"])))

    font = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": [font_manager.FontProperties(fname=str(font)).get_name(), "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 10, "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "none", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
    blue, orange, green, grey = "#2465A6", "#D36B2E", "#188069", "#8290A0"
    tx = np.array([r["step"] for r in training], dtype=float)
    vx = np.array([r["step"] for r in validation], dtype=float)
    mse = np.array([r["train_mse"] for r in training])
    vmse = np.array([r["full_image_mse"] for r in validation])
    counts = np.array([r["expected_count"] for r in training])
    vcounts = np.array([r["expected_count"] for r in validation])
    objective = np.array([r["objective"] for r in training])
    if not all(np.isfinite(x).all() for x in [tx, vx, mse, vmse, counts, vcounts, objective]):
        raise ValueError("Nonfinite plotted metric; inspect the log before plotting")
    best = validation[int(np.argmin(vmse))]
    latest = validation[-1]
    steps_per_epoch = config["steps_per_epoch"]
    warmup_step = config["warmup_epochs"] * steps_per_epoch
    created = datetime.now(timezone(timedelta(hours=8)))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.3))
    fig.subplots_adjust(left=.075, right=.975, top=.82, bottom=.145, hspace=.42, wspace=.22)
    fig.suptitle(f"{args.stage.upper()} 训练曲线 · {config['model_stage']}", x=.075, y=.975,
                 ha="left", fontsize=20, color="#1C2D3E")
    fig.text(.075, .919,
        f"日志截至 {datetime.fromisoformat(training[-1]['logged_at']).astimezone(created.tzinfo):%m月%d日 %H:%M}（北京时间）"
        f"  |  {int(tx[-1]):,} / {config['epochs'] * steps_per_epoch:,} 步"
        f"  |  {tx[-1] / steps_per_epoch:.2f} / {config['epochs']} 轮", color="#45576A", fontsize=11)
    fig.text(.075, .877,
        f"初始验证 MSE  {validation[0]['full_image_mse']:.5f}     "
        f"最佳  {best['full_image_mse']:.5f}（{best['step']:,} 步）     "
        f"最近  {latest['full_image_mse']:.5f}（{latest['step']:,} 步）", fontsize=11, color="#1C2D3E")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5EAF0", linewidth=.75)
        ax.set_xlim(0, tx[-1] * 1.025)
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}"))
        ax.set_xlabel("优化器更新步数（千步）")
        if warmup_step <= tx[-1]:
            ax.axvline(warmup_step, color="#A2ADBA", linestyle=":", linewidth=1.1)
        ax.tick_params(colors="#526171")
    ax = axes[0, 0]
    ax.set_title("① 训练重建误差（越低越好）", loc="left", pad=13)
    ax.plot(tx, mse, color=blue, alpha=.23, linewidth=.7, label="日志原值（通常为最近20步均值）")
    ax.plot(tx, trailing(mse, 20), color=blue, linewidth=1.9, label="后向20个日志点均值（约400步）")
    ax.set_ylabel("全图 RGB MSE")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)

    ax = axes[0, 1]
    ax.set_title("② 固定验证集重建误差（原始点）", loc="left", pad=13)
    ax.plot(vx, vmse, "o-", color=orange, markersize=3.2, linewidth=1.35, label="256张固定验证图")
    ax.axhline(vmse[0], color=grey, linestyle="--", linewidth=1, label="S1 初始验证值")
    ax.scatter([best["step"]], [best["full_image_mse"]], s=120, marker="*", color=green, zorder=5)
    ax.annotate(f"最佳 {best['full_image_mse']:.5f}",
        (best["step"], best["full_image_mse"]), xytext=(tx[-1] * .22, best["full_image_mse"] + .00020),
        arrowprops=dict(arrowstyle="-", color=green), color=green, fontsize=9)
    ax.scatter([latest["step"]], [latest["full_image_mse"]], s=40, color=orange, edgecolors="white", zorder=5)
    ax.set_ylabel("全图 RGB MSE")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)

    ax = axes[1, 0]
    ax.set_title("③ 每图期望高斯数量", loc="left", pad=13)
    ax.plot(tx, counts, color=blue, alpha=.2, linewidth=.6, label="训练：单次更新原值")
    ax.plot(tx, trailing(counts, 20), color=blue, linewidth=1.7, label="训练：后向20点均值")
    ax.plot(vx, vcounts, "o-", color=orange, markersize=3, linewidth=1.2, label="固定验证集均值")
    ax.set_ylabel("高斯数量（个 / 图）")
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)

    ax = axes[1, 1]
    ax.set_title("④ 总训练目标（含 REINFORCE 项）", loc="left", pad=13)
    ax.plot(tx, objective, color=blue, alpha=.4, linewidth=.7, label="每次记录的更新目标（完整保留）")
    ax.axhline(0, color=grey, linewidth=.8)
    ax.set_yscale("symlog", linthresh=.03, linscale=1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_ylabel("训练目标（对称对数刻度）")
    max_idx = int(np.argmax(objective))
    ax.annotate(f"尖峰 {objective[max_idx]:.3f}", (tx[max_idx], objective[max_idx]),
        xytext=(-85, -4), textcoords="offset points", color="#78463C", fontsize=9,
        arrowprops=dict(arrowstyle="-", color="#78463C"))
    ax.legend(loc="lower left", fontsize=8.3, frameon=False)
    fig.text(.075, .075,
        f"数据：官方训练集 {json.loads((stage / 'manifest.json').read_text())['train_count']:,} 图；"
        f"有效 batch {config['effective_batch_size']}（microbatch {config['batch_size']} × 累积 {config['gradient_accumulation']}）；"
        f"每轮 {steps_per_epoch:,} 次更新；虚线为 {config['warmup_epochs']:g} 轮 warmup 结束。",
        fontsize=9, color="#526171")
    fig.text(.075, .038,
        "验证使用固定遮挡与确定性数量分配；验证点未平滑。总训练目标可为负，不等同于重建 MSE。"
        "当前仅 S1，后续阶段尚未纳入此图。", fontsize=9, color="#526171")
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(args.outdir / f"{args.stage}_training_curves.{extension}", dpi=180)
    plt.close(fig)
    summary = dict(session=str(session), stage=args.stage, created_at=created.isoformat(),
        log_snapshot_sha256=hashlib.sha256(raw).hexdigest(), included_log_bytes=len(raw),
        training_points=len(training), validation_points=len(validation), latest_train=training[-1],
        initial_validation=validation[0], best_validation=best, latest_validation=latest,
        steps_per_epoch=steps_per_epoch, requested_epochs=config["epochs"],
        smoothing="trailing unweighted mean of 20 logged training points; validation unsmoothed",
        objective_scale="symlog, linear threshold 0.03; no outlier filtering or clipping",
        metric_semantics=dict(train_mse="sample-weighted mean since previous log, normally 20 optimizer updates",
            objective="last optimizer group only, MSE plus REINFORCE plus expected-count cost",
            training_expected_count="last optimizer group only",
            validation="fixed 256 official validation images, fixed masks, deterministic allocation"),
        artifacts=[f"{args.stage}_training_curves.{ext}" for ext in ["png", "pdf", "svg"]] + ["metrics.csv", "events_snapshot.jsonl"])
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(dict(outdir=str(args.outdir), training_points=len(training), validation_points=len(validation),
        last_step=int(tx[-1]), best_val=best["full_image_mse"], latest_val=latest["full_image_mse"]), indent=2))


if __name__ == "__main__":
    main()

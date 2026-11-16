#!/usr/bin/env python3
"""Export the completed original GMAE history; read logs only, no model loading."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

OUT = Path(__file__).resolve().parent
RUN = Path("/projects/xts0030/public/cxx/gaussian_mae/experiments/"
           "paper_recipe_200ep_20261107/baseline_200ep_seed44_b32")
config = json.loads((RUN / "config.json").read_text())
completion = json.loads((RUN / "completion.json").read_text())
raw = (RUN / "events.jsonl").read_bytes()
events = [json.loads(line) for line in raw.splitlines() if line.strip()]
train = [row for row in events if row.get("event") == "train"]
validation = [row for row in events if row.get("event") == "validation"]
spe = config["steps_per_epoch"]
total_steps = spe * config["epochs"]
assert completion["status"] == "completed"
assert completion["step"] == total_steps == train[-1]["step"] == validation[-1]["step"]
assert completion["full_epochs_completed"] == config["epochs"] == 200
assert completion["next_batch"] == 0
for rows, key in [(train, "train_mse"), (validation, "full_image_mse")]:
    assert all(np.isfinite(row[key]) and row[key] > 0 for row in rows)
    assert all(a["step"] < b["step"] for a, b in zip(rows, rows[1:]))
best = min(validation, key=lambda row: row["full_image_mse"])
assert best["full_image_mse"] == completion["best_val_mse"]
assert validation[-1]["full_image_mse"] == completion["last_validation"]["full_image_mse"]

fields = ["event", "logged_at", "step", "epoch_fraction", "learning_rate", "train_mse", "full_image_mse"]
with (OUT / "baseline_200ep_metrics.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in sorted(train + validation, key=lambda row: (row["step"], row["event"])):
        writer.writerow(dict(row, epoch_fraction=row["step"] / spe))

font = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
font_manager.fontManager.addfont(font)
plt.rcParams.update({
    "font.family": [font_manager.FontProperties(fname=font).get_name(), "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none",
})
tx = np.array([row["step"] / spe for row in train])
ty = np.array([row["train_mse"] for row in train])
vx = np.array([row["step"] / spe for row in validation])
vy = np.array([row["full_image_mse"] for row in validation])
lr = np.array([row["learning_rate"] for row in train])
best_x, best_y = best["step"] / spe, best["full_image_mse"]
ends = np.arange(1, len(ty) + 1)
starts = np.maximum(0, ends - 10)
sums = np.r_[0., np.cumsum(ty)]
trend = (sums[ends] - sums[starts]) / (ends - starts)

blue, orange, green = "#2563A6", "#D66A28", "#087E62"
fig = plt.figure(figsize=(14, 8.8))
gs = fig.add_gridspec(2, 2, height_ratios=[3.4, 1.1],
                      left=.085, right=.97, bottom=.145, top=.775,
                      wspace=.25, hspace=.62)
full = fig.add_subplot(gs[0, 0])
late = fig.add_subplot(gs[0, 1])
learning = fig.add_subplot(gs[1, :])
fig.suptitle("原版 GMAE：完整 200 轮训练曲线", x=.085, y=.97,
             ha="left", fontsize=23, color="#203449")
fig.text(.085, .921, "CelebA  |  batch 32  |  seed 44  |  BF16  |  mask 75%  |  全图 RGB MSE，越低越好",
         fontsize=11, color="#4B5D70")
fig.legend(handles=[
    Line2D([], [], color=blue, alpha=.30, lw=1, label="训练 MSE：日志窗口均值"),
    Line2D([], [], color=blue, lw=1.7, label="训练趋势：后向10个日志点均值"),
    Line2D([], [], color=orange, lw=1.5, label="验证 MSE：未平滑"),
    Line2D([], [], color=green, marker="*", lw=0, markersize=12, label="最佳验证"),
], loc="upper left", bbox_to_anchor=(.075, .894), ncol=4, frameon=False, fontsize=10)
fig.text(.085, .823, f"最佳验证：{best_y:.8f}（{best_x:.2f} 轮）     最终验证：{vy[-1]:.8f}（200 轮）",
         fontsize=12, color="#203449", weight="bold")

for ax, lower in [(full, 0), (late, 150)]:
    ax.plot(tx, ty, color=blue, lw=.6, alpha=.24, rasterized=True)
    ax.plot(tx, trend, color=blue, lw=1.5)
    ax.plot(vx, vy, color=orange, lw=1.2)
    ax.scatter([best_x], [best_y], color=green, marker="*", s=135, zorder=6)
    ax.scatter([200], [vy[-1]], color=orange, s=30, edgecolors="white", zorder=6, clip_on=False)
    ax.set_xlim(lower, 200)
    ax.set_xlabel("训练轮数（step / 5,087）", labelpad=7)
    ax.set_ylabel("全图 RGB MSE")
    ax.grid(axis="y", which="major", color="#E0E7EE", lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#526477")
full.set_title("全程：纵轴采用对数刻度", loc="left", pad=12, fontsize=12)
full.set_yscale("log")
full.set_yticks([.005, .01, .02, .05, .1])
full.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
full.yaxis.set_minor_formatter(NullFormatter())
full.axvspan(0, config["warmup_epochs"], color="#64748B", alpha=.08)
full.axvline(config["warmup_epochs"], color="#64748B", ls="--", lw=.8)
full.text(22, .063, "20轮预热结束", color="#64748B", fontsize=9)
late.set_title("最后50轮：纵轴放大，保留原始波动", loc="left", pad=12, fontsize=12)
visible = np.r_[ty[tx >= 150], vy[vx >= 150]]
span = np.ptp(visible)
late.set_ylim(visible.min() - .09 * span, visible.max() + .09 * span)
late.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.5f}"))
late.annotate(f"最佳 {best_y:.6f}\n{best_x:.2f} 轮", xy=(best_x, best_y),
              xytext=(172, visible.max() - .1 * span), color=green,
              fontsize=10, arrowprops=dict(arrowstyle="->", color=green, lw=1),
              bbox=dict(facecolor="white", edgecolor="none", alpha=.9))

learning.plot(tx, lr, color="#6554A4", lw=1.6)
learning.axvspan(0, config["warmup_epochs"], color="#64748B", alpha=.08)
learning.axvline(config["warmup_epochs"], color="#64748B", ls="--", lw=.8)
learning.set_xlim(0, 200)
learning.set_ylim(-.000003, .00011)
learning.set_yticks([0, .00005, .0001], labels=["0", "5e-5", "1e-4"])
learning.set_xlabel("训练轮数（epoch）")
learning.set_ylabel("学习率")
learning.set_title("学习率：20轮线性预热至 1e-4，随后余弦衰减至 0", loc="left", fontsize=11, pad=9)
learning.grid(axis="y", color="#E0E7EE", lw=.7)
learning.set_axisbelow(True)
fig.text(.085, .067,
         "训练日志通常为连续100步按图像数加权的均值；深蓝趋势仅用于展示。验证使用固定256张官方验证图。",
         fontsize=9, color="#526477")
fig.text(.085, .036,
         "训练已完成：1,017,400次更新。曲线从原始日志导出；未加载模型、未使用 GPU。",
         fontsize=9, color="#526477")
for extension in ["png", "pdf", "svg"]:
    fig.savefig(OUT / f"baseline_200ep_training_curves.{extension}", dpi=160)
plt.close(fig)
summary = dict(
    exported_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
    run=str(RUN), event_log_sha256=hashlib.sha256(raw).hexdigest(),
    completion=completion, train_points=len(train), validation_points=len(validation),
    best_validation=best, best_epoch_fraction=best_x,
    final_validation=validation[-1], epoch_axis="step / steps_per_epoch",
    train_log_definition="Image-weighted MSE since the previous train log, usually 100 updates",
    displayed_training_trend="Trailing unweighted average of 10 train log points",
    validation_smoothing="none",
    milestone_validation=[row for row in validation if row["step"] in
                          [20 * spe, 50 * spe, 100 * spe, 150 * spe, 200 * spe]],
)
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
print(json.dumps(dict(output=str(OUT), train_points=len(train), validation_points=len(validation),
                     best_mse=best_y, best_epoch=best_x, final_mse=vy[-1]), ensure_ascii=False))

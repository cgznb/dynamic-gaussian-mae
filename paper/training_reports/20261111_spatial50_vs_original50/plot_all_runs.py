#!/usr/bin/env python3
"""Freeze existing GMAE CSV logs and export training curves without CUDA."""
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
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, LogLocator, FuncFormatter, NullFormatter
import numpy as np


OUT = Path(__file__).resolve().parent
EXP = Path("/projects/xts0030/public/cxx/gaussian_mae/experiments")
BASELINE2 = Path("/personal_fast_storage/GMAE/runs/celeba_2ep_seed44_b32_v1")
BASELINE50 = Path("/projects/xts0030/public/cxx/gaussian_mae/runs/celeba_50ep_seed44_b32_v1")
FIXED = EXP / "spatial_s1_fixedlr1e4_20261109T121013114775955Z"
STAGED = EXP / "spatial_scratch_gpu0_20261109T092815"
NEW = EXP / "spatial_2gpu_patience10_20261110_foreground_retry1"
STEPS_PER_EPOCH = 5087
BLUE, ORANGE, GREEN, GREY = "#2563A6", "#CF662D", "#17806C", "#6C7B8B"
TZ = timezone(timedelta(hours=8))


SERIES = [
    dict(id="original50", title="原始复现 · 50轮", short="原始复现50轮", paths=[BASELINE2, BASELINE50],
         epochs=50, fixed_count=512, fixed_lr=1e-4,
         note="原始前2轮与后48轮日志拼接；固定512个高斯；横轴为累计轮数。"),
    dict(id="spatial_fixed50", title="空间S1 · 固定LR · 50轮", short="空间S1固定LR50轮", paths=[FIXED],
         epochs=50, note="独立已完成的50轮S1；固定学习率1e-4。"),
    dict(id="dynamic_no_warmup", title="动态高斯 · 无warmup", short="无warmup动态高斯", paths=[EXP / "dynamic32_no_warmup_seed44_20261109"],
         epochs=200, note="原动态数量模型；余弦学习率；曲线截至日志快照。"),
    dict(id="old_staged_s1", title="原分阶段版 · S1", short="原分阶段S1", paths=[STAGED / "s1"],
         epochs=50, note="原分阶段方案中的S1，50轮；5轮warmup后余弦下降。"),
    dict(id="old_staged_s2", title="原分阶段版 · S2", short="原分阶段S2", paths=[STAGED / "s2"],
         epochs=50, note="S2从S1最佳权重初始化；横轴仅计S2自身的轮数。"),
    dict(id="joint_s123", title="S1/S2/S3 · 全联合", short="S123全联合", paths=[EXP / "joint_s123_gpu0_200ep_seed44_20261110_retry1/training"],
         epochs=200, note="训练线为基础重建MSE；验证线为控制器追加后的纯重建MSE，不含数量成本。"),
    dict(id="new_a_s1_continuation", title="新双卡A · S1续训", short="新A的S1续训", paths=[FIXED, NEW / "a_s1_continue_s2_s3/s1_continue"],
         epochs=200, continuation_epoch=50,
         note="0—50轮继承原固定LR S1日志，虚线后为续训；横轴为总累计轮数。"),
    dict(id="new_b_joint_s12", title="新双卡B · S1+S2联合", short="新B的S12联合", paths=[NEW / "b_joint_s12_s3/joint_s12"],
         epochs=200, note="两个空间读取器从头联合训练；S3尚未开始，未生成后续阶段曲线。"),
]


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def number(row, key):
    value = row.get(key, "")
    if value in ("", None):
        return None
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite {key} in source CSV")
    return value


def style():
    font = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": [font_manager.FontProperties(fname=str(font)).get_name(), "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#AAB5C0", "text.color": "#203447", "axes.labelcolor": "#42576B",
        "xtick.color": "#53697A", "ytick.color": "#53697A"})


class SnapshotReader:
    def __init__(self):
        self.cache = {}
        self.directory = OUT / "data/curves/raw"
        self.directory.mkdir(parents=True, exist_ok=True)

    def read(self, path):
        path = path.resolve()
        if path in self.cache:
            return self.cache[path]
        raw = path.read_bytes()
        end = raw.rfind(b"\n") + 1
        if end <= 0:
            raise ValueError(f"No complete CSV rows: {path}")
        complete = raw[:end]
        digest = hashlib.sha256(complete).hexdigest()
        key = f"{len(self.cache)+1:02d}_{path.parent.name}_{digest[:10]}.csv"
        snapshot = self.directory / key
        snapshot.write_bytes(complete)
        rows = list(csv.DictReader(io.StringIO(complete.decode("utf-8"))))
        record = dict(source=str(path), snapshot=str(snapshot.relative_to(OUT)), sha256=digest,
            snapshot_bytes=len(complete), trailing_incomplete_bytes=len(raw) - end,
            rows=len(rows), frozen_at=datetime.now(TZ).isoformat())
        self.cache[path] = rows, record
        return rows, record


def extract(series, reader):
    events = {}
    inputs = []
    for directory in series["paths"]:
        rows, receipt = reader.read(directory / "metrics.csv")
        inputs.append(receipt)
        for row in rows:
            step = int(row["step"])
            if series["id"] == "original50" and step > 50 * STEPS_PER_EPOCH:
                continue
            for event, field in (("train", "train_mse"), ("validation", "val_mse")):
                mse = number(row, field)
                if mse is None:
                    continue
                lr = number(row, "learning_rate")
                lr_source = "logged"
                if lr is None and "fixed_lr" in series:
                    lr = series["fixed_lr"]
                    lr_source = "derived_from_fixed_run_configuration"
                if event == "validation":
                    count = number(row, "val_generated_count_mean")
                    count_kind = "deterministic_generated_count_mean"
                else:
                    count = number(row, "expected_count")
                    count_kind = "conditional_expected_count"
                if count is None:
                    count = number(row, "expected_count")
                    count_kind = "conditional_expected_count"
                if count is None and "fixed_count" in series:
                    count = series["fixed_count"]
                    count_kind = "derived_from_fixed_512_gaussian_configuration"
                record = dict(event=event, step=step, epoch=step / STEPS_PER_EPOCH,
                    train_mse=mse if event == "train" else None,
                    val_mse=mse if event == "validation" else None,
                    learning_rate=lr, learning_rate_source=lr_source if lr is not None else "unavailable",
                    gaussian_count=count, gaussian_count_semantics=count_kind if count is not None else "unavailable",
                    objective=number(row, "objective") if event == "train" else None,
                    gain_loss=number(row, "gain_loss") if event == "train" else None,
                    time=row.get("time"), source=str(directory / "metrics.csv"))
                events[event, step] = record
    records = sorted(events.values(), key=lambda x: (x["step"], x["event"]))
    train = [r for r in records if r["event"] == "train"]
    val = [r for r in records if r["event"] == "validation"]
    if not train or not val:
        raise ValueError(f"Both training and validation data required: {series['id']}")
    for group in (train, val):
        assert all(b["step"] > a["step"] for a, b in zip(group, group[1:]))
    best = min(val, key=lambda x: x["val_mse"])
    latest = val[-1]
    fields = list(records[0])
    target = OUT / "data/curves" / (series["id"] + ".csv")
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    summary = dict(id=series["id"], title=series["title"], note=series["note"],
        planned_epochs=series["epochs"], steps_per_epoch=STEPS_PER_EPOCH,
        min_step=min(r["step"] for r in records), max_step=max(r["step"] for r in records),
        latest_epoch=max(r["epoch"] for r in records), training_points=len(train), validation_points=len(val),
        best_validation_mse=best["val_mse"], best_validation_step=best["step"],
        latest_validation_mse=latest["val_mse"], latest_validation_step=latest["step"],
        latest_train_time=train[-1]["time"], latest_validation_time=latest["time"],
        inputs=inputs, normalized_csv=str(target.relative_to(OUT)),
        smoothing="trailing 1-epoch window of logged training MSE points, unweighted; validation raw and unsmoothed",
        validation_metric="full-image RGB MSE; joint S123 uses post-controller reconstruction MSE, excluding count cost")
    return dict(series=series, train=train, val=val, summary=summary)


def array(records, key):
    return np.array([r[key] for r in records], dtype=float)


def trailing_epoch(train):
    x, y = array(train, "epoch"), array(train, "train_mse")
    sums = np.r_[0., np.cumsum(y)]
    left = np.searchsorted(x, x - 1., side="left")
    end = np.arange(len(y)) + 1
    return (sums[end] - sums[left]) / (end - left)


def base_axis(ax, xmax, *, log=False):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E3EAF0", linewidth=.7)
    ax.set_xlim(0, max(.2, xmax) * 1.025)
    ax.set_xlabel("已训练 epoch（当前阶段）")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    if log:
        log_y(ax)


def log_y(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=8))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def continuation(ax, series):
    if "continuation_epoch" in series:
        ax.axvline(series["continuation_epoch"], color="#8B72B2", linestyle="--", linewidth=1)
        ax.set_xlabel("累计训练 epoch（虚线=续训起点50轮）")


def train_lines(ax, run, *, label=True, alpha=.2):
    tx = array(run["train"], "epoch")
    ax.plot(tx, array(run["train"], "train_mse"), color=BLUE, alpha=alpha, linewidth=.55,
        label="训练MSE原值" if label else None)
    ax.plot(tx, trailing_epoch(run["train"]), color=BLUE, linewidth=1.55,
        label="训练MSE（后向1轮均值）" if label else None)


def val_lines(ax, run, *, label=True, show_best=True):
    vx, vy = array(run["val"], "epoch"), array(run["val"], "val_mse")
    ax.plot(vx, vy, color=ORANGE, linewidth=1.3, marker="o", markersize=1.7,
        label="验证MSE（未平滑）" if label else None)
    if show_best:
        best = min(run["val"], key=lambda r: r["val_mse"])
        ax.scatter(best["epoch"], best["val_mse"], s=75, marker="*", color=GREEN,
            edgecolors="white", linewidth=.4, zorder=5)


def save_figure(fig, stem, dpi=180):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=dpi)


def overview(runs, snapshot_time):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10.3))
    fig.subplots_adjust(left=.055, right=.985, bottom=.125, top=.86, hspace=.4, wspace=.29)
    fig.suptitle("全部实验训练曲线 · 已运行的8个阶段", x=.055, y=.965, ha="left", fontsize=21)
    fig.text(.055, .918, f"日志快照：{snapshot_time:%Y年%m月%d日 %H:%M:%S}（北京时间）   |   各图横轴只展示实际已训练进度", fontsize=11, color="#53697A")
    for i, (ax, run) in enumerate(zip(axes.flat, runs), start=1):
        s, d = run["series"], run["summary"]
        base_axis(ax, d["latest_epoch"], log=True)
        train_lines(ax, run, label=i == 1)
        val_lines(ax, run, label=i == 1)
        continuation(ax, s)
        ax.set_title(f"{i}. {s['title']}\n{d['latest_epoch']:.2f} / {s['epochs']}轮 · 最佳验证 {d['best_validation_mse']:.6f}", loc="left", pad=11, fontsize=11)
        ax.set_ylabel("全图RGB MSE（对数刻度）")
        if i == 1:
            ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.text(.055, .065,
        "蓝色淡线为日志原训练MSE，蓝色实线为后向1轮窗口均值；橙线为原始验证点；绿星标记该曲线最低验证MSE。",
        fontsize=10, color="#53697A")
    fig.text(.055, .032,
        "原始复现50轮由前2轮+后48轮拼接；新A前50轮继承已完成S1。S123验证含控制器追加；不同配方/阶段的曲线不构成单因素消融。",
        fontsize=10, color="#53697A")
    save_figure(fig, "all_runs_training_curves")
    plt.close(fig)


def detail(run, snapshot_time):
    s, d = run["series"], run["summary"]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4))
    fig.subplots_adjust(left=.085, right=.975, bottom=.14, top=.81, hspace=.42, wspace=.25)
    fig.suptitle(s["title"], x=.085, y=.97, ha="left", fontsize=21)
    fig.text(.085, .919,
        f"日志快照 {snapshot_time:%Y-%m-%d %H:%M:%S}（北京时间）   |   {d['max_step']:,}步，{d['latest_epoch']:.2f}/{s['epochs']}轮",
        fontsize=11, color="#53697A")
    fig.text(.085, .872,
        f"最低验证MSE {d['best_validation_mse']:.8f}（第{d['best_validation_step']/STEPS_PER_EPOCH:.2f}轮）"
        f"    最近验证 {d['latest_validation_mse']:.8f}", fontsize=11)
    for ax in axes.flat:
        base_axis(ax, d["latest_epoch"])
        continuation(ax, s)
    ax = axes[0, 0]
    train_lines(ax, run)
    log_y(ax)
    ax.set_title("① 训练重建误差", loc="left", pad=12)
    ax.set_ylabel("全图RGB MSE（对数刻度）")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 1]
    val_lines(ax, run)
    log_y(ax)
    ax.set_title("② 固定256图验证误差", loc="left", pad=12)
    ax.set_ylabel("全图RGB MSE（对数刻度）")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 0]
    lr_records = [r for r in run["train"] if r["learning_rate"] is not None]
    ax.plot(array(lr_records, "epoch"), array(lr_records, "learning_rate"), color="#7464A7", linewidth=1.8)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e-4:g}"))
    ax.set_ylabel("学习率（单位 1e-4）")
    ax.set_title("③ 学习率" + ("（由固定配置补充）" if "fixed_lr" in s else "（日志原值）"), loc="left", pad=12)
    ax = axes[1, 1]
    for records, color, label in [(run["train"], BLUE, "训练条件期望数量"), (run["val"], ORANGE, "验证生成数量均值")]:
        points = [r for r in records if r["gaussian_count"] is not None]
        ax.plot(array(points, "epoch"), array(points, "gaussian_count"), color=color,
            linewidth=.75 if color == BLUE else 1.2, alpha=.32 if color == BLUE else .95, label=label)
    ax.set_title("④ 高斯数量" + ("（固定配置512）" if "fixed_count" in s else ""), loc="left", pad=12)
    ax.set_ylabel("高斯数量 / 图")
    ax.legend(frameon=False, fontsize=8)
    fig.text(.085, .075, s["note"], fontsize=10, color="#53697A")
    fig.text(.085, .035,
        "训练MSE与总训练目标不同；验证曲线未平滑。S123的验证MSE是追加后纯重建误差，不是含数量成本的模型选择目标。",
        fontsize=9, color="#53697A")
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "individual").mkdir(exist_ok=True)
    style()
    reader = SnapshotReader()
    runs = [extract(s, reader) for s in SERIES]
    snapshot_time = datetime.now(TZ)
    overview(runs, snapshot_time)
    with PdfPages(OUT / "all_runs_details.pdf") as pdf:
        for run in runs:
            fig = detail(run, snapshot_time)
            for ext in ("png", "pdf"):
                fig.savefig(OUT / "individual" / f"{run['series']['id']}.{ext}", dpi=180)
            pdf.savefig(fig)
            plt.close(fig)
    summary = dict(created_at=snapshot_time.isoformat(), gpu_used=False,
        source_read_policy="Each unique CSV read once; only complete newline-terminated rows included; raw snapshots and SHA256 retained.",
        epoch_axis="optimizer step / 5087; old S2 resets at its own stage; new A includes inherited first50 epochs.",
        series=[run["summary"] for run in runs],
        artifacts=["all_runs_training_curves.png", "all_runs_training_curves.pdf", "all_runs_details.pdf", "individual/", "data/curves/"])
    (OUT / "all_runs_summary.json").write_text(json.dumps(clean_json(summary), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"created_at": snapshot_time.isoformat(), "series": [{k: r["summary"][k] for k in ["id", "latest_epoch", "best_validation_mse", "training_points", "validation_points"]} for r in runs]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

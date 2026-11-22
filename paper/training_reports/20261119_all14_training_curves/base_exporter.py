#!/usr/bin/env python3
"""Freeze and plot current GMAE logs using CPU only; never load checkpoints."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


BASE = Path("/projects/xts0030/public/cxx/gaussian_mae/experiments")
REPORTS = Path("/projects/xts0030/public/cxx/gaussian_mae/reports")
BJ = ZoneInfo("Asia/Shanghai")
WINDOW = 51
RUNS = [
    dict(id="joint_s123", title="S1+S2+S3 联合", short="联合 S123", color="#8B57B5",
         relative="joint_s123_gpu0_200ep_seed44_20261110_retry1/training",
         note="随机初始化；count_cost=0.001；余弦学习率；无早停",
         validation="FP32 验证；MSE 包含 S3 追加后的重建结果"),
    dict(id="cost0_a_s2", title="新 A · S2 / cost=0", short="新 A · S2", color="#CA7A24",
         relative="spatial_countcost0_gpu1_20261111/a_s1_scratch/s2",
         note="从自身 S1 第18轮最佳权重迁移；S2 优化器、计步重新开始",
         validation="BF16 验证；S2 本阶段轮数不含此前 S1 训练"),
    dict(id="cost0_b", title="B · S1+S2 / cost=0", short="B · cost=0", color="#008B74",
         relative="spatial_countcost0_gpu1_20261111/b_joint_s12/joint_s12",
         note="随机初始化；动态总数；count_cost=0；固定学习率 1e-4",
         validation="BF16 验证；动态数量使用确定性分配"),
    dict(id="fixed512", title="B · 固定 512 个高斯", short="B · 固定512", color="#3475BE",
         relative="spatial_fixed_count_b_2gpu_20261115/b_fixed512/joint_s12",
         note="随机初始化；固定总数512；count_cost=0；固定学习率 1e-4",
         validation="BF16 验证；总数恒为512，空间分配仍学习"),
    dict(id="fixed1024", title="B · 固定 1024 个高斯", short="B · 固定1024", color="#D75262",
         relative="spatial_fixed_count_b_2gpu_20261115/b_fixed1024/joint_s12",
         note="随机初始化；固定总数1024；count_cost=0；固定学习率 1e-4",
         validation="BF16 验证；总数恒为1024，空间分配仍学习"),
]
PARENT = dict(id="cost0_a_s1", title="附录：新 A · 已完成的 S1", short="新 A · S1", color="#CA7A24",
              relative="spatial_countcost0_gpu1_20261111/a_s1_scratch/s1",
              note="随机初始化；28轮早停；第18轮最佳权重作为当前 S2 的父模型",
              validation="BF16 验证；本页是已完成的父阶段，不计入5个在训任务")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def trailing(y, width=WINDOW):
    y = np.asarray(y, dtype=float)
    cs = np.r_[0., np.cumsum(y)]
    stop = np.arange(1, len(y) + 1)
    start = np.maximum(0, stop - width)
    return (cs[stop] - cs[start]) / (stop - start)


def values(rows, field):
    return np.array([r[field] for r in rows], dtype=float)


def capture(spec, cutoff, outdir):
    source = BASE / spec["relative"]
    dest = outdir / "data" / spec["id"]
    dest.mkdir(parents=True)
    documents = {}
    sources = {}
    for name in ("config.json", "manifest.json", "lineage.json", "progress.json", "completion.json", "validation_filenames.json"):
        path = source / name
        if path.exists():
            raw = path.read_bytes()
            documents[name] = json.loads(raw)
            (dest / name).write_bytes(raw)
            sources[name] = dict(path=str(path), sha256=digest(raw))
    config, manifest = documents["config.json"], documents["manifest.json"]
    log_path = source / "events.jsonl"
    raw = log_path.read_bytes()
    complete = raw[:raw.rfind(b"\n") + 1]
    rows, included_lines = [], []
    excluded_after_cutoff = 0
    for line in complete.splitlines(keepends=True):
        if not line.strip():
            continue
        row = json.loads(line)
        if datetime.fromisoformat(row["logged_at"]) > cutoff:
            excluded_after_cutoff += 1
            continue
        rows.append(row)
        included_lines.append(line)
    snapshot = b"".join(included_lines)
    (dest / "events.jsonl.gz").write_bytes(gzip.compress(snapshot, mtime=0))
    # A restart may replay updates after the last saved checkpoint. Preserve the
    # complete source above, but derive the surviving model lineage explicitly.
    canonical, superseded, rollbacks = [], [], []
    resume_segment = 0
    for row in rows:
        if row['event'] == 'resumed':
            boundary = row['step']
            abandoned = [r for r in canonical if r.get('step', -1) > boundary]
            if abandoned:
                lost = [r for r in abandoned if r['event'] in ('train', 'validation')]
                assert lost, (spec['id'], 'rollback without metric evidence')
                rollbacks.append(dict(resumed_at=row['logged_at'], resume_step=boundary,
                    discarded_through_step=max(r['step'] for r in lost),
                    train_points=sum(r['event']=='train' for r in lost),
                    validation_points=sum(r['event']=='validation' for r in lost)))
                superseded.extend(lost)
                canonical = [r for r in canonical if r.get('step', -1) <= boundary]
            resume_segment += 1
        canonical.append(dict(row, resume_segment=resume_segment))
    rows = canonical
    superseded_bytes = b''.join((json.dumps(r, ensure_ascii=False)+'\n').encode() for r in superseded)
    (dest/'superseded_events.jsonl.gz').write_bytes(gzip.compress(superseded_bytes, mtime=0))
    train = [r for r in rows if r["event"] == "train"]
    val = [r for r in rows if r["event"] == "validation"]
    assert train and val, spec["id"]
    steps_per_epoch = config["steps_per_epoch"]
    assert steps_per_epoch == 5087 and config["effective_batch_size"] == 32
    assert manifest["val_count"] == 256 and manifest["test_used"] is False
    for series in (train, val):
        assert all(b["step"] > a["step"] for a, b in zip(series, series[1:])), spec["id"]
    for field in ("train_mse", "objective", "policy_loss", "expected_count", "learning_rate"):
        assert np.isfinite(values(train, field)).all(), (spec["id"], field)
    for field in ("full_image_mse", "generated_count_mean", "visible_mse", "masked_mse"):
        assert np.isfinite(values(val, field)).all(), (spec["id"], field)
    assert all(r["samples"] == 256 for r in val)
    assert all(r["step"] == r["epoch"] * steps_per_epoch for r in rows if r["event"] == "epoch_completed")
    if config.get("fixed_gaussians"):
        k = config["fixed_gaussians"]
        assert all(r["sampled_count_min"] == r["sampled_count_max"] == k for r in train)
        assert all(r["generated_count_min"] == r["generated_count_max"] == k for r in val)
    best = min(val, key=lambda r: r["full_image_mse"])
    criterion = "selection_objective" if spec["id"] == "joint_s123" else "full_image_mse"
    selected = min(val, key=lambda r: r[criterion])
    terminal = [r for r in rows if r['event'] == 'completed']
    completion = documents.get('completion.json', {})
    completed = bool(terminal and completion and
                     completion.get('execution_kind') == 'full_selected_training')
    if completed:
        assert terminal[-1]['step'] == completion['step']
        assert completion['next_batch'] == 0
        assert completion['step'] == completion['full_epochs_completed'] * steps_per_epoch
        assert completion.get('max_steps') is None and completion.get('train_limit') is None
        if completion.get('early_stopped'):
            assert completion['early_stopping']['bad_epochs'] >= completion['early_stopping']['patience']
    early_events = [r for r in rows if r['event'] == 'early_stop_epoch']
    early = {k: early_events[-1].get(k) for k in ('patience', 'bad_epochs', 'last_epoch', 'best_epoch')} if early_events else {}
    if completed:
        early = completion.get('early_stopping', early)
    # Cross-check the captured progress receipt at its own observation boundary.
    progress = documents.get("progress.json", {})
    if progress.get("last_validation", {}).get("step", float("inf")) <= val[-1]["step"]:
        matching = [r for r in val if r["step"] == progress["last_validation"]["step"]]
        assert matching and np.isclose(matching[-1]["full_image_mse"], progress["last_validation"]["full_image_mse"], rtol=0, atol=1e-12)
    fields = ["run_id", "stage_epoch_fraction"] + sorted(set().union(*(r.keys() for r in train + val)))
    with (dest / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if row["event"] in ("train", "validation"):
                writer.writerow(dict(run_id=spec["id"], stage_epoch_fraction=row["step"] / steps_per_epoch, **row))
    summary = dict(**spec, source=str(source), train_points=len(train), validation_points=len(val),
                   steps_per_epoch=steps_per_epoch, latest_train=train[-1], latest_validation=val[-1],
                   lowest_validation_mse=best, selected_best_validation=selected,
                   selection_criterion=criterion, completed=completed,
                   early_stopping=early, status='已早停' if completed and completion.get('early_stopped') else ('已完成' if completed else '训练中'),
                   fractional_epochs=max(r.get('step', 0) for r in rows) / steps_per_epoch,
                   config=config, lineage=documents["lineage.json"],
                   source_files=sources, log_source=str(log_path),
                   log_complete_prefix_sha256=digest(complete), log_snapshot_sha256=digest(snapshot),
                   captured_log_bytes=len(raw), included_log_bytes=len(snapshot),
                   incomplete_final_bytes=len(raw)-len(complete), excluded_after_cutoff=excluded_after_cutoff,
                   last_logged_at=rows[-1]["logged_at"])
    summary.update(resume_rollbacks=rollbacks, superseded_records=len(superseded),
                   superseded_events_sha256=digest(superseded_bytes))
    return dict(spec=spec, config=config, manifest=manifest, train=train, val=val, events=rows,
                tx=values(train, "step") / steps_per_epoch,
                vx=values(val, "step") / steps_per_epoch,
                best=best, selected=selected, summary=summary, superseded=superseded)


def setup_style():
    font = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": ["DejaVu Sans", font_manager.FontProperties(fname=font).get_name()],
                         "axes.unicode_minus": False, "font.size": 10.5, "axes.titlesize": 12,
                         "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#A6ADB8", "axes.labelcolor": "#394554",
                         "xtick.color": "#586574", "ytick.color": "#586574", "text.color": "#243548",
                         "figure.facecolor": "white", "savefig.facecolor": "white",
                         "pdf.fonttype": 42, "path.simplify": False})


def style_ax(ax, ylabel, xlabel="本阶段已训练轮数"):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(True, color="#D7DEE7", alpha=.65, linewidth=.6)
    ax.xaxis.set_major_locator(MaxNLocator(6))


def mse_scale(ax, logarithmic):
    if logarithmic:
        ax.set_yscale("log")
        ax.set_yticks([.006, .01, .02, .04, .08, .16])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.3f}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    else:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.4f}"))


def mse_panel(ax, run, late=False, common_ylim=None):
    tx, vx = run["tx"], run["vx"]
    tr, va = values(run["train"], "train_mse"), values(run["val"], "full_image_mse")
    color = run["spec"]["color"]
    ax.plot(tx, tr, color="#8996A6", alpha=.27, lw=.55, rasterized=True)
    ax.plot(tx, trailing(tr), color="#43576F", lw=1.4)
    ax.plot(vx, va, color=color, lw=1.6, marker="o", ms=2.2, alpha=.95)
    best_x = run["best"]["step"] / run["config"]["steps_per_epoch"]
    ax.plot(best_x, run["best"]["full_image_mse"], "*", color=color, ms=13, mec="white", mew=.7, zorder=6)
    if run["spec"]["id"] == "joint_s123":
        chosen = run["selected"]
        ax.plot(chosen["step"] / run["config"]["steps_per_epoch"], chosen["full_image_mse"],
                "D", mfc="none", mec="#202A38", ms=7, mew=1.1, zorder=7)
    endpoint = run['summary']['fractional_epochs']
    if run['summary']['completed']:
        ax.axvline(endpoint, color='#7A5661', lw=.9, ls='--', alpha=.8)
    ax.set_xlim(max(0, endpoint - 10) if late else 0, endpoint * 1.015)
    if late:
        lo = max(0, endpoint - 10)
        visible = np.r_[tr[tx >= lo], trailing(tr)[tx >= lo], va[vx >= lo]]
        width = np.ptp(visible)
        ax.set_ylim(visible.min() - .08 * width, visible.max() + .12 * width)
    elif common_ylim:
        ax.set_ylim(*common_ylim)
    mse_scale(ax, not late)
    style_ax(ax, "全图 RGB MSE ↓")


def heading(fig, title, subtitle, stamp):
    fig.suptitle(title, x=.065, y=.975, ha="left", fontsize=21, weight="bold")
    fig.text(.065, .900 if fig.get_figheight() < 8 else .927, subtitle, fontsize=10.5, color="#516477")
    fig.text(.065, .025, f"日志快照：{stamp}（北京时间）  |  仅使用已有日志；曲线不外推；验证点未平滑。",
             fontsize=9, color="#607286")


def overview(runs, stamp):
    fig, axes = plt.subplots(2, 3, figsize=(16.4, 10.2))
    fig.subplots_adjust(left=.065, right=.975, top=.82, bottom=.12, hspace=.47, wspace=.29)
    heading(fig, "5 项在训任务 · 训练与验证曲线", "同一批256张验证图；横轴为各自本阶段轮数。纵轴使用对数刻度，完整保留初始高误差。", stamp)
    handles = [Line2D([], [], color="#8996A6", alpha=.45, lw=1, label="训练原始日志"),
               Line2D([], [], color="#43576F", lw=1.6, label="训练51点滑动均值"),
               Line2D([], [], color="#B56B43", marker="o", lw=1.5, ms=3, label="各任务验证原始点"),
               Line2D([], [], color="#394554", marker="*", ls="", ms=10, label="最低验证 MSE")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.06, .9), ncol=4, frameon=False, fontsize=10)
    upper = max(max(values(r["train"], "train_mse")) for r in runs) * 1.1
    for ax, run in zip(axes.flat, runs):
        mse_panel(ax, run, common_ylim=(.0055, max(.13, upper)))
        ax.set_title(run["spec"]["title"], loc="left", color=run["spec"]["color"], pad=27, weight="bold")
        ax.text(0, 1.025, f"已训练 {run['tx'][-1]:.2f} 轮  |  最新 {run['val'][-1]['full_image_mse']:.6f}  |  最低 {run['best']['full_image_mse']:.6f}",
                transform=ax.transAxes, fontsize=8.6, color="#526477")
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(0, 1.08, "读图说明", transform=ax.transAxes, fontsize=14, weight="bold")
    notes = ["1 轮 = 5,087 次优化更新；上限均为200轮。",
             "浅灰线：约每20步记录一次的训练区间均值。",
             "深灰线：最近51条记录均值，约0.20轮。",
             "彩色点：每次验证实测 MSE，不做平滑。",
             "新 A 的 S2 已继承自身 S1 第18轮权重。",
             "S123：FP32 验证，包含 S3 追加结果。",
             "其余：BF16 验证，使用基础重建结果。",
             "S123 空心菱形：按含数量惩罚目标选模。",
             "训练预算、初始化和验证数值策略有差别。",
             "本图展示训练动态，不作为严格消融排名。"]
    for i, line in enumerate(notes):
        ax.text(0, .93 - i * .098, line, transform=ax.transAxes, fontsize=9.6, va="top", color="#43566C")
    return fig


def comparison(runs, stamp):
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.5))
    fig.subplots_adjust(left=.07, right=.97, top=.81, bottom=.15, hspace=.43, wspace=.24)
    heading(fig, "验证走势、高斯数量与实际进度", "所有验证点逐点展示；共同轮数不代表相同初始化或相同累计训练预算。", stamp)
    fig.legend(handles=[Line2D([], [], color=r["spec"]["color"], lw=2, label=r["spec"]["short"]) for r in runs],
               loc="upper left", bbox_to_anchor=(.065, .9), ncol=5, frameon=False)
    common = min(r["vx"][-1] for r in runs)
    for run in runs:
        c, vx = run["spec"]["color"], run["vx"]
        vm = values(run["val"], "full_image_mse")
        axes[0, 0].plot(vx, vm, color=c, lw=1.4, alpha=.9)
        axes[0, 1].plot(vx, vm, color=c, lw=1.4, marker="o", ms=2)
        axes[1, 0].plot(vx, values(run["val"], "generated_count_mean"), color=c, lw=1.5)
        started = next(r for r in run["events"] if r["event"] == "started")
        t0 = datetime.fromisoformat(started["logged_at"])
        hours = [(datetime.fromisoformat(r["logged_at"]) - t0).total_seconds() / 3600 for r in run["train"]]
        axes[1, 1].plot(hours, run["tx"], color=c, lw=1.8)
    axes[0, 0].set_title("A. 完整验证历史 · 对数刻度", loc="left", weight="bold")
    mse_scale(axes[0, 0], True)
    axes[0, 0].set_ylim(.0055, .13)
    axes[0, 0].set_xlim(left=0)
    style_ax(axes[0, 0], "验证全图 MSE ↓")
    axes[0, 1].set_title(f"B. 共同覆盖区间 · 第5–{common:.1f}轮放大", loc="left", weight="bold")
    ys = np.concatenate([values(r["val"], "full_image_mse")[(r["vx"] >= 5) & (r["vx"] <= common)] for r in runs])
    axes[0, 1].set_xlim(5, common)
    axes[0, 1].set_ylim(ys.min() * .94, ys.max() * 1.05)
    mse_scale(axes[0, 1], False)
    style_ax(axes[0, 1], "验证全图 MSE ↓")
    axes[1, 0].set_title("C. 每张验证图实际生成的高斯数", loc="left", weight="bold")
    axes[1, 0].axhline(1024, color="#485568", lw=.8, ls="--", zorder=0)
    axes[1, 0].set_ylim(0, 1080)
    axes[1, 0].set_xlim(left=0)
    style_ax(axes[1, 0], "平均高斯数")
    axes[1, 1].set_title("D. 日志记录的实际训练进度", loc="left", weight="bold")
    style_ax(axes[1, 1], "本阶段已训练轮数", "本任务启动后的经过时间（小时）")
    axes[1, 1].set_xlim(left=0)
    axes[1, 1].set_ylim(bottom=0)
    fig.text(.07, .065, "进度包含验证、保存和资源竞争等耗时；跨节点曲线不能用于单独归因架构速度。S123 数量含 S3 追加，其余为基础数量。",
             fontsize=9, color="#586B7F")
    return fig


def detail(run, stamp):
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.5))
    fig.subplots_adjust(left=.075, right=.975, top=.79, bottom=.14, hspace=.43, wspace=.25)
    s, c = run["spec"], run["spec"]["color"]
    cfg = run["config"]
    heading(fig, s["title"] + " · 完整训练记录", s["note"], stamp)
    fig.text(.075, .885, f"{run['summary']['status']} · {run['summary']['fractional_epochs']:.2f}轮 / {cfg['epochs']}轮上限   |   batch {cfg['batch_size']} × 累积 {cfg['gradient_accumulation']}   |   "
             f"最新验证 {run['val'][-1]['full_image_mse']:.6f}   |   最低验证 {run['best']['full_image_mse']:.6f}", fontsize=10)
    fig.legend(handles=[Line2D([], [], color="#8996A6", lw=1, alpha=.5, label="训练原始日志"),
                        Line2D([], [], color="#43576F", lw=1.6, label="训练51点滑动均值"),
                        Line2D([], [], color=c, marker="o", ms=3, label="验证原始点")],
               loc="upper left", bbox_to_anchor=(.07, .855), ncol=3, frameon=False, fontsize=9)
    mse_panel(axes[0, 0], run)
    axes[0, 0].set_title("A. 全过程重建误差 · 对数刻度", loc="left", weight="bold")
    mse_panel(axes[0, 1], run, late=True)
    axes[0, 1].set_title("B. 最近10轮重建误差 · 线性刻度", loc="left", weight="bold")
    ax = axes[1, 0]
    ex = values(run["train"], "expected_count")
    ax.plot(run["tx"], ex, color="#8996A6", alpha=.25, lw=.5, rasterized=True)
    ax.plot(run["tx"], trailing(ex), color="#43576F", lw=1.3, label="训练期望基础数（51点均值）")
    ax.plot(run["vx"], values(run["val"], "generated_count_mean"), color=c, lw=1.5, label="验证实际最终数")
    ax.axhline(1024, color="#64748B", ls="--", lw=.8, label="容量上限1024")
    ax.set_ylim(0, 1080)
    ax.set_xlim(0, run["tx"][-1] * 1.015)
    ax.set_title("C. 动态数量 / 固定数量", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_ax(ax, "每图平均高斯数")
    ax = axes[1, 1]
    objective = values(run["train"], "objective")
    ax.plot(run["tx"], objective, color="#8996A6", alpha=.22, lw=.5, rasterized=True)
    ax.plot(run["tx"], trailing(objective), color=c, lw=1.4, label="总目标（51点均值）")
    ax.plot(run["tx"], trailing(values(run["train"], "policy_loss")), color="#43576F", lw=1.1, label="REINFORCE项（51点均值）")
    ax.axhline(0, color="#7C8998", lw=.7)
    ax.set_yscale("symlog", linthresh=.01)
    ax.set_xlim(0, run["tx"][-1] * 1.015)
    ax.set_title("D. 优化目标与离散采样梯度项", loc="left", weight="bold")
    style_ax(ax, "训练目标（对称对数刻度）")
    ax.legend(frameon=False, fontsize=8)
    fig.text(.075, .083, s["validation"] + "。训练与验证的采样方式不同，两条曲线的差值不直接等同于过拟合。", fontsize=9, color="#586B7F")
    fig.text(.075, .054, "训练 MSE 是前一日志区间的样本加权均值；总目标/REINFORCE为记录时最后一组更新。总目标可为负，不等同于重建误差。",
             fontsize=8.7, color="#586B7F")
    return fig


def joint_gain(run, stamp):
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.3))
    fig.subplots_adjust(left=.075, right=.97, top=.835, bottom=.13, hspace=.43, wspace=.24)
    heading(fig, "联合 S123 · S3 增益分支曲线", "基础重建与追加后的重建均来自同一次验证；改进量 = 基础 MSE − 最终 MSE。", stamp)
    vx, tx = run["vx"], run["tx"]
    base = values(run["val"], "base_mse")
    final = values(run["val"], "full_image_mse")
    ax = axes[0, 0]
    ax.plot(vx, base, color="#43576F", lw=1.7, label="S3追加前")
    ax.plot(vx, final, color=run["spec"]["color"], lw=1.4, ls="--", label="S3追加后")
    mse_scale(ax, True)
    style_ax(ax, "验证全图 MSE ↓")
    ax.set_title("A. 追加前后重建误差", loc="left", weight="bold")
    ax.legend(frameon=False)
    ax = axes[0, 1]
    ax.plot(vx, (base - final) * 1e6, color="#008B74", lw=1.3, marker="o", ms=2.5)
    ax.axhline(0, color="#64748B", lw=.8)
    style_ax(ax, "MSE 改进量 × 10⁶（正值为改善）")
    ax.set_title("B. S3 追加的实际重建变化", loc="left", weight="bold")
    ax = axes[1, 0]
    ax.plot(vx, values(run["val"], "added_count_mean"), color="#8B57B5", lw=1.4)
    style_ax(ax, "每张图平均追加高斯数")
    ax.set_title("C. S3 实际追加数量", loc="left", weight="bold")
    ax = axes[1, 1]
    y = values(run["train"], "gain_loss")
    ax.plot(tx, y, color="#8996A6", lw=.5, alpha=.3, rasterized=True)
    ax.plot(tx, trailing(y), color="#8B57B5", lw=1.5)
    ax.set_yscale("log")
    style_ax(ax, "训练 gain_loss（缩放后的增益回归误差）")
    ax.set_title("D. 增益预测分支训练损失", loc="left", weight="bold")
    fig.text(.075, .07, "验证增益未经平滑；S3还会增加高斯数量与计算开销。训练gain_loss与图B的重建改善不是同一个指标。",
             fontsize=9, color="#586B7F")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args()
    cutoff = datetime.now(timezone.utc)
    outdir = args.outdir or REPORTS / ("active_training_curves_" + cutoff.strftime("%Y%m%dT%H%M%SZ"))
    outdir.mkdir(parents=True, exist_ok=False)
    runs = [capture(s, cutoff, outdir) for s in RUNS]
    parent = capture(PARENT, cutoff, outdir)
    assert len({r["manifest"]["val_names_sha256"] for r in runs + [parent]}) == 1
    assert len({r["config"]["val_seed"] for r in runs + [parent]}) == 1
    assert runs[1]["summary"]["lineage"]["parent_epoch"] == 18
    assert runs[1]["summary"]["lineage"]["inherited_optimizer"] is False
    setup_style()
    stamp = cutoff.astimezone(BJ).strftime("%Y-%m-%d %H:%M:%S")
    figures = [("01_train_validation_overview", overview(runs, stamp)),
               ("02_validation_count_progress", comparison(runs, stamp))]
    figures += [(f"{i+3:02d}_{r['spec']['id']}", detail(r, stamp)) for i, r in enumerate(runs)]
    figures += [("08_joint_s123_gain", joint_gain(runs[0], stamp)),
                ("09_parent_a_s1", detail(parent, stamp))]
    artifacts = []
    layout_checks = []
    with PdfPages(outdir / "all_training_curves.pdf", metadata={"Title": "GMAE active training curves", "Author": "GMAE experiment audit", "Subject": stamp}) as pdf:
        for name, fig in figures:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            bounds = fig.bbox
            outside = []
            for txt in fig.findobj(matplotlib.text.Text):
                if not txt.get_visible() or not txt.get_text() or txt.get_clip_on():
                    continue
                box = txt.get_window_extent(renderer)
                # Axis tick artists outside a fixed viewing range are not drawn.
                if txt in [label for ax in fig.axes for label in ax.get_xticklabels()+ax.get_yticklabels()]:
                    continue
                if box.x0 < -1 or box.y0 < -1 or box.x1 > bounds.width+1 or box.y1 > bounds.height+1:
                    outside.append(txt.get_text())
            layout_checks.append(dict(figure=name, outside_text=outside))
            assert not outside, (name, outside)
            fig.savefig(outdir / f"{name}.png", dpi=170)
            fig.savefig(outdir / f"{name}.pdf")
            pdf.savefig(fig)
            plt.close(fig)
            artifacts += [f"{name}.png", f"{name}.pdf"]
    summaries = [r["summary"] for r in runs + [parent]]
    flat = []
    for s in summaries:
        flat.append(dict(run_id=s["id"], task=s["title"], completed=s["completed"],
                         fractional_epochs=s["fractional_epochs"], latest_step=s["latest_train"]["step"],
                         latest_validation_step=s["latest_validation"]["step"],
                         latest_validation_mse=s["latest_validation"]["full_image_mse"],
                         lowest_validation_mse=s["lowest_validation_mse"]["full_image_mse"],
                         selected_checkpoint_mse=s["selected_best_validation"]["full_image_mse"],
                         latest_generated_count=s["latest_validation"]["generated_count_mean"],
                         train_points=s["train_points"], validation_points=s["validation_points"]))
    with (outdir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    audit = dict(created_at_beijing=stamp, cutoff_utc=cutoff.isoformat(), active_runs=5, parent_runs=1,
                 pdf_pages=len(figures), total_train_points=sum(s["train_points"] for s in summaries),
                 total_validation_points=sum(s["validation_points"] for s in summaries),
                 train_smoothing=f"trailing arithmetic mean of {WINDOW} logged interval means; about 0.20 epoch; raw curve retained",
                 validation_smoothing="none", x_axis="optimizer step / 5087; separate stage counters",
                 clipping="no data clipping in full histories; late/common-interval panels explicitly labelled",
                 source_validation="finite metrics, ordered steps, epoch boundaries, fixed counts, common validation identity, progress receipt matched",
                 model_selection="joint S123 uses validation selection_objective; others use raw validation MSE",
                 numeric_policy="joint S123 validation FP32; other current runs BF16; not a strict matched comparison",
                 training_launched=False, model_checkpoints_loaded=False, layout_checks=layout_checks,
                 artifacts=artifacts+["all_training_curves.pdf", "summary.csv", "summary.json", "README_zh.md"], runs=summaries)
    write_json(outdir / "summary.json", audit)
    readme = [f"# GMAE 当前训练曲线\n\n日志截止北京时间 {stamp}。\n",
              "包含5个当前在训任务，以及新A已完成的S1父阶段。完整PDF共9页。\n",
              "- 横轴为本阶段优化步数 / 5087；S2不拼接S1的轮数。\n- 浅灰训练线为日志原值；深色训练线为最近51条记录均值，约0.20轮。\n- 训练MSE是记录区间的样本加权均值，通常覆盖20次优化更新；objective/REINFORCE是记录时最后一组更新。\n- 验证点未经平滑。全程误差图使用对数纵轴；放大图明确标注范围。\n- 星号标记原始验证MSE最低点；S123空心菱形标记含数量惩罚目标选出的检查点。\n- S123验证为FP32并包含S3追加；其他任务为BF16。数据与验证seed相同不足以构成严格等预算比较。\n- 新A的S1训练28轮早停，但S2继承的是第18轮最佳权重，重置优化器/RNG/计步。\n- 每个任务的压缩日志快照、配置、谱系、原始指标CSV在data目录。源文件哈希与核验记录在summary.json。\n",
              "|任务|本阶段训练轮数|训练日志点|验证点|最新验证MSE|最低验证MSE|最新平均高斯数|\n|---|---:|---:|---:|---:|---:|---:|"]
    for row in flat:
        readme.append(f"|{row['task']}|{row['fractional_epochs']:.2f}|{row['train_points']}|{row['validation_points']}|{row['latest_validation_mse']:.6f}|{row['lowest_validation_mse']:.6f}|{row['latest_generated_count']:.2f}|")
    (outdir / "README_zh.md").write_text("\n".join(readme)+"\n")
    (outdir / "export_curves.py").write_bytes(Path(__file__).read_bytes())
    print(json.dumps(dict(outdir=str(outdir), snapshot_beijing=stamp, pdf_pages=len(figures),
                          training_points=audit["total_train_points"], validation_points=audit["total_validation_points"], summaries=flat), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

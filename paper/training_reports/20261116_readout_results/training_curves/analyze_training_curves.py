#!/usr/bin/env python3
"""Audit frozen-probe histories and plot observed training; never launch jobs.

Run with system Python (NumPy and Matplotlib). Only writes to --outdir.
Epochs in outputs are one-based; selection uses clean validation, never test.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np


DEFAULT_SUITE = Path("/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_readouts_20261115")
MODELS = ("baseline200", "joint_s12_b103", "countcost0_b_snapshot")
LABELS = dict(zip(MODELS, ("Original GMAE", "Main B (S1 + S2)", "Count-cost-0 B (step 280000)")))
ZH = dict(zip(MODELS, ("原版", "主套件 B", "countcost0 B（step280000 快照）")))
SEEDS = (17, 44, 203)
COLORS = dict(zip(SEEDS, ("#2474aa", "#d27729", "#218569")))
READOUTS = {"attributes": ("mean", "cls", "mean_cls"),
            "landmarks": ("mean", "cls", "mean_cls", "spatial")}
READ_LABEL = {"mean": "patch mean", "cls": "CLS", "mean_cls": "mean + CLS", "spatial": "spatial 4 x 4"}
FOCUS = (("attributes", "linear", "mean_cls"), ("attributes", "mlp", "mean_cls"),
         ("landmarks", "mlp", "mean_cls"), ("landmarks", "mlp", "spatial"))


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def mean(values):
    selected = [x for x in values if x is not None]
    return float(np.mean(selected)) if selected else None


def md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def audit_histories(suite):
    run = suite / "run"
    done, matrix, manifest = read(run / "completion.json"), read(run / "matrix.json"), read(suite / "suite.json")
    assert done["completed"] and done["test_used_for_selection"] is False
    assert done["contract"] == matrix["contract"]
    assert done["contract"]["suite_sha256"] == digest(suite / "suite.json")
    assert all(j["status"] == "completed" for j in matrix["jobs"].values())
    fits = {k: v for k, v in matrix["jobs"].items() if v["phase"] == "fit"}
    assert len(fits) == done["trained_heads"] == 126
    for name in ("train_probe.py", "metrics.py", "data.py"):
        assert digest(suite / "source" / name) == manifest["source_sha256"][name]

    records, sources, epoch_rows = [], [], []
    for job_id, job in sorted(fits.items()):
        receipt_path = Path(job["receipt"])
        assert digest(receipt_path) == job["receipt_sha256"], job_id
        receipt = read(receipt_path)
        contract = receipt["contract"]
        history_path = receipt_path.parent / "history.json"
        assert digest(history_path) == receipt["artifacts_sha256"]["history.json"], job_id
        assert receipt["completed"] and receipt["test_used"] is False
        assert contract["train_condition"] == contract["selection_condition"] == "clean"
        assert contract["fraction"] == 1.0 and contract["epochs"] == 200 and contract["patience"] == 30
        assert contract["lr"] == (1e-3 if contract["task"] == "attributes" else 1e-4)
        assert contract["batch_size"] == 1024 and contract["weight_decay"] == 0.01
        assert contract["train_cache"]["samples"] == 162770 and contract["val_cache"]["samples"] == 19867
        history = read(history_path)
        assert len(history) == receipt["epochs_completed"]
        assert [r["epoch"] for r in history] == list(range(len(history)))
        sign = 1 if contract["task"] == "attributes" else -1
        best_value = -sign * float("inf")
        best_epoch = None
        bad_epochs = 0
        for row in history:
            assert np.isfinite([row["train_loss"], row["selection_value"], row["best_value"]]).all()
            improved = sign * row["selection_value"] > sign * best_value
            if improved:
                best_value, best_epoch, bad_epochs = row["selection_value"], row["epoch"], 0
            else:
                bad_epochs += 1
            assert row["improved"] == improved and row["bad_epochs"] == bad_epochs, job_id
            assert row["best_value"] == best_value, job_id
        assert receipt["best_epoch"] == best_epoch and receipt["selection_value"] == best_value
        assert receipt["early_stopped"] == (bad_epochs >= contract["patience"])
        if receipt["early_stopped"]:
            assert bad_epochs == contract["patience"]
        else:
            assert len(history) == contract["epochs"]
        metric_path = receipt_path.parent / "validation_metrics.json"
        assert digest(metric_path) == receipt["artifacts_sha256"]["validation_metrics.json"]
        assert read(metric_path)[receipt["selection_metric"]] == best_value
        model = contract["train_cache"]["identity"]["model_id"]
        scalar = {"job_id": job_id, "model": model, "task": contract["task"],
                  "head": contract["head"], "readout": contract["readout"], "seed": contract["seed"],
                  "status": "early_stopped" if receipt["early_stopped"] else "epoch_cap",
                  "epochs_completed": len(history), "best_epoch_1based": best_epoch + 1,
                  "final_bad_epochs": bad_epochs, "lr": contract["lr"], "patience": contract["patience"],
                  "validation_metric": receipt["selection_metric"],
                  "best_validation_pct": best_value * 100,
                  "final_validation_pct": history[-1]["selection_value"] * 100,
                  "final_validation_worse_than_best_pp": sign * (best_value - history[-1]["selection_value"]) * 100,
                  "train_loss_at_validation_best": history[best_epoch]["train_loss"],
                  "train_loss_final": history[-1]["train_loss"],
                  "train_loss_reduction_after_validation_best_pct":
                      (1 - history[-1]["train_loss"] / history[best_epoch]["train_loss"]) * 100}
        for cutoff in (150, 180):
            value = history[cutoff - 1]["best_value"] if len(history) >= cutoff else None
            scalar[f"best_validation_through_epoch{cutoff}_pct"] = value * 100 if value is not None else None
            scalar[f"best_improvement_epoch{cutoff}_to_actual_stop_pp"] = sign * (best_value - value) * 100 if value is not None else None
        scalar["raw_improvement_mean191_200_vs181_190_pp"] = (
            sign * (np.mean([x["selection_value"] for x in history[190:200]]) -
                    np.mean([x["selection_value"] for x in history[180:190]])) * 100
            if len(history) == 200 else None)
        record = {"scalar": scalar, "history": history, "receipt": receipt}
        records.append(record)
        sources.append({"job_id": job_id, "receipt": str(receipt_path),
                        "receipt_sha256": job["receipt_sha256"], "history": str(history_path),
                        "history_sha256": receipt["artifacts_sha256"]["history.json"]})
        for row in history:
            epoch_rows.append({**{key: scalar[key] for key in ("model", "task", "head", "readout", "seed")},
                               "epoch_1based": row["epoch"] + 1, "train_loss": row["train_loss"],
                               "validation_pct": row["selection_value"] * 100,
                               "best_validation_so_far_pct": row["best_value"] * 100,
                               "improved": row["improved"], "bad_epochs": row["bad_epochs"]})
    index = defaultdict(list)
    for record in records:
        s = record["scalar"]
        index[(s["model"], s["task"], s["head"], s["readout"])].append(record)
    expected = {(model, task, head, readout) for model in MODELS for task in READOUTS
                for head in ("linear", "mlp") for readout in READOUTS[task]}
    assert set(index) == expected
    for group in index.values():
        group.sort(key=lambda x: x["scalar"]["seed"])
        assert tuple(r["scalar"]["seed"] for r in group) == SEEDS
    audit = {"created_at_beijing": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
             "suite": str(suite), "suite_completed_at": done["finished_at"],
             "matrix_completed_jobs": len(matrix["jobs"]), "verified_head_receipts": len(records),
             "verified_history_hashes": len(records), "verified_validation_metric_hashes": len(records),
             "epoch_history_rows": len(epoch_rows), "groups": len(index),
             "status_counts": dict(Counter(r["scalar"]["status"] for r in records)),
             "epoch_best_early_stopping_consistency": "passed", "test_metrics_used_for_continuation": False,
             "training_launched": False,
             "curve_policy": "raw observed per-seed histories; no extrapolation, smoothing, carry-forward, or changing-seed averages",
             "epoch_numbering": "one-based in plots, CSVs, report; original logs are zero-based",
             "sources": sources}
    return records, index, epoch_rows, audit


def group_metrics(index):
    output = []
    for key, group in sorted(index.items()):
        scalars = [g["scalar"] for g in group]
        row = dict(zip(("model", "task", "head", "readout"), key))
        row.update({"seeds": "/".join(map(str, SEEDS)),
                    "n_epoch_cap": sum(s["status"] == "epoch_cap" for s in scalars),
                    "n_early_stopped": sum(s["status"] == "early_stopped" for s in scalars),
                    "stop_epochs": "/".join(str(s["epochs_completed"]) for s in scalars),
                    "best_epochs_1based": "/".join(str(s["best_epoch_1based"]) for s in scalars),
                    "best_validation_pct_mean": mean(s["best_validation_pct"] for s in scalars),
                    "best_validation_pct_sd": float(np.std([s["best_validation_pct"] for s in scalars], ddof=1)),
                    "train_loss_reduction_after_best_pct_mean": mean(s["train_loss_reduction_after_validation_best_pct"] for s in scalars),
                    "final_validation_worse_than_best_pp_mean": mean(s["final_validation_worse_than_best_pp"] for s in scalars)})
        for cutoff in (150, 180):
            row[f"n_reached_epoch{cutoff}"] = sum(s["epochs_completed"] >= cutoff for s in scalars)
            for field in (f"best_validation_through_epoch{cutoff}_pct", f"best_improvement_epoch{cutoff}_to_actual_stop_pp"):
                row[f"{field}_mean_available"] = mean(s[field] for s in scalars)
        row["raw_improvement_mean191_200_vs181_190_pp_mean_capped"] = mean(s["raw_improvement_mean191_200_vs181_190_pp"] for s in scalars)
        output.append(row)
    return output, {(r["model"], r["task"], r["head"], r["readout"]): r for r in output}


def figure_legend(fig):
    handles = [Line2D([], [], color=COLORS[s], lw=2, label=f"Seed {s}") for s in SEEDS]
    handles += [Line2D([], [], color="#374151", marker="*", ls="", markersize=10, label="Best validation"),
                Line2D([], [], color="#374151", marker="x", ls="", markersize=7, label="Early stop"),
                Line2D([], [], color="#374151", marker="s", mfc="white", ls="", markersize=6, label="Epoch cap")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .95), ncol=6, frameon=False, fontsize=9)


def draw_curves(ax, group, kind, late=False):
    task = group[0]["scalar"]["task"]
    for record in group:
        s, history = record["scalar"], record["history"]
        x = np.arange(1, len(history) + 1)
        y = np.array([r["train_loss"] if kind == "loss" else 100 * r["selection_value"] for r in history])
        color = COLORS[s["seed"]]
        ax.plot(x, y, color=color, lw=1, alpha=.83)
        best = s["best_epoch_1based"] - 1
        if not late or x[best] >= 150:
            ax.plot(x[best], y[best], "*", color=color, ms=9, mec="white", mew=.35, zorder=5)
        marker = "x" if s["status"] == "early_stopped" else "s"
        ax.plot(x[-1], y[-1], marker=marker, color=color, mfc="white", mew=1.2, ms=6, zorder=4)
    ax.set_xlim((149, 203) if late else (0, 205))
    ax.set_xlabel("Epoch (1-based)")
    ax.grid(True, alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    if kind == "loss":
        ax.set_ylabel("Train BCE" if task == "attributes" else "Train SmoothL1")
        if task == "landmarks":
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    else:
        ax.set_ylabel("Validation macro AP (%)  |  higher better" if task == "attributes" else "Validation NME (%)  |  lower better")
    if late:
        observed = [100 * r["selection_value"] for g in group for r in g["history"] if r["epoch"] >= 149]
        span = max(observed) - min(observed)
        ax.set_ylim(min(observed) - .09 * span, max(observed) + .11 * span)


def full_figure(model, specifications, index, title):
    fig, axes = plt.subplots(len(specifications), 2, figsize=(12.8, 3.0 * len(specifications) + 1.3), squeeze=False)
    fig.suptitle(f"{LABELS[model]} | {title}", x=.5, y=.989, fontsize=15, weight="bold")
    figure_legend(fig)
    for row, (task, head, readout) in enumerate(specifications):
        group = index[(model, task, head, readout)]
        title_left = f"{chr(65 + row)}. {task.title()} / {head.upper()} / {READ_LABEL[readout]}"
        scalars = [g["scalar"] for g in group]
        ncap = sum(s["status"] == "epoch_cap" for s in scalars)
        best_text = " / ".join(str(s["best_epoch_1based"]) for s in scalars)
        for col, kind in enumerate(("loss", "validation")):
            ax = axes[row, col]
            draw_curves(ax, group, kind)
            # Match the vertical scale across the three encoders for this task/head/readout.
            values = [h["train_loss"] if kind == "loss" else h["selection_value"] * 100
                      for peer in MODELS for g in index[(peer, task, head, readout)] for h in g["history"]]
            span = max(values) - min(values)
            ax.set_ylim(min(values) - .07 * span, max(values) + .07 * span)
            ax.set_title(title_left if col == 0 else f"Best epochs: {best_text} | {ncap} capped, {3 - ncap} stopped", fontsize=10, loc="left", pad=10)
    fig.text(.5, .012, "Frozen encoders; clean train / validation. Raw per-seed curves; no extrapolation. "
             "Stars use validation selection. Matched y scales across encoders.", ha="center", fontsize=8.5, color="#4b5563")
    fig.subplots_adjust(left=.085, right=.98, top=.895, bottom=.065, wspace=.32, hspace=.47)
    return fig


def plot_all(out, index, grouped):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "savefig.facecolor": "white", "pdf.fonttype": 42})
    for model in MODELS:
        fig = full_figure(model, FOCUS, index, "training and validation")
        fig.savefig(out / f"{model}_focus.png", dpi=170)
        fig.savefig(out / f"{model}_focus.pdf")
        plt.close(fig)
    pages = 0
    with PdfPages(out / "all_126_heads_training_curves.pdf") as pdf:
        for model in MODELS:
            for task in READOUTS:
                for head in ("linear", "mlp"):
                    specs = [(task, head, readout) for readout in READOUTS[task]]
                    fig = full_figure(model, specs, index, f"{task} / {head.upper()} / all readouts")
                    pdf.savefig(fig)
                    plt.close(fig)
                    pages += 1
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle("Late validation curves | epochs 150-200 | mean + CLS", y=.99, fontsize=15, weight="bold")
    figure_legend(fig)
    for row, (task, head) in enumerate((("attributes", "linear"), ("landmarks", "mlp"))):
        for col, model in enumerate(MODELS):
            group = index[(model, task, head, "mean_cls")]
            ax = axes[row, col]
            draw_curves(ax, group, "validation", late=True)
            g = grouped[(model, task, head, "mean_cls")]
            gain = g["best_improvement_epoch150_to_actual_stop_pp_mean_available"]
            capped = g["n_epoch_cap"]
            ax.set_title(f"{LABELS[model]}\n{head.upper()}: best gain after 150 = {gain:.3f} pp ({capped}/3 capped)", fontsize=9.5, loc="left", pad=11)
            if col:
                ax.set_ylabel("")
    fig.text(.5, .014, "Each panel uses its own y scale to reveal late changes. Gain averages each seed's best by epoch 150 vs actual stop. "
             "Traces end at actual stops.", ha="center", fontsize=8.5, color="#4b5563")
    fig.subplots_adjust(left=.075, right=.985, top=.82, bottom=.085, hspace=.43, wspace=.2)
    fig.savefig(out / "late_validation_150_200.png", dpi=170)
    fig.savefig(out / "late_validation_150_200.pdf")
    plt.close(fig)
    return pages


def report(out, suite, records, grouped, audit):
    statuses = []
    for model in MODELS:
        selected = [r["scalar"] for r in records if r["scalar"]["model"] == model]
        statuses.append([ZH[model], len(selected), sum(s["status"] == "epoch_cap" for s in selected),
                         sum(s["status"] == "early_stopped" for s in selected)])
    lines = ["# 下游训练曲线与续训判断", "", "部分任务头仍值得继续，不能把达到 200 轮上限视为全部收敛；已经早停的头不宜直接强行续训。", "",
             f"分析时间：{audit['created_at_beijing']}。数据来自 `{suite}`。本次仅生成分析文件，没有启动训练。", "",
             "## 训练与曲线口径", "",
             "这是固定编码器后的下游任务头训练，编码器不更新。126 个头 = 3 个编码器 ×（3 种属性读取 + 4 种定位读取）× 2 种头 × 3 个种子。"
             "数据为 clean、100% 标注；训练 162770 张、验证 19867 张。最大 200 轮，patience=30，无 min_delta；AdamW，batch=1024，weight_decay=0.01。"
             "属性学习率恒定 1e-3，定位恒定 1e-4；没有学习率退火。MLP 为 hidden=256、GELU、dropout=0.1。", "",
             "横轴为从 1 开始的 epoch（原始日志从 0 开始）；左列是训练损失：属性为 BCE，定位为归一化坐标的 SmoothL1。"
             "右列是验证指标，不是验证损失：macro AP 越高越好，NME 越低越好。三种颜色对应种子 17/44/203；星号为验证最佳轮次，叉号为早停，方框为达到上限。"
             "图仅绘制实际记录，不补齐早停后的曲线，也不对变化中的种子集合求均值。", "",
             "表中‘百分点’=指标小数差×100；汇总先对每个种子计算，再求三种子的均值；SD 如有列出为三个下游种子间的样本 SD。"
             "epoch150 之前已停止的头，其‘150 轮之后增益’记为缺失，CSV 同时记录有效种子数。续训判断只用训练/验证记录，没有使用测试结果。", "",
             md_table(["模型", "任务头", "达到 200 轮上限", "早停"], statuses), "",
             "## 主要证据", "",
             "下表的全局读取均为 mean＋CLS。‘后期增益’比较各种子截至第 150 轮的最佳验证值与最终最佳验证值；全数达到 200 轮时就是第 150→200 轮的增益。", ""]
    rows = []
    for model in MODELS:
        for task, head, readout in FOCUS:
            g = grouped[(model, task, head, readout)]
            metric = "AP" if task == "attributes" else "NME"
            v150 = g["best_validation_through_epoch150_pct_mean_available"]
            valid = g["n_reached_epoch150"]
            gain = g["best_improvement_epoch150_to_actual_stop_pp_mean_available"]
            prefix = "+" if task == "attributes" else "−"
            rows.append([ZH[model], f"{'属性' if task == 'attributes' else '定位'} {head.upper()} / {READ_LABEL[readout]}",
                         g["stop_epochs"], g["best_epochs_1based"],
                         f"{metric} {g['best_validation_pct_mean']:.4f}%",
                         f"{v150:.4f}% → {g['best_validation_pct_mean']:.4f}%" if valid == 3 else "NA",
                         f"{prefix}{gain:.4f} pp" if valid == 3 else "NA"])
    lines += [md_table(["模型", "头/读取", "停止轮次 17/44/203", "最佳轮次 17/44/203", "最佳验证均值", "截至150轮→最终", "后期增益"], rows), ""]
    b_attr = grouped[(MODELS[1], "attributes", "mlp", "mean_cls")]
    b_spatial = grouped[(MODELS[1], "landmarks", "mlp", "spatial")]
    c_spatial = grouped[(MODELS[2], "landmarks", "mlp", "spatial")]
    lines += [
        "### 1. 属性线性头：仍有小幅改善，最值得延长上限", "",
        "两种 B 的 mean / CLS / mean＋CLS 线性属性头全部达到 200 轮，最佳轮次多接近末尾。mean＋CLS 的第 150→200 轮最佳 AP 增益分别约 +0.266 / +0.240 个百分点。"
        "原版同一头也达到上限，增益约 +0.150 个百分点。不能只延长 B 而保持原版 200 轮就宣称公平的结构比较。", "",
        "为了排除‘累计最佳曲线必然不下降’带来的误判，还检查了原始逐轮验证值：比较 191–200 与 181–190 轮的均值，"
        "两种 B 的 mean＋CLS 线性头三个种子都仍向好；数值在 per_head_convergence.csv 中。", "",
        "### 2. 属性 MLP：主要结果已平台，更多相同训练不太可能解决大差距", "",
        f"主套件 B 的 mean＋CLS MLP 在 {b_attr['best_epochs_1based']} 轮最佳，在 {b_attr['stop_epochs']} 轮全部早停；"
        f"第 150 轮之后的最佳 AP 平均只增 {b_attr['best_improvement_epoch150_to_actual_stop_pp_mean_available']:.4f} 个百分点。"
        f"从最佳轮次到停止时训练损失还下降 {b_attr['train_loss_reduction_after_best_pct_mean']:.3f}%，但最终验证 AP 平均下降 {b_attr['final_validation_worse_than_best_pp_mean']:.4f} 个百分点。", "",
        "countcost0 B 的同一头有两个种子早停，只有 seed17 达到 200 轮；该种子最佳在第 186 轮，第 180 轮之后的最佳 AP 只增约 0.011 个百分点。"
        "可以把尚未早停的头按统一规则继续观察，不应把两个已早停种子重新启动并重置早停计数。其他 MLP 读取有少量头仍到上限，完整状态见 CSV。", "",
        "### 3. 全局读取的定位 MLP：还在缓慢改善，但当前优先级较低", "",
        "两种 B 的 mean / CLS / mean＋CLS 定位 MLP 均达到 200 轮。mean＋CLS 的第 150→200 轮验证 NME 约减少 0.037 / 0.035 个百分点，"
        "第 180→200 轮只再减少约 0.009 / 0.013 个百分点，属于较小的边际收益。原始后期均值也在改善。"
        "它们的验证 NME 仍为 5.38% / 5.47%，明显高于空间读取的 3.79% / 3.92%。不能依据当前斜率外推何时追平。", "",
        "### 4. 空间读取的定位 MLP：训练损失下降，验证已经变差", "",
        f"主套件 B 在 {b_spatial['best_epochs_1based']} 轮最佳、{b_spatial['stop_epochs']} 轮早停。"
        f"最佳轮次之后训练 SmoothL1 又下降 {b_spatial['train_loss_reduction_after_best_pct_mean']:.2f}%，"
        f"但最终验证 NME 比最佳恶化 {b_spatial['final_validation_worse_than_best_pp_mean']:.4f} 个百分点。"
        f"countcost0 B 也类似：训练损失下降 {c_spatial['train_loss_reduction_after_best_pct_mean']:.2f}%，验证 NME 恶化 {c_spatial['final_validation_worse_than_best_pp_mean']:.4f} 个百分点。"
        "这些是验证表现已饱和或出现过拟合的证据，不支持简单增加相同学习率下的训练轮数。", "",
        "三种编码器的 spatial 线性定位头都在第 1 轮取得最佳、第 31 轮停止，不能把这种共同现象单独归因于 B 的特征质量；"
        "如研究该头，需要另设学习率/正则化实验，而非只加 epoch。", "",
        "## 建议与续训边界", "",
        "优先把属性线性头（mean、CLS、mean＋CLS）的上限延长至总计 300 轮；若到 300 仍有稳定验证增益，再考虑 400 轮。"
        "定位全局 MLP 可作为次优先级观察。统一保留 patience=30，继承既有最佳值和 bad_epochs，原版采用相同延长规则。"
        "这里的 300/400 是建议的上限，不是保证获得增益所需的轮数。", "",
        "固定编码器只续训任务头不会改善预训练编码器本身。已有曲线支持‘部分头尚未收敛’，但不支持‘B 与原版的大部分差距只是因为下游少训了几十轮’。"
        "本实验为可用检查点比较，预训练预算/学习率安排并不匹配；countcost0 是 step280000 冻结快照，不能称作当前最新最优权重。", "",
        "已检查的 6 个代表性 last.pt 保存了头权重、优化器、标准化参数、随机状态、轮次和早停计数，具备续训所需状态；没有逐个加载全部 126 个 checkpoint。"
        "现有训练器在完成回执存在时直接验证并返回，epochs 也是严格 contract 的一部分；不能在原目录简单改成 400 后重跑。"
        "真正续训应使用独立输出目录并显式记录 parent checkpoint/optimizer/RNG 的继承关系，保留原实验。"
        "改变学习率或重置 patience 则属于新方案，需与单纯延长上限分开评价。", "",
        "## 图表与复现", "",
        "- [主套件 B 曲线](joint_s12_b103_focus.png)",
        "- [countcost0 B 曲线](countcost0_b_snapshot_focus.png)",
        "- [原版曲线](baseline200_focus.png)",
        "- [第 150–200 轮验证放大图](late_validation_150_200.png)",
        "- [全部 126 个头曲线 PDF（12 页）](all_126_heads_training_curves.pdf)",
        "- [每头收敛统计](per_head_convergence.csv)",
        "- [每组收敛统计](group_convergence.csv)",
        "- [全部实际逐轮数据](observed_epoch_curves.csv)",
        "- [曲线数据与回执审计](curve_audit.json)", "",
        f"验证通过：{audit['verified_head_receipts']} 个训练回执哈希、{audit['verified_history_hashes']} 个 history 哈希、"
        f"{audit['verified_validation_metric_hashes']} 个最佳验证指标文件哈希，以及全部 {audit['epoch_history_rows']} 条逐轮记录的最佳值/最佳轮次/早停计数一致性。", "",
        "```bash", f"python {Path(__file__).resolve()}", "```", ""]
    (out / "训练曲线与续训建议.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    records, index, epoch_rows, audit = audit_histories(args.suite)
    rows, grouped = group_metrics(index)
    write_csv(args.outdir / "per_head_convergence.csv", [r["scalar"] for r in records])
    write_csv(args.outdir / "group_convergence.csv", rows)
    write_csv(args.outdir / "observed_epoch_curves.csv", epoch_rows)
    audit["atlas_pages"] = plot_all(args.outdir, index, grouped)
    report(args.outdir, args.suite, records, grouped, audit)
    audit["output_sha256"] = {p.name: digest(p) for p in sorted(args.outdir.iterdir())
                              if p.is_file() and p.name != "curve_audit.json"}
    write_json(args.outdir / "curve_audit.json", audit)
    print(json.dumps({k: audit[k] for k in ("verified_head_receipts", "epoch_history_rows", "groups", "status_counts", "atlas_pages", "training_launched")}, ensure_ascii=False))
    print(args.outdir)


if __name__ == "__main__":
    main()

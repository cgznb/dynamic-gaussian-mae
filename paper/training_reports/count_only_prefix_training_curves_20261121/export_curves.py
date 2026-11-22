#!/usr/bin/env python3
"""Export verified training curves for the count-only prefix suite.

The source logs are read as complete newline prefixes.  The script never
loads model checkpoints and writes an immutable log snapshot with hashes next
to the derived CSV, PNG, PDF, and JSON reports.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
import numpy as np


ROOT = Path("/projects/xts0030/public/cxx/gaussian_mae/experiments/count_only_prefix_2gpu_20261120")
OUT = Path("/projects/xts0030/public/cxx/gaussian_mae/reports/count_only_prefix_training_curves_20261121")
RUNS = [
    ("max512", "count_only_max512", "Query-bank capacity 512", 512),
    ("max1024", "count_only_max1024", "Query-bank capacity 1024", 1024),
]
SMOOTH_WIDTH = 51
FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
if Path(FONT).exists():
    font_manager.fontManager.addfont(FONT)
    FONT_NAME = font_manager.FontProperties(fname=FONT).get_name()
else:
    FONT_NAME = "DejaVu Sans"
plt.rcParams.update(
    {
        "font.family": [FONT_NAME, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def finite(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def trailing_mean(values: np.ndarray, width: int) -> np.ndarray:
    sums = np.r_[0.0, np.cumsum(values, dtype=float)]
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(0, ends - width)
    return (sums[ends] - sums[starts]) / (ends - starts)


def snapshot_events(path: Path) -> tuple[bytes, list[dict]]:
    raw = path.read_bytes()
    complete = raw[: raw.rfind(b"\n") + 1] if b"\n" in raw else b""
    events = [json.loads(line) for line in complete.splitlines() if line.strip()]
    if not events:
        raise RuntimeError(f"no complete events in {path}")
    return complete, events


def check_trace(events: list[dict], label: str) -> dict:
    train = [row for row in events if row.get("event") == "train"]
    validation = [row for row in events if row.get("event") == "validation"]
    completed = [row for row in events if row.get("event") == "completed"]
    if not train or not validation or len(completed) != 1:
        raise RuntimeError(f"{label}: incomplete event groups")
    for rows, fields in (
        (train, ["step", "epoch", "train_mse", "objective", "policy_loss", "cardinality_penalty"]),
        (validation, ["step", "epoch", "full_image_mse", "expected_count", "generated_count_mean"]),
    ):
        if any(not all(field in row for field in fields) for row in rows):
            raise RuntimeError(f"{label}: missing metric field")
        if any(not all(finite(row[field]) for field in fields if field in row) for row in rows):
            raise RuntimeError(f"{label}: non-finite metric")
        if any(a["step"] >= b["step"] for a, b in zip(rows, rows[1:])):
            raise RuntimeError(f"{label}: non-increasing steps")
    if any(a["epoch"] > b["epoch"] for a, b in zip(validation, validation[1:])):
        raise RuntimeError(f"{label}: non-increasing validation epochs")
    return {"train": train, "validation": validation, "completed": completed[0]}


def save_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "event",
        "logged_at",
        "step",
        "epoch",
        "batch",
        "learning_rate",
        "train_mse",
        "full_image_mse",
        "objective",
        "policy_loss",
        "cardinality_penalty",
        "expected_count",
        "raw_expected_count",
        "sampled_count_mean",
        "generated_count_mean",
        "generated_count_min",
        "generated_count_max",
        "visible_mse",
        "masked_mse",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (int(row.get("step", 0)), row.get("event", ""))))


def metric_arrays(trace: dict, steps_per_epoch: int) -> dict[str, np.ndarray]:
    train = trace["train"]
    validation = trace["validation"]
    arrays = {
        "tx": np.asarray([row["step"] / steps_per_epoch for row in train], dtype=float),
        "train_mse": np.asarray([row["train_mse"] for row in train], dtype=float),
        "objective": np.asarray([row["objective"] for row in train], dtype=float),
        "policy_loss": np.asarray([row["policy_loss"] for row in train], dtype=float),
        "cardinality_penalty": np.asarray([row["cardinality_penalty"] for row in train], dtype=float),
        "expected_count": np.asarray([row["expected_count"] for row in train], dtype=float),
        "raw_expected_count": np.asarray([row["raw_expected_count"] for row in train], dtype=float),
        "sampled_count_mean": np.asarray([row["sampled_count_mean"] for row in train], dtype=float),
        "vx": np.asarray([row["step"] / steps_per_epoch for row in validation], dtype=float),
        "val_mse": np.asarray([row["full_image_mse"] for row in validation], dtype=float),
        "val_expected_count": np.asarray([row["expected_count"] for row in validation], dtype=float),
        "val_generated_count_mean": np.asarray([row["generated_count_mean"] for row in validation], dtype=float),
    }
    arrays["train_mse_smooth"] = trailing_mean(arrays["train_mse"], SMOOTH_WIDTH)
    return arrays


def style_axis(ax):
    ax.grid(axis="y", which="major", color="#E4EAF0", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#526477")
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.4g}"))


def plot_branch(fig, axes, run, arrays, capacity, full=False):
    color_train = "#286BA6"
    color_val = "#D96A2B"
    color_expected = "#17836A"
    color_raw = "#7A56A3"
    color_sampled = "#9C6B30"
    color_policy = "#C33C54"
    color_penalty = "#17836A"
    color_objective = "#286BA6"

    tx, vx = arrays["tx"], arrays["vx"]
    train, val = arrays["train_mse"], arrays["val_mse"]
    best_index = int(np.argmin(val))
    best_x, best_y = vx[best_index], val[best_index]

    ax = axes[0]
    ax.plot(tx, train, color=color_train, alpha=0.20, linewidth=0.55, label="train MSE raw")
    ax.plot(tx, arrays["train_mse_smooth"], color=color_train, linewidth=1.35, label=f"train MSE trailing mean ({SMOOTH_WIDTH})")
    ax.plot(vx, val, color=color_val, linewidth=1.1, marker=".", markersize=2.4, label="validation MSE raw")
    ax.scatter([best_x], [best_y], marker="*", color="#17836A", s=120, zorder=5, label="best validation")
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("epoch")
    ax.set_ylabel("full-image RGB MSE")
    ax.set_title("MSE over the full training history", loc="left")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    style_axis(ax)

    ax = axes[1]
    recent_start = max(0.0, tx[-1] - 30.0)
    train_mask = tx >= recent_start
    val_mask = vx >= recent_start
    ax.plot(tx[train_mask], train[train_mask], color=color_train, alpha=0.26, linewidth=0.65)
    ax.plot(tx[train_mask], arrays["train_mse_smooth"][train_mask], color=color_train, linewidth=1.45)
    ax.plot(vx[val_mask], val[val_mask], color=color_val, linewidth=1.15, marker=".", markersize=3.0)
    ax.scatter([best_x], [best_y], marker="*", color="#17836A", s=105, zorder=5)
    ax.scatter([vx[-1]], [val[-1]], color=color_val, edgecolors="white", linewidths=0.5, s=30, zorder=5)
    visible = np.r_[train[train_mask], arrays["train_mse_smooth"][train_mask], val[val_mask]]
    lo, hi = float(np.min(visible)), float(np.max(visible))
    margin = max((hi - lo) * 0.14, hi * 0.001)
    ax.set_ylim(max(0.0, lo - margin), hi + margin)
    ax.text(
        0.03,
        0.97,
        f"best {best_y:.6f} @ epoch {best_x:.0f}\nlast {val[-1]:.6f} @ epoch {vx[-1]:.0f}",
        transform=ax.transAxes,
        va="top",
        color="#253E52",
        fontsize=8,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel("full-image RGB MSE")
    ax.set_title("Recent 30 epochs (validation points unsmoothed)", loc="left")
    style_axis(ax)

    ax = axes[2]
    ax.plot(tx, arrays["expected_count"], color=color_expected, linewidth=1.15, label="expected_count")
    ax.plot(tx, arrays["raw_expected_count"], color=color_raw, linewidth=0.95, label="raw_expected_count")
    ax.plot(tx, arrays["sampled_count_mean"], color=color_sampled, alpha=0.9, linewidth=0.9, label="sampled_count_mean")
    ax.plot(vx, arrays["val_expected_count"], color=color_expected, marker=".", markersize=2.5, linewidth=0.85, alpha=0.85, label="validation expected_count")
    ax.axhline(capacity, color="#6B7280", linestyle="--", linewidth=0.9, label=f"capacity {capacity}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("Gaussian count")
    ax.set_title("Count statistics", loc="left")
    ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)
    style_axis(ax)

    ax = axes[3]
    ax.plot(tx, arrays["objective"], color=color_objective, linewidth=0.8, alpha=0.85, label="objective")
    ax.plot(tx, arrays["policy_loss"], color=color_policy, linewidth=0.8, alpha=0.85, label="policy_loss")
    ax.plot(tx, arrays["cardinality_penalty"], color=color_penalty, linewidth=1.05, label="cardinality_penalty")
    ax.axhline(0.0, color="#8A96A3", linewidth=0.7)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss term")
    ax.set_title("Objective components logged during training", loc="left")
    ax.legend(loc="best", frameon=False, fontsize=8)
    style_axis(ax)

    for ax in axes:
        ax.set_xlim(0, tx[-1] + max(0.5, tx[-1] * 0.01))
    if full:
        fig.suptitle(f"{run['title']} | count-only prefix", x=0.06, y=0.992, ha="left", fontsize=15, color="#203449")
        fig.text(0.06, 0.952, f"{run['name']} | physical/effective batch 32 | BF16 | count_cost=0.001 | reference_budget=512", color="#526477", fontsize=9)
        fig.subplots_adjust(left=0.075, right=0.975, top=0.895, bottom=0.075, hspace=0.42)


def build_figures(histories: dict[str, dict], metadata: dict) -> None:
    colors = {"max512": "#286BA6", "max1024": "#D96A2B"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6))
    fig.suptitle("Count-only prefix training curves", x=0.06, y=0.985, ha="left", fontsize=17, color="#203449")
    fig.text(0.06, 0.958, "Raw train traces, 51-point trailing mean, unsmoothed validation, count and objective diagnostics", color="#526477", fontsize=9)

    for key, (trace, arrays, run, capacity) in histories.items():
        color = colors[key]
        axes[0, 0].plot(arrays["tx"], arrays["train_mse_smooth"], color=color, linewidth=1.45, label=f"{run['title']} train")
        axes[0, 0].plot(arrays["vx"], arrays["val_mse"], color=color, linewidth=1.05, marker=".", markersize=2.4, linestyle="--", label=f"{run['title']} validation")
        best = int(np.argmin(arrays["val_mse"]))
        axes[0, 0].scatter([arrays["vx"][best]], [arrays["val_mse"][best]], color=color, marker="*", s=105, zorder=5)
        axes[0, 1].plot(arrays["tx"], arrays["expected_count"], color=color, linewidth=1.2, label=f"{run['title']} expected")
        axes[0, 1].plot(arrays["vx"], arrays["val_generated_count_mean"], color=color, linewidth=0.85, marker=".", markersize=2.5, linestyle="--", label=f"{run['title']} val generated")
        axes[1, 0].plot(arrays["tx"], arrays["cardinality_penalty"], color=color, linewidth=1.25, label=f"{run['title']} penalty")
        axes[1, 0].plot(arrays["tx"], arrays["policy_loss"], color=color, linewidth=0.8, alpha=0.65, linestyle="--", label=f"{run['title']} policy")
        axes[1, 1].plot(arrays["tx"], arrays["objective"], color=color, linewidth=1.0, label=f"{run['title']} objective")

    ax = axes[0, 0]
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("epoch")
    ax.set_ylabel("full-image RGB MSE")
    ax.set_title("MSE comparison", loc="left")
    style_axis(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=7, ncol=2)

    ax = axes[0, 1]
    ax.set_xlabel("epoch")
    ax.set_ylabel("Gaussian count")
    ax.set_title("Expected and validation-generated counts", loc="left")
    ax.axhline(512, color="#6B7280", linestyle=":", linewidth=0.8, label="capacity 512")
    ax.axhline(1024, color="#9CA3AF", linestyle="--", linewidth=0.8, label="capacity 1024")
    style_axis(ax)
    ax.legend(loc="best", frameon=False, fontsize=7, ncol=2)

    ax = axes[1, 0]
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss term")
    ax.set_title("Quantity constraint and policy term", loc="left")
    ax.axhline(0.0, color="#8A96A3", linewidth=0.7)
    style_axis(ax)
    ax.legend(loc="best", frameon=False, fontsize=7, ncol=2)

    ax = axes[1, 1]
    ax.set_xlabel("epoch")
    ax.set_ylabel("objective")
    ax.set_title("Full optimization objective", loc="left")
    style_axis(ax)
    ax.legend(loc="best", frameon=False, fontsize=8)
    fig.text(0.06, 0.03, "Stars mark the best validation MSE within each branch; validation points are not smoothed.", color="#526477", fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.075, hspace=0.38, wspace=0.22)
    fig.savefig(OUT / "overview.png", dpi=180)
    fig.savefig(OUT / "training_curves.pdf")
    plt.close(fig)

    for key, (trace, arrays, run, capacity) in histories.items():
        fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.5))
        plot_branch(fig, axes.reshape(-1), run, arrays, capacity, full=True)
        fig.savefig(OUT / f"{key}_curves.png", dpi=180)
        if key == "max512":
            fig.savefig(OUT / "max512_curves.pdf")
        else:
            fig.savefig(OUT / "max1024_curves.pdf")
        plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    histories: dict[str, tuple[dict, dict[str, np.ndarray], dict, int]] = {}
    verification = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(ROOT),
        "output_root": str(OUT),
        "smoothing": f"trailing unweighted mean over {SMOOTH_WIDTH} logged training points",
        "validation_smoothing": "none",
        "checkpoints_loaded": False,
        "training_processes_modified": False,
        "runs": {},
    }
    summary_rows = []
    for key, dirname, title, capacity in RUNS:
        directory = ROOT / dirname
        events_path = directory / "training" / "events.jsonl"
        raw, events = snapshot_events(events_path)
        trace = check_trace(events, key)
        config_path = directory / "training" / "config.json"
        completion_path = directory / "training" / "completion.json"
        config = json.loads(config_path.read_text())
        completion = json.loads(completion_path.read_text())
        steps_per_epoch = int(config.get("steps_per_epoch", completion["lr_schedule"]["steps_per_epoch"]))
        arrays = metric_arrays(trace, steps_per_epoch)
        run = {"name": dirname, "title": title}
        histories[key] = (trace, arrays, run, capacity)

        snapshot_path = OUT / f"{key}_events_snapshot.jsonl"
        snapshot_path.write_bytes(raw)
        csv_path = OUT / f"{key}_metrics.csv"
        save_csv(csv_path, trace["train"] + trace["validation"])
        digest = hashlib.sha256(raw).hexdigest()
        best_index = int(np.argmin(arrays["val_mse"]))
        completed = trace["completed"]
        verification["runs"][key] = {
            "events_source": str(events_path),
            "events_snapshot": str(snapshot_path),
            "events_snapshot_sha256": digest,
            "events_snapshot_bytes": len(raw),
            "event_count": len(events),
            "train_points": len(trace["train"]),
            "validation_points": len(trace["validation"]),
            "finite_trace": True,
            "strictly_increasing_train_steps": True,
            "strictly_increasing_validation_steps": True,
            "completion_status": completed.get("status"),
            "checkpoint_sha256_from_completion": completed.get("checkpoint_sha256"),
            "checkpoint_was_loaded": False,
            "capacity": capacity,
            "steps_per_epoch": steps_per_epoch,
        }
        summary_rows.append(
            {
                "run": key,
                "title": title,
                "capacity": capacity,
                "status": completed.get("status"),
                "epochs_completed": completed.get("full_epochs_completed"),
                "best_epoch": trace["validation"][best_index]["epoch"],
                "best_val_mse": trace["validation"][best_index]["full_image_mse"],
                "last_epoch": trace["validation"][-1]["epoch"],
                "last_val_mse": trace["validation"][-1]["full_image_mse"],
                "last_expected_count": trace["validation"][-1]["expected_count"],
                "last_generated_count_mean": trace["validation"][-1]["generated_count_mean"],
                "min_cardinality_penalty": float(np.min(arrays["cardinality_penalty"])),
                "max_cardinality_penalty": float(np.max(arrays["cardinality_penalty"])),
                "last_cardinality_penalty": float(arrays["cardinality_penalty"][-1]),
                "min_policy_loss": float(np.min(arrays["policy_loss"])),
                "max_policy_loss": float(np.max(arrays["policy_loss"])),
            }
        )

    build_figures(histories, verification)
    with (OUT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    (OUT / "summary.json").write_text(json.dumps({"verification": verification, "runs": summary_rows}, indent=2) + "\n")
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps({"output": str(OUT), "runs": summary_rows}, indent=2))


if __name__ == "__main__":
    main()

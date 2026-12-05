#!/usr/bin/env python3
"""Plot existing 90-epoch probe validation traces; no inference or training."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_SOURCE = Path(
    "/projects/xts0030/public/cxx/gaussian_mae/evals/"
    "imagenet1k_vitb_camera_20261202/online_linear_probe_90ep"
)
VARIANTS = (
    ("fixed", "Fixed", "#2166AC"),
    ("camera_head", "Camera Head", "#D55E00"),
    ("camera_token", "Camera Token", "#168466"),
)
HEADS = (
    ("lars_mean", "A  LARS | Mean patch (768d)"),
    ("lars_cls", "B  LARS | CLS (768d)"),
    ("lars_mean_cls", "C  LARS | Mean + CLS (1536d)"),
    ("adamw_mean", "D  AdamW | Mean patch (768d)"),
    ("adamw_cls", "E  AdamW | CLS (768d)"),
)


def read_traces(source: Path) -> dict[str, dict[str, np.ndarray]]:
    traces = {}
    for variant, _, _ in VARIANTS:
        path = source / variant / "metrics.csv"
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        epochs = np.array([int(row["epoch"]) for row in rows])
        if not np.array_equal(epochs, np.arange(1, 91)):
            raise ValueError(f"Expected exactly epochs 1..90 in {path}")
        if int(rows[-1]["step"]) != 28080:
            raise ValueError(f"Unexpected final step in {path}")
        traces[variant] = {"epoch": epochs}
        for head, _ in HEADS:
            values = np.array([float(row[f"{head}_val_top1"]) for row in rows])
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {head} validation values in {path}")
            traces[variant][head] = values
    return traces


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("#FAFBFC")
    ax.grid(axis="both", color="#DDE2E6", linewidth=0.65, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9AA4AD")
    ax.set_xlabel("Probe training epoch")
    ax.set_ylabel("Validation Top-1 (%)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    traces = read_traces(args.source)
    args.output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 14.0))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.065, top=0.865, hspace=0.36, wspace=0.22)
    fig.suptitle(
        "ImageNet-1K: online linear probe validation curves",
        x=0.5,
        y=0.975,
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.946,
        "400-epoch pretrained camera variants | Frozen encoder | Unmasked input | Validation N = 50,000",
        ha="center",
        fontsize=11.5,
        color="#3D4751",
    )
    fig.text(
        0.5,
        0.924,
        "Raw validation points, no smoothing | Single pretraining seed and probe seed (44) | Final = epoch 90",
        ha="center",
        fontsize=11,
        color="#3D4751",
    )

    legend_handles = []
    for panel, (head, title) in zip(axes.flat, HEADS):
        for variant, label, color in VARIANTS:
            epochs = traces[variant]["epoch"]
            vals = traces[variant][head]
            (line,) = panel.plot(
                epochs,
                vals,
                color=color,
                label=label,
                linewidth=1.8,
                marker="o",
                markersize=2.3,
                markeredgewidth=0,
                alpha=0.95,
            )
            panel.plot(90, vals[-1], "o", color=color, markersize=5, markeredgecolor="white", markeredgewidth=0.7)
            if head == HEADS[0][0]:
                legend_handles.append(line)
        panel.set_title(title, loc="left", pad=10)
        panel.set_xlim(0, 93)
        panel.set_ylim(0, 47)
        panel.set_xticks([1, 15, 30, 45, 60, 75, 90])
        panel.set_yticks([0, 10, 20, 30, 40])
        panel.axvline(90, color="#818B94", linestyle=":", linewidth=0.8, zorder=0)
        style_axis(panel)
        panel.text(0.04, 0.215, "Epoch 90 Top-1", transform=panel.transAxes, fontsize=9.5, fontweight="bold", color="#38444F")
        for i, (variant, label, color) in enumerate(VARIANTS):
            panel.text(
                0.04,
                0.16 - i * 0.052,
                f"{label}: {traces[variant][head][-1]:.3f}%",
                transform=panel.transAxes,
                fontsize=9.5,
                color=color,
            )

    zoom = axes.flat[5]
    head = "lars_mean_cls"
    for variant, label, color in VARIANTS:
        epochs = traces[variant]["epoch"]
        keep = epochs >= 60
        vals = traces[variant][head]
        zoom.plot(epochs[keep], vals[keep], color=color, linewidth=1.8, marker="o", markersize=3.4, markeredgewidth=0)
        zoom.annotate(
            f"{vals[-1]:.3f}%",
            (90, vals[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=color,
        )
    zoom.set_title("F  LARS | Mean + CLS: late training", loc="left", pad=10)
    zoom.set_xlim(59, 96)
    zoom.set_ylim(38.5, 43.25)
    zoom.set_xticks([60, 65, 70, 75, 80, 85, 90])
    zoom.set_yticks([39, 40, 41, 42, 43])
    zoom.axvline(90, color="#818B94", linestyle=":", linewidth=0.8, zorder=0)
    style_axis(zoom)
    fig.legend(legend_handles, [v[1] for v in VARIANTS], loc="upper center", bbox_to_anchor=(0.5, 0.907), ncol=3, frameon=False, fontsize=12, handlelength=2.5, columnspacing=3)
    fig.text(
        0.075,
        0.025,
        "Each model: 5 separate probe heads trained together for 90 epochs (28,080 steps). "
        "Lines connect observed validation points; no error bars across seeds.",
        ha="left",
        fontsize=9.3,
        color="#52606B",
    )

    stem = args.output / "online_probe_validation_curves"
    for suffix in ("png", "pdf"):
        target = stem.with_suffix(f".{suffix}")
        fig.savefig(target, dpi=200, bbox_inches="tight", pad_inches=0.18)
        print(f"Saved {target} ({target.stat().st_size:,} bytes)")
    plt.close(fig)


if __name__ == "__main__":
    main()

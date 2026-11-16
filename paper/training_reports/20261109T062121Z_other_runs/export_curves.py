#!/usr/bin/env python3
"""Read complete log lines once and export three independent training histories."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments')
RUNS = [
    ('baseline_b32', '原版 GMAE · batch32', 'paper_recipe_200ep_20261107/baseline_200ep_seed44_b32', 1),
    ('dynamic_b32', '旧 dynamic · batch32', 'paper_recipe_200ep_20261107/dynamic_200ep_seed44_b32', 0),
    ('dynamic_b64', 'dynamic · batch64', 'dynamic_gpu1_batch_20261108/dynamic_200ep_seed44_b64', 1),
]
TZ = timezone(timedelta(hours=8))
FONT = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({
    'font.family': [font_manager.FontProperties(fname=FONT).get_name(), 'DejaVu Sans'],
    'axes.unicode_minus': False, 'font.size': 10, 'axes.spines.top': False,
    'axes.spines.right': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'mathtext.fontset': 'dejavusans',
})


def smooth(values, width=10):
    sums = np.r_[0., np.cumsum(values)]
    end = np.arange(1, len(values) + 1)
    start = np.maximum(0, end - width)
    return (sums[end] - sums[start]) / (end - start)


histories = []
summaries = []
for key, label, relative, gpu in RUNS:
    directory = ROOT / relative
    config = json.loads((directory / 'config.json').read_text())
    raw = (directory / 'events.jsonl').read_bytes()
    raw = raw[:raw.rfind(b'\n') + 1]
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    train = [row for row in events if row.get('event') == 'train']
    val = [row for row in events if row.get('event') == 'validation']
    for rows, metric in [(train, 'train_mse'), (val, 'full_image_mse')]:
        assert rows and all(np.isfinite(row[metric]) and row[metric] > 0 for row in rows)
        assert all(a['step'] < b['step'] for a, b in zip(rows, rows[1:]))
    fields = ['event', 'logged_at', 'step', 'epoch', 'learning_rate', 'train_mse',
              'full_image_mse', 'samples_per_second', 'expected_count']
    with (OUT / f'{key}_metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(sorted(train + val, key=lambda row: (row['step'], row['event'])))
    best = min(val, key=lambda row: row['full_image_mse'])
    spe = config['steps_per_epoch']
    summary = dict(key=key, label=label, directory=str(directory), gpu=gpu,
        latest_training=train[-1], latest_validation=val[-1], best_validation=best,
        epoch_fraction=train[-1]['step'] / spe, total_steps=config['epochs'] * spe,
        steps_per_epoch=spe, target_epochs=config['epochs'],
        peak_lr=config['lr'], warmup_epochs=config['warmup_epochs'],
        completion_receipt=(directory / 'completion.json').exists(),
        failure_receipt=(directory / 'failure.json').exists(),
        event_log_sha256=hashlib.sha256(raw).hexdigest(), snapshot_bytes=len(raw),
        train_points=len(train), validation_points=len(val))
    summaries.append(summary)
    histories.append((train, val, summary))

fig, axes = plt.subplots(3, 2, figsize=(14, 12.6))
fig.subplots_adjust(left=.075, right=.975, top=.855, bottom=.105, hspace=.56, wspace=.23)
fig.suptitle('另外三个实验：训练与验证曲线', x=.075, y=.975, ha='left',
             fontsize=21, color='#203449')
created = datetime.now(TZ)
fig.text(.075, .936, f'日志快照：{created:%Y年%m月%d日 %H:%M}（北京时间）  |  全图 RGB MSE，越低越好',
         color='#4B5D70', fontsize=11)
fig.legend(handles=[
    Line2D([], [], color='#286BA6', alpha=.25, lw=1, label='训练 MSE：原始日志'),
    Line2D([], [], color='#286BA6', lw=1.8, label='训练 MSE：后向10个日志点均值'),
    Line2D([], [], color='#D96A2B', lw=1.5, label='验证 MSE：原始点，未平滑'),
    Line2D([], [], color='#17836A', marker='*', lw=0, markersize=11, label='历史最佳验证'),
], loc='upper left', bbox_to_anchor=(.065, .919), ncol=4, frameon=False, fontsize=9)

for row_index, (train, val, summary) in enumerate(histories):
    spe = summary['steps_per_epoch']
    tx = np.array([item['step'] / spe for item in train])
    ty = np.array([item['train_mse'] for item in train])
    vx = np.array([item['step'] / spe for item in val])
    vy = np.array([item['full_image_mse'] for item in val])
    best = summary['best_validation']
    best_x, best_y = best['step'] / spe, best['full_image_mse']
    for col in range(2):
        ax = axes[row_index, col]
        lower = 0 if col == 0 else max(0, tx[-1] - 20)
        ax.plot(tx, ty, color='#286BA6', alpha=.22, lw=.65)
        ax.plot(tx, smooth(ty), color='#286BA6', lw=1.5)
        ax.plot(vx, vy, color='#D96A2B', lw=1.1, marker='.' if col == 1 else None, ms=3)
        ax.scatter([best_x], [best_y], marker='*', color='#17836A', s=120, zorder=5)
        ax.scatter([vx[-1]], [vy[-1]], s=30, color='#D96A2B', edgecolors='white', zorder=5)
        if col == 0:
            ax.set_yscale('log')
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            visible = np.r_[ty[tx >= lower], smooth(ty)[tx >= lower], vy[vx >= lower]]
            lo, hi = visible.min(), visible.max()
            margin = max((hi - lo) * .12, hi * .0005)
            ax.set_ylim(max(0, lo - margin), hi + margin)
            ax.text(.03, .97, f'最佳 {best_y:.6f}（第 {best_x:.2f} 轮）\n'
                    f'最近 {vy[-1]:.6f}（第 {vx[-1]:.2f} 轮）',
                    transform=ax.transAxes, va='top', color='#253E52', fontsize=9,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
        ax.set_xlim(lower, tx[-1] + max(.2, (tx[-1] - lower) * .015))
        ax.set_title(f"{summary['label']}  |  " + ('全程（纵轴对数）' if col == 0 else '最近20轮（纵轴线性）'),
                     loc='left', fontsize=11, pad=12)
        ax.set_xlabel('训练轮数（epoch）')
        ax.set_ylabel('重建 MSE')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.4g}'))
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.grid(axis='y', which='major', color='#E4EAF0', lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors='#526477')

fig.text(.075, .056,
         '三者使用同一组256张官方验证图；每个实验按自己的训练进度绘制，尚未全部完成。训练曲线仅含重建 MSE。',
         color='#526477', fontsize=9)
fig.text(.075, .029,
         'batch32 每轮5,087次更新，batch64 每轮2,544次更新；相同轮数下更新预算不同。近期面板保留全部原始波动。',
         color='#526477', fontsize=9)
for extension in ['png', 'pdf', 'svg']:
    fig.savefig(OUT / f'other_three_training_curves.{extension}', dpi=155)
plt.close(fig)
(OUT / 'summary.json').write_text(json.dumps(dict(created_at=created.isoformat(),
    metric='full-image RGB MSE', validation_smoothing='none',
    training_smoothing='trailing unweighted mean of 10 logged training MSE points',
    runs=summaries), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
for summary in summaries:
    print(json.dumps({key: summary[key] for key in ['key', 'epoch_fraction', 'latest_training',
        'latest_validation', 'best_validation', 'completion_receipt', 'failure_receipt']}, ensure_ascii=False))
print(OUT / 'other_three_training_curves.png')

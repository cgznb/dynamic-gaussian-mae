#!/usr/bin/env python3
"""Join preserved GMAE continuation logs and plot the RGB monitor histories."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np

STORAGE = Path('/projects/xts0030/public/cxx/gaussian_mae')
EXPERIMENT = STORAGE / 'experiments/intensity_poisson_20261105'
SOURCES = {
    'baseline': [Path('/personal_fast_storage/GMAE/runs/celeba_2ep_seed44_b32_v1'),
                 STORAGE / 'runs/celeba_50ep_seed44_b32_v1',
                 STORAGE / 'runs/celeba_75ep_seed44_b32_v1'],
    'dynamic': [EXPERIMENT / 'pilot_2ep_seed44_b32_v1',
                EXPERIMENT / 'intensity_50ep_seed44_b32_v1',
                EXPERIMENT / 'intensity_75ep_seed44_b32_v1'],
}
COLORS = {'baseline': '#3168a2', 'dynamic': '#d7772b'}
LABELS = {'baseline': '原版', 'dynamic': '动态版'}
STEPS_PER_EPOCH = 5087


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_logs():
    joined, source_info, duplicates, checks = {}, [], {}, {}
    for model, runs in SOURCES.items():
        events, duplicates[model] = {}, []
        for run in runs:
            path = run / 'metrics.csv'
            with path.open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            source_info.append({'model': model, 'run': str(run), 'path': str(path),
                                'sha256': sha256(path), 'row_count': len(rows),
                                'lineage': str(run / 'lineage.json') if (run / 'lineage.json').exists() else None})
            for line_no, row in enumerate(rows, 2):
                kind = 'train' if row.get('train_mse') else 'validation'
                if not row.get('train_mse') and not row.get('val_mse'):
                    raise ValueError(f'Unknown metric row {path}:{line_no}')
                record = {k: v for k, v in row.items() if v != ''}
                for k in ['step', 'epoch', 'batch']:
                    record[k] = int(record[k])
                for k in list(record):
                    if k not in ['step', 'epoch', 'batch', 'time']:
                        record[k] = float(record[k])
                record.update(model=model, kind=kind, epoch_fraction=record['step'] / STEPS_PER_EPOCH,
                              source_path=str(path), source_line=line_no)
                assert np.isfinite(record.get('train_mse', record.get('val_mse')))
                key = kind, record['step']
                if key in events:
                    duplicates[model].append({'kind': kind, 'step': record['step'],
                                              'discarded': events[key]['source_path'],
                                              'kept': str(path)})
                events[key] = record
        joined[model] = sorted(events.values(), key=lambda row: (row['step'], row['kind']))
        val = [row for row in joined[model] if row['kind'] == 'validation']
        best = min(val, key=lambda row: row['val_mse'])
        receipt = json.loads((runs[-1] / 'completion.json').read_text())
        assert receipt['status'] == 'completed'
        assert receipt['full_epochs_completed'] == 75
        assert receipt['step'] == 381525 == max(row['step'] for row in joined[model])
        assert np.isclose(best['val_mse'], receipt['best_val_mse'], rtol=0, atol=1e-15)
        assert val[0]['step'] == 0
        checks[model] = {'best_step': best['step'], 'best_epoch_fraction': best['epoch_fraction'],
                         'best_val_mse': best['val_mse'], 'best_epoch_number': int(np.ceil(best['epoch_fraction'])),
                         'best_generated_count_mean': best.get('val_generated_count_mean'),
                         'matches_completion_best': True, 'last_step': receipt['step'],
                         'observed_validation_points': len(val),
                         'observed_training_points': sum(row['kind'] == 'train' for row in joined[model])}
    return joined, source_info, duplicates, checks


def series(rows, kind, key):
    selected = [r for r in rows if r['kind'] == kind and key in r]
    return np.array([r['epoch_fraction'] for r in selected]), np.array([r[key] for r in selected])


def per_epoch(x, y):
    bins = np.clip(np.ceil(x).astype(int) - 1, 0, 74)
    return np.array([i + .5 for i in np.unique(bins)]), np.array([y[bins == i].mean() for i in np.unique(bins)])


def trailing(x, y, width=.5):
    return np.array([y[(x >= point - width) & (x <= point)].mean() for point in x])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=EXPERIMENT / 'training_review_75ep_20261107')
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    font_path = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({'font.family': [font_manager.FontProperties(fname=str(font_path)).get_name(), 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'font.size': 10,
                         'axes.titlesize': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    joined, source_info, duplicates, checks = read_logs()
    fields = sorted({key for rows in joined.values() for row in rows for key in row})
    with (args.outdir / 'training_metrics_joined.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(row for rows in joined.values() for row in rows)

    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    figure.subplots_adjust(left=.075, right=.975, top=.88, bottom=.15, hspace=.39, wspace=.25)
    for model, rows in joined.items():
        color, label = COLORS[model], LABELS[model]
        tx, ty = series(rows, 'train', 'train_mse')
        vx, vy = series(rows, 'validation', 'val_mse')
        ex, ey = per_epoch(tx, ty)
        axes[0, 0].plot(tx, ty, color=color, alpha=.12, lw=.5)
        axes[0, 0].plot(ex, ey, color=color, lw=2, label=label)
        axes[0, 1].plot(vx, vy, color=color, alpha=.22, lw=.65)
        axes[0, 1].plot(vx, np.minimum.accumulate(vy), color=color, lw=1.9, label=label+'历史最优')
        late = vx >= 50
        axes[1, 0].plot(vx[late], vy[late], color=color, alpha=.2, lw=.7)
        axes[1, 0].plot(vx[late], trailing(vx, vy)[late], color=color, lw=1.7, label=label+'最近0.5轮均值')
        axes[1, 0].plot(vx[late], np.minimum.accumulate(vy)[late], color=color, lw=1.2, ls='--')
        best = checks[model]
        bx, by = best['best_epoch_fraction'], best['best_val_mse']
        axes[1, 0].scatter([bx], [by], marker='*', s=165, color=color, edgecolors='white', linewidth=.7, zorder=6)
        text_xy = (64, .00653) if model == 'baseline' else (52, .00717)
        axes[1, 0].annotate(f"{label} best={by:.6f}\n第{best['best_epoch_number']}轮 / step {best['best_step']}",
                            xy=(bx, by), xytext=text_xy, fontsize=9, color=color,
                            arrowprops={'arrowstyle': '-', 'color': color, 'lw': .8},
                            bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .8})
    axes[0, 0].set(title='① 训练重建误差：持续下降', ylabel='RGB MSE（对数坐标，越低越好）', yscale='log', xlim=(0, 75))
    axes[0, 1].set(title='② 验证误差：原始记录与历史最优', ylabel='固定256张验证图 MSE（对数坐标）', yscale='log', xlim=(0, 75))
    for axis in axes[0]:
        axis.yaxis.set_major_locator(FixedLocator([.006, .01, .02, .04, .08]))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:g}'))
        axis.yaxis.set_minor_formatter(NullFormatter())
    axes[1, 0].set(title='③ 追加25轮：放大查看波动与 best', ylabel='固定256张验证图 MSE', xlim=(50, 75.5), ylim=(.0063, .0092))
    kx, ky = series(joined['dynamic'], 'validation', 'val_generated_count_mean')
    axes[1, 1].plot(kx, ky, color=COLORS['dynamic'], alpha=.22, lw=.65)
    axes[1, 1].plot(kx, trailing(kx, ky), color=COLORS['dynamic'], lw=1.8, label='动态版：验证集平均 K（最近0.5轮均值）')
    axes[1, 1].axhline(512, color=COLORS['baseline'], ls='--', lw=1.5, label='原版：固定512')
    cbest = checks['dynamic']
    axes[1, 1].scatter([cbest['best_epoch_fraction']], [cbest['best_generated_count_mean']],
                       marker='*', s=165, color=COLORS['dynamic'], edgecolors='white', zorder=6)
    axes[1, 1].annotate(f"动态版 best 对应 K={cbest['best_generated_count_mean']:.1f}",
                        xy=(cbest['best_epoch_fraction'], cbest['best_generated_count_mean']), xytext=(35, 460),
                        fontsize=9, arrowprops={'arrowstyle': '-', 'color': '.4', 'lw': .8},
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .8})
    axes[1, 1].set(title='④ 动态生成数量：随训练变化，并非单调下降', ylabel='每张验证图的平均 Gaussian 数量 K', xlim=(0, 75),
                   ylim=(min(300, float(ky.min()) - 15), max(540, float(ky.max()) + 15)))
    for axis in axes.ravel():
        axis.set_xlabel('各方案自身累计训练轮数（step / 5087）')
        axis.axvline(50, color='#666666', ls=':', lw=1.3)
        axis.grid(alpha=.15)
        axis.legend(frameon=False, fontsize=8.5, loc='upper right')
    figure.suptitle('GMAE 原版与动态生成方案｜完整 0–75 轮训练曲线', fontsize=19, y=.97)
    figure.text(.5, .915, '蓝色：原版　橙色：动态版　竖虚线：第50轮续训起点　星号：训练监控选出的各自 best',
                ha='center', fontsize=11)
    figure.text(.075, .075, '①浅线为已记录的训练RGB MSE；实线为每轮日志均值，不等于完整逐样本epoch均值。②浅线为每次验证，实线为历史最优。\n'
                '③浅线为每次验证，实线为向后0.5轮均值，横向虚线段为历史最优轨迹。④数量使用确定性验证模式，不是训练时随机采样数量。\n'
                '曲线均为 batch32 训练监控口径；与 batch8 配对重建评估的数值不可混用。动态版继承原版2轮兼容权重后另训自身75轮，初始化经历不同。',
                fontsize=9, ha='left', va='center', linespacing=1.6)
    for suffix in ['png', 'pdf']:
        figure.savefig(args.outdir / f'training_curves.{suffix}', dpi=170, bbox_inches='tight')
    plt.close(figure)
    manifest = {'source_files': source_info, 'source_sha256': sha256(Path(__file__)),
                'steps_per_epoch': STEPS_PER_EPOCH, 'final_epochs': 75,
                'deduplication': {'key': ['model', 'kind', 'step'], 'policy': 'later continuation wins', 'replacements': duplicates},
                'checks': checks, 'all_checks_passed': True,
                'notes': ['All six preserved stage logs were available; no missing early history.',
                          'Epoch axes use each model own training counter; dynamic inherited two-epoch compatible baseline weights first.',
                          'Training per-epoch means summarize logged MSE windows, not full per-sample epoch aggregates.',
                          'All quantitative monitor values use training validation batch32, never paired evaluation batch8.',
                          'Count curve uses deterministic validation-generated count mean.',
                          'Best markers use true unsmoothed minima and agree with completion receipts.',
                          'No model checkpoints, source training files, or protected source logs were modified.'],
                'artifacts': {name: str(args.outdir / name) for name in ['training_curves.png', 'training_curves.pdf', 'training_metrics_joined.csv']}}
    (args.outdir / 'curve_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'outdir': str(args.outdir), 'checks': checks, 'duplicates': duplicates}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

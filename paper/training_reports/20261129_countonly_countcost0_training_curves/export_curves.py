#!/usr/bin/env python3
"""CPU-only, reproducible plots from fixed complete-line prefixes of live logs."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, NullFormatter, FuncFormatter, LogLocator
import numpy as np

ROOT = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments/countonly_countcost0_1gpu_zenith_20261125_r2')
OUT = Path(__file__).resolve().parent
SNAP = OUT / 'source_snapshot'
KEYS = ('max512', 'max1024')
COLORS = {'max512': '#2069A8', 'max1024': '#D87326'}
WIDTH = 51
FONT = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
font_manager.fontManager.addfont(str(FONT))
plt.rcParams.update({
    'font.family': ['DejaVu Sans', font_manager.FontProperties(fname=str(FONT)).get_name()],
    'mathtext.fontset': 'dejavusans',
    'axes.unicode_minus': False, 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42,
    'axes.titlepad': 12,
})


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')


def snapshot():
    """Reuse sealed snapshots on rerender; never follow a moving source file."""
    receipt = SNAP / 'receipt.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    SNAP.mkdir(parents=True, exist_ok=True)
    meta = {'snapshot_started_utc': now(), 'source_root': str(ROOT), 'runs': {}}
    for key in KEYS:
        source = ROOT / f'count_only_{key}' / 'training'
        path = source / 'events.jsonl'
        captured_at = now()
        with path.open('rb') as handle:
            size = os.fstat(handle.fileno()).st_size
            data = handle.read(size)
        data = data[:data.rfind(b'\n') + 1]
        if not data:
            raise RuntimeError(f'No complete records: {path}')
        target = SNAP / f'{key}_events.jsonl.gz'
        target.write_bytes(gzip.compress(data, mtime=0))
        copied = {}
        for name in ('config.json', 'lineage.json', 'manifest.json', 'progress.json',
                     'validation_filenames.json', 'completion.json'):
            p = source / name
            if p.exists():
                raw = p.read_bytes()
                (SNAP / f'{key}_{name}').write_bytes(raw)
                copied[name] = hashlib.sha256(raw).hexdigest()
        meta['runs'][key] = {
            'captured_at_utc': captured_at, 'source': str(path),
            'source_bytes_at_open': size, 'complete_prefix_bytes': len(data),
            'omitted_partial_line_bytes': size - len(data),
            'snapshot': str(target), 'uncompressed_sha256': hashlib.sha256(data).hexdigest(),
            'copied_files_sha256': copied,
        }
    meta['snapshot_finished_utc'] = now()
    dump(receipt, meta)
    return meta


def trailing_mean(values):
    sums = np.r_[0., np.cumsum(values, dtype=float)]
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(0, ends - WIDTH)
    return (sums[ends] - sums[starts]) / (ends - starts)


def csv_write(path, rows, columns=None):
    columns = columns or list(rows[0])
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def load_run(key, receipt):
    data = gzip.decompress((SNAP / f'{key}_events.jsonl.gz').read_bytes())
    assert hashlib.sha256(data).hexdigest() == receipt['runs'][key]['uncompressed_sha256']
    events = [json.loads(line) for line in data.splitlines() if line.strip()]
    config = json.loads((SNAP / f'{key}_config.json').read_text())
    train = [r for r in events if r['event'] == 'train']
    val = [r for r in events if r['event'] == 'validation']
    completed = [r for r in events if r['event'] == 'completed']
    spe = config['steps_per_epoch']
    for rows, fields in ((train, ('train_mse', 'expected_count', 'raw_expected_count', 'sampled_count_mean')),
                         (val, ('full_image_mse', 'masked_mse', 'visible_mse', 'generated_count_mean'))):
        assert rows and all(a['step'] < b['step'] for a, b in zip(rows, rows[1:]))
        assert all(np.isfinite(r[f]) for r in rows for f in fields)
    assert [r['epoch'] for r in val] == list(range(1, len(val) + 1))
    assert all(r['step'] == r['epoch'] * spe and r['samples'] == 256 for r in val)
    assert config['count_cost'] == 0 and config['early_stop_patience'] == 0
    assert config['epochs'] == 200 and config['gradient_accumulation'] == 1
    assert all(r['cardinality_penalty'] == 0 for r in train)
    best = min(val, key=lambda r: r['full_image_mse'])
    progress = json.loads((SNAP / f'{key}_progress.json').read_text())
    recorded_best = progress.get('best_val', progress.get('best_val_mse'))
    assert np.isclose(recorded_best, best['full_image_mse'], rtol=0, atol=1e-14)
    if completed:
        assert len(completed) == 1 and len(val) == config['epochs']
    a = {'tx': np.array([r['step'] / spe for r in train]),
         'vx': np.array([r['step'] / spe for r in val]),
         'ty': np.array([r['train_mse'] for r in train]),
         'vy': np.array([r['full_image_mse'] for r in val])}
    a['smooth'] = trailing_mean(a['ty'])
    for field in ('expected_count', 'raw_expected_count', 'sampled_count_mean'):
        a[field] = np.array([r[field] for r in train])
    for field in ('masked_mse', 'visible_mse', 'generated_count_mean'):
        a[f'val_{field}'] = np.array([r[field] for r in val])
    status = 'completed' if completed else 'running_at_snapshot'
    summary = {
        'run': key, 'status': status, 'epochs_completed': len(val),
        'last_logged_train_epoch': float(a['tx'][-1]),
        'last_train_logged_at': train[-1]['logged_at'],
        'last_validation_logged_at': val[-1]['logged_at'],
        'best_epoch': best['epoch'], 'best_step': best['step'],
        'best_validation_mse': best['full_image_mse'],
        'last_validation_mse': val[-1]['full_image_mse'],
        'last_validation_generated_count': val[-1]['generated_count_mean'],
        'last_validation_expected_count': val[-1]['expected_count'],
        'train_log_points': len(train), 'validation_points': len(val),
        'steps_per_epoch': spe, 'capacity': config['query_bank_capacity'],
        'first_validation_mse': val[0]['full_image_mse'],
        'last20_validation_mean': float(a['vy'][-20:].mean()),
        'last20_validation_min': float(a['vy'][-20:].min()),
        'last20_validation_max': float(a['vy'][-20:].max()),
    }
    rows = []
    smooth_by_step = dict(zip([r['step'] for r in train], a['smooth']))
    for row in train + val:
        row = dict(row, epoch_fraction=row['step'] / spe)
        if row['event'] == 'train':
            row['train_mse_trailing_mean_51'] = smooth_by_step[row['step']]
        rows.append(row)
    rows.sort(key=lambda r: (r['step'], r['event']))
    fields = ['event', 'logged_at', 'epoch', 'epoch_fraction', 'step', 'batch',
              'train_mse', 'train_mse_trailing_mean_51', 'full_image_mse',
              'masked_mse', 'visible_mse', 'expected_count', 'raw_expected_count',
              'sampled_count_mean', 'generated_count_mean', 'learning_rate',
              'objective', 'policy_loss', 'cardinality_penalty', 'samples']
    csv_write(OUT / f'{key}_metrics.csv', rows, fields)
    return {'key': key, 'config': config, 'summary': summary, 'best': best, 'a': a}


def axis(ax, title, ylabel, log=False):
    ax.set_title(title, loc='left', fontsize=12, fontweight='bold', color='#263B50')
    ax.set_xlabel('Epoch（step / 5087）')
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 202)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    if log:
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.3g}'))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)


def heading(fig, title, subtitle, footer):
    fig.suptitle(title, x=.065, y=.975, ha='left', fontsize=19, color='#182F46')
    fig.text(.065, .931, subtitle, fontsize=10, color='#536477', linespacing=1.7, va='top')
    fig.text(.065, .025, footer, fontsize=9, color='#536477', linespacing=1.7)
    fig.subplots_adjust(left=.075, right=.97, top=.845, bottom=.12, hspace=.4, wspace=.25)


def mark_best(ax, run, color, label=False):
    b = run['best']
    ax.scatter(b['epoch'], b['full_image_mse'], marker='*', s=155,
               color=color, edgecolors='white', linewidth=.65, zorder=8,
               label=f"最佳验证：epoch {b['epoch']}" if label else None)


def plot_overview(runs, receipt):
    fig, axs = plt.subplots(2, 2, figsize=(15, 10.6))
    axes = axs.ravel()
    for run in runs:
        key, a = run['key'], run['a']
        c = COLORS[key]
        axes[0].plot(a['tx'], a['ty'], c=c, alpha=.16, lw=.45, rasterized=True)
        axes[0].plot(a['tx'], a['smooth'], c=c, lw=1.25, label=key)
        axes[1].plot(a['vx'], a['vy'], c=c, lw=1.1, marker='.', ms=3, label=key)
        mark_best(axes[1], run, c)
        mask = a['vx'] >= 120
        axes[2].plot(a['vx'][mask], a['vy'][mask], c=c, lw=1, marker='o', ms=3,
                     label=f"{key}：best {run['best']['epoch']} / {run['best']['full_image_mse']:.8f}")
        mark_best(axes[2], run, c)
        axes[3].plot(a['vx'], a['val_generated_count_mean'], c=c, lw=1.2,
                     marker='.', ms=3, label=f'{key}：验证生成数')
        axes[3].axhline(run['summary']['capacity'], c=c, ls=':', lw=.8, alpha=.7)
    axis(axes[0], 'A  训练重建 MSE：原始记录与短窗均线', 'Full-image RGB MSE', log=True)
    axis(axes[1], 'B  每轮验证 MSE：全部原始验证点', 'Full-image RGB MSE', log=True)
    axis(axes[2], 'C  后期验证放大：epoch 120 起', 'Full-image RGB MSE')
    axes[2].set_xlim(119, 202)
    axis(axes[3], 'D  验证时平均生成高斯数', 'Gaussian count')
    axes[3].set_ylim(0, 1100)
    for ax in axes:
        ax.legend(frameon=False, fontsize=9, loc='best')
    end = receipt['snapshot_finished_utc'][:19].replace('T', ' ')
    statuses = []
    for run in runs:
        s = run['summary']
        statuses.append(f"{run['key']}：{s['epochs_completed']}/200 轮完成" + (
            '' if s['status'] == 'completed' else f"，第 {s['epochs_completed'] + 1} 轮进行中"))
    heading(fig, 'Count-only · count_cost = 0｜训练与验证曲线',
            f"快照：{end} UTC   |   {'   |   '.join(statuses)}\n"
            'Seed 44 · batch 32 · bf16 · LR 1e−4（恒定）· mask 75% · 无早停',
            '训练浅线：日志原始值（通常每 20 步的样本加权均值）；深线：51 点后向均线（约 0.20 轮）。\n'
            '验证：固定 256 张官方验证子集，逐轮原始值，不平滑；星号为最低验证 MSE。虚线表示高斯数量上限。')
    return fig


def plot_detail(run, receipt):
    fig, axs = plt.subplots(2, 2, figsize=(15, 10.6))
    axes = axs.ravel()
    key, a, s = run['key'], run['a'], run['summary']
    train_c, val_c = '#2069A8', '#D87326'
    start = max(0, float(a['vx'][-1]) - 40)
    for ax, lower in ((axes[0], 0), (axes[1], start)):
        t, v = a['tx'] >= lower, a['vx'] >= lower
        ax.plot(a['tx'][t], a['ty'][t], color=train_c, alpha=.2, lw=.5,
                rasterized=True, label='训练 MSE 原始日志')
        ax.plot(a['tx'][t], a['smooth'][t], color=train_c, lw=1.3, label='训练 MSE：51 点均线')
        ax.plot(a['vx'][v], a['vy'][v], color=val_c, lw=1.2, marker='.', ms=4,
                label='验证 MSE：逐轮原始点')
        mark_best(ax, run, '#189277', label=True)
    axis(axes[0], 'A  全程训练与验证', 'Full-image RGB MSE', log=True)
    axis(axes[1], 'B  最近 40 个已完成轮次附近', 'Full-image RGB MSE')
    axes[1].set_xlim(start, max(a['tx'][-1], a['vx'][-1]) + .7)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[1].text(.03, .97, f"最佳：{s['best_validation_mse']:.8f} @ epoch {s['best_epoch']}\n"
                f"最后验证：{s['last_validation_mse']:.8f} @ epoch {s['epochs_completed']}",
                transform=axes[1].transAxes, va='top', fontsize=9,
                bbox={'facecolor': 'white', 'alpha': .9, 'edgecolor': 'none'})
    for field, label, c in (('vy', '全图 MSE', '#D87326'),
                            ('val_masked_mse', '遮挡区域 MSE', '#805BB0'),
                            ('val_visible_mse', '可见区域 MSE', '#189277')):
        axes[2].plot(a['vx'], a[field], c=c, lw=1, marker='.', ms=2.5, label=label)
    axis(axes[2], 'C  验证重建误差：全图 / 遮挡 / 可见', 'Validation MSE', log=True)
    axes[2].legend(frameon=False, fontsize=9)
    for field, label, c in (
        ('raw_expected_count', '无上限 Poisson 原始期望', '#805BB0'),
        ('expected_count', '上限条件化后的期望', '#189277'),
        ('sampled_count_mean', '训练实际采样均值', '#9D7137'),
    ):
        axes[3].plot(a['tx'], a[field], c=c, alpha=.18, lw=.45, rasterized=True)
        axes[3].plot(a['tx'], trailing_mean(a[field]), c=c, lw=1.2, label=label)
    axes[3].plot(a['vx'], a['val_generated_count_mean'], c='#2069A8', ls='--',
                 lw=1.1, marker='.', ms=2.5, label='验证实际生成均值（未平滑）')
    axes[3].axhline(s['capacity'], c='#566573', ls=':', lw=1,
                    label=f"容量上限 {s['capacity']}")
    axis(axes[3], 'D  高斯数量：原始期望、受限期望与生成数', 'Gaussian count')
    axes[3].set_ylim(bottom=0)
    axes[3].legend(frameon=False, fontsize=8.5, loc='best')
    status = '200/200 轮完成' if s['status'] == 'completed' else (
        f"{s['epochs_completed']}/200 轮完成；日志进度 {s['last_logged_train_epoch']:.2f} 轮，仍在训练")
    heading(fig, f'{key}｜Count-only · count_cost = 0',
            f"{status}\n最后训练日志：{s['last_train_logged_at'][:19].replace('T', ' ')} UTC；"
            f"最佳验证：epoch {s['best_epoch']}，MSE {s['best_validation_mse']:.8f}",
            '训练 MSE 原始值通常覆盖 20 步；附加均线为 51 点后向均值。验证使用固定 256 张图像，全部保留原始点。\n'
            '数量原始记录是当前 batch 的统计量；浅线为原值，深线为 51 点均线。无上限期望可超过容量，实际生成数受上限约束。')
    return fig


def main():
    receipt = snapshot()
    runs = [load_run(key, receipt) for key in KEYS]
    assert (SNAP / 'max512_validation_filenames.json').read_bytes() == (SNAP / 'max1024_validation_filenames.json').read_bytes()
    source = Path('/personal_fast_storage/GMAE/versions/countonly_countcost0_1gpu_20261125_r2/training/train_dynamic.py')
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    assert all(r['config']['source_sha256']['training/train_dynamic.py'] == source_hash for r in runs)
    csv_write(OUT / 'summary.csv', [r['summary'] for r in runs])
    dump(OUT / 'summary.json', {'snapshot': receipt, 'runs': [r['summary'] for r in runs]})
    with PdfPages(OUT / 'training_curves.pdf') as pdf:
        pdf.infodict()['Title'] = 'Count-only count_cost=0 training curves, 2026-11-29'
        pdf.infodict()['Subject'] = 'One overview and two individual runs; fixed live-log snapshots'
        for name, fig in [('overview', plot_overview(runs, receipt))] + [
            (f"{run['key']}_curves", plot_detail(run, receipt)) for run in runs
        ]:
            fig.savefig(OUT / f'{name}.png', dpi=170)
            pdf.savefig(fig, dpi=170)
            plt.close(fig)
    with zipfile.ZipFile(OUT / 'curve_data_csv.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUT.glob('*.csv')):
            archive.write(path, path.name)
    s1, s2 = [r['summary'] for r in runs]
    report = f'''# Count-only、count_cost=0 训练曲线

快照读取结束：{receipt['snapshot_finished_utc']}。

| 模型 | 已完成轮次 | 最佳验证 epoch | 最佳验证 MSE | 最后验证 MSE |
|---|---:|---:|---:|---:|
| max512 | {s1['epochs_completed']}/200，已完成 | {s1['best_epoch']} | {s1['best_validation_mse']:.10f} | {s1['last_validation_mse']:.10f} |
| max1024 | {s2['epochs_completed']}/200，仍在训练 | {s2['best_epoch']} | {s2['best_validation_mse']:.10f} | {s2['last_validation_mse']:.10f} |

- [三页 PDF](training_curves.pdf)：总览、max512 详情、max1024 详情。
- [总览 PNG](overview.png)、[max512 PNG](max512_curves.png)、[max1024 PNG](max1024_curves.png)。
- [全部曲线 CSV 压缩包](curve_data_csv.zip)。
- 验证指标是固定 256 张 CelebA 官方验证子集的全图 RGB MSE，越低越好；两组使用相同文件列表和固定 mask。不是下游测试指标。
- 训练 `train_mse` 是日志间隔内按图像数加权的均值，通常每 20 optimizer steps 一条；图中浅线是原始日志值，深线附加 51 点后向均值（约 0.20 epoch，起始不足窗口时按已有点平均）。
- 横轴统一为 `step / 5087`，避免训练 0 起始 epoch 与验证已完成 epoch 的偏移。每轮验证均为原始点，不平滑。
- 数量日志、训练 masked/visible MSE 是当前 optimizer group 的统计量，并非上述日志窗口均值。本报告只绘制验证 masked/visible MSE，数量曲线明确区分原始统计量与附加均线。
- `raw_expected_count` 是未施加容量条件的 Poisson 均值；`expected_count` 是给定 K 不超过容量后的条件期望；训练采样数与验证生成数都不超过容量。max512/max1024 是容量，不是固定生成数量。
- 两组均为 seed44、batch32、accumulation1、bf16、mask75%、学习率恒为 1e-4、count_cost=0、patience=0、目标200轮。模型重建训练从各自随机初始化开始。
- 星号按所有已记录 validation 的 `full_image_mse` 最小值选出，符合训练保存 best.pt 的规则；本次无需重新加载 checkpoint。
- max1024 最后训练日志位于 {s2['last_logged_train_epoch']:.4f} epoch；其最佳轮次还可能变化。不能由两组当前最佳 MSE 的微小差别推断容量效果的统计显著性。
- 源码定义：`versions/countonly_countcost0_1gpu_20261125_r2/training/train_dynamic.py:868-891`（日志均值）、`:776-795`（最佳选择）、`:892-900`（轮末验证）。源码 SHA256 与两组 config 中记录一致。
- `source_snapshot/receipt.json` 保存采集时刻、源路径、固定字节前缀大小与 SHA256。再次运行本脚本会复用现有快照，不刷新活动训练记录。
'''
    (OUT / 'README.md').write_text(report)
    import pymupdf as fitz
    with fitz.open(OUT / 'training_curves.pdf') as doc:
        assert len(doc) == 3
        pages = []
        for index, page in enumerate(doc):
            text = page.get_text()
            assert len(text) > 250
            pix = page.get_pixmap(matrix=fitz.Matrix(1, 1), alpha=False)
            pix.save(OUT / f'pdf_page_{index + 1}_check.png')
            pages.append({'page': index + 1, 'text_characters': len(text),
                          'render_width': pix.width, 'render_height': pix.height})
    verification = {
        'verified_at_utc': now(), 'pdf_pages': pages,
        'source_sha256_matches_run_configs': True,
        'train_steps_strictly_increasing': True, 'validation_steps_strictly_increasing': True,
        'all_epochs_validated_once': True, 'validation_lists_identical': True,
        'finite_plotted_metrics': True, 'best_validation_matches_progress': True,
        'checkpoints_loaded': False, 'training_modified': False, 'gpu_used': False,
        'smoothing': {'train_mse': '51 logged points, trailing unweighted mean', 'validation': 'none'},
        'files': {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in sorted(OUT.iterdir()) if p.suffix in ('.pdf', '.png', '.csv', '.zip')},
    }
    dump(OUT / 'verification.json', verification)
    print(json.dumps({'output': str(OUT), 'runs': [r['summary'] for r in runs], 'pdf_pages': len(pages)}, indent=2))


if __name__ == '__main__':
    main()

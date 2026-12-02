#!/usr/bin/env python3
"""Read completed Gaussian suites and export a descriptive comparison."""
from pathlib import Path
import csv
import hashlib
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parent
BASE = Path('/projects/xts0030/public/cxx/planned_tasks')
ROOTS = {
    'Uniform': BASE / 'gmae_uniform_three_gaussian_downstream_20261129',
    'Count-only': BASE / 'gmae_decoder_layers_six_models_20261121',
    'Camera': BASE / 'gmae_camera_six_downstream_20261125/decoder',
}
LABELS = {
    'uniform_dynamic_countcost0_best89': 'Uniform Dynamic',
    'uniform_fixed512_best112': 'Uniform Fixed512',
    'uniform_fixed1024_best75': 'Uniform Fixed1024',
    'count_only_max512': 'Count max512 (last115)',
    'count_only_max1024': 'Count max1024 (last150)',
    'fixed_200': 'Camera Fixed-200',
    'camera_head_200': 'Camera Head-200',
    'camera_token_200': 'Camera Token-200',
    'fixed_300': 'Camera Fixed-300',
    'camera_head_300': 'Camera Head-300',
    'camera_token_300': 'Camera Token-300',
}
COLORS = {'Uniform': '#2563a3', 'Count-only': '#a86824', 'Camera': '#34816a'}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    selected = {}
    provenance = {}
    main_rows, controls, layers, long_rows, lineage = [], [], [], [], []
    for family, root in ROOTS.items():
        suite = read(root / 'suite.json')
        complete = read(root / 'run/completion.json')
        summary = read(root / 'run/results_summary.json')
        assert complete['completed'] and read(root / 'run/report_verification.json')['completed']
        checks = [(root / 'suite.json', complete['suite_sha256'])]
        checks += [(root / p, h) for p, h in complete['receipts_sha256'].items()]
        checks += [(root / 'run' / p, h) for p, h in complete['results_sha256'].items()]
        assert all(sha(p) == expected for p, expected in checks), family
        provenance[family] = dict(root=str(root), completed_at=complete['completed_at'],
            completion_sha256=sha(root / 'run/completion.json'),
            results_sha256=sha(root / 'run/results_summary.json'),
            metric_source_sha256=sha(root / 'source/metrics.py'),
            files_hash_checked=len(checks), protocol=summary['protocol'])
        for spec in suite['models']:
            mid = spec['id']
            if mid not in LABELS:
                continue
            m = summary['models'][mid]
            selected[mid] = dict(family=family, label=LABELS[mid], source_root=str(root),
                                 model_spec=spec, results=m)
            r = m['reconstruction']['celeba_reconstruction']['means']
            v = m['quantitative']['voc2012']['methods']
            e = m['quantitative']['bsds500']['methods']
            main_rows.append(dict(family=family, model=mid, label=LABELS[mid],
                selected_epoch=spec['selected_epoch'], mean_gaussian_count=r['gaussian_count'],
                mse=r['mse'], psnr=r['psnr'], ssim=r['ssim'],
                mean_image_iou=v['depth_L16']['mean_image_iou'],
                mean_image_dice=v['depth_L16']['mean_image_dice'],
                ods=e['depth_L16']['ods'], ois=e['depth_L16']['ois'], ap=e['depth_L16']['ap']))
            controls.append(dict(family=family, model=mid, label=LABELS[mid],
                depth_iou=v['depth_L16']['mean_image_iou'], random_iou=v['random_L16']['mean_image_iou'],
                complement_iou=v['depth_L16_complement_sensitivity']['mean_image_iou'],
                depth_ods=e['depth_L16']['ods'], random_ods=e['random_L16']['ods'],
                sobel_ods=e['reconstruction_sobel']['ods'],
                depth_ap=e['depth_L16']['ap'], random_ap=e['random_L16']['ap'],
                sobel_ap=e['reconstruction_sobel']['ap'], canny_f1=e['reconstruction_canny_fixed']['f1'],
                ods_threshold=e['depth_L16']['ods_threshold']))
            cfg = spec['model_config']
            lineage.append(dict(model=mid, label=LABELS[mid], family=family,
                checkpoint_kind='last' if family == 'Count-only' else 'best',
                selected_epoch=spec['selected_epoch'], seed=cfg.get('seed', spec.get('pretraining_seed')),
                training_budget_epochs=spec.get('pretraining_budget_epochs', cfg.get('epochs')),
                full_epochs_completed=spec.get('full_epochs_completed'),
                count_cost=cfg.get('count_cost'),
                checkpoint_sha256=spec['checkpoint_sha256'], checkpoint=spec['checkpoint']))
            for layer in [4, 8, 16, 32, 64]:
                sv, be = v[f'depth_L{layer}'], e[f'depth_L{layer}']
                layers.append(dict(family=family, model=mid, label=LABELS[mid], layer=layer,
                    iou=sv['mean_image_iou'], dice=sv['mean_image_dice'], ods=be['ods'],
                    ois=be['ois'], ap=be['ap'], random_iou=v[f'random_L{layer}']['mean_image_iou'],
                    complement_iou=v[f'depth_L{layer}_complement_sensitivity']['mean_image_iou']))
            for dataset, result in m['reconstruction'].items():
                for metric, value in result['means'].items():
                    long_rows.append(dict(family=family, model=mid, dataset=dataset, samples=result['samples'],
                                          method='reconstruction', metric=metric, value=value))
            for dataset, result in m['quantitative'].items():
                for method, values in result['methods'].items():
                    for metric, value in values.items():
                        if value is None or isinstance(value, (int, float)):
                            long_rows.append(dict(family=family, model=mid, dataset=dataset,
                                samples=result['samples'], method=method, metric=metric, value=value))
    assert len(main_rows) == 11 and len(layers) == 55
    assert len({p['metric_source_sha256'] for p in provenance.values()}) == 1
    # Recompute the all-foreground control using the SAME per-image estimand as the main table.
    root = ROOTS['Uniform']
    mid = 'uniform_dynamic_countcost0_best89'
    ids = list(selected[mid]['results']['quantitative']['voc2012']['row_hashes'])
    ratios = []
    for ident in ids:
        path = root / 'run/metrics' / mid / 'voc2012' / f'{ident}.json'
        expected = selected[mid]['results']['quantitative']['voc2012']['row_hashes'][ident]
        assert sha(path) == expected
        row = read(path)['metrics']['depth_L16']
        ratios.append(row['true_foreground'] / row['valid_pixels'])
    baseline = dict(samples=len(ratios), mean_image_iou=float(np.mean(ratios)),
                    mean_image_dice=float(np.mean([2*x/(1+x) for x in ratios])))
    write_csv('main_metrics.csv', main_rows)
    write_csv('controls.csv', controls)
    write_csv('layer_sensitivity.csv', layers)
    write_csv('all_metrics_long.csv', long_rows)
    write_csv('lineage.csv', lineage)
    write_json('comparison_results.json', dict(models=selected, all_foreground_baseline=baseline))

    lines = [
        '# Uniform、Count-only 与 Camera 高斯下游对比', '',
        '比较 11 个已完成评分的模型快照：Uniform 3组、旧 Count-only 2组、Camera 系列6组。', '',
        '**身份限制：Count-only 是 count_cost=0.001 的 last115/last150；不代表 best105/best140，'
        '也不代表 2026-11-29 完成的 count_cost=0 r2。后者当前未找到同协议高斯下游评分。**', '',
        '三套评分代码 SHA256 相同。共同协议为75%遮挡、mask seed1044、FP32、208×176、主分析L16；'
        'CelebA完整测试集19962张、VOC验证集1449张、BSDS测试集200张。Camera Head/Token保留各自预测的相机参数。', '',
        'Camera Fixed 是该系列固定相机基线；它与 Uniform Fixed512 是不同架构和训练线。'
        'Camera名称中的200/300表示训练预算，具体所用best epoch见lineage.csv。', '',
        '## 主结果', '',
        table(['模型', '平均K', 'MSE↓', 'PSNR↑', 'SSIM↑', 'IoU↑', 'Dice↑', 'ODS↑', 'OIS↑', 'AP↑'],
              [[r['label'], f"{r['mean_gaussian_count']:.2f}", f"{r['mse']:.6f}", f"{r['psnr']:.3f}",
                f"{r['ssim']:.4f}", f"{r['mean_image_iou']*100:.3f}%", f"{r['mean_image_dice']*100:.3f}%",
                f"{r['ods']:.4f}", f"{r['ois']:.4f}", f"{r['ap']:.4f}"] for r in main_rows]), '',
        '平均K为完整CelebA测试集均值；Count的max512/max1024是查询库容量上限，实际约346/371个高斯。', '',
        'IoU/Dice为逐图计算后平均；PSNR也逐图计算后平均。像素汇总IoU/Dice另列CSV。'
        'ODS为统一阈值下汇总匹配计数的最佳F1；OIS为逐图选择阈值后汇总匹配计数的F1，'
        '逐图最佳F1均值是另一个指标。边缘阈值网格0.01至0.99，允许标准插值；不是部署阈值选择。', '',
        '## 对照实验', '',
        f"全部有效像素预测为前景：逐图平均IoU={baseline['mean_image_iou']*100:.5f}%，"
        f"Dice={baseline['mean_image_dice']*100:.5f}%（n={baseline['samples']}）。", '',
        table(['模型', '深度IoU', '随机IoU', '反向前景IoU', '深度ODS', '随机ODS', 'RGB Sobel ODS', '固定Canny F1'],
              [[r['label'], f"{100*r['depth_iou']:.3f}%", f"{100*r['random_iou']:.3f}%",
                f"{100*r['complement_iou']:.3f}%", f"{r['depth_ods']:.4f}", f"{r['random_ods']:.4f}",
                f"{r['sobel_ods']:.4f}", f"{r['canny_f1']:.4f}"] for r in controls]), '',
        '所有11个快照在L16的深度边缘ODS均低于各自随机分组和重建RGB Sobel对照。'
        '随机对照打乱高斯分组/加入顺序，每次栅格化仍使用原生深度。RGB对照来自重建图像。'
        'Canny阈值固定为25/51，仅输出单个F1，AP未定义，不应当作0或与阈值扫描AP混用。', '',
        '## 所有深度层数', '',
        table(['模型', 'L', 'IoU', 'Dice', 'ODS', 'OIS', 'AP', '随机IoU', '反向IoU'],
              [[r['label'], r['layer'], f"{100*r['iou']:.3f}%", f"{100*r['dice']:.3f}%", f"{r['ods']:.4f}",
                f"{r['ois']:.4f}", f"{r['ap']:.4f}", f"{100*r['random_iou']:.3f}%",
                f"{100*r['complement_iou']:.3f}%"] for r in layers]), '',
        '## 解释边界', '',
        'Camera系列重建误差整体较低；Uniform Dynamic在L16的深度边缘指标最高。'
        'Camera固定相机基线的前景IoU最高。加入相机Head/Token并未一致改善这些高斯结构指标。', '',
        '单预训练seed44，无跨预训练种子的SD或显著性结论。Count用last，其他系列用validation-best；'
        '预训练时长、学习率、架构、数量惩罚、高斯预算及相机模型不同，不能作为纯相机或分配策略的因果消融。'
        'L是高斯分组层数，不是神经网络decoder block数；层图是最后引起RGB变化的组号，并非校准的物理深度。', '',
        '原始逐数据集重建指标、全部评分方法及逐图最佳F1等见all_metrics_long.csv；完整数组及源快照身份见comparison_results.json。', '',
        '## 来源', '',
    ]
    lines.extend(f"- {family}: `{root}/run/results_summary.json`" for family, root in ROOTS.items())
    (OUT / 'REPORT_ZH.md').write_text('\n'.join(lines) + '\n')

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    with PdfPages(OUT / 'comparison.pdf') as pdf:
        fig, axes = plt.subplots(1, 4, figsize=(18, 7.6), sharey=True)
        y = np.arange(len(main_rows))
        for ax, key, title, scale in zip(axes, ['mse', 'mean_image_iou', 'ods', 'ap'],
                ['CelebA MSE (lower)', 'VOC mean image IoU, % (higher)', 'BSDS ODS (higher)', 'BSDS AP (higher)'], [1, 100, 1, 1]):
            for j, r in enumerate(main_rows):
                ax.scatter(r[key]*scale, j, color=COLORS[r['family']], s=55, zorder=3)
                if key in ['mean_image_iou', 'ods', 'ap']:
                    prefix = {'mean_image_iou': 'iou', 'ods': 'ods', 'ap': 'ap'}[key]
                    ax.scatter(controls[j][f'random_{prefix}']*scale, j, facecolor='none',
                               edgecolor=COLORS[r['family']], marker='D', s=40, zorder=3)
                if key in ['ods', 'ap']:
                    ax.scatter(controls[j][f'sobel_{key}'], j, color=COLORS[r['family']], marker='x', s=40, zorder=3)
            if key == 'mean_image_iou':
                ax.axvline(baseline['mean_image_iou']*100, ls='--', color='#777777', lw=1)
            ax.set_title(title, fontsize=10)
            ax.set_axisbelow(True)
            ax.grid(axis='y', alpha=.15)
            ax.axhline(2.5, color='#cccccc', lw=1)
            ax.axhline(4.5, color='#cccccc', lw=1)
            ax.margins(x=.15)
        axes[0].set_yticks(y, [r['label'] for r in main_rows])
        axes[0].invert_yaxis()
        fig.suptitle('Uniform / Count-only / Camera: completed Gaussian evaluations, primary L=16', fontsize=14)
        handles = [Line2D([], [], marker='o', ls='', color='black', label='Depth grouping / reconstruction'),
                   Line2D([], [], marker='D', ls='', color='black', markerfacecolor='none', label='Random grouping'),
                   Line2D([], [], marker='x', ls='', color='black', label='Reconstructed RGB Sobel'),
                   Line2D([], [], ls='--', color='#777777', label='All-foreground IoU')]
        fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(.56, .045), frameon=False)
        fig.text(.55, .018, 'Count: old count_cost=0.001 last115/150. Others: validation-best. Single pretraining seed; budgets and architectures differ.',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=[0, .11, 1, .94])
        pdf.savefig(fig)
        fig.savefig(OUT / 'comparison.png', dpi=160)
        plt.close(fig)
        fig, axes = plt.subplots(2, 3, figsize=(16, 8.8))
        for col, family in enumerate(ROOTS):
            group = [r for r in main_rows if r['family'] == family]
            for r in group:
                data = [v for v in layers if v['model'] == r['model']]
                axes[0, col].plot([v['layer'] for v in data], [100*v['iou'] for v in data], marker='o', label=r['label'])
                axes[1, col].plot([v['layer'] for v in data], [v['ods'] for v in data], marker='o', label=r['label'])
            for row in range(2):
                ax = axes[row, col]
                ax.set_xscale('log', base=2)
                ax.set_xticks([4, 8, 16, 32, 64], ['4', '8', '16', '32', '64'])
                ax.axvline(16, color='#777777', ls=':', lw=1)
                ax.set_xlabel('Gaussian groups L')
                ax.grid(alpha=.15)
                ax.set_ylim((23, 31) if row == 0 else (.12, .43))
            axes[0, col].set_title(family)
            axes[0, col].axhline(baseline['mean_image_iou']*100, ls='--', color='#777777', lw=1)
            axes[1, col].legend(fontsize=8, loc='lower right', frameon=False)
        axes[0, 0].set_ylabel('VOC mean image IoU, %')
        axes[1, 0].set_ylabel('BSDS ODS')
        fig.suptitle('All prespecified Gaussian group counts; common axes across families', fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, .95])
        pdf.savefig(fig)
        plt.close(fig)
    artifact_names = ['REPORT_ZH.md', 'main_metrics.csv', 'controls.csv', 'layer_sensitivity.csv',
                      'all_metrics_long.csv', 'lineage.csv', 'comparison_results.json', 'comparison.pdf', 'comparison.png']
    write_json('verification.json', dict(completed=True, at=datetime.now(timezone.utc).isoformat(),
        source_suites=provenance, models=len(main_rows), layer_rows=len(layers), scalar_metric_rows=len(long_rows),
        all_foreground_baseline=baseline, all_primary_depth_ods_below_random_and_sobel=all(
            r['depth_ods'] < r['random_ods'] and r['depth_ods'] < r['sobel_ods'] for r in controls),
        artifacts_sha256={n: sha(OUT / n) for n in artifact_names}))
    print(json.dumps(dict(output=str(OUT), models=len(main_rows), layer_rows=len(layers),
                         scalar_metric_rows=len(long_rows), baseline=baseline), ensure_ascii=False))


if __name__ == '__main__':
    main()

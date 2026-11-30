"""Read sealed Camera mask75 results and export a reviewable comparison."""
from pathlib import Path
from datetime import datetime, timezone
import collections
import csv
import hashlib
import json
import math
import shutil
import statistics
import sys

ROOT = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_camera_six_downstream_20261125')
PROBES = ROOT / 'probes_mask75_v1'
RUN = PROBES / 'run'
OUT = Path(__file__).resolve().parent
MODELS = ['fixed_200', 'camera_head_200', 'camera_token_200',
          'fixed_300', 'camera_head_300', 'camera_token_300']
LABELS = {m: m.replace('camera_head', 'Camera Head').replace('camera_token', 'Camera Token')
          .replace('fixed', 'Fixed Camera').replace('_', ' · ') for m in MODELS}
READOUTS = {'mean': 'Mean', 'cls': 'CLS', 'mean_cls': 'Mean+CLS', 'spatial': 'Spatial'}
ATTR = [('macro_ap', 'AP'), ('macro_auroc', 'AUROC'), ('macro_f1', 'F1'),
        ('macro_accuracy', 'Accuracy'), ('macro_balanced_accuracy', 'Balanced accuracy'),
        ('macro_sensitivity', 'Sensitivity'), ('macro_specificity', 'Specificity')]
LAND = [('nme', 'NME'), ('median_nme', 'Median NME'), ('failure_rate', 'FR@0.1'),
        ('ced_auc', 'CED AUC@0.1'), ('mean_point_error_pixels', 'Mean point error (px)')]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                       '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                      ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def fmt(metric, key, digits=3):
    scale = 1 if key == 'mean_point_error_pixels' else 100
    return f'{metric["mean"] * scale:.{digits}f} ± {metric["sd"] * scale:.{digits}f}'


def main():
    sys.path.insert(0, str(ROOT))
    from finalize_mask75 import validate
    validate(ROOT)  # This validation function performs no writes.
    suite = read(PROBES / 'suite.json')
    data = read(RUN / 'results_summary.json')
    completion = read(RUN / 'completion.json')
    groups = {(g['model'], g['task'], g['readout']): g for g in data['groups']}
    retrieval = {(r['model'], r['readout']): r['metrics'] for r in data['retrieval']}
    metric_checks = 0
    for g in data['groups']:
        for metric in g['metrics'].values():
            vals = metric['values']
            if metric['mean'] is None:
                continue
            assert len(vals) == 3
            assert math.isclose(statistics.mean(vals), metric['mean'], abs_tol=1e-12)
            assert math.isclose(statistics.stdev(vals), metric['sd'], abs_tol=1e-12)
            metric_checks += 1
    long_rows = []
    for g in data['groups']:
        for key, metric in g['metrics'].items():
            long_rows.append(dict(model=g['model'], task=g['task'], readout=g['readout'],
                                  metric=key, mean=metric['mean'], sd=metric['sd'],
                                  n_defined=metric['n_defined'], n_seeds=metric['n_seeds'],
                                  seed17=metric['values'][0], seed44=metric['values'][1],
                                  seed203=metric['values'][2]))
    write_csv('all_metrics_mean_sd_and_seeds.csv', long_rows)
    write_csv('retrieval_all_readouts.csv', [dict(model=m, readout=r, **{
        k: retrieval[(m, r)][k] for k in ['recall_at_1', 'recall_at_5', 'recall_at_10',
        'mrr', 'median_rank', 'queries', 'gallery_images', 'positive_count_per_query']})
        for m in MODELS for r in ['mean', 'cls', 'mean_cls']])
    shutil.copyfile(RUN / 'results_per_seed.csv', OUT / 'results_per_seed.csv')
    shutil.copyfile(RUN / 'results_summary.json', OUT / 'source_results_summary.json')

    lines = ['# Camera 六模型 mask75 下游评估', '',
        '六个检查点均已完成：126 个 MLP 头训练、126 次测试评估、18 次检索。完成时间为 2026-11-27 14:08:46 UTC。', '',
        '训练、验证、测试均固定遮挡 75% patch（保留 25%）；冻结共同编码器，只训练 MLP。相机分支不直接输入 probe。'
        '三个预训练架构均为 seed44，每个检查点使用下游种子 17、44、203。训练/验证/测试分别为 162770/19867/19962 张。', '',
        '每个种子先独立计算测试指标，再计算三个指标的均值和样本标准差（ddof=1）；不平均预测。'
        '所有表中百分比指标均乘以100，SD使用同一单位；像素误差和median rank除外。'
        'SD仅反映下游头初始化与训练波动。测试集曾重复用于既有实验，这些结果是描述性比较，无独立预训练种子推断或显著性结论。', '',
        '属性为40项属性等权宏平均；AP/AUROC不依赖分类阈值，F1等使用各属性在验证集上选定的阈值。'
        '关键点NME按真实双眼间距归一化，FR阈值为0.1，CED AUC积分上限为0.1。'
        '检索是在19962张图库中找到同一张图的另一遮挡视图，每个query只有一个正确匹配；没有训练检索头，不是身份识别。', '',
        'MLP最多200 epoch，patience=30，hidden=256，dropout=0.1，batch=1024。'
        '属性学习率0.001、关键点0.0001、weight decay=0.01。全部头在mask75验证集选定后才进行测试。', '',
        '## 检查点身份', '',
        '200/300是预训练预算；实际评估的是对应阶段验证集最佳检查点。Fixed Camera与Uniform Fixed512/Fixed1024不是同一实验。', '',
        table(['模型与预算', '最佳epoch', '选择时验证重建MSE'],
              [[LABELS[m['id']], m['original_epoch'], f'{m["selected_reconstruction_mse"]:.9f}'] for m in suite['models']]), '',
        '## 统一读出比较', '',
        '属性统一使用Mean+CLS（768维），关键点统一使用Spatial（6144维），检索统一使用Mean+CLS。各读出的全部结果随后列出。', '',
        table(['模型', 'AP ↑ (%)', 'AUROC ↑ (%)', 'F1 ↑ (%)', 'NME ↓ (%)', 'FR ↓ (%)', '检索Top-1 ↑ (%)'],
              [[LABELS[m], *[fmt(groups[(m,'attributes','mean_cls')]['metrics'][k],k) for k in ['macro_ap','macro_auroc','macro_f1']],
                *[fmt(groups[(m,'landmarks','spatial')]['metrics'][k],k) for k in ['nme','failure_rate']],
                f'{retrieval[(m,"mean_cls")]["recall_at_1"]*100:.3f}'] for m in MODELS]), '',
        '## 全部属性指标与读出', '',
        '所有属性列均为宏平均、单位%。Mean/CLS为384维，Mean+CLS为768维；Spatial未用于属性。', '',
        table(['模型', '读出'] + [title+' ↑' for key,title in ATTR],
              [[LABELS[m],READOUTS[r]] + [fmt(groups[(m,'attributes',r)]['metrics'][k],k) for k,_ in ATTR]
               for m in MODELS for r in ['mean','cls','mean_cls']]), '',
        '## 全部关键点指标与读出', '',
        'NME、Median NME、FR越低越好；CED AUC越高越好。Mean point error的单位为像素。'
        'Spatial维数与头参数量更大，跨读出差异同时包含头容量差异。', '',
        table(['模型', '读出'] + [title for key,title in LAND],
              [[LABELS[m],READOUTS[r]] + [fmt(groups[(m,'landmarks',r)]['metrics'][k],k) for k,_ in LAND]
               for m in MODELS for r in ['mean','cls','mean_cls','spatial']]), '',
        '关键点均值预测基线：NME=8.710697%，FR@0.1=25.543533%。', '',
        '## 全部同图跨遮挡检索指标', '',
        '使用query mask seed1044、gallery mask seed2044。单次确定性评估，没有下游训练种子SD。MRR在此乘以100展示。', '',
        table(['模型', '读出', 'Top-1 (%)', 'Top-5 (%)', 'Top-10 (%)', 'MRR ×100', 'Median rank'],
              [[LABELS[m],READOUTS[r]] + [f'{retrieval[(m,r)][k]*100:.4f}' for k in ['recall_at_1','recall_at_5','recall_at_10','mrr']]
                + [retrieval[(m,r)]['median_rank']] for m in MODELS for r in ['mean','cls','mean_cls']]), '',
        '## 200到300 epoch预算的变化', '',
        '以下为同一预训练lineage的描述性变化，同时包含续训与学习率减半的影响。', '',
        table(['架构', '属性读出', 'AP变化（百分点）', '关键点读出', 'NME变化（百分点）'],
              [[variant, 'Mean+CLS', f'{100*(groups[(variant+"_300","attributes","mean_cls")]["metrics"]["macro_ap"]["mean"]-groups[(variant+"_200","attributes","mean_cls")]["metrics"]["macro_ap"]["mean"]):+.4f}',
                'Spatial', f'{100*(groups[(variant+"_300","landmarks","spatial")]["metrics"]["nme"]["mean"]-groups[(variant+"_200","landmarks","spatial")]["metrics"]["nme"]["mean"]):+.4f}']
               for variant in ['fixed','camera_head','camera_token']]), '',
        'Camera Head-300的属性AP最高；Fixed Camera-300的关键点NME最低。Camera Token-300的验证重建MSE最低，但其属性AP和关键点NME均落后于另外两个300预算模型。', '',
        '## 来源与核查', '',
        f'- 源目录：`{PROBES}`',
        '- 原有finalize_mask75.validate只读核查通过（包括probe与decoder完成凭据、模型身份与结果哈希）。',
        f'- 逐项复算{metric_checks}组指标的三种子均值及样本SD，通过绝对误差1e-12核对。',
        '- 全部42个模型/任务/读出组合均含3个种子；126行原始结果及18行检索结果均导出。',
        '- source_results_summary.json及results_per_seed.csv为源结果原样副本；CSV指标保留0–1原始单位。',
        '- 未启动训练或重新评估；既有完成结果未修改。', '']
    (OUT / 'REPORT_ZH.md').write_text('\n'.join(lines))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.0), sharey=True)
    y = np.arange(6)
    colors = ['#455a64', '#0277bd', '#d16b32'] * 2
    for ax, task, readout, metric, title in [
        (axes[0], 'attributes', 'mean_cls', 'macro_ap', 'Attribute macro AP (%) ↑\nMean + CLS'),
        (axes[1], 'landmarks', 'spatial', 'nme', 'Landmark NME (%) ↓\nSpatial')]:
        values = [groups[(m,task,readout)]['metrics'][metric] for m in MODELS]
        for i, val in enumerate(values):
            ax.errorbar(val['mean']*100, i, xerr=val['sd']*100, fmt='o',
                        color=colors[i], capsize=4, markersize=6)
        ax.set_title(title)
    vals = [retrieval[(m,'mean_cls')]['recall_at_1']*100 for m in MODELS]
    axes[2].scatter(vals, y, c=colors, s=42)
    axes[2].set_title('Same-image retrieval Top-1 (%) ↑\nMean + CLS')
    axes[0].set_yticks(y, [LABELS[m] for m in MODELS])
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis='x', alpha=.22)
        ax.axhline(2.5,color='#cccccc',lw=.8,ls='--')
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(5.6,-.6)
    fig.suptitle('Frozen encoder probes · fixed 75% masking · CelebA test n=19,962', fontsize=13, y=.98)
    fig.text(.5,.025,'200/300 denote pretraining budgets; validation-best checkpoints. Error bars: sample SD across 3 head seeds.\n'
             'One pretraining seed; reused test split. Axis ranges differ. Retrieval has no trained probe or seed SD.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.94))
    fig.savefig(OUT/'comparison_overview.pdf',bbox_inches='tight')
    fig.savefig(OUT/'comparison_overview.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    manifest = dict(generated_at=datetime.now(timezone.utc).isoformat(), source=str(PROBES),
        source_completion=completion, metric_groups_recomputed=metric_checks,
        source_sha256={str(p):sha(p) for p in [PROBES/'suite.json',RUN/'completion.json',RUN/'results_summary.json',RUN/'results_per_seed.csv']},
        artifacts_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='verification.json'})
    (OUT/'verification.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'output':str(OUT),'summary_groups':len(groups),'retrievals':len(retrieval),
                      'metric_groups_recomputed':metric_checks,'artifacts':list(manifest['artifacts_sha256'])},ensure_ascii=False))


if __name__ == '__main__':
    main()

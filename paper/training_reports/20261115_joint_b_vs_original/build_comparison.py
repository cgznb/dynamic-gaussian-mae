#!/usr/bin/env python3
"""Compare completed frozen-encoder downstream results; never run training."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
TASKS = Path('/projects/xts0030/public/cxx/planned_tasks')
ROOTS = [TASKS / 'gmae_downstream_extended_20261113', TASKS / 'gmae_downstream_joint_b_20261115']
MODELS = ['baseline200', 'joint_s12_b103', 'countcost0_b_snapshot']
LABELS = ['Original GMAE', 'Main B', 'Count cost = 0 B']
ZH = ['原版 GMAE', '主套件 B', 'countcost0 B 快照']
COLORS = ['#334155', '#2879b9', '#d27631']
RECIPES = ['linear_clean100', 'mlp_clean100', 'linear_clean10', 'linear_clean1',
           'linear_mask50_100', 'linear_mask75_100']
RECIPE_LABELS = ['Linear / 100% labels', 'MLP / 100% labels', 'Linear / 10% labels',
                 'Linear / 1% labels', 'Linear / train mask 50%', 'Linear / train mask 75%']
RECIPE_ZH = ['线性头／100%标注', 'MLP／100%标注', '线性头／10%标注',
             '线性头／1%标注', '线性头／训练遮挡50%', '线性头／训练遮挡75%']
CONDITIONS = ['clean', 'mask25', 'mask50', 'mask75', 'mask90']
SEEDS = [17, 44, 203]
GROUP_KEYS = ['model', 'task', 'recipe', 'condition']


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def md_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    manifests = [read(root / 'suite.json') for root in ROOTS]
    completions = [read(root / 'run/completion.json') for root in ROOTS]
    summaries = [read(root / 'run/results_summary.json') for root in ROOTS]
    sources, audits, scalar_checks = {}, [], 0
    groups, seed_rows, retrieval, model_roots = {}, {}, {}, {}
    for root, manifest, completion, summary in zip(ROOTS, manifests, completions, summaries):
        assert completion['completed'] and completion['test_used_for_selection'] is False
        matrix = read(root / 'run/matrix.json')
        assert completion['contract'] == matrix['contract']
        assert completion['contract']['suite_sha256'] == digest(root / 'suite.json')
        assert all(row['status'] == 'completed' for row in matrix['jobs'].values())
        for relative, expected in completion['results_sha256'].items():
            assert digest(root / 'run' / relative) == expected
        for relative, expected in manifest['source_sha256'].items():
            assert digest(root / 'source' / relative) == expected
        gate = read(root / 'run/validation_selection_complete.json')
        assert len(gate['selected_heads']) == completion['trained_heads']
        assert gate['test_used_for_selection'] is False
        for model in manifest['models']:
            model_roots[model['id']] = root
        with (root / 'run/results_per_seed.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == completion['evaluations']
        by_group = defaultdict(list)
        for row in rows:
            key = tuple(row[k] for k in GROUP_KEYS)
            by_group[key].append(row)
            seed_rows[(*key, int(row['seed']))] = row
            assert int(row['samples']) == 19962 and row['selection_uses_test'] == 'False'
        for group in summary['groups']:
            key = tuple(group[k] for k in GROUP_KEYS)
            groups[key] = group
            records = by_group[key]
            assert sorted(int(row['seed']) for row in records) == SEEDS
            for metric, aggregate in group['metrics'].items():
                values = np.array([float(row[metric]) for row in records])
                assert np.isclose(values.mean(), aggregate['mean'], rtol=0, atol=1e-12), (key, metric)
                assert np.isclose(values.std(ddof=1), aggregate['sd'], rtol=0, atol=1e-12), (key, metric)
                scalar_checks += 2
        for item in summary['retrieval']:
            retrieval[item['model'], item['condition']] = item['metrics']
        audits.append(dict(suite=str(root), completed=completion['completed'],
            finished_at=completion['finished_at'], matrix_job_statuses=dict(Counter(row['status'] for row in matrix['jobs'].values())),
            trained_heads=completion['trained_heads'], evaluations=completion['evaluations'],
            retrievals=completion['retrievals'], all_group_means_and_sample_sds_recomputed=True,
            source_seals_verified=True, results_hashes_verified=True,
            selected_head_count=len(gate['selected_heads']), test_used_for_selection=False))
        for rel in ['suite.json', 'run/completion.json', 'run/matrix.json', 'run/results_summary.json', 'run/results_per_seed.csv']:
            sources[str(root / rel)] = digest(root / rel)
    protocol_keys = ['data_root', 'data_hashes', 'tasks', 'recipes', 'conditions', 'seeds', 'epochs',
                     'patience', 'learning_rates', 'probe_batch_size', 'landmark_initialization', 'train_mask_protocol']
    assert all(manifests[0][k] == manifests[1][k] for k in protocol_keys)
    workers = ['data.py', 'encoder.py', 'extract.py', 'metrics.py', 'retrieval.py', 'train_probe.py']
    assert all(manifests[0]['source_sha256'][k] == manifests[1]['source_sha256'][k] for k in workers)
    assert manifests[1]['reference_results_sha256'] == digest(ROOTS[0] / 'run/results_summary.json')

    def metric(model, task, recipe, condition, key):
        return groups[model, task, recipe, condition]['metrics'][key]

    def display(model, task, recipe, condition, key):
        v = metric(model, task, recipe, condition, key)
        return f'{100*v["mean"]:.3f} ± {100*v["sd"]:.3f}'

    comparisons, paired_rows, wins = [], [], {}
    for task, primary, higher in [('attributes', 'macro_ap', True), ('landmarks', 'nme', False)]:
        for model in MODELS[1:]:
            wins[model, task] = 0
        for recipe in RECIPES:
            for condition in CONDITIONS:
                row = dict(task=task, recipe=recipe, condition=condition, metric=primary,
                           direction='higher_is_better' if higher else 'lower_is_better', unit='percent')
                for model in MODELS:
                    value = metric(model, task, recipe, condition, primary)
                    row[model + '_mean_pct'] = value['mean'] * 100
                    row[model + '_sd_pct'] = value['sd'] * 100
                for model in MODELS[1:]:
                    delta = row[model + '_mean_pct'] - row['baseline200_mean_pct']
                    row[model + '_minus_baseline_pp'] = delta
                    row[model + '_relative_change_pct'] = delta / row['baseline200_mean_pct'] * 100
                    paired = [100 * (float(seed_rows[model, task, recipe, condition, seed][primary]) -
                                     float(seed_rows['baseline200', task, recipe, condition, seed][primary])) for seed in SEEDS]
                    row[model + '_paired_delta_sd_pp'] = float(np.std(paired, ddof=1))
                    wins[model, task] += int(delta > 0 if higher else delta < 0)
                comparisons.append(row)
                for seed in SEEDS:
                    paired_row = dict(task=task, recipe=recipe, condition=condition, seed=seed, metric=primary)
                    for model in MODELS:
                        paired_row[model + '_pct'] = float(seed_rows[model, task, recipe, condition, seed][primary]) * 100
                    paired_rows.append(paired_row)
    write_csv('comparison_all_conditions.csv', comparisons)
    write_csv('comparison_per_seed.csv', paired_rows)
    retrieval_rows = []
    for condition in CONDITIONS[1:]:
        for model in MODELS:
            result = retrieval[model, condition]
            retrieval_rows.append(dict(model=model, condition=condition, queries=result['queries'],
                recall_at_1_pct=result['recall_at_1'] * 100, recall_at_5_pct=result['recall_at_5'] * 100,
                recall_at_10_pct=result['recall_at_10'] * 100, mrr_pct=result['mrr'] * 100,
                recall_at_1_minus_baseline_pp=(result['recall_at_1'] - retrieval['baseline200', condition]['recall_at_1']) * 100))
    write_csv('retrieval_comparison.csv', retrieval_rows)
    attribute_rows = []
    for recipe in ['linear_clean100', 'mlp_clean100']:
        values = {}
        for model in MODELS:
            records = [read(Path(seed_rows[model, 'attributes', recipe, 'clean', seed]['metrics_file'])) for seed in SEEDS]
            values[model] = {item['attribute']: [next(x for x in r['per_attribute'] if x['attribute'] == item['attribute'])['ap']
                                               for r in records] for item in records[0]['per_attribute']}
        for attr in values[MODELS[0]]:
            row = dict(recipe=recipe, condition='clean', attribute=attr)
            for model in MODELS:
                row[model + '_ap_pct'] = float(np.mean(values[model][attr]) * 100)
                row[model + '_ap_sd_pct'] = float(np.std(values[model][attr], ddof=1) * 100)
            for model in MODELS[1:]:
                row[model + '_minus_baseline_pp'] = row[model + '_ap_pct'] - row['baseline200_ap_pct']
            attribute_rows.append(row)
    write_csv('per_attribute_clean.csv', attribute_rows)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ax, task, primary, title in zip(axes, ['attributes', 'landmarks'], ['macro_ap', 'nme'],
                                      ['Attribute macro AP (%) - higher is better', 'Landmark NME (%) - lower is better']):
        x = np.arange(4)
        for i, (model, label, color) in enumerate(zip(MODELS, LABELS, COLORS)):
            vals = [metric(model, task, recipe, 'clean', primary) for recipe in RECIPES[:4]]
            ax.bar(x + (i-1)*.24, [100*v['mean'] for v in vals], .23,
                   yerr=[100*v['sd'] for v in vals], capsize=3, color=color, label=label)
        ax.set_xticks(x, ['Linear\n100% labels', 'MLP\n100% labels', 'Linear\n10% labels', 'Linear\n1% labels'])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.91), ncol=3,
               frameon=False, fontsize=10)
    fig.suptitle('Frozen encoders: clean-input downstream results', fontsize=15, fontweight='bold')
    fig.text(.5, .015, 'Official test: 19,962 images. Bars: mean; error bars: SD over downstream seeds 17 / 44 / 203. Unequal pretraining budgets.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=[0,.045,1,.86])
    fig.savefig(OUT/'clean_results.png', dpi=180)
    fig.savefig(OUT/'clean_results.pdf')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    for i, model in enumerate(MODELS):
        for ax, task, primary in zip(axes[:2], ['attributes','landmarks'], ['macro_ap','nme']):
            vals = [100*metric(model,task,'linear_clean100',condition,primary)['mean'] for condition in CONDITIONS]
            ax.plot([0,25,50,75,90], vals, marker='o', linewidth=2, label=LABELS[i], color=COLORS[i])
        axes[2].plot([25,50,75,90], [100*retrieval[model,c]['recall_at_1'] for c in CONDITIONS[1:]],
                     marker='o', linewidth=2, label=LABELS[i], color=COLORS[i])
    for ax,title,ylabel in zip(axes,['Attributes: clean-trained linear head','Landmarks: clean-trained linear head','Same-image masked retrieval'],
                               ['Macro AP (%) - higher is better','NME (%) - lower is better','Recall@1 (%) - higher is better']):
        ax.set_title(title,fontsize=10)
        ax.set_xlabel('Test patches masked (%)')
        ax.set_ylabel(ylabel)
        ax.set_xticks([0,25,50,75,90] if ax is not axes[2] else [25,50,75,90])
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Occlusion robustness',fontsize=15,fontweight='bold')
    fig.text(.5,.015,'Classification/landmarks: 100% labels, 3-seed mean. Retrieval: one fixed query mask per image, 19,962-image clean gallery.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,.94])
    fig.savefig(OUT/'occlusion_results.png',dpi=180)
    fig.savefig(OUT/'occlusion_results.pdf')
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.7))
    for column, model in enumerate(MODELS[1:]):
        for row_index,(task,primary,scale) in enumerate([('attributes','macro_ap',16),('landmarks','nme',5)]):
            ax=axes[row_index,column]
            delta=np.array([[100*(metric(model,task,r,c,primary)['mean']-metric('baseline200',task,r,c,primary)['mean'])
                             for c in CONDITIONS] for r in RECIPES])
            im=ax.imshow(delta,cmap='RdBu' if task=='attributes' else 'RdBu_r',vmin=-scale,vmax=scale,aspect='auto')
            for y in range(6):
                for x in range(5):
                    ax.text(x,y,f'{delta[y,x]:+.2f}',ha='center',va='center',fontsize=9,
                            color='white' if abs(delta[y,x])>scale*.55 else '#111827')
            ax.set_xticks(range(5),['Clean','Mask25','Mask50','Mask75','Mask90'])
            ax.set_yticks(range(6),RECIPE_LABELS if column==0 else ['']*6)
            ax.set_title(f'{LABELS[column+1]} - original: {"AP" if task=="attributes" else "NME"} (pp)',fontsize=10)
            fig.colorbar(im,ax=ax,fraction=.035,pad=.025)
    fig.suptitle('All 60 matched downstream conditions per model',fontsize=15,fontweight='bold')
    fig.text(.5,.015,'Cells are model minus original, in percentage points. Red indicates worse performance. These are descriptive comparisons, not significance tests.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,.95])
    fig.savefig(OUT/'all_conditions_delta.png',dpi=180)
    fig.savefig(OUT/'all_conditions_delta.pdf')
    plt.close(fig)

    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    finished=datetime.fromisoformat(completions[1]['finished_at']).astimezone(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')
    report=['# 主套件 B / countcost0 B 与原版 GMAE 下游比较', '',
      f'核对时间：{stamp}。新四卡套件于北京时间 **{finished}** 完成：72/72 任务头、360/360 测试、8/8 检索，队列 482/482 项完成。', '',
      '**本轮冻结编码器评估中，两种 B 模型都没有超过原版。每个新模型在 30 组属性 AP 和 30 组关键点 NME 比较中均落后；主套件 B 在这 60 组中均优于 countcost0 B 快照。**', '',
      '## 比较口径', '',
      '使用官方 train162770 / val19867 / test19962 划分。编码器冻结，只训练任务头；六种配方、五种测试输入、下游种子17/44/203与此前扩展套件一致。核心数据、编码器、特征提取、任务头、指标、检索代码哈希相同。', '',
      '属性 macro AP 是40个属性 AP 的平均，越高越好，不是分类准确率。NME 是五点定位平均误差除以真实双眼间距，越低越好。表中均值±样本标准差先逐种子计算指标，再对3个种子汇总；SD不表示预训练不确定性。F1阈值仅用所选检查点的干净验证集确定，遮挡测试复用该阈值。', '',
      '## 完整输入结果', '',
      '属性 macro AP，单位 %，均值 ± SD：', '',
      md_table(['配方',*ZH],[[label,*[display(model,'attributes',recipe,'clean','macro_ap') for model in MODELS]]
                            for label,recipe in zip(RECIPE_ZH,RECIPES)]), '',
      '关键点 NME，单位 %，均值 ± SD：', '',
      md_table(['配方',*ZH],[[label,*[display(model,'landmarks',recipe,'clean','nme') for model in MODELS]]
                            for label,recipe in zip(RECIPE_ZH,RECIPES)]), '',
      '全标注线性属性 AP：主套件 B 比原版低11.397个百分点，countcost0 B低13.924个百分点；换用MLP后仍分别低9.232和11.532个百分点。全标注线性定位 NME 从原版3.989%升至5.082%/5.209%；MLP从3.199%升至3.847%/3.974%。', '',
      '全标注干净输入的属性 macro F1（验证集阈值），单位 %：', '',
      md_table(['任务头',*ZH],[[label,*[display(model,'attributes',recipe,'clean','macro_f1') for model in MODELS]]
                             for label,recipe in [('线性','linear_clean100'),('MLP','mlp_clean100')]]), '',
      '## 遮挡鲁棒性', '',
      '下表均为干净输入训练的全标注线性头，展示5种测试遮挡条件：', '',
      md_table(['测试输入','原版 AP%','B AP%','cost0 B AP%','原版 NME%','B NME%','cost0 B NME%'],
               [[c,*[f'{100*metric(m,"attributes","linear_clean100",c,"macro_ap")["mean"]:.3f}' for m in MODELS],
                    *[f'{100*metric(m,"landmarks","linear_clean100",c,"nme")["mean"]:.3f}' for m in MODELS]] for c in CONDITIONS]), '',
      '90%遮挡下，B/原版 AP 差距缩小并不表示B更好：其绝对AP仍更低。定位差距反而扩大。采用75%遮挡训练后，90%遮挡测试 AP 为57.794% / 46.413% / 43.882%，NME为5.855% / 7.625% / 7.683%（原版/B/cost0 B）；两种新模型仍未胜过原版。', '',
      '## 同图遮挡检索', '',
      '在19962张完整测试图组成的图库中，找回遮挡查询对应的同一张图。每张图只有一个正确对象，不是身份识别；此任务不训练下游头，因此没有3种子SD。', '',
      md_table(['遮挡比例',*[x+' Recall@1%' for x in ZH]],
               [[c,*[f'{100*retrieval[m,c]["recall_at_1"]:.3f}' for m in MODELS]] for c in CONDITIONS[1:]]), '',
      '25%–75%遮挡下Recall@1接近饱和；90%遮挡揭示明显差异：原版99.619%，B89.270%，cost0 B89.285%。cost0 B在检索上略高于B，但两者均明显低于原版。', '',
      '## 与之前旧空间模型的关系', '',
      md_table(['模型','线性 AP%','MLP AP%','线性 NME%','MLP NME%'],
               [[label,f'{100*metric(m,"attributes","linear_clean100","clean","macro_ap")["mean"]:.3f}',
                  f'{100*metric(m,"attributes","mlp_clean100","clean","macro_ap")["mean"]:.3f}',
                  f'{100*metric(m,"landmarks","linear_clean100","clean","nme")["mean"]:.3f}',
                  f'{100*metric(m,"landmarks","mlp_clean100","clean","nme")["mean"]:.3f}']
                for m,label in [('spatial_s1_140','旧S1累计140轮'),('spatial_s2_100','旧S2：50+50轮'),('joint_s12_b103','主套件B'),('countcost0_b_snapshot','countcost0 B快照')]]), '',
      'B的重建验证误差虽优于旧S2，但属性下游AP更低，MLP定位也没有改善。这批检查点的重建指标提升尚未转化为更好的冻结编码器表征。', '',
      '## 训练与解释边界', '',
      '- 原版预训练预算200轮，选中step977000；主套件B在103轮早停，选中step469000；countcost0 B使用step280000（第56轮内）的固定快照，原预训练仍未结束。这是不同预算检查点的比较，不能据此单独归因于count cost。',
      '- 所有预训练都只有seed44。下游3种子不能替代预训练多种子重复，以上比较未做统计显著性或等效性检验。',
      '- 测试集与此前下游实验相同，所有新头仍遵守验证集选模；本轮不是全新独立盲测。',
      '- 一些属性头达到200轮上限时仍接近最佳，结论限于本次协议；全标注线性定位头在三模型中均选第1轮并于31轮早停，存在共同优化限制，MLP结果也应一起看。',
      '- 干净定位三模型均优于约8.711% NME的训练集平均关键点常数基线；这表示学到了定位信息，但新模型未达到原版。',
      '- 评估的是冻结编码器和小任务头；没有直接测量Gaussian decoder或S3控制器的下游能力。', '',
      '## 文件与来源', '',
      '- `comparison_all_conditions.csv`：60组条件、两模型相对原版的差值及相对变化；百分点差值=新模型−原版。',
      '- `comparison_per_seed.csv`：180条逐种子匹配记录；`per_attribute_clean.csv`：两种任务头的40属性AP明细。',
      '- `retrieval_comparison.csv`：4种遮挡检索；`audit.json`：完成状态、口径和重新汇总检查。',
      '- `clean_results.png/.pdf`、`occlusion_results.png/.pdf`、`all_conditions_delta.png/.pdf`：可直接使用的对比图。',
      f'- 新结果：{ROOTS[1]}/run/results_summary.json', f'- 原版参照：{ROOTS[0]}/run/results_summary.json', '']
    (OUT/'结果对比.md').write_text('\n'.join(report))
    win_counts={f'{model}/{task}':dict(new_better=count,baseline_better=30-count,total=30)
                for (model,task),count in wins.items()}
    write_json('audit.json',dict(generated_at=stamp,suites=audits,sources_sha256=sources,
        matched_protocol_keys=protocol_keys,identical_scientific_workers=workers,
        source_reference_results_unchanged=True,recomputed_scalar_checks=scalar_checks,
        no_training_started_by_this_report=True,test_samples=19962,downstream_seeds=SEEDS,
        aggregation='mean and sample SD (ddof=1) of per-seed metrics, not averaged predictions',
        pretraining_budget_matched=False,win_counts=win_counts))
    print(json.dumps(dict(output=str(OUT),new_completed_at_beijing=finished,
        matched_conditions=len(comparisons),paired_seed_rows=len(paired_rows),
        recomputed_scalar_checks=scalar_checks,win_counts=win_counts),ensure_ascii=False))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Audit completed readout controls and produce descriptive reports; no training."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'

from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
SUITE = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_readouts_20261115')
RUN = SUITE / 'run'
MODELS = ['baseline200', 'joint_s12_b103', 'countcost0_b_snapshot']
ZH = dict(zip(MODELS, ['原版', '主套件 B', 'countcost0 B 快照']))
LABELS = ['Original GMAE', 'Main B', 'Count cost = 0 B']
COLORS = ['#334155', '#2879b9', '#d27631']
READS = ['mean', 'cls', 'mean_cls']
RLABEL = {'mean': 'patch mean', 'cls': 'CLS', 'mean_cls': 'mean + CLS', 'spatial': '4x4 spatial'}
CONDS = ['clean', 'mask25', 'mask50', 'mask75', 'mask90']
KEYS = ['model', 'task', 'head', 'readout', 'condition']
SEEDS = [17, 44, 203]


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def beijing(value):
    return datetime.fromisoformat(value).astimezone(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')


def main():
    manifest, done = read(SUITE / 'suite.json'), read(RUN / 'completion.json')
    matrix, summary = read(RUN / 'matrix.json'), read(RUN / 'results_summary.json')
    gate = read(RUN / 'validation_selection_complete.json')
    launch = read(RUN / 'launch_verification.json')
    assert done['completed'] and done['test_used_for_selection'] is False
    assert done['contract'] == matrix['contract']
    assert done['contract']['suite_sha256'] == digest(SUITE / 'suite.json')
    assert (done['trained_heads'], done['evaluations'], done['retrievals']) == (126, 630, 36)
    for name, expected in manifest['source_sha256'].items():
        assert digest(SUITE / 'source' / name) == expected, name
    for name, expected in manifest['entrypoint_sha256'].items():
        assert digest(SUITE / name) == expected, name
    for name, expected in done['results_sha256'].items():
        assert digest(RUN / name) == expected, name
    for model in manifest['models']:
        assert digest(SUITE / model['checkpoint']) == model['checkpoint_sha256']
    assert Counter(j['phase'] for j in matrix['jobs'].values()) == manifest['expected_jobs']
    assert all(j['status'] == 'completed' for j in matrix['jobs'].values())
    fits = {k: j for k, j in matrix['jobs'].items() if j['phase'] == 'fit'}
    assert set(fits) == set(gate['selected_heads']) == set(gate['expected_head_ids'])
    assert gate['completed'] and gate['test_used_for_selection'] is False
    assert gate['suite_sha256'] == digest(SUITE / 'suite.json')
    assert gate['expected_head_count'] == 126
    first_test = min(j['started_at'] for j in matrix['jobs'].values() if j['phase'] == 'features_test')
    assert datetime.fromisoformat(first_test) > datetime.fromisoformat(gate['selected_at'])

    receipts, convergence = {}, []
    for job_id, job in matrix['jobs'].items():
        assert identity(job['command']) == job['command_sha256']
        assert identity(job.get('actual_command', job['command'])) == job.get('actual_command_sha256', job['command_sha256'])
        path = Path(job['receipt'])
        assert digest(path) == job['receipt_sha256'], job_id
        receipt = read(path)
        assert receipt['completed'] and receipt.get('status', 'completed') in ['complete', 'completed']
        receipts[job_id] = receipt
        if job['phase'] == 'fit':
            assert receipt['test_used'] is False
            assert receipt['best_checkpoint_sha256'] == gate['selected_heads'][job_id]
            assert digest(receipt['best_checkpoint']) == gate['selected_heads'][job_id]
            for filename in ['manifest.json', 'validation_metrics.json', 'history.json']:
                assert digest(path.parent / filename) == receipt['artifacts_sha256'][filename]
            contract = receipt['contract']
            assert contract['train_cache']['split'] == 'train' and contract['val_cache']['split'] == 'val'
            assert contract['train_cache']['identity'] == contract['val_cache']['identity']
            assert contract['readout'] == contract['train_cache']['identity']['readout']
            assert contract['head_config']['input_dim'] == manifest['readout_dimensions'][contract['readout']]
            history = read(path.parent / 'history.json')
            chooser = max if contract['task'] == 'attributes' else min
            best = chooser(r['selection_value'] for r in history)
            assert abs(best - receipt['selection_value']) < 1e-12
            earlier = chooser(r['selection_value'] for r in history[:150])
            convergence.append(dict(model=contract['train_cache']['identity']['model_id'],
                task=contract['task'], head=contract['head'], readout=contract['readout'], seed=contract['seed'],
                epochs_run=len(history), best_epoch_index=receipt['best_epoch'], validation_best=best,
                improvement_after_epoch150_pp=100 * (best-earlier) * (1 if contract['task']=='attributes' else -1)))
        elif job['phase'] in ['evaluate', 'retrieval']:
            assert digest(path.parent / 'metrics.json') == receipt['artifacts_sha256']['metrics.json']
        else:
            assert digest(path.parent / 'metadata.json') == receipt['metadata_sha256']
    print('825 completion receipts, source seals, selected heads and metric hashes verified.', flush=True)

    with (RUN / 'results_per_seed.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 630
    by_group, seed_records = defaultdict(list), {}
    metric_objects = {}
    for row in rows:
        key = tuple(row[k] for k in KEYS)
        by_group[key].append(row)
        seed_records[(*key, int(row['seed']))] = row
        assert int(row['samples']) == 19962 and row['selection_uses_test'] == 'False'
        metrics = read(row['metrics_file'])
        assert metrics['readout'] == row['readout'] and metrics['split'] == 'test'
        for field, value in metrics.items():
            if isinstance(value, (float, int)) and not isinstance(value, bool):
                assert np.isclose(float(row[field]), value, atol=1e-12, rtol=0), field
        assert metrics['checkpoint_sha256'] == gate['selected_heads'][Path(metrics['checkpoint']).parent.name]
        metric_objects[(*key, int(row['seed']))] = metrics
    groups = {}
    scalar_checks = 0
    for group in summary['groups']:
        key = tuple(group[k] for k in KEYS)
        groups[key] = group['metrics']
        records = by_group[key]
        assert sorted(int(r['seed']) for r in records) == SEEDS
        for name, stat in group['metrics'].items():
            values = np.array([float(r[name]) for r in records])
            assert np.isclose(values.mean(), stat['mean'], atol=1e-12, rtol=0), (key,name)
            assert np.isclose(values.std(ddof=1), stat['sd'], atol=1e-12, rtol=0), (key,name)
            scalar_checks += 2
    assert len(groups) == 210

    module_spec = importlib.util.spec_from_file_location('sealed_readout_metrics', SUITE / 'source/metrics.py')
    metrics_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(metrics_module)
    prediction_checks, raw_max_error = 0, 0.0
    attribute_rows = []
    for key, metrics in metric_objects.items():
        model, task, head, readout, condition, seed = key
        if condition != 'clean':
            continue
        directory = Path(seed_records[key]['metrics_file']).parent
        receipt = read(directory / 'completion.json')
        assert digest(directory / 'predictions.npz') == receipt['predictions_sha256']
        with np.load(directory / 'predictions.npz', allow_pickle=False) as data:
            assert len(data['names']) == 19962
            if task == 'attributes':
                recomputed = [metrics_module.average_precision(data['targets'][:,i], data['predictions'][:,i])
                              for i in range(40)]
                primary = np.mean(recomputed)
                for item, recomputed_ap in zip(metrics['per_attribute'], recomputed):
                    assert abs(item['ap'] - recomputed_ap) < 1e-12
            else:
                primary = metrics_module.landmark_metrics(data['targets'], data['predictions'])['nme']
        error = abs(primary - metrics['macro_ap' if task=='attributes' else 'nme'])
        raw_max_error = max(raw_max_error,error)
        assert error < 1e-12
        prediction_checks += 1
    print(f'{scalar_checks} summary scalars and {prediction_checks} clean-input prediction files recomputed.', flush=True)

    def stat(model, task, head, readout, condition, metric=None):
        metric = metric or ('macro_ap' if task == 'attributes' else 'nme')
        return groups[model, task, head, readout, condition][metric]

    def value(model, task, head, readout, condition='clean', metric=None):
        return 100 * stat(model,task,head,readout,condition,metric)['mean']

    def display(model, task, head, readout, condition='clean'):
        s = stat(model,task,head,readout,condition)
        return f'{100*s["mean"]:.3f} ± {100*s["sd"]:.3f}'

    flat, deltas = [], []
    for (model, task, head, readout, condition), metrics in groups.items():
        primary = 'macro_ap' if task == 'attributes' else 'nme'
        flat.append(dict(model=model,task=task,head=head,readout=readout,condition=condition,
                         metric=primary,mean_pct=100*metrics[primary]['mean'],sd_pct=100*metrics[primary]['sd'],
                         clean_validation_selection_pct=100*metrics['selection_value']['mean']))
        if readout != 'mean':
            paired = np.array([100*(float(seed_records[model,task,head,readout,condition,s][primary])-
                                   float(seed_records[model,task,head,'mean',condition,s][primary])) for s in SEEDS])
            deltas.append(dict(model=model,task=task,head=head,readout=readout,condition=condition,
                               metric=primary,minus_mean_pp=float(paired.mean()),paired_delta_sd_pp=float(paired.std(ddof=1))))
    write_csv('all_primary_metrics.csv',flat)
    write_csv('readout_deltas.csv',deltas)
    write_csv('head_convergence.csv',convergence)

    gains, wins = [], []
    for model in MODELS[1:]:
        for task, metric in [('attributes','macro_ap'),('landmarks','nme')]:
            cases=[(k,v) for k,v in groups.items() if k[0]==model and k[1]==task]
            winner_count=sum((v[metric]['mean']-groups[('baseline200',*k[1:])][metric]['mean']) *
                             (1 if task=='attributes' else -1) > 0 for k,v in cases)
            wins.append(dict(model=model,task=task,groups=len(cases),wins_over_original=winner_count))
        for head in ['linear','mlp']:
            old_gap=value('baseline200','attributes',head,'mean')-value(model,'attributes',head,'mean')
            new_gap=value('baseline200','attributes',head,'mean_cls')-value(model,'attributes',head,'mean_cls')
            gains.append(dict(model=model,head=head,mean_gap_pp=old_gap,concat_gap_pp=new_gap,
                gap_reduction_pp=old_gap-new_gap,gap_reduction_fraction=(old_gap-new_gap)/old_gap,
                own_concat_gain_pp=value(model,'attributes',head,'mean_cls')-value(model,'attributes',head,'mean')))
    write_csv('attribute_gap_reduction.csv',gains)

    for model in MODELS:
        for head in ['linear','mlp']:
            for readout in READS:
                items=[metric_objects[model,'attributes',head,readout,'clean',s]['per_attribute'] for s in SEEDS]
                for index in range(40):
                    assert len({x[index]['attribute'] for x in items}) == 1
                    vals=np.array([x[index]['ap'] for x in items])
                    mean_vals=np.array([metric_objects[model,'attributes',head,'mean','clean',s]['per_attribute'][index]['ap'] for s in SEEDS])
                    ref=np.array([metric_objects['baseline200','attributes',head,readout,'clean',s]['per_attribute'][index]['ap'] for s in SEEDS])
                    attribute_rows.append(dict(model=model,head=head,readout=readout,
                        attribute=items[0][index]['attribute'],prevalence_pct=100*items[0][index]['prevalence'],
                        ap_pct=100*vals.mean(),sd_pct=100*vals.std(ddof=1),
                        minus_own_mean_pp=100*(vals-mean_vals).mean(),minus_original_same_readout_pp=100*(vals-ref).mean()))
    write_csv('per_attribute_clean.csv',attribute_rows)

    retrieval, retrieval_rows = {}, []
    for item in summary['retrieval']:
        model, readout, cond=item['model'],item['readout'],item['condition']
        directory=RUN/'retrieval'/model/readout/cond
        receipt=read(directory/'completion.json')
        assert read(directory/'metrics.json') == item['metrics']
        assert digest(directory/'ranks.npz') == receipt['artifacts_sha256']['ranks.npz']
        with np.load(directory/'ranks.npz',allow_pickle=False) as data:
            ranks=data['ranks']
            assert len(ranks)==19962 and np.all(ranks>=1) and np.all(ranks<=19962)
            recomputed={'recall_at_1':float(np.mean(ranks<=1)), 'recall_at_5':float(np.mean(ranks<=5)),
                        'recall_at_10':float(np.mean(ranks<=10)), 'mrr':float(np.mean(1/ranks))}
        assert all(abs(item['metrics'][k]-v)<1e-12 for k,v in recomputed.items())
        retrieval[model,readout,cond]=item['metrics']
        retrieval_rows.append(dict(model=model,readout=readout,condition=cond,
            **{k+'_pct':100*v for k,v in recomputed.items()}))
    write_csv('retrieval.csv',retrieval_rows)

    old_rows = {}
    for reference in manifest['reference_suites']:
        parent=Path(reference['path'])
        assert digest(parent/'suite.json')==reference['suite_sha256']
        assert digest(parent/'run/results_summary.json')==reference['results_sha256']
        for row in csv.DictReader((parent/'run/results_per_seed.csv').open()):
            old_rows[row['model'],row['task'],row['recipe'],row['seed'],row['condition']]=row
    reproduced=[]
    for row in rows:
        if (row['task'],row['readout']) not in [('attributes','mean'),('landmarks','spatial')]:
            continue
        previous=old_rows[row['model'],row['task'],row['head']+'_clean100',row['seed'],row['condition']]
        metric='macro_ap' if row['task']=='attributes' else 'nme'
        reproduced.append(dict(model=row['model'],task=row['task'],head=row['head'],seed=row['seed'],condition=row['condition'],
            metric=metric,current_pct=100*float(row[metric]),previous_pct=100*float(previous[metric]),
            difference_pp=100*(float(row[metric])-float(previous[metric]))))
    write_csv('previous_protocol_reproduction.csv',reproduced)
    max_reproduction=max(abs(r['difference_pp']) for r in reproduced)

    # Figures are standalone scientific artifacts; SD is over downstream seeds.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig, axes=plt.subplots(2,2,figsize=(13,9))
    for ax,head in zip(axes[0],['linear','mlp']):
        x=np.arange(3)
        for i,(model,label,color) in enumerate(zip(MODELS,LABELS,COLORS)):
            vals=[value(model,'attributes',head,r) for r in READS]
            errors=[100*stat(model,'attributes',head,r,'clean')['sd'] for r in READS]
            bars=ax.bar(x+(i-1)*.24,vals,width=.23,yerr=errors,capsize=2,color=color,label=label)
            ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
        ax.set_xticks(x,[RLABEL[r] for r in READS]);ax.set_ylim(0,80)
        ax.set_ylabel('Attribute macro AP (%) — higher is better')
        ax.set_title(f'Clean inputs: {head.upper()} attributes')
    ax=axes[1,0];reads=READS+['spatial'];x=np.arange(4)
    for i,(model,label,color) in enumerate(zip(MODELS,LABELS,COLORS)):
        vals=[value(model,'landmarks','mlp',r) for r in reads]
        errors=[100*stat(model,'landmarks','mlp',r,'clean')['sd'] for r in reads]
        bars=ax.bar(x+(i-1)*.24,vals,width=.23,yerr=errors,capsize=2,color=color,label=label)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
    ax.set_xticks(x,[RLABEL[r] for r in reads]);ax.set_ylim(0,7.3)
    ax.set_ylabel('Landmark NME (%) — lower is better');ax.set_title('Clean inputs: MLP landmarks')
    ax=axes[1,1];x=np.arange(3)
    for i,(model,label,color) in enumerate(zip(MODELS,LABELS,COLORS)):
        vals=[100*retrieval[model,r,'mask90']['recall_at_1'] for r in READS]
        bars=ax.bar(x+(i-1)*.24,vals,width=.23,color=color,label=label)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    ax.set_xticks(x,[RLABEL[r] for r in READS]);ax.set_ylim(0,110)
    ax.set_ylabel('Same-image Recall@1 (%) — higher is better');ax.set_title('90% masked queries; clean gallery')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
    fig.suptitle('Fixed-checkpoint readout controls | frozen encoders | official CelebA test',fontsize=14)
    fig.tight_layout(rect=(0,.05,1,.96))
    for ext in ['png','pdf']:fig.savefig(OUT/f'readout_overview.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),sharey=True)
    for ax,model in zip(axes,MODELS):
        for r,c in zip(READS+['spatial'],['#718096','#7c3aed','#15966c','#d27631']):
            vals=[value(model,'landmarks','mlp',r,cond) for cond in CONDS]
            ax.plot([0,25,50,75,90],vals,marker='o',lw=2,color=c,label=RLABEL[r])
        ax.set_title(LABELS[MODELS.index(model)]);ax.set_xlabel('Masked patches (%)')
        ax.set_xticks([0,25,50,75,90]);ax.grid(alpha=.2)
    axes[0].set_ylabel('Landmark NME (%) — lower is better')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Spatial readouts lead on clean inputs; severe masking changes the ranking',fontsize=13)
    fig.tight_layout(rect=(0,.1,1,.95))
    for ext in ['png','pdf']:fig.savefig(OUT/f'landmark_occlusion.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)

    audit=dict(checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),suite=str(SUITE),
        completed=True,finished_at_beijing=beijing(done['finished_at']),requested_gpus=launch['requested_gpus'],
        queue_jobs=len(matrix['jobs']),trained_heads=126,evaluations=630,retrievals=36,
        summary_groups=210,recomputed_mean_and_sample_sd_scalars=scalar_checks,
        recomputed_clean_primary_prediction_files=prediction_checks,raw_prediction_max_error=raw_max_error,
        retrieval_rank_files_recomputed=36,all_job_receipt_hashes_verified=True,
        selected_head_hashes_and_metric_hashes_verified=True,source_seals_verified=True,
        checkpoint_export_hashes_verified=True,validation_selection_gate_verified=True,
        gate_at=gate['selected_at'],first_test_extraction_at=first_test,
        reproduction_rows=len(reproduced),reproduction_max_primary_difference_pp=max_reproduction,
        scope_note='Large feature-cache arrays and all prediction files were not rehashed; clean predictions and all retrieval ranks were audited.',
        wins=wins,attribute_gaps=gains,
        sources={str(p):digest(p) for p in [SUITE/'suite.json',RUN/'completion.json',RUN/'matrix.json',
                 RUN/'results_summary.json',RUN/'results_per_seed.csv',RUN/'validation_selection_complete.json']})
    write_json('audit.json',audit)

    lines=[
        '# GMAE 固定权重读取方式对照：结果与解释',
        f'核查时间：{audit["checked_at"]}。四卡套件在北京时间 **{audit["finished_at_beijing"]}** 正式完成：825/825 队列项、126/126 个任务头、630/630 次评估、36/36 组检索。',
        '**mean＋CLS 明显改善两种 B 的属性识别，支持原 patch 均值读取没有充分利用当前编码器信息的解释；但同样使用拼接特征的原版仍明显领先。CLS 单独替换 patch mean 无法普遍解决问题。关键点任务在完整输入下仍以原空间池化最好，严重遮挡时则出现明显反转。**',
        '## 评估口径与复现检查',
        '固定原版 step977000、B step469000、countcost0 B step280000 的编码器权重，只训练下游头。countcost0 B 是上一轮使用的中途快照，不代表后来预训练的最新最佳权重。',
        '官方 CelebA train162770/val19867/test19962。所有头都在完整输入、全标注上训练；线性与256隐藏维MLP，种子17/44/203，最多200轮、patience30。mean和CLS均384维，拼接768维，关键点空间池化6144维。',
        'AP为40属性的宏平均排序指标，越高越好，不是图像分类正确率。NME为五点平均像素距离除以真实双眼间距，越低越好。所有均值±SD先逐种子计算，再取均值和样本标准差ddof=1，未平均预测概率；SD不表示预训练不确定性。',
        f'旧读取方式的180条逐种子/条件主指标与上一轮相比，最大绝对差仅 **{max_reproduction:.7f} 个百分点**。这支持本轮保持了原评估口径。源码/回执/选中权重/指标哈希均核对，重新汇总{scalar_checks}个均值和SD标量，另从126份clean预测重算AP/NME、从36份排名重算检索指标，全部一致。',
        f'全部126个头选模完成于{beijing(gate["selected_at"])}，首次测试特征提取在{beijing(first_test)}之后；未使用test选检查点。本报告完整展示读取方法，不根据test指定新的最优读取方案。',
        '## 属性分类：拼接的收益清楚，但未追平原版',
        table(['任务头','读取','原版 AP%','B AP%','cost0 B AP%'],
              [[head,RLABEL[r],*[display(m,'attributes',head,r) for m in MODELS]]
               for head in ['linear','mlp'] for r in READS]),
        '下面的“差距缩小”是同样读取规则下相对原版差距的描述性变化，不是被证明的因果贡献比例。原版也必须切换到mean＋CLS再比较，不能只升级B的读取。',
        table(['模型','头','mean时落后/百分点','拼接时落后/百分点','差距缩小'],
              [[ZH[g['model']],g['head'],f'{g["mean_gap_pp"]:.3f}',f'{g["concat_gap_pp"]:.3f}',
                f'{100*g["gap_reduction_fraction"]:.1f}%'] for g in gains]),
        '三模型在线性和MLP下，mean＋CLS的clean验证集AP都高于单独mean或CLS，测试集趋势与验证集一致。MLP拼接的验证AP为原版70.916%、B64.281%、cost0 B63.605%。',
        'B单用CLS：线性56.924%、MLP61.070%，相对mean略低；cost0 B单用CLS分别提升2.757、1.840个百分点。说明CLS的作用依赖模型，不能说“语义都在CLS里”。拼接收益更支持mean与CLS在现有任务头下提供互补的可用信息。',
        '拼接同时使输入宽度与任务头参数量变大，尚不能把全部收益归因于信息内容；若要分离容量效应，需要维数匹配控制。主套件B的MLP拼接头均在185轮以内早停，150轮以后最多再增0.0065个验证AP百分点，继续训练同一头预计难以填补当前差距，但这不是全局最优证明。',
        '## 哪些属性被补回来了',
    ]
    attrs={ (r['model'],r['head'],r['readout'],r['attribute']):r for r in attribute_rows }
    attr_names={'Wearing_Hat':'戴帽子','Eyeglasses':'戴眼镜','Bangs':'刘海','Bald':'秃顶','Sideburns':'鬓角'}
    lines += [table(['属性（线性头）','原版拼接 AP%','B mean→拼接 AP%','cost0 B mean→拼接 AP%'],
        [[label,f'{attrs["baseline200","linear","mean_cls",name]["ap_pct"]:.2f}',
          *[f'{attrs[m,"linear","mean",name]["ap_pct"]:.2f} → {attrs[m,"linear","mean_cls",name]["ap_pct"]:.2f}'
            for m in MODELS[1:]]] for name,label in attr_names.items()]),
        '线性拼接令两种B的40/40属性都改善；MLP拼接令B的40/40、cost0 B的39/40属性改善。但两种B在两类头下的40/40属性仍全部低于同样拼接的原版。眼镜信息有明显补回，帽子、刘海、秃顶等仍存在较大差距。',
        '## 关键点定位：全局读取不能代替空间布局',
        table(['任务头','读取','原版 NME%','B NME%','cost0 B NME%'],
              [[head,RLABEL[r],*[display(m,'landmarks',head,r) for m in MODELS]]
               for head in ['linear','mlp'] for r in READS+['spatial']]),
        '完整输入下，三模型的clean验证与测试均以4×4空间池化最好。B的MLP从mean 5.946%改善到拼接5.453%，仍弱于原空间池化3.847%；原版空间池化为3.199%。全局均值/CLS压缩了空间布局，保留区域位置对定位有用；这里不同读取维数也不同，不能把差异只归因于空间信息。',
        '线性空间池化头都选第一轮，存在共同优化限制；应结合MLP结果判断。',
        '## 遮挡：拼接有帮助，但鲁棒性差距仍在',
        '以下头都在clean输入上训练。90%遮挡属于输入分布变化，不能用它的测试结果重新选择读取方式。',
        table(['任务/读取（mask90）','原版','B','cost0 B'],[
            ['MLP属性AP%，mean',*[f'{value(m,"attributes","mlp","mean","mask90"):.3f}' for m in MODELS]],
            ['MLP属性AP%，拼接',*[f'{value(m,"attributes","mlp","mean_cls","mask90"):.3f}' for m in MODELS]],
            ['MLP定位NME%，空间池化',*[f'{value(m,"landmarks","mlp","spatial","mask90"):.3f}' for m in MODELS]],
            ['MLP定位NME%，拼接',*[f'{value(m,"landmarks","mlp","mean_cls","mask90"):.3f}' for m in MODELS]],
            ['同图检索R@1%，mean',*[f'{100*retrieval[m,"mean","mask90"]["recall_at_1"]:.3f}' for m in MODELS]],
            ['同图检索R@1%，拼接',*[f'{100*retrieval[m,"mean_cls","mask90"]["recall_at_1"]:.3f}' for m in MODELS]],
        ]),
        '值得单独关注：MLP定位在完整输入下空间池化最好，在90%遮挡下却由拼接优于空间池化。原版也从空间池化10.750%降到拼接7.336%。说明读取方式影响干净输入和严重遮挡的权衡；“空间池化总是最好”不成立。',
        '检索是在19962张clean图库中寻找遮挡查询的同一张图，不是身份识别，也不训练任务头。拼接使B的mask90 R@1提高2.164个百分点，cost0 B提高1.368个百分点，但仍落后于原版约8–9个百分点。25%–75%遮挡下接近饱和，小幅排名差别不应过度解释。',
        '检索使用整向量L2和余弦相似度，未分别归一化mean与CLS分支；拼接的分支尺度会影响结果，不能把它当成经过调优的融合方案。',
        '## 对之前假设的更新',
        '1. 当前patch mean读取确实没有充分发挥两种B：拼接能带来稳定的属性增益，尤其是countcost0 B；但收益也混合了额外读取维数/任务头容量。',
        '2. 单独读取CLS无法普遍追平原版，且即使双方都拼接，B/原版的MLP属性差距仍有6.829个百分点，cost0 B仍有7.426个百分点；此前的读取假设只能解释部分现象。',
        '3. 两种B在全部30组同读取/同头/同遮挡属性AP和40组关键点NME比较中都未胜过原版。严重遮挡的无头检索差距也保留。当前结果不能解释为“只是分类器没调好”。',
        '4. 此次只测试编码器mean/CLS和空间池化，没有测试空间读取器输出，更没有整网微调；不能据此排除读取器中存在其他可用信息。',
        '5. 仍然混有预训练约192/92/55轮、不同学习率，以及单个预训练种子等因素；不能单独认定count cost、REINFORCE或空间结构造成剩余差距。',
        '对后续工作的优先建议是对齐预训练步数与学习率后比较，同时把mean＋CLS和关键点spatial都保留为预先确定的读取对照。如果要专门证明CLS互补性，再加维数/容量匹配控制。本次只做结果审计和报告，没有启动新训练。',
        '## 文件',
        '- `all_primary_metrics.csv`：全部210组主指标；`readout_deltas.csv`：相对mean的配对种子差值。',
        '- `attribute_gap_reduction.csv`：同读取规则下的原版差距变化；`per_attribute_clean.csv`：720行属性明细。',
        '- `head_convergence.csv`：126个头的选模与后期改善；`previous_protocol_reproduction.csv`：180条旧协议复现。',
        '- `retrieval.csv`：36组检索；`audit.json`：完成、完整性和重算回执。',
        '- `readout_overview.png/.pdf`、`landmark_occlusion.png/.pdf`：可导出的对比图。',
        f'- 原始套件：`{SUITE}`。复现报告：`python {OUT / "analyze_results.py"}`。',
    ]
    (OUT/'结果分析.md').write_text('\n\n'.join(lines)+'\n')
    print(json.dumps(dict(completed=True,finished_at_beijing=audit['finished_at_beijing'],
        scalar_checks=scalar_checks,clean_prediction_checks=prediction_checks,
        raw_prediction_max_error=raw_max_error,reproduction_max_difference_pp=max_reproduction,
        attribute_gaps=gains,output=str(OUT)),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()

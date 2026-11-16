import csv
import datetime as dt
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

BASE = Path('/projects/xts0030/public/cxx/planned_tasks')
OUT = Path('/personal_fast_storage/GMAE/paper/training_reports/20261113_downstream_results')
OUT.mkdir(parents=True, exist_ok=True)
SUITES = {'initial': 'gmae_downstream_celeba_20261112', 'extended': 'gmae_downstream_extended_20261113'}
MODELS = ['baseline200', 'spatial_s1_140', 'spatial_s2_100']
LABELS = dict(zip(MODELS, ['原版 GMAE', '空间 S1', '空间 S2']))
RECIPES = ['linear_clean100', 'linear_clean10', 'linear_clean1', 'mlp_clean100', 'linear_mask50_100', 'linear_mask75_100']
CONDITIONS = ['clean', 'mask25', 'mask50', 'mask75', 'mask90']
summaries, raw, audit, train_rows, attr_rows = {}, [], {}, [], []

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()

def write_csv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

for sid, name in SUITES.items():
    run = BASE/name/'run'
    summary = json.loads((run/'results_summary.json').read_text())
    summaries[sid] = summary
    rows = list(csv.DictReader((run/'results_per_seed.csv').open()))
    completion = json.loads((run/'completion.json').read_text())
    matrix = json.loads((run/'matrix.json').read_text())
    assert completion['completed']
    for filename, digest in completion['results_sha256'].items():
        assert sha(run/filename) == digest
    groups_checked = 0
    max_error = 0.0
    for group in summary['groups']:
        selected = [r for r in rows if r['model'] == group['model'] and r['task'] == group['task']
                    and r['condition'] == group['condition'] and float(r['fraction']) == group['fraction']
                    and ('recipe' not in group or r['recipe'] == group['recipe'])]
        assert len(selected) == 3
        for key, metric in group['metrics'].items():
            vals = [float(r[key]) for r in selected]
            err = max(abs(statistics.mean(vals)-metric['mean']), abs(statistics.stdev(vals)-metric['sd']))
            assert err < 1e-12
            max_error = max(max_error, err)
            groups_checked += 1
    for row in rows:
        metrics = json.loads(Path(row['metrics_file']).read_text())
        for key, value in metrics.items():
            if isinstance(value, (float, int)) and not isinstance(value, bool) and row.get(key):
                assert abs(float(row[key])-value) < 1e-12
        raw.append({'suite': sid, **row})
        for attr in metrics.get('per_attribute', []):
            attr_rows.append({'suite': sid, **{k:row.get(k, '') for k in ['model','recipe','fraction','seed','condition']}, **attr})
    for file in sorted((run/'probes').glob('*/completion.json')):
        d = json.loads(file.read_text()); c = d['contract']
        train_rows.append({'suite': sid, 'head_id': file.parent.name, 'task': c['task'], 'fraction': c['fraction'],
                           'seed': c['seed'], 'head': c.get('head','linear'), 'train_condition': c.get('train_condition','clean'),
                           'epochs_completed': d['epochs_completed'], 'best_epoch_zero_based': d['best_epoch'],
                           'best_epoch_one_based': d['best_epoch']+1, 'early_stopped': d['early_stopped'],
                           'receipt': str(file)})
    audit[sid] = {'root': str(run), 'completion': completion, 'matrix_job_status_counts': dict(Counter(j['status'] for j in matrix['jobs'].values())),
                  'csv_rows': len(rows), 'summary_groups': len(summary['groups']), 'summary_mean_sd_pairs_recomputed': groups_checked,
                  'summary_max_absolute_error': max_error, 'summary_hashes_checked': True,
                  'csv_numeric_metrics_match_original_json': True}

write_csv('all_per_seed_results.csv', raw)
write_csv('all_per_attribute_results.csv', attr_rows)
write_csv('training_diagnostics.csv', train_rows)
group_rows = []
for sid, summary in summaries.items():
    for group in summary['groups']:
        row = {'suite': sid, **{k:v for k,v in group.items() if k not in ['metrics','seeds']}, 'seeds':'17,44,203'}
        for key, values in group['metrics'].items():
            row[key+'_mean'] = values['mean']; row[key+'_sd'] = values['sd']
        group_rows.append(row)
write_csv('all_summary_results.csv', group_rows)
write_csv('retrieval_results.csv', [{'model':r['model'], **r['metrics']} for r in summaries['extended']['retrieval']])
audit['audited_at_beijing'] = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()
audit['verification_scope'] = 'Summary hashes, all CSV numeric fields versus metrics JSON, all 216 groups mean and sample SD recomputation. Companion audits verified all 881 matrix receipt hashes and 144 selected best checkpoints. Predictions arrays and large feature caches were not rehashed or inference rerun during this report.'
(OUT/'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')

def lookup(model, task, recipe, condition='clean', sid='extended'):
    return next(g for g in summaries[sid]['groups'] if g['model']==model and g['task']==task and g['condition']==condition
                and (g.get('recipe')==recipe if sid=='extended' else g['fraction']==recipe))

def metric(g, key, sd=True):
    m=g['metrics'][key]
    return f"{m['mean']*100:.3f}"+(f" ± {m['sd']*100:.3f}" if sd else '')

lines = []
def p(s=''): lines.append(s+'\n')
def table(headers, rows):
    p('| '+' | '.join(headers)+' |')
    p('| '+' | '.join(['---']*len(headers))+' |')
    for row in rows: p('| '+' | '.join(map(str,row))+' |')
    p()

p('GMAE 下游任务详细汇报（2026-11-13，北京时间）')
p('本次实时读取两套实验的完成回执、任务矩阵、逐种子结果和指标定义。主要结论：原版 GMAE 的 encoder 在当前三套已完成权重中整体最好；S1/S2 未表现出普遍的下游优势。扩展轮30组属性比较全部由原版领先，30组定位比较中原版领先28组，S1领先2组（MLP、75%/90%遮挡）。这些是相同任务设置下三种子均值的描述性排序，不是独立统计检验。')
p('两轮共完成144个任务头、648项测试评价，另有12项同图检索。648项共用同一个19,962张图像测试集，并非648个独立测试集。')
table(['实验','训练头','测试评价','检索','正式完成（北京时间）'], [
 ['首轮，最长50轮',36,108,0,'2026-11-13 01:00:39'], ['扩展轮，最长200轮',108,540,12,'2026-11-13 02:47:53']])
p('全部881个矩阵任务回执及144个所选任务头权重经核对；汇总文件哈希匹配完成回执。重算216个汇总组的均值/样本SD，与原文件最大误差3.56e-15；逐种子CSV数值与原始metrics.json一致。本报告没有重新推理或重算所有预测数组，也没有修改原训练、权重和结果。')
p('比较对象与评价口径如下。')
table(['模型简称','实际预训练预算','来源与选中checkpoint'], [
 ['原版 GMAE（编号3）','200轮','从头训练，20轮warmup＋余弦；best step977000，约192.06轮'],
 ['空间 S1（编号11）','140轮','固定学习率，原50轮＋续训90轮，正式早停；best step657000，约129.15轮'],
 ['空间 S2（编号10）','父S1 50轮＋S2 50轮','另一条余弦S1分支迁移；S2 best step231000，约45.41轮']])
p('S2的父模型不是这里的S1_140。三个预训练种子均为44，预算、学习率和谱系不同，因此只能比较现有权重，不能将差异全部归因于S1/S2结构。所列预算是消耗的训练成本，不是best checkpoint实际位置。')
p('官方CelebA划分：训练162,770、验证19,867、测试19,962张；100%/10%/1%标注对应162,770/16,277/1,627张训练图。三个下游种子为17、44、203，各模型使用相同子集。encoder冻结；属性使用384维平均特征，定位使用4×4空间池化的6144维特征。MLP为hidden256、GELU、dropout0.1。')
p('以下AP、AUROC、F1、NME和失败率统一乘100。AP/AUROC/F1越高越好；NME与失败率越低越好。±为三个下游种子的样本SD（ddof=1），不包含预训练多种子不确定性，也不是置信区间。属性macro AP是40项属性AP的等权平均；F1阈值逐属性在所选checkpoint的干净验证集确定，并沿用于所有遮挡测试。NME逐图计算五点平均像素距离除以真实双眼距离，再对图像平均；失败率定义为NME>10%。')

p('完整输入属性识别：原版在全量、少标签和MLP条件下均领先。')
table(['设置','原版 AP','S1 AP','S2 AP'], [[r]+[metric(lookup(m,'attributes',r),'macro_ap') for m in MODELS] for r in RECIPES])
p('完整输入下的辅助属性指标如下，均为40属性宏平均。')
table(['模型','头','AP','AUROC','F1','平衡准确率','敏感度','特异度'], [[LABELS[m],r]+[metric(lookup(m,'attributes',r),k,False) for k in ['macro_ap','macro_auroc','macro_f1','macro_balanced_accuracy','macro_sensitivity','macro_specificity']] for r in ['linear_clean100','mlp_clean100'] for m in MODELS])
p('全量线性头：原版比S1/S2的AP分别高9.078/8.691个百分点；MLP将原版/S1/S2的AP分别提高2.133/4.143/5.124个百分点，但两种空间模型仍落后原版。S2的干净属性识别通常优于S1，这种优势未普遍延续到严重遮挡。')
p('全量完整输入下，线性头与MLP两种读出中，原版均在40/40项属性AP上高于S1和S2，差距并非仅由少数属性拉动。下表列出线性头中原版相对较强空间模型差距最大的8个属性；属于事后描述性分析。')
attribute_means = {}
for m in MODELS:
    subset = [r for r in attr_rows if r['suite']=='extended' and r['model']==m and r['recipe']=='linear_clean100' and r['condition']=='clean']
    attribute_means[m] = {name: statistics.mean(r['ap'] for r in subset if r['attribute']==name) for name in dict.fromkeys(r['attribute'] for r in subset)}
largest_gaps = sorted(attribute_means[MODELS[0]], key=lambda name: attribute_means[MODELS[0]][name]-max(attribute_means[MODELS[1]][name],attribute_means[MODELS[2]][name]), reverse=True)[:8]
table(['属性','原版AP','S1 AP','S2 AP'], [[name]+[f'{attribute_means[m][name]*100:.3f}' for m in MODELS] for name in largest_gaps])

p('五点定位：完整输入下，扩展轮各设置均明显优于常数预测器。')
table(['设置','原版 NME','S1 NME','S2 NME'], [[r]+[metric(lookup(m,'landmarks',r),'nme') for m in MODELS] for r in RECIPES])
table(['模型','线性全量失败率','MLP全量失败率'], [[LABELS[m],metric(lookup(m,'landmarks','linear_clean100'),'failure_rate'),metric(lookup(m,'landmarks','mlp_clean100'),'failure_rate')] for m in MODELS])
p('全量训练均值常数预测器NME=8.7107%，失败率25.5435%；原版MLP达到NME=3.1991%、失败率0.9184%。这是图像特征带来有效定位信息的证据。注意多个全量线性头在第1或第2轮就取得验证最优，随后早停；best_epoch=0表示完成第1轮后的checkpoint，不能读成没有训练。')
p('扩展轮54个定位头全部按协议早停；54个属性头中45个达到200轮上限、9个早停。完成指实验按预算或早停规则正式结束，不代表所有设置都已达到充分收敛或最优超参数。')

p('遮挡鲁棒性：先看完整输入训练的全量线性头。遮挡为固定随机patch缺失，隐藏patch不进入encoder，不等同真实物体遮挡。')
table(['任务/指标','模型']+CONDITIONS, [[task+' / '+key,LABELS[m]]+[metric(lookup(m,task,'linear_clean100',c),key,False) for c in CONDITIONS] for task,key in [('attributes','macro_ap'),('landmarks','nme')] for m in MODELS])
p('MLP在干净图像上的优势不能保证极端遮挡性能：原版MLP定位NME在90%遮挡时为10.7505%，差于原版线性头8.0504%；S2 MLP达到13.6861%，也差于其线性头9.5489%。S1 MLP在75%/90%遮挡定位分别为6.0723%/9.9463%，优于同设置的原版MLP6.2340%/10.7505%，这是总体排序中的两项例外；遮挡训练的原版线性头仍有更低误差。S2 MLP在90%遮挡的属性AP=40.6697%，也低于其线性头42.1279%。')
p('90%遮挡下，完整图训练的MLP定位失败率为原版48.420%、S1 41.612%、S2 68.118%；三者的NME都差于不读图像的训练均值常数基线8.7107%。因此不能只根据完整输入结果判断鲁棒性。')
p('遮挡训练能缓解这种退化，以下对照原版全量线性头。S1/S2的全量结果见后文完整矩阵。')
table(['训练输入','完整图 AP','90%遮挡 AP','完整图 NME','90%遮挡 NME'], [[r,metric(lookup('baseline200','attributes',r),'macro_ap',False),metric(lookup('baseline200','attributes',r,'mask90'),'macro_ap',False),metric(lookup('baseline200','landmarks',r),'nme',False),metric(lookup('baseline200','landmarks',r,'mask90'),'nme',False)] for r in ['linear_clean100','linear_mask50_100','linear_mask75_100']])
p('原版75%遮挡训练把90%遮挡AP由47.6946提高到57.7938（+10.0992个百分点），NME由8.0504降至5.8554（相对降低27.27%）；代价是完整图AP下降1.5891个百分点、NME增加0.2494个百分点。遮挡训练缓存固定，每轮不重新采样；所有头仍按干净验证集选优。')

p('同图检索：在19,962张干净测试图中，寻找遮挡query对应的同一张原图。它测同图特征稳定性，不是跨照片身份识别；没有任务头种子维度。下表Recall@k和MRR均乘100，中位排名保留原值。')
table(['模型','遮挡','Recall@1','Recall@5','Recall@10','MRR','中位排名'], [[LABELS[r['model']],r['condition']]+[f"{r['metrics'][k]*100:.3f}" for k in ['recall_at_1','recall_at_5','recall_at_10','mrr']]+[r['metrics']['median_rank']] for r in summaries['extended']['retrieval']])
p('25%–75%遮挡时多数检索指标接近饱和；90%遮挡更能区分模型：原版R@1=99.619%，S1=91.143%，S2=77.813%。三者中位排名都为1，单独看该指标会掩盖尾部失败。')

p('首轮结果应保留为诊断记录。旧协议最长50轮，定位lr=1e-3且随机初始化；新协议最长200轮、定位lr=1e-4，并以训练均值初始化输出。定位的改善同时包含学习率、初始化与训练预算的变化。')
table(['任务','标签比例','原版 clean','S1 clean','S2 clean'], [[task,str(int(f*100))+'%']+[metric(lookup(m,task,f,sid='initial'),key) for m in MODELS] for task,key in [('attributes','macro_ap'),('landmarks','nme')] for f in [1.0,0.1]])
p('首轮定位所有模型、比例和遮挡条件都差于对应训练均值常数预测器：全量clean NME约17%–20%，10%标签约63%，而常数基线约8.71%。这是任务头优化失败的负结果，不能用来判断encoder没有定位信息。新轮修正后定位明显有效，但全量线性头很早选优也提示尚未达到充分优化的结论。')

p('解释边界：每套实验内部都先完成全部任务头的验证选优并封存best哈希，再提取测试特征；初轮选优封存00:57:03，扩展轮02:37:43。扩展方案是在查看首轮表现后调整，并复用同一个官方测试集，因此属于发展性实验，不能称从未查看过的一次性独立验证。没有预训练多种子对照，也没有匹配训练预算的结构消融。')
p('当前只评估冻结encoder的40属性、五点定位及同图检索。没有正式的分割、目标检测、身份识别、ImageNet迁移、S3推理追加收益或完整Gaussian渲染链路延迟结果。不能从本报告推出动态Gaussian分配策略或S3已带来整体收益。')
p('建议将原版作为当前下游主基线；普通完整图应用优先考察MLP，严重缺失场景优先考察遮挡训练线性头。后续若要论证空间结构收益，需要统一预训练预算、学习率配方、初始化和多预训练种子，并在新保留评估集上确认。应继续保留当前负面结果，避免仅挑选有利任务。上述建议依据现有实验作探索性判断，未启动新实验。')

p('所有设置的完整主指标矩阵如下，保留三种子SD。逐种子全部指标、40属性明细和训练诊断另存CSV。')
for sid in ['initial','extended']:
    for task,key in [('attributes','macro_ap'),('landmarks','nme')]:
        p(('首轮' if sid=='initial' else '扩展轮')+'：'+task+'，指标 '+key+' ×100。')
        conds = ['clean','mask50','mask75'] if sid=='initial' else CONDITIONS
        recipes = [1.0,0.1] if sid=='initial' else RECIPES
        table(['设置','模型']+conds, [[r,LABELS[m]]+[metric(lookup(m,task,r,c,sid),key) for c in conds] for r in recipes for m in MODELS])

p('原始证据路径：')
for sid,name in SUITES.items():
    run=BASE/name/'run'
    p(f"- {sid}：[完成回执]({run}/completion.json)、[逐种子结果]({run}/results_per_seed.csv)、[汇总结果]({run}/results_summary.json)、[选优封存]({run}/validation_selection_complete.json)。")
p()
p('报告附件：[全部逐种子指标](all_per_seed_results.csv)、[全部汇总指标](all_summary_results.csv)、[逐属性指标](all_per_attribute_results.csv)、[检索指标](retrieval_results.csv)、[训练诊断](training_diagnostics.csv)、[本次核验记录](audit.json)、[主要结果图](overview.png)。CSV比例型指标保留未乘100的原值；NME并非限定在0–1，像素误差、计数、轮数与排名保留各自单位。正文主指标表格和图按百分比显示。')
(OUT/'REPORT_ZH.md').write_text(''.join(lines),encoding='utf-8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(12.5,8.8),constrained_layout=True)
colors=['#2463a0','#d87924','#3b9270']
names=['Original GMAE','Spatial S1','Spatial S2']
for i,(m,label,color) in enumerate(zip(MODELS,names,colors)):
    x=[j+(i-1)*0.24 for j in range(4)]
    rec=['linear_clean1','linear_clean10','linear_clean100','mlp_clean100']
    for ax,task,key in [(axes[0,0],'attributes','macro_ap'),(axes[0,1],'landmarks','nme')]:
        gs=[lookup(m,task,r) for r in rec]
        ax.bar(x,[g['metrics'][key]['mean']*100 for g in gs],width=.23,color=color,label=label,
               yerr=[g['metrics'][key]['sd']*100 for g in gs],capsize=2)
    for ax,task,key in [(axes[1,0],'attributes','macro_ap'),(axes[1,1],'landmarks','nme')]:
        ax.plot([0,25,50,75,90],[lookup(m,task,'linear_clean100',c)['metrics'][key]['mean']*100 for c in CONDITIONS],marker='o',color=color,label=label)
for ax in axes.flat:
    ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
for ax in axes[0]:
    ax.set_xticks(range(4),['Linear 1%','Linear 10%','Linear 100%','MLP 100%'])
axes[0,0].set(title='Clean attribute classification',ylabel='Macro AP (%) - higher is better',ylim=(0,80))
axes[0,1].set(title='Clean five-landmark localization',ylabel='NME (%) - lower is better',ylim=(0,10))
axes[0,1].axhline(8.7107,color='#777777',ls='--',lw=1,label='Training-mean predictor')
axes[1,0].set(title='Occlusion: clean-trained linear probes',xlabel='Masked patches (%)',ylabel='Macro AP (%)',ylim=(35,75))
axes[1,1].set(title='Occlusion: clean-trained linear probes',xlabel='Masked patches (%)',ylabel='NME (%)',ylim=(0,11))
axes[0,0].legend(frameon=False); axes[0,1].legend(frameon=False,fontsize=8)
fig.suptitle('GMAE downstream evaluation | CelebA test n=19,962\nThree probe seeds; one pretraining seed; unequal pretraining budgets',fontsize=14)
fig.savefig(OUT/'overview.png',dpi=200)
fig.savefig(OUT/'overview.pdf')
plt.close(fig)
print(json.dumps({'report_dir':str(OUT),'per_seed_rows':len(raw),'summary_rows':len(group_rows),'attribute_rows':len(attr_rows),'training_heads':len(train_rows)},ensure_ascii=False))

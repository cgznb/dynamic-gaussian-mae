#!/usr/bin/env python3
"""CPU-only export of the two requested ablations from immutable log copies."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, MaxNLocator
import fitz
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments')
SPE = 5087
WINDOW = 0.2
spec = importlib.util.spec_from_file_location(
    'verified_reader', OUT.parent/'20261124_selected7_training_curves/export_curves.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
reader.OUT = OUT
SPECS = [
    ('learned', '学习空间分配', '#176BBD',
     'spatial_fixed_count_b_2gpu_20261115/b_fixed1024/joint_s12'),
    ('uniform', '均匀空间分配', '#C86B21',
     'uniform_allocation_b_20261121_2gpu_3tasks_retry3/fixed1024_uniform/joint_s12'),
    ('cost001', 'count_cost = 0.001', '#176BBD',
     's12_poisson_ablation_4gpu_20261117/transport_cost001/joint_s12'),
    ('cost0', 'count_cost = 0', '#C86B21',
     's12_poisson_ablation_4gpu_20261117/transport_cost0/joint_s12'),
]
RUNS = {}
ARTIFACTS = []


def save_json(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def prepare():
    (OUT/'data').mkdir(exist_ok=True)
    (OUT/'details').mkdir(exist_ok=True)
    for key, name, color, rel in SPECS:
        source = reader.capture(ROOT/rel)
        docs = source['documents']
        cfg, done = docs['config.json'], docs['completion.json']
        train, val = source['series']['train'], source['series']['validation']
        best = min(val, key=lambda x: x['full_image_mse'])
        assert done['status'] == 'completed' and done['early_stopped']
        assert done['step'] == done['full_epochs_completed']*SPE
        assert best['full_image_mse'] == done['best_val_mse']
        assert val[-1]['full_image_mse'] == done['last_validation']['full_image_mse']
        assert val[-1]['step'] == done['step']
        ends = [v for v in val if v['step'] % SPE == 0]
        assert [v['step']//SPE for v in ends] == list(range(done['full_epochs_completed']+1))
        run = dict(id=key, name=name, color=color, source=source, config=cfg,
                   completion=done, train=train, validation=val, epoch_validation=ends,
                   best=best, end=done['full_epochs_completed'])
        RUNS[key] = run
        for typ, rows in [('train', train), ('validation', val)]:
            fields = ['step','epoch_fraction','train_mse','full_image_mse','objective',
                      'cardinality_penalty','policy_loss','learning_rate','expected_count',
                      'sampled_count_mean','generated_count_mean','is_epoch_end']
            with (OUT/'data'/f'{key}_{typ}.csv').open('w', newline='', encoding='utf-8-sig') as f:
                w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
                for row in rows:
                    d = {k: row.get(k) for k in fields}
                    d.update(epoch_fraction=row['step']/SPE, is_epoch_end=row['step'] % SPE == 0)
                    w.writerow(d)
        print(key, 'train', len(train), 'validation', len(val), 'discarded', len(source['discarded']), flush=True)
    names = [r['source']['documents']['validation_filenames.json'] for r in RUNS.values()]
    assert all(n == names[0] for n in names)
    diffs = {}
    for a, b in [('learned','uniform'), ('cost001','cost0')]:
        x, y = RUNS[a]['config'], RUNS[b]['config']
        diffs[f'{a}_vs_{b}'] = {k: {a:x.get(k), b:y.get(k)} for k in sorted(x.keys()|y.keys()) if x.get(k)!=y.get(k)}
    assert set(diffs['cost001_vs_cost0']) == {'count_cost','outdir','started_at'}
    save_json('config_differences.json', diffs)
    summary = {}
    for k,r in RUNS.items():
        best = r['best']
        common = 85 if k in ['learned','uniform'] else 33
        within = [v for v in r['epoch_validation'] if 0 < v['step'] <= common*SPE]
        summary[k] = dict(source=r['source']['path'], completed_epochs=r['end'],
                          best_epoch=best['step']/SPE, best_step=best['step'],
                          best_mse=best['full_image_mse'], best_K=best['generated_count_mean'],
                          terminal_mse=r['validation'][-1]['full_image_mse'],
                          terminal_K=r['validation'][-1]['generated_count_mean'],
                          common_horizon=common, common_horizon_mse=within[-1]['full_image_mse'],
                          common_horizon_best_epoch_validation=min(v['full_image_mse'] for v in within),
                          discarded_records=r['source']['discarded'], resume_steps=r['source']['resumes'])
        zero = [v for v in r['validation'] if v['generated_count_mean'] == 0]
        summary[k]['zero_K_validation'] = dict(
            records=len(zero), first_step=zero[0]['step'] if zero else None,
            last_step=zero[-1]['step'] if zero else None,
            first_epoch=zero[0]['step']/SPE if zero else None,
            last_epoch=zero[-1]['step']/SPE if zero else None,
            mse_values=sorted(set(v['full_image_mse'] for v in zero)))
    save_json('summary.json', summary)
    save_json('provenance.json', {k:{'source':r['source']['path'], 'sha256':r['source']['sha256']} for k,r in RUNS.items()})


def arrays(rows, key):
    return np.array([x['step']/SPE for x in rows]), np.array([x[key] for x in rows])


def smooth(rows, key):
    x,y = arrays(rows,key)
    left = np.searchsorted(x,x-WINDOW)
    cumul = np.r_[0.,np.cumsum(y)]
    return x, (cumul[1:]-cumul[left])/(np.arange(len(y))+1-left)


def axes_style(ax, title, ylabel='全图 RGB MSE ↓', log=False):
    ax.set_title(title, loc='left', pad=10, fontsize=12, weight='bold')
    ax.set_xlabel('训练轮数 epoch（step / 5087）')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.2, linewidth=.6); ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(7))
    if log:
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:.3f}'))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v,p: ''))
    else:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:.4f}' if 'MSE' in ylabel else f'{v:.0f}'))


def training(ax, runs):
    for r in runs:
        x,y = arrays(r['train'],'train_mse')
        ax.plot(x,y,color=r['color'],alpha=.13,lw=.45,rasterized=True)
        xx,yy = smooth(r['train'],'train_mse')
        ax.plot(xx,yy,color=r['color'],lw=1.7,label=r['name'])
        ax.scatter([xx[-1]],[yy[-1]],marker='s',s=30,color=r['color'],zorder=5)
    ax.legend(loc='upper right', fontsize=9)


def validation(ax, runs, epoch_only=False, best=False):
    for i,r in enumerate(runs):
        rows = r['epoch_validation'] if epoch_only else r['validation']
        x,y = arrays(rows,'full_image_mse')
        ax.plot(x,y,color=r['color'],lw=1.05,ls='--',marker='o',ms=2.5,
                label=r['name'],alpha=.9,rasterized=False)
        if best:
            b=r['best']; bx=b['step']/SPE; by=b['full_image_mse']
            ax.scatter([bx],[by],marker='*',s=130,color=r['color'],edgecolor='white',lw=.7,zorder=6)
            offset = (15,48) if bx < 40 else (-12,28+i*18)
            ax.annotate(f'最佳 {by:.8f}\nepoch {bx:.2f}',xy=(bx,by),xytext=offset,
                        textcoords='offset points',ha='left' if bx < 40 else 'right',fontsize=8.5,color=r['color'],
                        arrowprops=dict(arrowstyle='-',color=r['color'],lw=.7),
                        bbox=dict(boxstyle='round,pad=.25',fc='white',alpha=.9,ec='none'))
        ax.scatter([r['end']],[r['validation'][-1]['full_image_mse']],marker='s',s=30,color=r['color'],zorder=5)


def decorate(fig, title, subtitle, runs, footer):
    compact = fig.get_figheight() < 8
    fig.suptitle(title,x=.06,y=.977,ha='left',fontsize=19,weight='bold')
    fig.text(.06,.905 if compact else .935,subtitle,fontsize=10.5,color='#48566A')
    fig.text(.06,.045 if compact else .034,footer,fontsize=9,color='#48566A',linespacing=1.5)
    fig.text(.94,.018,'GMAE · 2026-11-25 UTC',ha='right',fontsize=8,color='#6C7685')
    fig.subplots_adjust(left=.075,right=.96,top=.82 if compact else .87,
                        bottom=.21 if compact else .14,wspace=.24,hspace=.42)


def save_figure(fig, name, pdf):
    png = OUT/f'{name}.png'
    fig.savefig(png,dpi=175,facecolor='white')
    fig.savefig(OUT/f'{name}.pdf',facecolor='white')
    pdf.savefig(fig,facecolor='white')
    ARTIFACTS.append(str(png.relative_to(OUT)))
    plt.close(fig)


def allocation_figure(pdf):
    runs=[RUNS['learned'],RUNS['uniform']]
    fig,axs=plt.subplots(2,2,figsize=(14,10))
    axes_style(axs[0,0],'训练曲线｜全程，对数纵轴',log=True); training(axs[0,0],runs)
    axes_style(axs[0,1],'验证曲线｜全部原始验证点，对数纵轴',log=True)
    validation(axs[0,1],runs,best=True)
    for ax in axs[0]:
        ax.set_xlim(0,179); ax.axvline(85,color='#707987',ls=':',lw=1)
    axes_style(axs[1,0],'验证曲线｜共同区间，轮末值，epoch 20–85')
    for r in runs:
        rows=[v for v in r['epoch_validation'] if 20 <= v['step']/SPE <= 85]
        x,y=arrays(rows,'full_image_mse')
        axs[1,0].plot(x,y,'o--',color=r['color'],ms=3,lw=1,label=r['name'])
    axs[1,0].set_xlim(20,85);axs[1,0].legend(fontsize=9)
    axes_style(axs[1,1],'验证最佳值随训练推进｜前85轮，仅轮末点')
    for i,r in enumerate(runs):
        rows=[v for v in r['epoch_validation'] if 0 < v['step']/SPE <= 85]
        x,y=arrays(rows,'full_image_mse'); y=np.minimum.accumulate(y)
        axs[1,1].step(x,y,where='post',color=r['color'],lw=1.6,label=r['name'])
        axs[1,1].annotate(f'{y[-1]:.8f}',xy=(85,y[-1]),xytext=(-7,12 if i==0 else -18),
                          textcoords='offset points',ha='right',color=r['color'],fontsize=10)
    axs[1,1].set_xlim(20,85);axs[1,1].set_ylim(.00625,.0105)
    decorate(fig,'Fixed1024 B：学习空间分配 vs 均匀空间分配',
             '共同设置：固定1024高斯；batch 4 × 累积8；LR = 1e-4；75%遮挡；seed44；最大200轮、早停耐心10',runs,
             '浅线＝日志中的训练 MSE；深实线＝0.2 epoch 滑动平均；圆点虚线＝未经平滑的验证 MSE。\n'
             '★＝全程最佳验证权重；■＝训练终点（学习174轮 / 均匀85轮）；灰竖线＝85轮。右下为累计最佳值，不是逐次验证值。')
    save_figure(fig,'01_allocation_comparison',pdf)


def count_figure(pdf):
    runs=[RUNS['cost001'],RUNS['cost0']]
    fig,axs=plt.subplots(2,2,figsize=(14,10))
    axes_style(axs[0,0],'训练曲线｜全程，对数纵轴',log=True); training(axs[0,0],runs)
    axes_style(axs[0,1],'验证曲线｜全部原始验证点，对数纵轴',log=True)
    validation(axs[0,1],runs,best=True)
    for ax in axs[0]:ax.set_xlim(0,140);ax.axvline(33,color='#707987',ls=':',lw=1)
    axes_style(axs[1,0],'验证曲线｜共同区间，轮末值，对数纵轴',log=True)
    for r in runs:
        rows=[v for v in r['epoch_validation'] if 10 <= v['step']/SPE <= 33]
        x,y=arrays(rows,'full_image_mse')
        axs[1,0].plot(x,y,'o--',color=r['color'],lw=1.1,ms=3,label=r['name'])
    axs[1,0].set_xlim(10,33);axs[1,0].legend(fontsize=9,loc='upper left')
    axs[1,0].annotate('23.20–29.29轮\nK = 0，MSE = 0.4022',xy=(27,.4021952953),xytext=(19,.075),
                      fontsize=9,color='#A34D12',arrowprops=dict(arrowstyle='->',color='#A34D12',lw=.9))
    axes_style(axs[1,1],'验证时实际平均高斯数量｜全程','平均高斯数量 K')
    for r in runs:
        x,y=arrays(r['epoch_validation'],'generated_count_mean')
        axs[1,1].plot(x,y,'o-',color=r['color'],lw=1.1,ms=2.3,label=r['name'])
        b=r['best'];axs[1,1].scatter([b['step']/SPE],[b['generated_count_mean']],marker='*',s=115,
                                    color=r['color'],edgecolor='white',zorder=4)
    axs[1,1].axhline(1024,color='#707987',ls=':',lw=1,label='数量上限1024')
    axs[1,1].set_xlim(0,140);axs[1,1].set_ylim(0,1120);axs[1,1].legend(fontsize=8.5,loc='lower right')
    for ax in axs.flat:
        ax.axvspan(118000/SPE,149000/SPE,color='#C86B21',alpha=.07,zorder=0)
    decorate(fig,'连续坐标反传 B：有数量惩罚 vs 无数量惩罚',
             '共同设置：动态高斯，上限1024；batch 16 × 累积2；LR = 1e-4；75%遮挡；seed44；同一份训练源码',runs,
             '浅线＝日志中的训练 MSE；深实线＝0.2 epoch 滑动平均；圆点虚线＝未经平滑的验证 MSE。\n'
             '★＝最佳权重；■＝训练终点（136轮 / 33轮）；浅橙区域＝无惩罚组的零高斯异常区间。MSE不含数量惩罚或策略梯度项。')
    save_figure(fig,'02_countcost_comparison',pdf)


def detail_figure(r,pdf):
    fig,axs=plt.subplots(1,2,figsize=(14,6.5))
    x,y=arrays(r['train'],'train_mse');sx,sy=smooth(r['train'],'train_mse')
    vx,vy=arrays(r['validation'],'full_image_mse')
    start=20 if r['end']>=85 else 10
    for i,ax in enumerate(axs):
        log = i==0 or r['id']=='cost0'
        axes_style(ax,'完整训练过程｜对数纵轴' if i==0 else f'训练后段｜epoch {start}–{r["end"]}'+('，对数纵轴' if log else ''),log=log)
        ax.plot(x,y,color='#176BBD',alpha=.13,lw=.45,rasterized=True)
        ax.plot(sx,sy,color='#176BBD',lw=1.5,label='训练 MSE：0.2轮滑动平均')
        ax.plot(vx,vy,color='#C86B21',ls='--',marker='o',ms=2,lw=1,label='验证 MSE：原始点，不平滑')
        ax.axvline(r['end'],color='#707987',ls=':',lw=1)
        for step in r['source']['resumes']:
            ax.axvline(step/SPE,color='#A4AFBB',ls='-.',lw=.8)
        b=r['best'];ax.scatter([b['step']/SPE],[b['full_image_mse']],marker='*',s=120,color='#C86B21',zorder=5)
        if i==1:
            ax.set_xlim(start,r['end']+1)
            values=np.r_[sy[sx>=start],vy[vx>=start]]
            lo,hi=float(values.min()),float(values.max());ax.set_ylim(lo*.94,hi*1.05)
        else:ax.set_xlim(0,r['end']+2)
        ax.legend(loc='upper right',fontsize=9)
    decorate(fig,r['name']+'：训练与验证曲线',
             f'最佳验证 MSE = {r["best"]["full_image_mse"]:.8f}（epoch {r["best"]["step"]/SPE:.2f}）；训练于第{r["end"]}轮早停', [r],
             '蓝色实线＝训练；橙色圆点虚线＝验证。训练采用随机遮挡/采样，验证采用固定遮挡及确定性采样，二者并非同一批输入。\n'
             '灰色点划线（如有）＝从同一实验检查点恢复；浅蓝色原始训练点保留，后段视图按趋势与验证值设置纵轴范围。')
    save_figure(fig,'details/'+r['id'],pdf)


def write_report():
    text='''# 两组消融的训练曲线与配置核对

数据日期：2026-11-25 UTC。仅读取既有日志与完成回执，不加载GPU、不改训练目录。

## 如何读图

- 对比图左上是训练MSE：浅线为原始日志点，深实线为过去0.2 epoch的滑动平均。
- 对比图右上是验证MSE：所有原始验证点均保留，不做平滑。
- 颜色在对比图中区分模型；单模型详情图统一蓝色训练、橙色验证。
- 横轴是optimizer step / 5087；不是日志中零起始epoch字段。
- 星号为全程最佳验证权重，方块为训练终点。已停止实验不延长曲线。
- MSE为全图RGB误差，不含REINFORCE代理项和数量惩罚。训练输入及采样随机，验证固定；不能仅凭两条曲线间距诊断过拟合。

## 第一组：固定1024高斯，空间分配

| 项目 | 学习分配 | 均匀分配 |
|---|---|---|
| 分配概率 | S1强度归一化 | 每格1/64 |
| 训练分配 | Multinomial(1024,p) | Multinomial(1024,uniform) |
| 空间分配策略梯度 | REINFORCE | 概率固定，分配score为0 |
| 固定高斯数 | 1024 | 1024 |
| batch × 累积 | 4 × 8 | 4 × 8 |
| 学习率 | 恒定1e-4 | 恒定1e-4 |
| count_cost | 0 | 0 |
| 配置中的验证间隔 | 每1000步+轮末 | 每5087步，即轮末 |
| 配置中的保存间隔 | 500步 | 5087步 |
| 最佳MSE / 对应epoch | 0.005870619752 / 164 | 0.006738176799 / 75 |
| 停止epoch | 174 | 85 |
| 前85轮最佳，仅轮末验证 | 0.006792109132 | 0.006738176799 |

共同：dual_ca、S1+S2从零联合训练，seed44；CelebA官方训练划分162770张；208×176图像、8×8 patch、75%遮挡；BF16；AdamW betas=(0.9,0.95)、weight_decay=0.05；无warmup；最大200轮、早停耐心10、min_delta=0；同一256张验证图、val_seed1044。

实际日志补充：学习分配在step667500恢复；初始和恢复config的val_every均写1000，但恢复后的现存日志只有轮末验证。绘图使用实际记录，不补造中间点。恢复config的显存比例由0.8变0.4；模型/优化超参数不变。两种分配实现的部分源码哈希不同，与各自代码变体一起存档，不能声称完全同一源码。

均匀分配是训练时格子概率相等，不要求每次每格恰好16个；确定性验证另有分配规则。曲线支持学习分配全程最佳更低，但前85轮轮末最佳仍为均匀分配略低。

## 第二组：连续坐标反传B，数量惩罚

除count_cost、输出目录与启动时间外，两个初始config全部相同，source_sha256字典也完全相同。

| 项目 | count_cost=0.001 | count_cost=0 |
|---|---|---|
| 数量惩罚 | 0.001 × E[K]/512 | 无 |
| batch × 累积 | 16 × 2 | 16 × 2 |
| 学习率 | 恒定1e-4，无warmup | 相同 |
| 优化器 | AdamW，betas=(0.9,0.95)，WD=0.05 | 相同 |
| 初始化 | seed44，从零联合训练S1+S2 | 相同 |
| 高斯总数 | 条件Poisson，初始期望512，上限1024 | 相同 |
| 空间梯度 | 连续坐标反传 | 相同 |
| 总数梯度 | REINFORCE，物理batch内leave-one-out基线 | 相同 |
| 连续密度参数 | 带宽0.65格，uniform_mix=0.001，逆CDF32次 | 相同 |
| 网格 | 8×8 | 相同 |
| 编码器/解码器 | 各6层、dim384、8 heads、dropout0.1 | 相同 |
| S1/S2 reader | depth1、dim384、8 heads、FFN ratio4、dropout0 | 相同 |
| 训练图像/遮挡 | CelebA官方训练162770张；208×176；patch8；遮挡75% | 相同 |
| 精度 | BF16，reader attention算术FP32 | 相同 |
| 验证 | 固定256张、固定mask、val_seed1044；每1000步+轮末 | 相同 |
| 验证位置/数量 | Sobol固定序列seed2044；round(E[K]) | 相同 |
| 最佳权重/早停选择 | 不含惩罚的全图RGB MSE | 相同 |
| 预算/早停 | 最多200轮，patience10，min_delta0 | 相同 |
| 记录/保存 | 每20步训练日志；每500步存盘 | 相同 |
| 恢复情况 | step520500原状态恢复，LR不变 | 无 |

这里uniform_mix=0.001是两组共同的连续密度混合参数，不能与count_cost=0.001混为一谈。
两组总数仍使用离散采样与REINFORCE；“连续坐标反传”仅指空间位置路径。
每次还有1次随机采样验证诊断，不参与最佳权重选择，也未混入本图的确定性验证曲线。

同为第33轮：有惩罚MSE=0.008821282419，无惩罚=0.009672289772；实际平均K分别538.83594与1010.87891。
全程最佳：有惩罚0.006487625593（step639000，epoch125.61431，K491.35547）；无惩罚0.009424226533（step116000，epoch22.80322，K1022.68750）。
实际训练136与33轮。这是训练结果差异，不是预设预算不同。证据支持该实现中数量惩罚控制用量并改善本次重建优化；单次预训练种子不能证明普遍或显著优势。

完整曲线揭示的重要异常：无惩罚组在step118000至149000（epoch23.19638至29.29035）的38个验证记录中，256张验证图全部生成0个高斯，期望数量约6.4e-7，MSE固定为0.402195295319；同期训练日志也记录K=0和MSE约0.4。第30轮已恢复到约1023个高斯，最后第33轮早停。有惩罚组的现存验证日志没有全批次零高斯记录。
这说明无惩罚这次运行发生过数量退化与重建失效，不能把最终差距仅解释为正常收敛速度不同。日志证实异常现象，但尚未定位导致它的具体梯度或数值机制。

## 文件

`ablation_training_curves.pdf`共6页：两组对比各1页，四个单模型详情各1页。
`data/*_train.csv`、`data/*_validation.csv`包含数值；`summary.json`包含关键对照；`config_differences.json`保存完整配置差异。
`data/sources/`保存日志压缩快照与原始JSON；`provenance.json`记录源文件SHA256；`verification.json`记录完成检查。
'''
    (OUT/'配置与读图说明.md').write_text(text)


def verify():
    doc=fitz.open(OUT/'ablation_training_curves.pdf')
    assert len(doc)==6
    pages=[]
    for i,page in enumerate(doc):
        assert len(page.get_text())>100
        pix=page.get_pixmap(matrix=fitz.Matrix(.7,.7))
        preview=OUT/'details'/f'pdf_page_{i+1}.png';pix.save(preview)
        pages.append({'page':i+1,'width':page.rect.width,'height':page.rect.height,'text_characters':len(page.get_text())})
    for name in ARTIFACTS:
        with Image.open(OUT/name) as im:im.verify()
    for run in RUNS.values():
        for name,expected in run['source']['sha256'].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
    save_json('verification.json',{'status':'passed','pdf_pages':pages,'png_count':len(ARTIFACTS),
              'same_validation_filenames':True,'completion_best_and_terminal_verified':True,
              'source_files_unchanged':True,'training_processes_modified':False,
              'epoch_validation_complete':True,'smoothing_window_epochs':WINDOW,
              'continuous_pair_only_training_config_difference':'count_cost',
              'validation_smoothing':False})
    print('Verified six-page PDF and',len(ARTIFACTS),'PNGs; source hashes unchanged.',flush=True)


def main():
    prepare();reader.styling()
    plt.rcParams.update({'font.size':10,'axes.titlesize':12,'pdf.compression':6})
    with PdfPages(OUT/'ablation_training_curves.pdf') as pdf:
        allocation_figure(pdf);count_figure(pdf)
        for r in RUNS.values():detail_figure(r,pdf)
    write_report();verify()


if __name__=='__main__':main()

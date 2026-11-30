#!/usr/bin/env python3
"""Export seven user-selected GMAE histories from immutable CPU log snapshots."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter, NullFormatter
import matplotlib.pyplot as plt
import numpy as np
import fitz
from PIL import Image, ImageOps, ImageDraw

ROOT = Path('/projects/xts0030/public/cxx/gaussian_mae')
OUT = Path(__file__).resolve().parent
SPE = 5087
SMOOTH_EPOCHS = 0.2
STAMP = datetime.now(timezone.utc).isoformat()
EX = ROOT / 'experiments'
SPECS = [
    dict(id='original', title='Original · 固定512查询', color='#2460A7',
         path=ROOT/'runs/celeba_200ep_from75_seed44_b32_v1',
         note='batch32 × 累积1；LR=1e-4；75→200轮同状态续训', family=1),
    dict(id='dynamic_b_halflr', title='Dynamic B · 半学习率', color='#008270',
         path=EX/'spatial_countcost0_b_halflr_1gpu_20261118/b_halflr/joint_s12',
         parent=EX/'spatial_countcost0_gpu1_20261111/b_joint_s12/joint_s12',
         note='batch4 × 累积8；LR=1e-4→5e-5；动态总数，上限1024', family=1),
    dict(id='fixed512_b_halflr', title='Fixed-512 B · 半学习率', color='#BC6525',
         path=EX/'spatial_legacy_b_fixed_batch32_halflr_20261120/b_fixed512/joint_s12',
         parent=EX/'spatial_legacy_b_fixed_batch32_20261118/b_fixed512/joint_s12',
         note='batch32 × 累积1；LR=1e-4→5e-5；学习空间分配', family=1),
    dict(id='fixed1024_b_micro4', title='Fixed-1024 B · batch4 × 累积8', color='#7954A1',
         path=EX/'spatial_fixed_count_b_2gpu_20261115/b_fixed1024/joint_s12',
         note='从零训练；LR=1e-4；学习空间分配', family=2),
    dict(id='fixed1024_b_batch32', title='Fixed-1024 B · batch32 × 累积1', color='#BC4C6D',
         path=EX/'spatial_legacy_b_fixed_batch32_20261118/b_fixed1024/joint_s12',
         note='从零训练；LR=1e-4；学习空间分配', family=2),
    dict(id='fixed1024_b_halflr', title='Fixed-1024 B · 半学习率', color='#41872E',
         path=EX/'spatial_legacy_b_fixed_batch32_halflr_20261120/b_fixed1024/joint_s12',
         parent=EX/'spatial_legacy_b_fixed_batch32_20261118/b_fixed1024/joint_s12',
         note='batch32 × 累积1；LR=1e-4→5e-5；学习空间分配', family=2),
    dict(id='fixed1024_b_uniform', title='Fixed-1024 B · 均匀分配对照', color='#5B6976',
         path=EX/'uniform_allocation_b_20261121_2gpu_3tasks_retry3/fixed1024_uniform/joint_s12',
         note='batch4 × 累积8；LR=1e-4；各格分配概率=1/64', family=2),
]
SOURCES = {}
FIGURES = []
AUDITS = []


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write_json(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def capture(path):
    path = path.resolve()
    if str(path) in SOURCES:
        return SOURCES[str(path)]
    key = f'{len(SOURCES)+1:02d}_{path.parent.name}_{path.name}'
    dest = OUT/'data'/'sources'/key
    dest.mkdir(parents=True, exist_ok=True)
    docs, checksums = {}, {}
    for name in ['config.json','resume_config.json','manifest.json','lineage.json','completion.json',
                 'progress.json','validation_filenames.json']:
        p=path/name
        if p.exists():
            raw=p.read_bytes(); docs[name]=json.loads(raw)
            (dest/name).write_bytes(raw); checksums[str(p)] = sha(raw)
    raw=(path/'events.jsonl').read_bytes()
    assert raw.endswith(b'\n'), path
    (dest/'events.jsonl.gz').write_bytes(gzip.compress(raw, mtime=0))
    checksums[str(path/'events.jsonl')] = sha(raw)
    events=[json.loads(line) for line in raw.splitlines() if line.strip()]
    series={t:[] for t in ['train','validation']}
    erased=[]; boundaries=[]
    for e in events:
        if e.get('event')=='resumed':
            cutoff=e['step']; boundaries.append(cutoff)
            # Events written after the restored checkpoint belong to abandoned work.
            for typ, rows in series.items():
                while rows and rows[-1]['step']>cutoff:
                    old=rows.pop(); erased.append(dict(event=typ,step=old['step'],reason='resume rollback'))
        typ=e.get('event')
        if typ in series:
            assert isinstance(e.get('step'),int)
            rows=series[typ]
            assert not rows or e['step']>=rows[-1]['step'], (path,typ,e['step'])
            if rows and e['step']==rows[-1]['step']:
                erased.append(dict(event=typ,step=rows[-1]['step'],reason='same-step repeated record'))
                rows.pop()
            rows.append(e)
    config_file='config.json' if 'config.json' in docs else 'resume_config.json'
    cfg=docs[config_file]; manifest=docs['manifest.json']
    if config_file!='config.json': docs['config.json']=cfg
    physical=cfg['batch_size']; accumulation=cfg.get('gradient_accumulation',1)
    assert physical*accumulation==32
    derived=math.ceil(math.ceil(manifest['train_count']/physical)/accumulation)
    assert derived==SPE and cfg.get('steps_per_epoch',derived)==SPE
    assert manifest['val_count']==256 and manifest['test_used'] is False
    assert cfg['val_seed']==1044 and cfg['seed']==44
    for t,rows in series.items():
        assert rows and all(a['step']<b['step'] for a,b in zip(rows,rows[1:]))
        name='train_mse' if t=='train' else 'full_image_mse'
        assert all(math.isfinite(r[name]) and r[name]>=0 for r in rows)
        if t=='validation': assert all(r['samples']==256 for r in rows)
    source=dict(path=str(path), key=key, dest=str(dest), documents=docs, config_file=config_file,
                series=series, sha256=checksums, discarded=erased, resumes=boundaries)
    SOURCES[str(path)]=source
    return source


def make_segments(path, parent_override=None):
    src=capture(path); lin=src['documents'].get('lineage.json',{})
    parent=parent_override or lin.get('parent') or lin.get('parent_run')
    start=lin.get('starting_step',lin.get('start_step',0))
    chain=[]
    if parent and start:
        chain=make_segments(Path(parent))
        for seg in chain:
            seg['train']=[r for r in seg['train'] if r['step']<=start]
            seg['validation']=[r for r in seg['validation'] if r['step']<=start]
        chain=[seg for seg in chain if seg['train'] or seg['validation']]
        inherited=lin.get('parent_best_val',lin.get('best_at_start',{}).get('val_mse'))
        if inherited is not None:
            vals=[r for seg in chain for r in seg['validation']]
            assert any(abs(r['full_image_mse']-inherited)<1e-11 for r in vals), (path,'inherited best absent')
    chain.append(dict(source=src, train=[r for r in src['series']['train'] if r['step']>=start],
                      validation=[r for r in src['series']['validation'] if r['step']>=start]))
    return chain


def assemble(spec):
    segs=make_segments(spec['path'],spec.get('parent'))
    source=segs[-1]['source']; docs=source['documents']; cfg=docs['config.json']; comp=docs['completion.json']
    assert comp['status']=='completed' and comp['execution_kind']=='full_selected_training'
    assert comp['next_batch']==0 and comp['step']==comp['full_epochs_completed']*SPE
    train=[r for s in segs for r in s['train']]; vals=[r for s in segs for r in s['validation']]
    for rows in [train,vals]: assert all(a['step']<b['step'] for a,b in zip(rows,rows[1:])), spec['id']
    best=min(vals,key=lambda x:x['full_image_mse'])
    assert abs(best['full_image_mse']-comp['best_val_mse'])<1e-12
    assert abs(vals[-1]['full_image_mse']-comp['last_validation']['full_image_mse'])<1e-12
    assert vals[-1]['step']==comp['step']
    fixed=cfg.get('fixed_gaussians',512 if spec['id']=='original' else None)
    if fixed and spec['id']!='original':
        assert all(r['generated_count_min']==r['generated_count_max']==fixed for r in vals)
    lin=docs.get('lineage.json',{})
    boundary=lin.get('starting_step',lin.get('start_step',0))
    # Annotation table gives exact best checkpoints for the first three runs.
    selection_path=Path('/projects/xts0030/public/cxx/planned_tasks/gmae_decoder_layers_latest_gpu0_20261120/models.json')
    original_ids={'original':'original','dynamic_b_halflr':'dynamic_b','fixed512_b_halflr':'fixed512_b'}
    if spec['id'] in original_ids:
        sel=next(m for m in json.loads(selection_path.read_text())['models'] if m['id']==original_ids[spec['id']])
        assert best['step']==sel['selected_step']
    summary=dict(id=spec['id'],title=spec['title'],source=str(spec['path']),
                 group=spec['family'],physical_batch=cfg['batch_size'],accumulation=cfg.get('gradient_accumulation',1),
                 effective_batch=32,seed=cfg['seed'],precision=cfg['precision'],lr=cfg['lr'],
                 steps_per_epoch=SPE,count_cost=cfg.get('count_cost'),fixed_gaussians=fixed,
                 allocation=cfg.get('allocation_mode','learned' if spec['id']!='original' else 'fixed query bank'),
                 best_step=best['step'],best_epoch_fraction=best['step']/SPE,best_validation_mse=best['full_image_mse'],
                 final_validation_mse=vals[-1]['full_image_mse'],completed_epochs=comp['full_epochs_completed'],
                 completed_at=comp['finished_at'],termination=comp.get('termination_reason','max_epochs'),
                 branch_or_resume_step=boundary,branch_or_resume_epoch=boundary/SPE,
                 parent_validation_mse=lin.get('parent_best_val'),train_points=len(train),validation_points=len(vals),
                 segment_sources=[s['source']['path'] for s in segs],log_rollback_records_removed=sum(len(s['source']['discarded']) for s in segs))
    return dict(spec=spec,segments=segs,train=train,validation=vals,source=source,
                config=cfg,receipt=comp,best=best,summary=summary,boundary=boundary)


def smooth(rows,field):
    xx=np.asarray([r['step']/SPE for r in rows]); yy=np.asarray([r[field] for r in rows])
    start=np.searchsorted(xx,xx-SMOOTH_EPOCHS,side='left'); cs=np.r_[0,np.cumsum(yy)]
    return xx,(cs[1:]-cs[start])/(np.arange(len(yy))+1-start)


def styling():
    f='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    font_manager.fontManager.addfont(f)
    plt.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=f).get_name()],
        'axes.unicode_minus':False,'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#A8B0BA','axes.labelcolor':'#314258','text.color':'#233348',
        'xtick.color':'#536476','ytick.color':'#536476','pdf.fonttype':42,'path.simplify':False,
        'figure.facecolor':'white','savefig.facecolor':'white'})


def axes_style(ax,ylabel):
    ax.set_xlabel('累计训练轮数（step / 5087）'); ax.set_ylabel(ylabel)
    ax.grid(alpha=.24,linewidth=.6);ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(6))


def header(fig,title,subtitle):
    fig.text(.065,.97,title,fontsize=19,weight='bold',va='top')
    fig.text(.065,.933,subtitle,fontsize=10.1,va='top',color='#536476')
    fig.text(.065,.022,'训练线为日志记录的区间均值；验证点未平滑；所有数值均为验证/训练指标，不是测试结果。',fontsize=9,color='#536476')


def markers(ax,run,low,high,best=True):
    if low<=run['boundary']/SPE<=high and run['boundary']:
        ax.axvline(run['boundary']/SPE,color='#242C37',ls='--',lw=1,alpha=.8)
    end=run['summary']['completed_epochs']
    if low<=end<=high:ax.axvline(end,color='#AA403B',ls=':',lw=1.2)
    if best and low<=run['best']['step']/SPE<=high:
        ax.plot(run['best']['step']/SPE,run['best']['full_image_mse'],'*',color=run['spec']['color'],ms=13,mec='white',mew=.7,zorder=8)


def loss_panel(ax,run,late=False):
    color=run['spec']['color'];end=run['summary']['completed_epochs']
    lower=max(0,end-40)
    if run['spec'].get('parent'):lower=max(0,min(lower,run['boundary']/SPE-2))
    if not late:lower=0
    visible=[]
    for i,s in enumerate(run['segments']):
        if not s['train']:continue
        rows=s['train'];xx=np.array([r['step']/SPE for r in rows]);yy=np.array([r['train_mse'] for r in rows])
        ax.plot(xx,yy,color='#7C8B9B',lw=.45,alpha=.23,rasterized=True)
        sx,sy=smooth(rows,'train_mse');ax.plot(sx,sy,color='#34485C',lw=1,alpha=.9)
        v=s['validation'];vx=np.array([r['step']/SPE for r in v]);vy=np.array([r['full_image_mse'] for r in v])
        ax.plot(vx,vy,color=color,ls='--' if i<len(run['segments'])-1 else '-',lw=1.05,
                marker='o',ms=1.7,alpha=.55 if i<len(run['segments'])-1 else .95)
        visible.extend(yy[xx>=lower]);visible.extend(vy[vx>=lower])
    ax.set_xlim(lower,end+max(1,(end-lower)*.015))
    if not late:
        ax.set_yscale('log');ax.set_ylim(.0038,.16)
        ax.set_yticks([.004,.006,.01,.02,.05,.1]);ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'));ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        lo=min(visible);hi=max(visible);pad=max(.00015,(hi-lo)*.08);ax.set_ylim(max(0,lo-pad),hi+pad)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.4f}'))
    markers(ax,run,lower,end+1)
    axes_style(ax,'全图 RGB MSE ↓')


def legend(fig,y=.899):
    handles=[Line2D([],[],color='#7C8B9B',alpha=.4,label='训练原始记录'),
        Line2D([],[],color='#34485C',label='训练均值（最近0.2轮）'),
        Line2D([],[],color='#2460A7',marker='o',ms=3,label='验证原始点'),
        Line2D([],[],color='#2460A7',ls='--',alpha=.6,label='父训练验证段'),
        Line2D([],[],color='#2460A7',marker='*',ls='',ms=10,label='最佳验证权重'),
        Line2D([],[],color='#242C37',ls='--',label='续训起点'),
        Line2D([],[],color='#AA403B',ls=':',label='训练结束')]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.06,y),ncol=4,frameon=False,fontsize=9.3)


def export_fig(fig,name,pdf):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for entry in fig.legends:
        bounds = entry.get_window_extent(renderer)
        for ax in fig.axes:
            for title in [ax.title, ax._left_title, ax._right_title]:
                if title.get_text():
                    assert not bounds.overlaps(title.get_window_extent(renderer)), (name, title.get_text(), 'legend overlap')
    for note in fig.texts:
        for ax in fig.axes:
            assert not note.get_window_extent(renderer).overlaps(ax.get_tightbbox(renderer)), (name, note.get_text(), 'figure text overlap')
    AUDITS.append(dict(figure=name,legend_title_overlap=False,figure_text_axes_overlap=False))
    fig.savefig(OUT/(name+'.png'),dpi=145)
    fig.savefig(OUT/(name+'.pdf'))
    pdf.savefig(fig)
    FIGURES.append(name)
    plt.close(fig)


def overview(runs,group,pdf):
    n=len(runs);fig,axes=plt.subplots(n,2,figsize=(14.4,3.25*n+2.35))
    fig.subplots_adjust(left=.075,right=.97,top=.78 if n==3 else .81,bottom=.085,hspace=.63,wspace=.22)
    header(fig,'原表的三条训练' if group==1 else 'Fixed-1024 B 的四条训练',
           '左：完整继承历史，对数纵轴。右：后期/半学习率分支放大，线性纵轴。')
    legend(fig)
    for i,run in enumerate(runs):
        for j in [0,1]:loss_panel(axes[i,j],run,late=bool(j))
        s=run['summary'];best=run['best']
        axes[i,0].set_title(run['spec']['title'],loc='left',fontsize=12.3,color=run['spec']['color'],pad=35,weight='bold')
        axes[i,0].text(0,1.035,run['spec']['note'],transform=axes[i,0].transAxes,fontsize=9)
        axes[i,1].set_title(f"最佳 {best['full_image_mse']:.6f} @ {best['step']/SPE:.2f}轮 | 结束 {s['completed_epochs']}轮",loc='left',fontsize=10.8,pad=14)
    export_fig(fig,f'0{group}_overview',pdf)


def comparisons(runs,pdf):
    fig,axes=plt.subplots(1,2,figsize=(15.6,8.6));fig.subplots_adjust(left=.065,right=.975,bottom=.14,top=.70,wspace=.24)
    header(fig,'7 条训练 · 验证曲线对照','同一组256张验证图；原始验证点；不同初始化、训练预算和验证频率，不能当作严格结构消融。')
    handles=[]
    for r in runs:
        color=r['spec']['color'];v=r['validation'];x=[e['step']/SPE for e in v];y=[e['full_image_mse'] for e in v]
        for ax in axes:
            ax.plot(x,y,color=color,lw=1.05,alpha=.85)
            ax.plot(r['best']['step']/SPE,r['best']['full_image_mse'],'*',ms=11,color=color,mec='white',mew=.5)
            ax.plot(x[-1],y[-1],'s',ms=4,color=color)
        handles.append(Line2D([],[],color=color,label=r['spec']['title']))
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.06,.88),ncol=2,frameon=False,fontsize=10)
    axes[0].set_yscale('log');axes[0].set_ylim(.005,.13);axes[0].set_title('全程；星号=最佳权重，方块=末轮')
    axes[1].set_xlim(60,202);axes[1].set_ylim(.0052,.009);axes[1].set_title('后期验证放大（仅裁剪显示范围）')
    for ax in axes:axes_style(ax,'验证全图 MSE ↓');ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.4f}'));ax.yaxis.set_minor_formatter(NullFormatter())
    export_fig(fig,'03_validation_comparison',pdf)


def details(run,index,pdf):
    fig,ax=plt.subplots(2,3,figsize=(16.8,10.2));fig.subplots_adjust(left=.065,right=.975,bottom=.14,top=.79,hspace=.48,wspace=.30)
    s=run['summary']; c=run['config'];color=run['spec']['color']
    header(fig,run['spec']['title'],run['spec']['note']+f"；seed44；BF16；有效batch32；最佳step {s['best_step']:,}")
    legend(fig)
    loss_panel(ax[0,0],run);ax[0,0].set_title('训练 / 验证全程')
    loss_panel(ax[0,1],run,True);ax[0,1].set_title('后期 / 续训局部')
    all_count=[]
    for seg in run['segments']:
        v=seg['validation'];x=np.array([r['step']/SPE for r in v]);t=seg['train'];tx=[r['step']/SPE for r in t]
        if run['spec']['id']=='original':
            count=[512]*len(v)
        else:
            count=[r['generated_count_mean'] for r in v]
            if t and 'expected_count' in t[0]:ax[0,2].plot(tx,[r['expected_count'] for r in t],color='#8498AC',lw=.7,alpha=.5)
        ax[0,2].plot(x,count,color=color,lw=1.1);all_count.extend(count)
        lr=seg['source']['documents']['config.json']['lr']
        xx=[r['step']/SPE for r in t];yy=[r.get('learning_rate',lr) for r in t]
        ax[1,1].plot(xx,yy,color=color,lw=1.3)
        if t and 'policy_loss' in t[0]:
            px,py=smooth(t,'policy_loss');ax[1,0].plot(xx,[r['policy_loss'] for r in t],color='#8498AC',alpha=.18,lw=.4,rasterized=True)
            ax[1,0].plot(px,py,color=color,lw=1)
        if v and 'masked_mse' in v[0]:
            ax[1,2].plot(x,[r['masked_mse'] for r in v],color='#BC6525',lw=1)
            ax[1,2].plot(x,[r['visible_mse'] for r in v],color='#2460A7',lw=1)
    ax[0,2].set_title('高斯数量：彩色=验证；灰色=训练期望')
    axes_style(ax[0,2],'每图高斯数')
    if min(all_count)==max(all_count):ax[0,2].set_ylim(min(all_count)*.92,max(all_count)*1.08)
    ax[1,0].set_title('策略梯度代理项（可正可负）')
    if run['spec']['id']=='original':
        ax[1,0].axis('off');ax[1,0].text(.05,.72,'Original 没有计数 / 分配策略项。\n\n训练目标为全图重建 MSE。',transform=ax[1,0].transAxes,fontsize=12)
    else:
        ax[1,0].axhline(0,color='#A0AAB5',lw=.7);axes_style(ax[1,0],'policy_loss（不是重建误差）')
        ax[1,0].set_yscale('symlog',linthresh=.003)
    ax[1,1].set_title('学习率（取自日志或已核对配置）');axes_style(ax[1,1],'学习率')
    ax[1,1].set_ylim(0,.000115)
    ax[1,1].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    ax[1,2].set_title('验证：遮挡区域 / 可见区域 MSE')
    if run['spec']['id']=='original':
        ax[1,2].axis('off');ax[1,2].text(.05,.72,'原版日志只保存全图验证 MSE，\n没有遮挡 / 可见区域的历史分量。',transform=ax[1,2].transAxes,fontsize=12)
    else:
        axes_style(ax[1,2],'验证 MSE ↓');ax[1,2].set_yscale('log');ax[1,2].legend(['遮挡区域','可见区域'],frameon=False,fontsize=9)
    fig.text(.065,.056,f"最佳验证 MSE={s['best_validation_mse']:.8f}；末轮={s['final_validation_mse']:.8f}；终止={s['completed_epochs']}轮；结束时间={s['completed_at'][:19]} UTC",fontsize=10)
    export_fig(fig,f'{index:02d}_{run["spec"]["id"]}',pdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild-unpublished', action='store_true', help='Rebuild this report before delivery; never changes training sources.')
    args = parser.parse_args()
    if (OUT/'verification.json').exists():
        if not args.rebuild_unpublished:
            raise SystemExit('Refuse to overwrite a verified report without --rebuild-unpublished')
        (OUT/'verification.json').unlink()
    (OUT/'data').mkdir(exist_ok=True)
    styling(); runs=[assemble(s) for s in SPECS]
    val_hashes={src['documents']['manifest.json']['val_names_sha256'] for src in SOURCES.values()}
    assert len(val_hashes)==1
    for run in runs:
        path=OUT/'data'/(run['spec']['id']+'.csv')
        keys=['run_id','source','segment','event','step','epoch_fraction','train_mse','full_image_mse','visible_mse','masked_mse','learning_rate','expected_count','generated_count_mean','policy_loss','objective','logged_at']
        with path.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=keys);w.writeheader()
            for i,seg in enumerate(run['segments']):
                for e in sorted(seg['train']+seg['validation'],key=lambda x:x['step']):
                    row={k:e.get(k) for k in keys};row.update(run_id=run['spec']['id'],source=seg['source']['path'],segment=i,epoch_fraction=e['step']/SPE)
                    w.writerow(row)
    write_json(OUT/'summary.json',dict(created_at=STAMP,smoothing_epoch_window=SMOOTH_EPOCHS,runs=[r['summary'] for r in runs]))
    fields=list(runs[0]['summary'])
    with (OUT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(r['summary'] for r in runs)
    source_index=[{k:v for k,v in src.items() if k not in ['series','documents']} for src in SOURCES.values()]
    write_json(OUT/'source_audit.json',dict(created_at=STAMP,sources=source_index,validation_filenames_hash=list(val_hashes)[0],
        parent_history_policy='Include only parent events at or before inherited checkpoint; never append parent future events.',
        rollback_policy='Remove events beyond restored step; retain the last same-step event; preserve all source lines in gzip snapshots.',
        smoothing_policy='Trailing mean over 0.2 epoch; independently within source segments; no validation smoothing.'))
    print('Captured and checked 7 runs,',len(SOURCES),'source directories.',flush=True)
    with PdfPages(OUT/'all_7_training_curves.pdf') as pdf:
        overview(runs[:3],1,pdf);overview(runs[3:],2,pdf);comparisons(runs,pdf)
        for i,run in enumerate(runs,4):details(run,i,pdf);print('Plotted',run['spec']['id'],flush=True)
    doc=fitz.open(OUT/'all_7_training_curves.pdf');assert len(doc)==10
    previews=[];page_checks=[]
    for i,page in enumerate(doc):
        text=page.get_text();assert len(text)>100
        pix=page.get_pixmap(matrix=fitz.Matrix(.7,.7),alpha=False)
        im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
        canvas=Image.new('RGB',(620,440),'#E9EEF3');thumb=ImageOps.contain(im,(600,405));canvas.paste(thumb,((620-thumb.width)//2,10))
        ImageDraw.Draw(canvas).text((10,420),f'Page {i+1}',fill='#253447');previews.append(canvas)
        overflow=[]
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    x0,y0,x1,y1=span['bbox']
                    if min(x0,y0)<-1 or x1>page.rect.width+1 or y1>page.rect.height+1:overflow.append(span['text'])
        assert not overflow,(i,overflow)
        page_checks.append(dict(page=i+1,text_characters=len(text),text_within_page=True))
    contact=Image.new('RGB',(620*2,440*5),'white')
    for i,im in enumerate(previews):contact.paste(im,((i%2)*620,(i//2)*440))
    contact.save(OUT/'contact_sheet.png')
    for name in FIGURES:
        with Image.open(OUT/(name+'.png')) as im:im.verify()
    for src in SOURCES.values():
        for path,h in src['sha256'].items():assert sha(Path(path).read_bytes())==h,('source changed',path)
        raw=gzip.decompress((Path(src['dest'])/'events.jsonl.gz').read_bytes())
        assert sha(raw)==src['sha256'][str(Path(src['path'])/'events.jsonl')]
    hashes={str(p.relative_to(OUT)):sha(p.read_bytes()) for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.png','.pdf','.json','.csv','.py']}
    write_json(OUT/'verification.json',dict(status='passed',checked_at=datetime.now(timezone.utc).isoformat(),runs=7,pdf_pages=10,
        source_directories=len(SOURCES),raw_training_points=sum(len(r['train']) for r in runs),validation_points=sum(len(r['validation']) for r in runs),
        artifact_hashes=hashes,source_hashes_unchanged=True,compressed_logs_verified=True,common_256_validation_set=True,
        best_metrics_match_completion_receipts=True,first3_best_steps_match_evaluation_snapshots=True,
        terminal_steps_match_completion_receipts=True,validation_unsmoothed=True,training_processes_modified=False,checkpoints_loaded=False,page_checks=page_checks,layout_checks=AUDITS))
    lines=['# 用户选中的7条 GMAE 训练曲线','',f'生成时间：{STAMP}（UTC）。','',
        '原表三条：Original、Dynamic B 半学习率、Fixed-512 B 半学习率。Fixed-1024 四条：microbatch4、batch32、batch32 半学习率、均匀分配。','',
        '- all_7_training_curves.pdf：10页，含两组总览、验证比较、7条逐项详情。',
        '- 01_overview.png / 02_overview.png：两组完整历史及后期放大。',
        '- data/*.csv：逐条原始记录；data/sources/：原始日志压缩快照、配置和回执。',
        '- summary.csv / summary.json：配置、最佳点和结束状态；verification.json：文件、数值与PDF核对。','',
        '横轴统一为累计优化step/5087。Original沿2→50→75→200轮谱系拼接；三条半学习率分支只接对应父训练到继承权重的step为止，之后父训练的独立进度不混入分支。',
        '训练原始线为日志中保存的区间均值，叠加最近0.2轮记录的滑动均值；验证点不平滑。各段平滑独立计算。原始日志未修改；恢复检查点之后的废弃训练记录从绘图序列剔除，完整原行仍在压缩快照中。',
        '图中浅色虚线为父训练验证段，黑虚线为续训起点，星号为最佳验证checkpoint，红点线为训练结束。所有7条均有正式完成回执。',
        'MSE取全图RGB误差。policy_loss是带符号的梯度代理项，不等于重建误差。共同验证样本为256张、seed1044；不同物理batch、优化器配置、验证频率、起点和训练长度使本图不构成严格因果消融。','',
        '|模型|最佳验证 MSE|最佳累计轮数|结束轮数|末轮验证 MSE|', '|---|---:|---:|---:|---:|']
    for r in runs:
        s=r['summary'];lines.append(f"|{s['title']}|{s['best_validation_mse']:.8f}|{s['best_epoch_fraction']:.3f}|{s['completed_epochs']}|{s['final_validation_mse']:.8f}|")
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print('VERIFIED',OUT/'all_7_training_curves.pdf',flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Freeze all 14 reconstruction branches and render their actual log history on CPU."""
from __future__ import annotations

import argparse
import csv
import gc
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import shutil

import fitz
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
from PIL import Image, ImageDraw

import base_exporter as base
import legacy_exporter as legacy

ROOT = Path(__file__).resolve().parent
DATA_ROOT = base.BASE.parent
STEPS = 5087
RAW, SMOOTH, INK = '#8996A6', '#43576F', '#243548'
GROUPS = [('batch32', 'batch32 · 动态 B / 固定512 B / 固定1024 B', '02_batch32'),
          ('legacy', '旧版五组 · batch4 × 累积8', '03_legacy'),
          ('continuous', '连续坐标 / 连续密度 · batch16 × 累积2', '04_continuous')]
SPEC_KEYS = ('id', 'title', 'short', 'color', 'group', 'relative', 'note', 'validation')


def specifications():
    specs = legacy.specifications()
    specs += [dict(id='halflr', title='动态 B · 学习率减半续训', short='B · LR减半', color='#087F72',
                   group='continuation', relative='spatial_countcost0_b_halflr_1gpu_20261118/b_halflr/joint_s12',
                   note='从父实验最佳 step516000 分叉；继承优化器与随机状态；固定 LR 1e-4 → 5e-5',
                   validation='BF16验证；旧版动态分配；早停计数从分叉点重新累计'),
              dict(id='original75to200', title='原版 GMAE · 75→200轮续训', short='原版 · 75→200', color='#206CA5',
                   group='continuation', relative='../runs/celeba_200ep_from75_seed44_b32_v1',
                   note='原版固定512个学习式高斯查询；严格续训；batch32 × 累积1；固定 LR 1e-4',
                   validation='BF16验证；原版模型；与改进版固定512 B是不同模型')]
    return specs


def snapshot_source(source, dest, cutoff):
    dest.mkdir(parents=True, exist_ok=False)
    docs, source_files = {}, {}
    for name in ('config.json', 'resume_config.json', 'manifest.json', 'lineage.json',
                 'progress.json', 'completion.json', 'validation_filenames.json'):
        if not (source / name).exists():
            continue
        raw = (source / name).read_bytes()
        docs[name] = json.loads(raw)
        (dest / name).write_bytes(raw)
        source_files[name] = dict(path=str(source / name), sha256=base.digest(raw))
    raw = (source / 'events.jsonl').read_bytes()
    complete = raw[:raw.rfind(b'\n') + 1]
    included, events = [], []
    for line in complete.splitlines(keepends=True):
        row = json.loads(line)
        if datetime.fromisoformat(row['logged_at']) <= cutoff:
            included.append(line)
            events.append(row)
    frozen = b''.join(included)
    (dest / 'events.jsonl.gz').write_bytes(gzip.compress(frozen, mtime=0))
    record = dict(source=str(source), source_files=source_files, log_snapshot_sha256=base.digest(frozen),
                  included_log_bytes=len(frozen), incomplete_final_bytes=len(raw)-len(complete),
                  excluded_after_cutoff=len(complete.splitlines())-len(included))
    return docs, events, record


def capture_original(spec, cutoff, outdir):
    dest = outdir / 'data' / spec['id']
    dest.mkdir(parents=True)
    parts = [('original_0_2', Path('/personal_fast_storage/GMAE/runs/celeba_2ep_seed44_b32_v1'), -1, 2*STEPS),
             ('original_2_50', DATA_ROOT/'runs/celeba_50ep_seed44_b32_v1', 2*STEPS, 50*STEPS),
             ('original_50_75', DATA_ROOT/'runs/celeba_75ep_seed44_b32_v1', 50*STEPS, 75*STEPS),
             ('original_75_200', DATA_ROOT/'runs/celeba_200ep_from75_seed44_b32_v1', 75*STEPS, None)]
    combined, segments, manifests = [], [], []
    for label, source, lower, upper in parts:
        docs, events, record = snapshot_source(source, dest/'segments'/label, cutoff)
        cfg = docs.get('config.json', docs.get('resume_config.json'))
        assert cfg['batch_size'] == 32 and cfg['val_seed'] == 1044
        manifests.append(docs['manifest.json'])
        chosen = [dict(r, source_segment=label) for r in events
                  if r['event'] in ('train', 'validation') and r['step'] > lower
                  and (upper is None or r['step'] <= upper)]
        assert chosen
        if lower >= 0:
            resumed = [r for r in events if r['event'] == 'resumed']
            assert resumed[0]['step'] == lower
        if upper is not None:
            assert docs['completion.json']['step'] == upper
        combined.extend(chosen)
        segments.append(dict(label=label, start_step_exclusive=lower, end_step_inclusive=upper,
                             plotted_records=len(chosen), **record))
    assert len({m['val_names_sha256'] for m in manifests}) == 1
    # Display-derived values are separated from the byte-preserved source configuration.
    config = dict(cfg, steps_per_epoch=STEPS, gradient_accumulation=1, effective_batch_size=32)
    train = [r for r in combined if r['event'] == 'train']
    val = [r for r in combined if r['event'] == 'validation']
    best = min(val, key=lambda r:r['full_image_mse'])
    terminal = [r for r in events if r['event'] == 'completed']
    completion = docs.get('completion.json', {})
    completed = bool(terminal and completion)
    if completed:
        assert terminal[-1]['step'] == completion['step'] == 200*STEPS
    summary = dict(**spec, source=str(source), source_files={}, segments=segments, config=config,
                   config_derived_fields=['steps_per_epoch', 'gradient_accumulation', 'effective_batch_size'],
                   lineage=docs['lineage.json'], train_points=len(train), validation_points=len(val),
                   latest_train=train[-1], latest_validation=val[-1], lowest_validation_mse=best,
                   selected_best_validation=best, selection_criterion='full_image_mse',
                   completed=completed, status='已完成' if completed else '训练中', early_stopping={},
                   fractional_epochs=max(r.get('step', 0) for r in events)/STEPS,
                   last_logged_at=events[-1]['logged_at'], boundary_step=75*STEPS,
                   boundary_label='第75轮继续训练', smoothing_points=10)
    return dict(spec=spec, config=config, manifest=manifests[-1], events=combined, train=train, val=val,
                tx=base.values(train,'step')/STEPS, vx=base.values(val,'step')/STEPS,
                best=best, selected=best, summary=summary)


def prepare_plot_history(run, parent=None):
    s = run['summary']
    if parent is not None:
        start = s['lineage']['starting_step']
        assert start == 516000 and s['lineage']['inherited_optimizer'] is True
        history = [dict(e, source_segment=parent['spec']['id']) for e in parent['events']
                   if e['event'] in ('train','validation') and e['step'] <= start]
        own = [dict(e, source_segment=s['id']) for e in run['events'] if e['event'] in ('train','validation')]
        assert all(e['step'] > start for e in own)
        boundary = next(v for v in parent['val'] if v['step'] == start)
        assert abs(boundary['full_image_mse'] - s['lineage']['parent_best_val']) < 1e-12
        s.update(boundary_step=start, boundary_label=f'第{start/STEPS:.2f}轮 LR减半',
                 inherited_history=dict(run_id=parent['spec']['id'], through_step_inclusive=start,
                                        parent_log_sha256=parent['summary']['log_snapshot_sha256']))
        run['events'] = history + own
    elif s['id'] != 'original75to200':
        run['events'] = [dict(e, source_segment=s['id']) for e in run['events']
                         if e['event'] in ('train','validation')]
    run['train'] = [r for r in run['events'] if r['event']=='train']
    run['val'] = [r for r in run['events'] if r['event']=='validation']
    run['tx'], run['vx'] = [base.values(run[k], 'step')/STEPS for k in ('train','val')]
    for kind, field in [('train','train_mse'), ('val','full_image_mse')]:
        rows = run[kind]
        assert all(b['step'] > a['step'] for a,b in zip(rows, rows[1:])), s['id']
        assert np.isfinite(base.values(rows,field)).all() and (base.values(rows,field)>0).all()
    assert all(v['samples'] == 256 for v in run['val'])
    run['best'] = min(run['val'],key=lambda v:v['full_image_mse'])
    run['selected'] = min(run['val'],key=lambda v:v[s['selection_criterion']])
    s.update(train_points=len(run['train']), validation_points=len(run['val']),
             lowest_validation_mse=run['best'], selected_best_validation=run['selected'])
    s.setdefault('smoothing_points',51)


def save_plot_data(run, outdir):
    dest = outdir/'data'/run['spec']['id']
    events = run['events']
    raw = b''.join((json.dumps(e,ensure_ascii=False,allow_nan=False)+'\n').encode() for e in events)
    (dest/'plotted_events.jsonl.gz').write_bytes(gzip.compress(raw,mtime=0))
    run['summary']['plotted_events_sha256'] = base.digest(raw)
    fields = ['run_id','stage_epoch_fraction']+sorted(set().union(*(e.keys() for e in events)))
    with (dest/'plotted_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for e in events:
            entry = {k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in e.items()}
            writer.writerow(dict(run_id=run['spec']['id'],stage_epoch_fraction=e['step']/STEPS,**entry))


def capture_all(cutoff, outdir):
    specs=specifications()
    runs=[]
    for spec in specs:
        r = capture_original(spec,cutoff,outdir) if spec['id']=='original75to200' else base.capture(spec,cutoff,outdir)
        runs.append(r)
        print(json.dumps(dict(phase='captured',run=spec['id'],epoch=r['summary']['fractional_epochs'])),flush=True)
    byid={r['spec']['id']:r for r in runs}
    assert len(runs)==14 and len({r['manifest']['val_names_sha256'] for r in runs})==1
    assert all(r['config']['val_seed']==1044 for r in runs)
    for r in runs:
        prepare_plot_history(r,byid['cost0_b'] if r['spec']['id']=='halflr' else None)
        save_plot_data(r,outdir)
        if not r['summary']['completed']:
            age=(cutoff-datetime.fromisoformat(r['summary']['last_logged_at'])).total_seconds()
            assert 0<=age<600,(r['spec']['id'],age)
    audit=dict(cutoff_utc=cutoff.isoformat(),created_at_beijing=cutoff.astimezone(base.BJ).strftime('%Y-%m-%d %H:%M:%S'),
               runs=[r['summary'] for r in runs], common_validation_sha256=runs[0]['manifest']['val_names_sha256'],
               validation_smoothing='none',train_smoothing='51 points for modified models; 10 for original; about 0.20 epoch; reset at segment changes',
               x_axis='cumulative optimizer steps / 5087; A S2 excludes S1; halflr includes parent only through step516000',
               training_processes_modified=False,model_checkpoints_loaded=False)
    base.write_json(outdir/'snapshot.json',audit)
    return audit,runs


def load_snapshot(outdir):
    audit=json.loads((outdir/'snapshot.json').read_text())
    runs=[]
    for s in audit['runs']:
        events=[json.loads(line) for line in gzip.decompress((outdir/'data'/s['id']/'plotted_events.jsonl.gz').read_bytes()).splitlines()]
        train=[r for r in events if r['event']=='train'];val=[r for r in events if r['event']=='validation']
        discarded=outdir/'data'/s['id']/'superseded_events.jsonl.gz'
        superseded=[json.loads(line) for line in gzip.decompress(discarded.read_bytes()).splitlines()] if discarded.exists() else []
        runs.append(dict(spec={k:s[k] for k in SPEC_KEYS},config=s['config'],summary=s,events=events,train=train,val=val,superseded=superseded,
                         tx=base.values(train,'step')/STEPS,vx=base.values(val,'step')/STEPS,
                         best=s['lowest_validation_mse'],selected=s['selected_best_validation']))
    return audit,runs


def smoothed(run,field='train_mse'):
    rows=run['train'];y=base.values(rows,field);result=np.empty_like(y)
    start=0
    for end in range(1,len(rows)+1):
        if end==len(rows) or (rows[end]['source_segment'],rows[end].get('resume_segment'))!=(rows[start]['source_segment'],rows[start].get('resume_segment')):
            result[start:end]=base.trailing(y[start:end],run['summary']['smoothing_points'])
            start=end
    return result


def mse_scale(ax,logarithmic):
    if logarithmic:
        limits=ax.get_ylim()
        ax.set_yscale('log')
        if limits[0]<=0:
            positives=np.concatenate([np.asarray(line.get_ydata(),dtype=float).ravel() for line in ax.lines])
            limits=(positives[positives>0].min()*.86,limits[1])
        ax.set_yticks([.005,.006,.008,.01,.02,.04,.08,.16,.4])
        ax.set_ylim(limits)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:.3f}'))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:.4f}'))


def heading(fig,title,subtitle,stamp):
    fig.suptitle(title,x=.065,y=.978,ha='left',fontsize=21,weight='bold')
    fig.text(.065,.905 if fig.get_figheight()<8 else .930,subtitle,fontsize=10.2,color='#516477')
    fig.text(.065,.021,f'日志截止：{stamp}（北京时间）   |   验证点未平滑；曲线只覆盖实际记录。',fontsize=9,color='#607286')


def common_legend(color=INK, *, s123=False, random=False, replay=False):
    handles=[Line2D([],[],color=RAW,alpha=.5,lw=1,label='浅灰：原始训练日志'),
             Line2D([],[],color=SMOOTH,lw=1.7,label='深灰蓝：训练约0.20轮滑动均值'),
             Line2D([],[],color=color,marker='o',ms=3,lw=1.5,label='彩色：验证原值（颜色与各图标题一致）'),
             Line2D([],[],color=INK,marker='*',ms=10,ls='',label='★：最低原始验证 MSE')]
    if s123:handles.append(Line2D([],[],color=INK,marker='D',mfc='none',ls='',ms=6,label='◇：S123按综合目标选模'))
    if random:handles.append(Line2D([],[],color='#B08247',ls='--',lw=1,label='棕色虚线：随机验证（诊断）'))
    if replay:handles.append(Line2D([],[],color='#CE8C83',marker='x',ls='',ms=4,label='淡红×：恢复前未保留的更新'))
    return handles


def boundaries(ax,run,label=False):
    s=run['summary'];boundary=s.get('boundary_step')
    if boundary is not None:
        x=boundary/STEPS
        ax.axvspan(0,x,color='#CAD1D8',alpha=.15,zorder=-5)
        ax.axvline(x,color='#687786',ls=':',lw=1)
        if label:ax.text(x,.95,s['boundary_label'],transform=ax.get_xaxis_transform(),fontsize=7.5,
                         ha='left' if x<=ax.get_xlim()[0]+1e-6 else 'right',va='top',color='#586574',
                         bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=2))
    if s['completed']:ax.axvline(s['fractional_epochs'],color='#7A5661',ls='--',lw=1)
    for replay in s.get('resume_rollbacks',[]):
        ax.axvline(replay['resume_step']/STEPS,color='#CE8C83',ls=':',lw=.75,alpha=.8)


def mse_panel(ax,run,*,zoom=False,branch=False,random=False):
    s=run['summary'];c=run['spec']['color'];tx,vx=run['tx'],run['vx']
    tr,va=base.values(run['train'],'train_mse'),base.values(run['val'],'full_image_mse')
    mean=smoothed(run)
    ax.plot(tx,tr,color=RAW,alpha=.30,lw=.5,rasterized=True)
    discarded=[e for e in run.get('superseded',[]) if e['event']=='train']
    if discarded:
        ax.plot(base.values(discarded,'step')/STEPS,base.values(discarded,'train_mse'),color='#CE8C83',marker='x',ms=3,lw=.5,alpha=.8)
    ax.plot(tx,mean,color=SMOOTH,lw=1.35)
    ax.plot(vx,va,color=c,lw=1.15,marker='o',ms=1.8)
    best=run['best'];ax.plot(best['step']/STEPS,best['full_image_mse'],'*',color=c,ms=12,mec='white',mew=.6,zorder=6)
    if s['id']=='joint_s123':
        selected=run['selected']
        ax.plot(selected['step']/STEPS,selected['full_image_mse'],'D',mfc='none',mec=INK,ms=7,mew=1.1,zorder=7)
    endpoint=s['fractional_epochs']
    left=s['boundary_step']/STEPS if branch else max(0,endpoint-10) if zoom else 0
    ax.set_xlim(left,max(endpoint*1.012,left+.01))
    ys=[tr[tx>=left],mean[tx>=left],va[vx>=left]]
    if random:
        y=np.array([v['random_hard']['full_image_mse_mean'] for v in run['val']])
        ax.plot(vx,y,color='#B08247',ls='--',lw=.8,alpha=.8)
        ys.append(y[vx>=left])
    shown=np.concatenate(ys);spread=max(float(np.ptp(shown)),1e-6)
    if zoom or branch:ax.set_ylim(shown.min()-.08*spread,shown.max()+.10*spread)
    else:ax.set_ylim(shown.min()*.86,shown.max()*1.15)
    mse_scale(ax,not(zoom or branch))
    boundaries(ax,run,label=not zoom)
    base.style_ax(ax,'全图 RGB MSE ↓','累计训练轮数' if s.get('boundary_step') else '本阶段训练轮数')


def overview(runs,stamp,title,all_runs=False):
    count=len(runs);cols=3 if count in (3,5,14) else 2;rows=math.ceil(count/cols)
    figsize=(18,23) if all_runs else (17.4,7.2 if rows==1 else 11.4)
    fig,axes=plt.subplots(rows,cols,figsize=figsize,squeeze=False)
    top=.86 if all_runs else .77 if rows>1 else .70
    fig.subplots_adjust(left=.065,right=.975,top=top,bottom=.09 if rows>1 else .15,hspace=.57,wspace=.30)
    heading(fig,title,'完整历史使用对数纵轴，保留初期误差和异常峰值；各面板纵轴范围不同。',stamp)
    fig.legend(handles=common_legend(s123=any(r['spec']['id']=='joint_s123' for r in runs)),
               loc='upper left',bbox_to_anchor=(.06,.85 if rows==1 else .905),ncol=3,fontsize=8.5,frameon=False)
    for ax,r in zip(axes.flat,runs):
        mse_panel(ax,r)
        s=r['summary']
        ax.set_title(r['spec']['title'],loc='left',color=r['spec']['color'],fontsize=11.6,pad=28,weight='bold')
        ax.text(0,1.025,f"{s['status']} · {s['fractional_epochs']:.2f}轮 | 最低 {r['best']['full_image_mse']:.6f}",
                transform=ax.transAxes,fontsize=8.4,color='#526477')
    for ax in list(axes.flat)[count:]:
        ax.axis('off')
        notes=['1轮 = 5087次优化更新；有效batch均为32。','灰色背景：续训分支继承的真实父实验历史。',
               '点状竖线：续训 / 学习率变更边界。','虚线竖线：已完成实验的真实停止位置。',
               'A的S2单独计轮，不累加此前S1。','S123按MSE＋数量惩罚选模；◇与★可不同。',
               'S123使用FP32验证，其余使用BF16。','下游固定512探针任务尚未产生训练日志。']
        for i,n in enumerate(notes):ax.text(0,.95-i*.105,n,transform=ax.transAxes,fontsize=9.0,color=SMOOTH)
    return fig


def continuations(runs,stamp):
    fig,axes=plt.subplots(2,2,figsize=(17,11.4))
    fig.subplots_adjust(left=.07,right=.975,top=.77,bottom=.10,hspace=.50,wspace=.25)
    heading(fig,'两个续训分支 · 完整历史与续训区间','父实验日志按真实继承边界拼接；灰色背景为继承历史，点状竖线为续训起点。',stamp)
    fig.legend(handles=common_legend(),loc='upper left',bbox_to_anchor=(.065,.90),ncol=2,frameon=False,fontsize=9)
    for col,r in enumerate(runs):
        mse_panel(axes[0,col],r)
        mse_panel(axes[1,col],r,branch=True)
        axes[0,col].set_title(r['spec']['title']+' · 完整历史',color=r['spec']['color'],loc='left',pad=26)
        axes[0,col].text(0,1.02,f"累计 {r['summary']['fractional_epochs']:.2f}轮 | 最低验证 {r['best']['full_image_mse']:.6f}",transform=axes[0,col].transAxes,fontsize=9)
        axes[1,col].set_title('仅放大本次续训 · 线性纵轴',loc='left',fontsize=11)
    return fig


def detail(run,stamp):
    s=run['summary'];cfg=run['config'];color=run['spec']['color']
    fig,axes=plt.subplots(2,2,figsize=(15.4,11.2))
    fig.subplots_adjust(left=.075,right=.972,top=.755,bottom=.15,hspace=.47,wspace=.25)
    heading(fig,run['spec']['title']+' · 详细曲线',run['spec']['note'],stamp)
    selected=f"；所选模型 {run['selected']['full_image_mse']:.6f}" if s['id']=='joint_s123' else ''
    fig.text(.075,.884,f"{s['status']} · {s['fractional_epochs']:.2f} / 200轮  |  batch {cfg['batch_size']} × 累积{cfg['gradient_accumulation']}  |  最新 {run['val'][-1]['full_image_mse']:.6f}  |  最低 {run['best']['full_image_mse']:.6f}"+selected,fontsize=9.2)
    is_cont=s['group']=='continuous'
    fig.legend(handles=common_legend(color,s123=s['id']=='joint_s123',random=is_cont,replay=bool(s.get('resume_rollbacks'))),loc='upper left',bbox_to_anchor=(.07,.853),ncol=3,frameon=False,fontsize=8)
    for ax,zoom in zip(axes[0],(False,True)):mse_panel(ax,run,zoom=zoom,random=is_cont)
    axes[0,0].set_title('A. 完整历史 · 对数纵轴',loc='left',fontsize=11)
    axes[0,1].set_title('B. 最近10轮 · 线性纵轴',loc='left',fontsize=11)
    if s['id']=='original75to200':
        mse_panel(axes[1,0],run,branch=True)
        axes[1,0].set_title('C. 本次75轮之后的续训',loc='left',fontsize=11)
        ax=axes[1,1];ax.axis('off')
        lines=['D. 原版续训配置与历史', '原版：固定512个可学习的高斯查询。',
               '完整历史：0→2→50→75→200轮目标。', '第75轮恢复模型、优化器、随机数和采样状态。',
               '学习率固定1e-4；本任务不启用早停。', '浅灰训练日志约每100步记录；平滑窗口10点。',
               '原日志未记录动态数量、policy_loss和逐步学习率，', '因此不为这些量生成观测曲线。']
        for i,line in enumerate(lines):ax.text(0,1-i*.12,line,transform=ax.transAxes,fontsize=11 if i==0 else 9.5,color=INK if i==0 else SMOOTH)
    else:
        ax=axes[1,0]
        ex=base.values(run['train'],'expected_count')
        ax.plot(run['tx'],ex,color=RAW,alpha=.25,lw=.5,rasterized=True)
        ax.plot(run['tx'],smoothed(run,'expected_count'),color=SMOOTH,lw=1.3,label='训练期望基础数（短窗口均值）')
        ax.plot(run['vx'],base.values(run['val'],'generated_count_mean'),color=color,lw=1.3,label='验证实际最终数')
        ax.axhline(1024,color='#64748B',ls='--',lw=.7)
        ax.set_ylim(0,1080);ax.set_xlim(0,s['fractional_epochs']*1.012)
        ax.set_title('C. 高斯数量',loc='left',fontsize=11)
        ax.legend(frameon=False,fontsize=8,loc='lower right')
        boundaries(ax,run);base.style_ax(ax,'每图平均高斯数','累计 / 本阶段训练轮数')
        ax=axes[1,1]
        ax.plot(run['tx'],base.values(run['train'],'objective'),color=RAW,alpha=.22,lw=.5,rasterized=True)
        ax.plot(run['tx'],smoothed(run,'objective'),color=color,lw=1.2,label='总目标（短窗口均值）')
        ax.plot(run['tx'],smoothed(run,'policy_loss'),color=SMOOTH,lw=1.0,label='REINFORCE项（短窗口均值）')
        ax.axhline(0,color='#7C8998',lw=.7);ax.set_yscale('symlog',linthresh=.01)
        ax.set_xlim(0,s['fractional_epochs']*1.012);boundaries(ax,run)
        ax.set_title('D. 优化目标与REINFORCE项',loc='left',fontsize=11)
        base.style_ax(ax,'训练目标（对称对数纵轴）','累计 / 本阶段训练轮数');ax.legend(frameon=False,fontsize=8)
    fig.text(.075,.088,run['spec']['validation']+'。训练与验证采样不同，曲线间距不能直接视为过拟合。',fontsize=8.7,color=SMOOTH)
    note='原始训练MSE是日志区间均值，并非单个batch；训练滑动均值约0.20轮，验证不平滑。'
    if s['completed']:note+=f" 虚线竖线：第{s['fractional_epochs']:.0f}轮{'早停' if s['status']=='已早停' else '完成'}。"
    if s.get('resume_rollbacks'):
        replay=s['resume_rollbacks'][0]
        note=f"第{replay['resume_step']/STEPS:.3f}轮断点恢复；此前{replay['train_points']}条未保存训练记录以淡红×保留，不纳入有效历史的平滑均值。"
    fig.text(.075,.055,note,fontsize=8.6,color=SMOOTH)
    return fig


def validation_count(runs,stamp):
    fig,axes=plt.subplots(2,3,figsize=(18,11.6))
    fig.subplots_adjust(left=.065,right=.975,top=.72,bottom=.10,hspace=.45,wspace=.29)
    heading(fig,'三组实验 · 验证误差与高斯数量','叠加图中颜色对应图例中的实验；验证点不平滑，早停后不延长曲线。',stamp)
    for col,(group,title,_) in enumerate(GROUPS):
        chosen=[r for r in runs if r['spec']['group']==group]
        for r in chosen:
            c=r['spec']['color']
            axes[0,col].plot(r['vx'],base.values(r['val'],'full_image_mse'),color=c,lw=1,marker='o',ms=1.5,label=r['spec']['short'])
            axes[1,col].plot(r['vx'],base.values(r['val'],'generated_count_mean'),color=c,lw=1.1)
        axes[0,col].set_title(title.split(' · ')[0],loc='left',fontsize=12,pad=76)
        axes[0,col].legend(loc='lower left',bbox_to_anchor=(-.03,1.015),ncol=2,fontsize=7.6,frameon=False)
        mse_scale(axes[0,col],True);base.style_ax(axes[0,col],'验证全图 MSE ↓')
        axes[1,col].set_ylim(0,1080);axes[1,col].axhline(1024,color='#64748B',ls='--',lw=.7)
        base.style_ax(axes[1,col],'验证每图平均高斯数')
        for ax in axes[:,col]:ax.set_xlim(left=0)
    return fig


def branch_comparison(runs,stamp):
    byid={r['spec']['id']:r for r in runs};parent=byid['cost0_b'];branch=byid['halflr'];orig=byid['original75to200']
    fig,axes=plt.subplots(1,2,figsize=(17,7.3))
    fig.subplots_adjust(left=.07,right=.975,top=.72,bottom=.16,wspace=.24)
    heading(fig,'续训后的验证走势','只画真实验证点；不同模型、学习率与训练预算的单次轨迹不构成严格因果比较。',stamp)
    start=branch['summary']['boundary_step']/STEPS
    for r,color,label in [(parent,'#9C667D','父实验继续训练 · LR=1e-4'),(branch,'#087F72','减半分支 · LR=5e-5')]:
        mask=r['vx']>=start
        axes[0].plot(r['vx'][mask],base.values(r['val'],'full_image_mse')[mask],color=color,lw=1.1,marker='o',ms=2,label=label)
    axes[0].set_xlim(start,max(parent['vx'][-1],branch['vx'][-1])*1.01)
    axes[0].axhline(branch['summary']['lineage']['parent_best_val'],color=SMOOTH,lw=.8,ls=':',label='分叉父模型 MSE')
    axes[0].set_title('动态 B · 同一父模型分叉之后',loc='left',pad=12)
    mask=orig['vx']>=75
    axes[1].plot(orig['vx'][mask],base.values(orig['val'],'full_image_mse')[mask],color=orig['spec']['color'],lw=1,marker='o',ms=2,label='75轮后的原版验证点')
    old=min(v['full_image_mse'] for v in orig['val'] if v['step']<=75*STEPS)
    axes[1].axhline(old,color=SMOOTH,lw=1,ls='--',label=f'前75轮最佳 {old:.6f}')
    axes[1].set_xlim(75,orig['vx'][-1]*1.008);axes[1].set_title('原版 GMAE · 从第75轮继续',loc='left',pad=12)
    for ax in axes:
        ax.legend(frameon=False,fontsize=8.6);mse_scale(ax,False);base.style_ax(ax,'验证全图 MSE ↓','累计训练轮数')
    return fig


def lr_page(runs,stamp):
    fig,axes=plt.subplots(2,2,figsize=(17,10.8))
    fig.subplots_adjust(left=.07,right=.97,top=.80,bottom=.12,hspace=.48,wspace=.25)
    heading(fig,'学习率曲线 · 所有14个任务','重合的固定学习率线按图例列出；原版虚线仅表示已保存配置，不伪造逐步日志。',stamp)
    groups=[('batch32','batch32三组'),('legacy','旧版五组'),('continuous','连续采样四组'),('continuation','续训两组')]
    for ax,(group,title) in zip(axes.flat,groups):
        for r in [r for r in runs if r['spec']['group']==group]:
            if r['spec']['id']=='original75to200':
                ax.plot([0,r['summary']['fractional_epochs']],[r['config']['lr']]*2,color=r['spec']['color'],ls='--',lw=1.2,label=r['spec']['short']+'（配置）')
            else:ax.plot(r['tx'],base.values(r['train'],'learning_rate'),color=r['spec']['color'],lw=1.2,label=r['spec']['short'])
        ax.set_ylim(0,.000115);ax.set_xlim(left=0);ax.set_title(title,loc='left')
        ax.legend(frameon=False,fontsize=8,ncol=2,loc='lower left')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:.1e}'));base.style_ax(ax,'学习率','累计 / 本阶段训练轮数')
    return fig


def verify(outdir,audit,runs):
    checked=0
    for r in runs:
        s=r['summary'];dest=outdir/'data'/s['id']
        if s['id']=='original75to200':
            sources=[(dest/'segments'/part['label'],part) for part in s['segments']]
        else:sources=[(dest,s)]
        for directory,source in sources:
            assert base.digest(gzip.decompress((directory/'events.jsonl.gz').read_bytes()))==source['log_snapshot_sha256']
            for name,metadata in source['source_files'].items():assert base.digest((directory/name).read_bytes())==metadata['sha256']
        raw=gzip.decompress((dest/'plotted_events.jsonl.gz').read_bytes())
        assert base.digest(raw)==s['plotted_events_sha256']
        if 'superseded_events_sha256' in s:
            assert base.digest(gzip.decompress((dest/'superseded_events.jsonl.gz').read_bytes()))==s['superseded_events_sha256']
        with (dest/'plotted_metrics.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(r['events'])
        for row,e in zip(rows,r['events']):
            field='train_mse' if e['event']=='train' else 'full_image_mse'
            assert int(row['step'])==e['step'] and float(row[field])==e[field]
            assert row['source_segment']==e['source_segment']
            assert abs(float(row['stage_epoch_fraction'])-e['step']/STEPS)<1e-10
        checked+=len(rows)
    document=fitz.open(outdir/'all_training_curves.pdf')
    assert len(document)==audit['pdf_pages']
    thumbnails=[]
    for index,page in enumerate(document):
        assert len(page.get_text())>100,(index,'empty page')
        pix=page.get_pixmap(matrix=fitz.Matrix(.35,.35),alpha=False)
        im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples);im.thumbnail((390,360))
        tile=Image.new('RGB',(410,395),'#edf0f4');tile.paste(im,((410-im.width)//2,5))
        ImageDraw.Draw(tile).text((10,375),f'Page {index+1:02d} - {audit["page_names"][index]}',fill=INK)
        thumbnails.append(tile)
    contact=Image.new('RGB',(4*410,math.ceil(len(thumbnails)/4)*395),'white')
    for i,tile in enumerate(thumbnails):contact.paste(tile,((i%4)*410,(i//4)*395))
    contact.save(outdir/'contact_sheet.jpg',quality=93)
    for path in outdir.glob('*.png'):
        with Image.open(path) as image:image.verify()
    hashes={str(p.relative_to(outdir)):base.digest(p.read_bytes()) for p in outdir.rglob('*') if p.is_file() and p.name!='verification.json'}
    result=dict(status='passed',runs_checked=len(runs),pdf_pages=len(document),csv_metric_rows_checked=checked,
                snapshot_hashes_verified=True,source_metadata_hashes_verified=True,
                validation_smoothing='none',continuation_boundaries_verified=True,
                training_processes_modified=False,model_checkpoints_loaded=False,
                layout_checks=audit['layout_checks'],artifact_sha256=hashes)
    base.write_json(outdir/'verification.json',result)
    return result


def summarize(outdir,audit,runs):
    flat=[]
    for r in runs:
        s=r['summary'];cfg=r['config']
        flat.append(dict(run_id=s['id'],task=s['title'],status=s['status'],epoch=s['fractional_epochs'],
                         physical_batch=cfg['batch_size'],accumulation=cfg['gradient_accumulation'],effective_batch=32,
                         latest_validation_mse=r['val'][-1]['full_image_mse'],minimum_raw_mse=r['best']['full_image_mse'],
                         selected_mse=r['selected']['full_image_mse'],selected_step=r['selected']['step'],
                         early_stop_bad=s['early_stopping'].get('bad_epochs'),train_points=len(r['train']),validation_points=len(r['val'])))
    with (outdir/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    byid={r['spec']['id']:r for r in runs}
    collapsed=[v for v in byid['transport_cost0']['val'] if v['generated_count_mean']==0]
    audit.update(active_runs=sum(not r['summary']['completed'] for r in runs),
                 completed_runs=sum(r['summary']['completed'] for r in runs),
                 total_train_points=sum(len(r['train']) for r in runs),total_validation_points=sum(len(r['val']) for r in runs),
                 zero_gaussian_interval=dict(run='transport_cost0',validation_points=len(collapsed),
                    first_epoch=collapsed[0]['step']/STEPS,last_epoch=collapsed[-1]['step']/STEPS,
                    mse_min=min(v['full_image_mse'] for v in collapsed),mse_max=max(v['full_image_mse'] for v in collapsed)))
    lines=[f"# 全部14个重建与续训分支的训练曲线\n\n日志截止北京时间 {audit['created_at_beijing']}。PDF共{audit['pdf_pages']}页。\n",
           '- 浅灰是训练日志原值；它本身是前一日志区间的均值，并非单个batch。',
           '- 深灰蓝是约0.20轮的训练滑动均值：改进版51点，原版10点；跨续训来源边界重新起算。',
           '- 彩色点和线是验证原值，颜色与各面板标题一致，未作平滑。各实验对比页的颜色映射见独立图例。',
           '- 星号是原始验证MSE最低点；S123空心菱形按MSE＋数量惩罚选模，可能与星号不同。',
           '- 虚线竖线是实际停止位置；点状竖线是续训边界，浅灰背景是继承的父实验历史。',
           '- 连续采样详情页的棕色虚线是单次随机验证，只作诊断，不用于选模。',
           '- 完整历史用对数纵轴；最近10轮及续训放大图用线性纵轴。各面板范围不同，请按刻度比较。',
           '- 所有实验有效batch32，同一批256张验证图，val_seed1044；S123为FP32验证，其余BF16。',
           '- A只计S2本阶段。减半分支仅拼接父日志至step516000；此后的父实验日志另画，绝不混入分支。',
           '- 原版按0→2→50→75→200目标拼接真实记录；它与改进版固定512 B不同，不补造原版缺失的policy_loss等诊断。',
           '- transport cost=.001与transport固定512分别从step520500、563000恢复；主曲线按保存状态接续，恢复前未保存的15、23条训练记录保留为淡红×及独立快照。',
           '- transport cost=0在23.20—29.29轮出现38次零高斯验证，MSE约0.402，随后恢复，33轮早停；图中保留完整异常。',
           '- 固定512旧B、transport cost=0、density_score固定512分别在137、33、98轮早停。',
           '- 新准备的固定512下游探针套件尚未产生训练曲线；本文范围为此前正在跟踪的14个重建分支。',
           '- data目录含原始日志快照、来源哈希、配置/谱系、绘图CSV。所有处理仅CPU读日志，未加载模型检查点。\n',
           '|任务|状态|batch×累积|轮数|最新MSE|最低原始MSE|所选模型MSE|\n|---|---|---|---:|---:|---:|---:|']
    for x in flat:lines.append(f"|{x['task']}|{x['status']}|{x['physical_batch']}×{x['accumulation']}|{x['epoch']:.2f}|{x['latest_validation_mse']:.6f}|{x['minimum_raw_mse']:.6f}|{x['selected_mse']:.6f}|")
    lines+=['\n## PDF页面索引\n']+[f'{i+1}. {name}' for i,name in enumerate(audit['page_names'])]
    (outdir/'README_zh.md').write_text('\n'.join(lines)+'\n')
    return flat


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir',type=Path);parser.add_argument('--reuse-snapshot',type=Path)
    parser.add_argument('--resume-render', action='store_true')
    parser.add_argument('--render-limit', type=int, default=1000)
    args=parser.parse_args()
    if args.reuse_snapshot:
        outdir=args.reuse_snapshot.resolve();audit,runs=load_snapshot(outdir)
    else:
        cutoff=datetime.now(timezone.utc)
        outdir=args.outdir or base.REPORTS/('all14_training_curves_'+cutoff.strftime('%Y%m%dT%H%M%SZ'))
        outdir.mkdir(parents=True,exist_ok=False);audit,runs=capture_all(cutoff,outdir)
    base.setup_style();plt.rcParams.update({'figure.max_open_warning':0})
    base.mse_scale=mse_scale
    stamp=audit['created_at_beijing']
    print(json.dumps(dict(phase='snapshot_ready',outdir=str(outdir),snapshot_beijing=stamp)),flush=True)
    constructors=[('01_all14_overview',lambda:overview(runs,stamp,'全部14个实验 · 训练与验证总览',True))]
    constructors += [(name,lambda group=group,title=title:overview([r for r in runs if r['spec']['group']==group],stamp,title)) for group,title,name in GROUPS]
    constructors += [('05_continuations',lambda:continuations([r for r in runs if r['spec']['group']=='continuation'],stamp)),
                     ('06_validation_and_count',lambda:validation_count(runs,stamp)),
                     ('07_batch4_vs_batch32',lambda:legacy.batch_comparison(runs,stamp)),
                     ('08_continuation_validation',lambda:branch_comparison(runs,stamp))]
    constructors += [(f'{i+9:02d}_{r["spec"]["id"]}',lambda r=r:detail(r,stamp)) for i,r in enumerate(runs)]
    constructors += [('23_joint_s123_gain',lambda:base.joint_gain(next(r for r in runs if r['spec']['id']=='joint_s123'),stamp)),
                     ('24_learning_rates',lambda:lr_page(runs,stamp))]
    layouts=[];rendered=0
    for name,constructor in constructors:
        page_path=outdir/f'{name}.pdf';png_path=outdir/f'{name}.png';layout_path=outdir/f'{name}.layout.json'
        saved_ok=False
        if args.resume_render and page_path.exists() and png_path.exists():
            try:
                with Image.open(png_path) as image:image.verify()
                with fitz.open(page_path) as doc:
                    assert len(doc)==1 and len(doc[0].get_text())>100
                    rect=doc[0].rect
                    assert all(b[0]>=-1 and b[1]>=-1 and b[2]<=rect.width+1 and b[3]<=rect.height+1 for b in doc[0].get_text('blocks'))
                saved_ok=True
            except (AssertionError,RuntimeError,ValueError,OSError):
                saved_ok=False
        if saved_ok:
            layouts.append(json.loads(layout_path.read_bytes()) if layout_path.exists()
                           else dict(figure=name,saved_png_integrity=True,saved_pdf_text_bounds=True))
            continue
        if rendered>=args.render_limit:
            print(json.dumps(dict(phase='render_batch_complete',rendered=rendered,next_figure=name)),flush=True)
            return
        fig=constructor();fig.canvas.draw();renderer=fig.canvas.get_renderer()
        ticks=[t for ax in fig.axes for t in ax.get_xticklabels()+ax.get_yticklabels()]
        outside=[]
        for t in fig.findobj(matplotlib.text.Text):
            if not t.get_visible() or not t.get_text() or t.get_clip_on() or t in ticks:continue
            box=t.get_window_extent(renderer)
            if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1:outside.append(t.get_text())
        assert not outside,(name,outside)
        overlaps=[]
        for i,t in enumerate(fig.texts):
            for other in fig.texts[i+1:]:
                if t.get_text() and other.get_text() and t.get_window_extent(renderer).overlaps(other.get_window_extent(renderer)):
                    overlaps.append([t.get_text(),other.get_text()])
        assert not overlaps,(name,overlaps)
        layout=dict(figure=name,outside_text=outside,overlapping_figure_text=overlaps)
        layouts.append(layout);base.write_json(layout_path,layout)
        fig.savefig(png_path,dpi=150);fig.savefig(page_path);plt.close(fig)
        del fig;gc.collect();rendered+=1
        print(json.dumps(dict(phase='rendered',figure=name)),flush=True)
    document=fitz.open()
    for name,_ in constructors:
        with fitz.open(outdir/f'{name}.pdf') as page:document.insert_pdf(page)
    document.set_metadata({'title':'GMAE: all 14 training branches','subject':stamp})
    document.save(outdir/'all_training_curves.pdf',garbage=4,deflate=True);document.close()
    audit.update(pdf_pages=len(constructors),page_names=[x[0] for x in constructors],layout_checks=layouts)
    flat=summarize(outdir,audit,runs)
    for name in ('export_curves.py','base_exporter.py','legacy_exporter.py','audit_sources.py'):
        if (ROOT/name).resolve()!=(outdir/name).resolve():shutil.copyfile(ROOT/name,outdir/name)
    base.write_json(outdir/'summary.json',audit)
    verification=verify(outdir,audit,runs)
    print(json.dumps(dict(status=verification['status'],outdir=str(outdir),pdf_pages=audit['pdf_pages'],
                         train_points=audit['total_train_points'],validation_points=audit['total_validation_points'],summary=flat),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

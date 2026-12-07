"""Render the frozen audit CSV snapshots; never read or modify checkpoints."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
FONT = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
fontManager.addfont(FONT)
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'],
                     'mathtext.fontset': 'dejavusans',
                     'axes.unicode_minus': False, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.dpi': 160})
snapshot = json.loads((ROOT/'inventory_snapshot.json').read_text())
runs = snapshot['runs']
families = list(dict.fromkeys(r['family'] for r in runs))
family_names = ['v1：正交相机，固定512高斯', 'v1：可变高斯数量，count cost=0.003',
                'v2：透视相机与训练配方修订', 'v2：相机约束实验']
colors = {'fixed': '#2864ac', 'camera_head': '#cf5b24', 'camera_token': '#188876'}
heads = ['lars_mean', 'lars_cls', 'lars_mean_cls', 'adamw_mean', 'adamw_cls']
pages = []

def label(r):
    v = r['config']['variant']
    v = {'fixed': 'Fixed', 'camera_head': 'Head', 'camera_token': 'Token'}[v]
    if 'count_only' in r['family']:
        return v + f" max{r['config']['max_gaussians']}"
    if 'symbreak' in r['family']:
        return r['run'].split('/')[0].replace('canon_', '') + ' / ' + v
    return v

def key(r):
    return str(families.index(r['family'])+1) + '_' + r['run'].replace('/', '_')

def records(r, kind):
    return [x for x in csv.DictReader(open(r['metrics_snapshot'])) if x['kind'] == kind]

def series(rows, col, fractional=False):
    selected = [r for r in rows if r.get(col)]
    return (np.array([float(r['step'])/312 if fractional else float(r['epoch']) for r in selected]),
            np.array([float(r[col]) for r in selected]))

def style(ax, title, ylabel='MSE', xlabel='训练轮次'):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.2)

def raw_train(ax, rows, col, color, name):
    x,y = series(rows, col, True)
    if not len(x): return
    cuts = np.r_[0, np.where(np.diff(x)<0)[0]+1, len(x)]
    for j,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
        xx,yy=x[a:b],y[a:b]
        ax.plot(xx,yy,color=color,alpha=.16,lw=.6,label=name+' 原始' if j==0 else None)
        sm=np.array([yy[max(0,i-10):i+1].mean() for i in range(len(yy))])
        ax.plot(xx,sm,color=color,lw=1.2,label=name+' 11点均值' if j==0 else None)
        if j: ax.axvline(xx[0], color='#888888', ls=':', lw=.7, alpha=.5)

def save(fig, pdf, name):
    for ax in fig.axes:
        if ax.get_yscale() == 'log':
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
    fig.tight_layout(rect=(0,.035,1,.95))
    footer = '快照：2026-12-05 UTC  |  验证点未平滑。'
    if name and name.startswith('run_'):
        footer += '训练淡线为原始日志，粗线为11条记录的滑动均值；恢复回退处断开。'
    elif name in ['online_probe_'+v for v in colors]:
        footer += '训练淡线为原始记录，粗线为5轮滑动均值。'
    fig.text(.02,.012,footer,fontsize=8,color='#555555')
    pdf.savefig(fig)
    if name:
        fig.savefig(ROOT/(name+'.png'))
        pages.append(name)
    plt.close(fig)

with PdfPages(ROOT/'all_training_curves.pdf') as pdf:
    fig,axs=plt.subplots(2,2,figsize=(14,9))
    for f,ax,fn in zip(families,axs.flat,family_names):
        for r in [r for r in runs if r['family']==f]:
            x,y=series(records(r,'val'),'val_masked_mse')
            ax.plot(x,y,lw=1.1,label=label(r))
            ax.scatter(x[-1],y[-1],s=20)
        ax.set_yscale('log'); ax.set_xlim(0,400)
        style(ax,fn,'验证 masked MSE（对数轴）');ax.legend(fontsize=8)
    fig.suptitle('14条 ImageNet 预训练谱系：全部验证曲线',fontsize=16)
    save(fig,pdf,'overview_validation')

    fig,axs=plt.subplots(1,3,figsize=(15,5))
    for v,ax in zip(colors,axs):
        for i in [0,2]:
            r=next(r for r in runs if r['family']==families[i] and r['config']['variant']==v)
            x,y=series(records(r,'val'),'val_masked_mse')
            ax.plot(x,y,label='v1' if i==0 else 'v2',lw=1.3)
        ax.set_xlim(20,250);ax.set_ylim(.014,.035);style(ax,v);ax.legend()
    fig.suptitle('同轮次观察：v2误差更低；多项配方同时改变，不能归因于相机单因素',fontsize=14)
    save(fig,pdf,'v1_v2_matched_epochs')

    fig,axs=plt.subplots(2,2,figsize=(14,9))
    for r in [r for r in runs if 'count_only' in r['family']]:
        val=records(r,'val')
        for ax,col in zip(axs.flat,['val_masked_mse','val_generated_count_mean','val_generated_count_std','val_focal_std']):
            x,y=series(val,col);ax.plot(x,y,lw=1.1,label=label(r))
    for ax,title,unit in zip(axs.flat,['验证重建误差','实际生成高斯数量：逐图均值','生成高斯数量：逐图SD','焦距的逐图SD'],['MSE','K','SD(K)','SD(f)']):
        style(ax,title,unit);ax.legend(fontsize=8)
    axs[0,0].set_ylim(.018,.035)
    fig.suptitle('Count-only：数量与重建质量需要一起评价',fontsize=15)
    save(fig,pdf,'count_quality')

    fig,axs=plt.subplots(2,2,figsize=(14,9))
    for r in [r for r in runs if 'symbreak' in r['family']]:
        val=records(r,'val')
        for ax,col in zip(axs.flat,['val_focal_cv','val_cf_delta_mse','val_dual_focal_corr','val_dual_xview_mse']):
            x,y=series(val,col)
            if len(x): ax.plot(x,y,lw=1.2,label=label(r))
    for ax,title,unit in zip(axs.flat,['焦距相对变化 SD/mean','均值相机MSE - 预测相机MSE','裁剪尺度与预测焦距变化的相关','双裁剪交叉重建'],['CV(f)','ΔMSE','Pearson r','MSE']):
        style(ax,title,unit);ax.legend(fontsize=8)
    fig.suptitle('相机约束：变化是否被渲染使用？这不是物理相机或真实深度的验证',fontsize=14)
    save(fig,pdf,'camera_diagnostics')

    summary=[]
    for r in runs:
        tr,val=records(r,'train'),records(r,'val')
        fig,axs=plt.subplots(2,2,figsize=(14,9))
        raw_train(axs[0,0],tr,'train_masked_mse','#607ca3','训练 masked MSE')
        x,y=series(val,'val_masked_mse');axs[0,0].plot(x,y,color='#cc6328',lw=1,marker='.',ms=2,label='验证 masked MSE')
        style(axs[0,0],'完整训练和验证曲线');axs[0,0].set_yscale('log');axs[0,0].legend(fontsize=8)
        axs[0,1].plot(x,y,color='#cc6328',lw=1,marker='.',ms=2)
        best_i=int(np.argmin(y));axs[0,1].scatter(x[best_i],y[best_i],marker='*',s=85,color='#a32929',label=f'best ep{int(x[best_i])}: {y[best_i]:.6f}')
        if len(y)>30:
            tail=y[x>=20];axs[0,1].set_ylim(tail.min()*.98,tail.max()*1.02)
        style(axs[0,1],'验证曲线放大（原始点）');axs[0,1].legend(fontsize=8)
        if 'count_only' in r['family']:
            raw_train(axs[1,0],tr,'train_sampled_count_mean','#607ca3','训练 K')
            xx,yy=series(val,'val_generated_count_mean');axs[1,0].plot(xx,yy,color='#cc6328',label='验证 K')
            style(axs[1,0],'高斯数量','K')
        elif 'symbreak' in r['family']:
            for col,name in [('val_cf_delta_mse','均值相机替换 ΔMSE'),('val_cf_shuffle_delta_mse','错配相机 ΔMSE')]:
                xx,yy=series(val,col);axs[1,0].plot(xx,yy,label=name)
            axs[1,0].axhline(0,color='gray',ls=':',lw=.8);style(axs[1,0],'相机干预','ΔMSE')
        else:
            xx,yy=series(val,'val_focal_mean');axs[1,0].plot(xx,yy,label='焦距均值')
            _,sd=series(val,'val_focal_std');axs[1,0].fill_between(xx,yy-sd,yy+sd,alpha=.2,label='逐图 ±1 SD')
            style(axs[1,0],'相机输出','focal')
        axs[1,0].legend(fontsize=8)
        xx,yy=series(tr,'lr',True);axs[1,1].plot(xx,yy,color='#188876')
        style(axs[1,1],'主干学习率；相机分支可能使用独立倍率','LR')
        completed='完成400轮' if r.get('completion') else f'未完成400轮；已验证{int(x[-1])}轮'
        fig.suptitle(f"{family_names[families.index(r['family'])]} / {label(r)}\n{completed}",fontsize=14)
        save(fig,pdf,'run_'+key(r))
        seen=set();dups=0;reg=0;prev=-1
        for row in csv.DictReader(open(r['metrics_snapshot'])):
            k=(row['kind'],row['step']);dups+=k in seen;seen.add(k)
            reg+=int(row['step'])<prev;prev=int(row['step'])
        summary.append({'family':r['family'],'run':r['run'],'completed':bool(r.get('completion')),
                        'last_logged_step':r['progress']['step'],'full_epochs_validated':int(x[-1]),
                        'best_epoch':int(x[best_i]),'best_val_masked_mse':float(y[best_i]),
                        'last_val_masked_mse':float(y[-1]),'duplicate_kind_step':dups,'step_rollbacks':reg,
                        'metrics_snapshot':r['metrics_snapshot']})

    online_root=Path('/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet1k_vitb_camera_20261202/online_linear_probe_90ep')
    online={}
    manifest=json.loads((ROOT/'source_manifest.json').read_text())
    for v in colors:
        src=online_root/v/'metrics.csv';raw=src.read_bytes()
        dst=ROOT/'raw_curves'/'online_probe'/v/'metrics.csv';dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw)
        online[v]=list(csv.DictReader(raw.decode().splitlines()))
        manifest.append({'path':str(src),'sha256':hashlib.sha256(raw).hexdigest(),'snapshot':str(dst)})
    fig,axs=plt.subplots(2,3,figsize=(15,9))
    for h,ax in zip(heads,axs.flat):
        for v,rows in online.items():
            ax.plot([int(x['epoch']) for x in rows],[float(x[h+'_val_top1']) for x in rows],color=colors[v],label=v,lw=1.2)
        style(ax,h,'验证 Top-1 (%)','线性头训练轮次');ax.legend(fontsize=8)
    axs.flat[-1].axis('off');axs.flat[-1].text(.05,.7,'固定同一预训练 best checkpoint\n冻结编码器，mask0在线增强\n3模型 × 5读出 = 15个头\n全部完成90轮\n每轮验证N=50,000\n验证曲线未平滑',fontsize=13,linespacing=1.8)
    fig.suptitle('v1在线线性探测：全部15个头的验证曲线',fontsize=15)
    save(fig,pdf,'online_probe_validation')
    for v,rows in online.items():
        fig,axs=plt.subplots(2,5,figsize=(18,8))
        x=np.array([int(r['epoch']) for r in rows])
        for j,h in enumerate(heads):
            for i,(suffix,yl) in enumerate([('loss','交叉熵'),('top1','Top-1 (%)')]):
                ax=axs[i,j];y=np.array([float(r[h+'_train_'+suffix]) for r in rows])
                ax.plot(x,y,color='#607ca3',alpha=.3,lw=.8,label='训练原始')
                sm=np.array([y[max(0,k-4):k+1].mean() for k in range(len(y))])
                ax.plot(x,sm,color='#607ca3',lw=1.2,label='训练5轮均值')
                ax.plot(x,[float(r[h+'_val_'+suffix]) for r in rows],color='#cc6328',lw=1.1,label='验证原始')
                style(ax,h,yl,'头训练轮次')
                if j==0:ax.legend(fontsize=7)
        fig.suptitle(f'在线线性探测 / {v}：各头训练与验证（此页训练平滑窗口为5轮）',fontsize=15)
        save(fig,pdf,'online_probe_'+v)

(ROOT/'curve_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (ROOT/'curve_summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
manifest = list({entry['path']: entry for entry in manifest}.values())
(ROOT/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
with zipfile.ZipFile(ROOT/'raw_curve_data.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted((ROOT/'raw_curves').rglob('*')):
        if p.is_file():z.write(p,p.relative_to(ROOT))
    for name in ['inventory_snapshot.json','source_manifest.json','curve_summary.csv','curve_summary.json','build_curves.py']:
        z.write(ROOT/name,name)
print(json.dumps({'pdf':str(ROOT/'all_training_curves.pdf'),'pages':len(pages),'runs':len(summary)},ensure_ascii=False))

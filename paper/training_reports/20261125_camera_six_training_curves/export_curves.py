#!/usr/bin/env python3
"""CPU-only, immutable log snapshots for six camera runs and three lineages."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pymupdf
from PIL import Image, ImageOps, ImageDraw

ROOT = Path('/projects/xts0030/public/cxx/gaussian_mae')
OUT = Path(__file__).resolve().parent
DELIVERY = OUT / 'downloads'
SPE = 5087
WINDOW = 0.2
COLORS = {'fixed':'#2673B8','camera_head':'#D58232','camera_token':'#25937A'}
NAMES = {'fixed':'Fixed Camera','camera_head':'Camera Head','camera_token':'Camera Token'}
STAMP = datetime.now(timezone.utc).isoformat()


def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def read_run(variant, phase):
    root=(ROOT/'runs/gmae_camera_variants_mse_only_20261122'/f'{variant}_epochval_seed44_b32_v1'
          if phase=='original' else ROOT/'continuations/camera_mse_halflr_20261124'/variant)
    run_id=f'{variant}_{phase}'
    snapshot=OUT/'data'/'sources'/run_id
    snapshot.mkdir(parents=True,exist_ok=True)
    docs={}; hashes={}
    for name in ['config.json','resume_config.json','manifest.json','completion.json','progress.json',
                 'validation_filenames.json','train_filenames.json']:
        p=root/name
        if p.exists():
            raw=p.read_bytes(); docs[name]=json.loads(raw)
            hashes[name]=hashlib.sha256(raw).hexdigest()
            if name=='train_filenames.json': (snapshot/(name+'.gz')).write_bytes(gzip.compress(raw,mtime=0))
            else: (snapshot/name).write_bytes(raw)
    raw=(root/'events.jsonl').read_bytes()
    assert raw.endswith(b'\n'), root
    hashes['events.jsonl']=hashlib.sha256(raw).hexdigest()
    (snapshot/'events.jsonl.gz').write_bytes(gzip.compress(raw,mtime=0))
    events=[json.loads(x) for x in raw.splitlines() if x.strip()]
    tr=[e for e in events if e.get('event')=='train']
    va=[e for e in events if e.get('event')=='validation']
    expected=list(range(1,201) if phase=='original' else range(201,301))
    assert [e['epoch'] for e in va]==expected
    assert all(e['step']==e['epoch']*SPE and e['samples']==256 for e in va)
    for rows,key in [(tr,'train_mse'),(va,'full_image_mse')]:
        assert all(a['step']<b['step'] for a,b in zip(rows,rows[1:]))
        assert all(math.isfinite(e[key]) and e[key]>=0 for e in rows)
    comp=docs['completion.json']; cfg=docs.get('config.json',docs.get('resume_config.json'))
    manifest=docs['manifest.json']
    best=min(va,key=lambda e:e['full_image_mse'])
    assert comp['status']=='completed' and events[-1]['event']=='completed'
    assert comp['full_epochs_completed']==expected[-1] and comp['step']==expected[-1]*SPE
    assert abs(comp['best_val_mse']-best['full_image_mse'])<1e-12
    assert abs(comp['last_validation']['full_image_mse']-va[-1]['full_image_mse'])<1e-12
    assert cfg['batch_size']==32 and cfg['seed']==44 and cfg['val_seed']==1044
    assert cfg['precision']=='bf16' and manifest['train_count']==162770 and manifest['val_count']==256
    assert manifest['test_used'] is False and len(docs['validation_filenames.json'])==256
    checkpoints={}
    for name in ['best.pt','last.pt']:
        p=root/name
        checkpoints[name]={'path':str(p),'bytes':p.stat().st_size,'sha256':sha_file(p)}
    assert checkpoints['last.pt']['sha256']==comp['checkpoint_sha256']
    resumed=[e for e in events if e.get('event')=='resumed']
    early=[e for e in va if e.get('early_stopping_triggered')]
    nominal_best=None
    if early:
        nominal_best=min((e for e in va if e['epoch']<=early[0]['epoch']),key=lambda e:e['full_image_mse'])
    summary=dict(id=run_id,variant=variant,phase=phase,source=str(root),epochs=[expected[0],expected[-1]],
        best_epoch=best['epoch'],best_step=best['step'],best_val_mse=best['full_image_mse'],
        final_val_mse=va[-1]['full_image_mse'],finished_at=comp['finished_at'],
        train_logged_points=len(tr),validation_points=len(va),physical_batch=32,accumulation=1,
        effective_batch=32,precision='bf16',seed=44,validation_seed=1044,
        validation_count=256,train_count=162770,test_used=False,
        validation_filenames_sha256=hashes['validation_filenames.json'],
        train_filenames_sha256=hashes['train_filenames.json'],
        source_files_sha256=hashes,checkpoints=checkpoints,
        source_sha256=cfg['source_sha256'],
        early_stop_first_trigger_epoch=early[0]['epoch'] if early else None,
        nominal_patience_best_epoch=nominal_best['epoch'] if nominal_best else None,
        nominal_patience_best_mse=nominal_best['full_image_mse'] if nominal_best else None,
        actual_final_epoch=expected[-1],resumed=resumed)
    return dict(id=run_id,variant=variant,phase=phase,root=root,train=tr,validation=va,
                best=best,cfg=cfg,docs=docs,summary=summary)


def smooth(rows):
    xx=np.array([r['step']/SPE for r in rows]); yy=np.array([r['train_mse'] for r in rows])
    start=np.searchsorted(xx,xx-WINDOW,side='left');cs=np.r_[0,np.cumsum(yy)]
    return xx,(cs[1:]-cs[start])/(np.arange(len(yy))+1-start)


def style():
    f='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    font_manager.fontManager.addfont(f)
    plt.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=f).get_name()],
        'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#B1BBC5','text.color':'#20364C','axes.labelcolor':'#20364C',
        'xtick.color':'#526779','ytick.color':'#526779','figure.facecolor':'white',
        'savefig.facecolor':'white','pdf.fonttype':42,'path.simplify':False})


def polish(ax, ylabel='重建 MSE'):
    ax.grid(alpha=.20,lw=.6);ax.set_axisbelow(True)
    ax.set_xlabel('累计 epoch（step / 5087）');ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(7))


def title(fig, main, sub):
    fig.text(.065,.97,main,fontsize=18,weight='bold',va='top')
    fig.text(.065,.929,sub,fontsize=9.6,color='#526779',va='top')
    fig.legend(handles=[Line2D([0],[0],color='#2673B8',alpha=.25,lw=1,label='训练原始记录'),
                        Line2D([0],[0],color='#2673B8',lw=1.4,label='训练短窗均线'),
                        Line2D([0],[0],color='#263D50',marker='o',ms=3,lw=.8,label='验证原始点'),
                        Line2D([0],[0],color='#2673B8',marker='*',ms=9,lw=0,label='阶段最佳验证')],
               loc='upper left',bbox_to_anchor=(.06,.908),frameon=False,ncol=4,fontsize=8.4)
    fig.text(.065,.025,'训练原始线 = 已记录的约100-step区间均值；平滑窗口0.2 epoch；验证点不平滑。',fontsize=8.5,color='#526779')
    fig.text(.065,.009,'固定256张验证子集；单种子；训练/验证采样不同，曲线间距不能直接解释为泛化差距。',fontsize=8.5,color='#526779')


def plot_run(ax,run,best_label=True):
    c=COLORS[run['variant']];tr=run['train'];va=run['validation']
    ax.plot([e['step']/SPE for e in tr],[e['train_mse'] for e in tr],c=c,alpha=.16,lw=.55,rasterized=True)
    xx,yy=smooth(tr);ax.plot(xx,yy,c=c,lw=1.35)
    ax.plot([e['epoch'] for e in va],[e['full_image_mse'] for e in va],c='#263D50',lw=.70,
            marker='o',ms=2.4,mec='white',mew=.25,alpha=.9)
    best=run['best'];ax.plot(best['epoch'],best['full_image_mse'],'*',c=c,ms=13,mec='white',mew=.7,zorder=9)
    if best_label:
        ax.text(.97,.95,f"最佳验证 {best['full_image_mse']:.8f}\nepoch {best['epoch']}",
                transform=ax.transAxes,ha='right',va='top',fontsize=9,
                bbox={'boxstyle':'round,pad=.35','fc':'white','ec':'#D5DEE6','alpha':.95})
    polish(ax)


def create_figures(runs):
    style();figs=[]
    # Three families, three independent continuation branches from the matching last.pt.
    fig,axs=plt.subplots(2,2,figsize=(14,9.4));fig.subplots_adjust(left=.08,right=.97,bottom=.11,top=.855,hspace=.40,wspace=.24)
    title(fig,'六个 Camera 实验 · 训练与验证总览','三条1–200 epoch训练 + 三条201–300 epoch半学习率续训；续训从父模型epoch200 last.pt开始。')
    for run in runs:
        c=COLORS[run['variant']];va=run['validation'];xx,yy=smooth(run['train'])
        label=NAMES[run['variant']] if run['phase']=='original' else None
        axs[0,0].plot([e['epoch'] for e in va],[e['full_image_mse'] for e in va],c=c,lw=.95,marker='o',ms=1.7,label=label)
        axs[0,1].plot([e['epoch'] for e in va],[e['full_image_mse'] for e in va],c=c,lw=.95,marker='o',ms=2)
        axs[1,0].plot([e['step']/SPE for e in run['train']],[e['train_mse'] for e in run['train']],c=c,lw=.45,alpha=.12,rasterized=True)
        axs[1,0].plot(xx,yy,c=c,lw=1.05)
        b=run['best'];axs[0,1].plot(b['epoch'],b['full_image_mse'],'*',c=c,ms=10,mec='white',mew=.5)
    axs[0,0].set_yscale('log');axs[0,0].set_title('验证：完整1–300 epoch（对数纵轴）',loc='left',weight='bold')
    axs[0,0].legend(fontsize=8.5)
    axs[0,1].set_xlim(100,302);axs[0,1].set_ylim(.00485,.0070);axs[0,1].set_title('验证：后半程细节（原始点）',loc='left',weight='bold')
    axs[1,0].set_yscale('log');axs[1,0].set_title('训练：原始记录 + 0.2 epoch均线',loc='left',weight='bold')
    for ax in [axs[0,0],axs[0,1],axs[1,0]]:
        polish(ax);ax.axvline(200,c='#7D8996',ls='--',lw=1);ax.axvline(100,c='#AAB4BE',ls=':',lw=.8)
    ax=axs[1,1];ax.axis('off')
    rows=[]
    for v in COLORS:
        a=next(r for r in runs if r['variant']==v and r['phase']=='original')['summary']
        b=next(r for r in runs if r['variant']==v and r['phase']=='halflr')['summary']
        rows.append([NAMES[v],f"{a['best_val_mse']:.6f}\nE{a['best_epoch']}",f"{b['best_val_mse']:.6f}\nE{b['best_epoch']}",f"{100*(1-b['best_val_mse']/a['best_val_mse']):.2f}%"])
    t=ax.table(cellText=rows,colLabels=['模型','200轮最佳','300轮续训最佳','MSE下降'],cellLoc='center',loc='upper center',bbox=[0,.35,1,.60])
    t.auto_set_font_size(False);t.set_fontsize(9.5)
    for (row,col),cell in t.get_celld().items():
        cell.set_edgecolor('#D5DEE6');cell.set_linewidth(.5)
        if row==0:cell.set_facecolor('#EDF3F8');cell.get_text().set_weight('bold')
    ax.text(0,.19,'虚线：epoch200阶段边界；点线：epoch100后LR减半。\n续训阶段LR=2.5e-5，三条均完整跑至300 epoch。\n差异仅反映同一验证子集上的单种子结果。',fontsize=9.2,va='top')
    figs.append(('01_overview',fig))
    fig,axs=plt.subplots(3,2,figsize=(14,12));fig.subplots_adjust(left=.08,right=.97,bottom=.085,top=.855,hspace=.42,wspace=.23)
    title(fig,'六个实验 · 独立训练阶段','左列：原训练1–200 epoch；右列：半学习率续训201–300 epoch。每个面板保留原始记录。')
    for i,v in enumerate(COLORS):
        for j,phase in enumerate(['original','halflr']):
            run=next(r for r in runs if r['variant']==v and r['phase']==phase);ax=axs[i,j]
            plot_run(ax,run);ax.set_title(NAMES[v]+(' · 1–200' if j==0 else ' · 201–300'),loc='left',weight='bold')
            if j==0:ax.set_yscale('log');ax.axvline(100,c='#AAB4BE',ls=':',lw=.8)
            else:ax.set_xlim(200,301)
    figs.append(('02_six_panels',fig))
    fig,axs=plt.subplots(3,1,figsize=(14,12));fig.subplots_adjust(left=.08,right=.97,bottom=.09,top=.855,hspace=.40)
    title(fig,'三条完整 lineage · 1–300 epoch','按真实父checkpoint拼接；在epoch200边界分段绘制，平滑不跨越学习率续训边界。')
    for i,v in enumerate(COLORS):
        ax=axs[i]
        for phase in ['original','halflr']:
            run=next(r for r in runs if r['variant']==v and r['phase']==phase);plot_run(ax,run,best_label=phase=='halflr')
        ax.set_yscale('log');ax.set_xlim(0,302);ax.axvline(200,c='#687888',ls='--',lw=1.2)
        ax.axvline(100,c='#AAB4BE',ls=':',lw=.8);ax.set_title(NAMES[v],loc='left',weight='bold')
        ax.text(201,.052,'续训 LR=2.5e-5',fontsize=9,color='#526779')
    figs.append(('03_stitched_lineages',fig))
    for run in runs:
        fig,axs=plt.subplots(1,2,figsize=(14,6.4));fig.subplots_adjust(left=.08,right=.97,bottom=.15,top=.80,wspace=.22)
        start,end=run['summary']['epochs'];c=run['summary']
        title(fig,NAMES[run['variant']]+f' · epoch {start}–{end}',
              f"batch32 × accumulation1；seed44；bf16；{len(run['train'])}个训练记录；{len(run['validation'])}个未平滑验证点。")
        for ax in axs:plot_run(ax,run)
        axs[0].set_title('完整阶段',loc='left',weight='bold')
        if run['phase']=='original':axs[0].set_yscale('log');axs[0].axvline(100,c='#AAB4BE',ls=':',lw=.8)
        lo=max(start,end-50);axs[1].set_xlim(lo,end+1)
        vals=[e['full_image_mse'] for e in run['validation'] if e['epoch']>=lo]
        trs=[e['train_mse'] for e in run['train'] if e['step']/SPE>=lo]
        y=np.array(vals+trs);yl,yh=np.quantile(y,[.005,.995]);pad=.1*(yh-yl)
        axs[1].set_ylim(yl-pad,yh+pad);axs[1].set_title('最后50轮细节',loc='left',weight='bold')
        figs.append((f"run_{run['id']}",fig))
    return figs


def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'figures').mkdir(exist_ok=True);DELIVERY.mkdir(parents=True,exist_ok=True)
    runs=[read_run(v,p) for v in COLORS for p in ['original','halflr']]
    assert len({r['summary']['validation_filenames_sha256'] for r in runs})==1
    assert len({r['summary']['train_filenames_sha256'] for r in runs})==1
    for v in COLORS:
        a=next(r for r in runs if r['variant']==v and r['phase']=='original')
        b=next(r for r in runs if r['variant']==v and r['phase']=='halflr')
        assert len(b['summary']['resumed'])==1
        re=b['summary']['resumed'][0]
        assert Path(re['checkpoint'])==a['root']/'last.pt' and re['step']==200*SPE and re['epoch']==200
        assert re['learning_rate']==2.5e-5
        assert a['cfg']['model']==b['cfg']['model']
    write_json(OUT/'summary.json',[r['summary'] for r in runs])
    for kind,key,fields in [('train','train_mse',['step','epoch','batch','train_mse','train_learning_rate','logged_at']),
                             ('validation','full_image_mse',['step','epoch','full_image_mse','samples','learning_rate','improved','early_stopping_triggered','logged_at'])]:
        with (OUT/'data'/f'{kind}_raw.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['run_id','phase','variant','epoch_fraction']+fields);w.writeheader()
            for r in runs:
                for e in r[kind]:
                    row={'run_id':r['id'],'phase':r['phase'],'variant':r['variant'],'epoch_fraction':e['step']/SPE}
                    row.update({k:e.get(k) for k in fields});w.writerow(row)
    figs=create_figures(runs);pdf=OUT/'camera_six_training_curves.pdf'
    with PdfPages(pdf) as pp:
        for name,fig in figs:
            fig.savefig(OUT/'figures'/f'{name}.png',dpi=170)
            fig.savefig(OUT/'figures'/f'{name}.pdf')
            pp.savefig(fig);plt.close(fig)
    rendered=[]
    with pymupdf.open(pdf) as doc:
        assert len(doc)==9
        for i,page in enumerate(doc):
            pix=page.get_pixmap(matrix=pymupdf.Matrix(1,1),alpha=False)
            p=OUT/'figures'/f'verification_page_{i+1:02d}.png';pix.save(p)
            im=Image.open(p).convert('RGB');assert np.asarray(im).std()>10
            rendered.append(p)
    thumbs=[]
    for i,p in enumerate(rendered):
        im=Image.open(p).convert('RGB');im.thumbnail((430,370));tile=Image.new('RGB',(450,395),'#e6eaf0')
        tile.paste(im,((450-im.width)//2,10));ImageDraw.Draw(tile).text((12,375),f'Page {i+1}',fill='black');thumbs.append(tile)
    montage=Image.new('RGB',(1350,1185),'white')
    for i,t in enumerate(thumbs):montage.paste(t,((i%3)*450,(i//3)*395))
    montage.save(OUT/'figures'/'verification_contact_sheet.png')
    lines=['# 六个 Camera 实验训练曲线','',f'导出时间：{STAMP}。仅CPU读取既有日志与checkpoint，未修改训练。','',
       '三条1–200 epoch原训练与三条201–300 epoch续训，均已完成。续训来自各自epoch200的last.pt；它们不是六条从零开始的独立训练。','',
       '| 模型 | 阶段 | 最佳epoch | 最佳验证MSE | 最终验证MSE |','|---|---|---:|---:|---:|']
    for r in runs:
        s=r['summary'];lines.append(f"| {NAMES[r['variant']]} | {s['epochs'][0]}–{s['epochs'][1]} | {s['best_epoch']} | {s['best_val_mse']:.8f} | {s['final_val_mse']:.8f} |")
    lines+=['','训练曲线原始值是代码记录的约100个step区间均值，非逐batch轨迹；浅线为原始记录，深色线为0.2 epoch滑动均值，验证点不平滑。训练/验证样本与随机mask不同，不能直接用两条线的差距判断泛化。',
       '','六个阶段的训练名单、256张验证名单完全一致；seed=44、batch=32、bf16。最佳点取实际跑完阶段的验证最小值，并与completion.json核验。test_used=false。',
       '','原Camera Head于epoch145、Token于epoch171曾触发早停标记，但旧循环仍跑到200；图中按实际完整轨迹展示。若严格执行当时patience规则，选点会不同，不能把本图full-run best描述成当时提前停止的模型。',
       '','三条续训的验证MSE均继续下降；Token在本次单种子、固定验证子集上最低。尚不能据此推断正式下游或独立测试的优劣。','',
       'PDF共9页：总览、六面板、三条完整lineage、六个独立阶段细节。data/train_raw.csv和data/validation_raw.csv保留全部记录；summary.json保存checkpoint哈希、配置、来源与时间。']
    (OUT/'README_ZH.md').write_text('\n'.join(lines)+'\n')
    verification=dict(status='passed',generated_at=STAMP,run_count=6,pdf_pages=9,
        training_logged_points=sum(len(r['train']) for r in runs),validation_points=sum(len(r['validation']) for r in runs),
        per_run_validation_points={r['id']:len(r['validation']) for r in runs},
        all_validation_filenames_identical=True,all_train_filenames_identical=True,
        finite_and_strictly_ordered_series=True,receipt_best_and_final_values_match=True,
        last_checkpoint_sha256_matches_completion=True,parent_checkpoint_paths_and_steps_verified=True,
        png_pages_rendered_and_nonblank=True,training_processes_modified=False,gpu_used=False,
        raw_train_semantics='logged interval MSE, approximately 100 optimizer steps',
        smoothing_epochs=WINDOW,validation_smoothed=False,
        pdf_sha256=sha_file(pdf),visual_inspection='pending')
    write_json(OUT/'verification.json',verification)
    for name in ['camera_six_training_curves.pdf','README_ZH.md','summary.json','verification.json']:
        shutil.copy2(OUT/name,DELIVERY/name)
    for name,_ in figs:shutil.copy2(OUT/'figures'/f'{name}.png',DELIVERY/f'{name}.png')
    shutil.copy2(OUT/'data'/'train_raw.csv',DELIVERY/'train_raw.csv')
    shutil.copy2(OUT/'data'/'validation_raw.csv',DELIVERY/'validation_raw.csv')
    print(json.dumps({'out':str(OUT),'delivery':str(DELIVERY),'verification':verification},ensure_ascii=False,indent=2))


if __name__=='__main__':main()

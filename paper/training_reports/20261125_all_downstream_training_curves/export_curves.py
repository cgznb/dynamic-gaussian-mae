#!/usr/bin/env python3
"""Plot all pretraining histories behind the 20 evaluated GMAE checkpoints.

CPU/log-only export. Original training directories are never modified.
"""
from pathlib import Path
import csv, gzip, hashlib, importlib.util, json, math, zipfile
from datetime import datetime, timezone
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, FuncFormatter, NullFormatter
import pymupdf as fitz
from PIL import Image, ImageOps, ImageDraw

OUT=Path(__file__).resolve().parent
BASE=OUT.parent/'20261125_all_downstream_comparison'
SPE=5087
WINDOW=.2
STAMP='2026-11-25 UTC'
prior=OUT.parent/'20261124_selected7_training_curves/export_curves.py'
spec=importlib.util.spec_from_file_location('existing_curve_reader',prior)
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
reader.OUT=OUT
DATA=json.loads((BASE/'comparison_data.json').read_text())
BY_ID={r['model_id']:r for r in DATA['training']}
ROOT=Path('/projects/xts0030/public/cxx/gaussian_mae')
EX=ROOT/'experiments'
PARENTS={
 BY_ID['spatial_s1_140']['run_path']:dict(path=EX/'spatial_s1_fixedlr1e4_20261109T121013114775955Z'),
 BY_ID['spatial_s2_100']['run_path']:dict(path=EX/'spatial_scratch_gpu0_20261109T092815/s1',cross=True),
 BY_ID['old_countcost0_a_s2']['run_path']:dict(path=EX/'spatial_countcost0_gpu1_20261111/a_s1_scratch/s1',cross=True),
 BY_ID['dynamic_b']['run_path']:dict(path=Path(BY_ID['countcost0_b_snapshot']['run_path'])),
 BY_ID['fixed512_b']['run_path']:dict(path=Path(BY_ID['batch32_fixed512_b']['run_path'])),
 BY_ID['fixed1024_halflr_best130']['run_path']:dict(path=EX/'spatial_legacy_b_fixed_batch32_20261118/b_fixed1024/joint_s12'),
}
FAMILIES=[
 ('01_original_spatial','原版与空间读取系列',['baseline200','original','spatial_s1_140','spatial_s2_100','joint_s12_b103','old_countcost0_a_s2']),
 ('02_dynamic_count','动态 B 与 Count-only 系列',['countcost0_b_snapshot','dynamic_b','batch32_dynamic_b','count_only_max512','count_only_max1024']),
 ('03_fixed512','Fixed-512 系列',['legacy_fixed512_b137','density_score_fixed512_e98','batch32_fixed512_b','fixed512_b']),
 ('04_fixed1024','Fixed-1024 系列',['fixed1024_micro4_best164','fixed1024_halflr_best130']),
]
RUNS=[];FIGURES=[];MAPPING=[];LAYOUT=[]

def write_json(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def lineage(path):
    path=Path(path);src=reader.capture(path);lin=src['documents'].get('lineage.json',{})
    info=PARENTS.get(str(path),{})
    parent=info.get('path',lin.get('parent',lin.get('parent_run')))
    cross=info.get('cross',False)
    start=lin.get('starting_step',lin.get('start_step',0))
    parent_cut=lin.get('parent_step',0) if cross else start
    segs=[];offset=0
    if parent and parent_cut:
        segs=lineage(parent)
        parent_offset=segs[-1]['offset']
        absolute_cut=parent_offset+parent_cut
        trimmed=[]
        for s in segs:
            z={**s,'train':[r for r in s['train'] if r['step']+s['offset']<=absolute_cut],
               'validation':[r for r in s['validation'] if r['step']+s['offset']<=absolute_cut]}
            if z['train'] or z['validation']:trimmed.append(z)
        segs=trimmed
        offset=absolute_cut if cross else parent_offset
    segs.append({'source':src,'offset':offset,'start':start,'cross':cross,
                 'train':[r for r in src['series']['train'] if r['step']>=start],
                 'validation':[r for r in src['series']['validation'] if r['step']>=start]})
    return segs

def prepare():
    OUT.mkdir(exist_ok=True);(OUT/'data').mkdir(exist_ok=True);(OUT/'details').mkdir(exist_ok=True)
    # Reuse identical compressed snapshots on a layout-only rerun. The bytes
    # freshly read from each source must hash to the cached snapshot key.
    gzip_cache={}
    for p in (OUT/'data'/'sources').glob('*/events.jsonl.gz'):
        packed=p.read_bytes();gzip_cache[reader.sha(gzip.decompress(packed))]=packed
    def cached_compress(raw,mtime=0):
        h=reader.sha(raw)
        return gzip_cache[h] if h in gzip_cache else gzip.compress(raw,mtime=mtime)
    reader.gzip=SimpleNamespace(compress=cached_compress)
    seen={}
    for row in DATA['training']:
        seen.setdefault(row['run_path'],[]).append(row)
    assert len(seen)==17
    for index,(path,selected) in enumerate(seen.items(),1):
        segs=lineage(path);src=segs[-1]['source'];docs=src['documents'];co=docs['completion.json'];cfg=docs['config.json']
        assert co['status']=='completed' and co['next_batch']==0
        assert co['step']==co['full_epochs_completed']*SPE
        vals=src['series']['validation'];best=min(vals,key=lambda r:r['full_image_mse'])
        assert math.isclose(best['full_image_mse'],co['best_val_mse'],abs_tol=1e-12),(path,'minimum vs receipt')
        assert vals[-1]['step']==co['step']
        assert math.isclose(vals[-1]['full_image_mse'],co['last_validation']['full_image_mse'],abs_tol=1e-12)
        offset=segs[-1]['offset'];fixed=cfg.get('fixed_gaussians') or (512 if not cfg.get('model_stage') else None)
        for row in selected:
            v=next(r for r in vals if r['step']==row['checkpoint_step'])
            assert abs(v['full_image_mse']-row['validation_mse_evaluated_checkpoint'])<1e-12
            MAPPING.append({'run_id':f'R{index:02d}','model_id':row['model_id'],'model_name':row['model_name'],
                            'checkpoint_step':row['checkpoint_step'],'local_epoch':row['checkpoint_step']/SPE,
                            'plot_lineage_epoch':(row['checkpoint_step']+offset)/SPE,'validation_mse':v['full_image_mse'],
                            'final_run_epoch':co['full_epochs_completed'],'run_path':path})
        name=selected[0]['model_name']
        if len(selected)>1:
            name={'original_75to200_snapshot':'原版75→200','countcost0_b_halflr_snapshot':'Dynamic B · 半LR分支',
                  'legacy_fixed512_b137':'Fixed512 B · 4×8'}[selected[0]['model_id']]
        else:
            for end in ['·最终最佳','·半LR最佳','·4×8最佳','末轮']:
                if name.endswith(end) and end=='末轮':name=name[:-2]
        r=dict(id=f'R{index:02d}',name=name,selected=selected,path=path,segments=segs,source=src,config=cfg,completion=co,
               best=best,offset=offset,end=(co['step']+offset)/SPE,fixed=fixed)
        RUNS.append(r)
        fields=['source_key','source_stage','source_step','stage_epoch','lineage_epoch','train_mse','full_image_mse','learning_rate',
                'expected_count','generated_count_mean','sampled_count_mean','masked_mse','visible_mse','policy_loss']
        for typ in ['train','validation']:
            with (OUT/'data'/f'{r["id"]}_{typ}.csv').open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                for s in segs:
                    for e in s[typ]:
                        v={k:e.get(k) for k in fields};v.update(source_key=s['source']['key'],source_stage=s['source']['documents']['config.json'].get('model_stage','original'),
                            source_step=e['step'],stage_epoch=e['step']/SPE,lineage_epoch=(e['step']+s['offset'])/SPE)
                        v['learning_rate']=e.get('learning_rate',s['source']['documents']['config.json']['lr']);w.writerow(v)
        print('Captured',r['id'],name,len(src['series']['train']),len(vals),'selected',[x['checkpoint_step'] for x in selected],flush=True)
    assert len(MAPPING)==20
    valnames=[v['documents']['validation_filenames.json'] for v in reader.SOURCES.values()]
    assert all(v==valnames[0] for v in valnames)
    write_json('checkpoint_mapping.json',MAPPING)
    with (OUT/'checkpoint_mapping.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(MAPPING[0]));w.writeheader();w.writerows(MAPPING)
    summaries=[]
    for r in RUNS:
        summaries.append({'run_id':r['id'],'name':r['name'],'selected_model_ids':[s['model_id'] for s in r['selected']],
                          'best_step':r['best']['step'],'best_local_epoch':r['best']['step']/SPE,'best_validation_mse':r['best']['full_image_mse'],
                          'final_epoch':r['completion']['full_epochs_completed'],'final_validation_mse':r['completion']['last_validation']['full_image_mse'],
                          'lineage_axis_end_epoch':r['end'],'epoch_offset':r['offset']/SPE,
                          'physical_batch':r['config']['batch_size'],'accumulation':r['config'].get('gradient_accumulation',1),
                          'lr_schedule':r['selected'][0]['learning_rate_schedule'],'run_path':r['path'],
                          'source_dirs':[s['source']['path'] for s in r['segments']]})
    write_json('summary.json',summaries)

def setup():
    reader.styling();plt.rcParams.update({'font.size':10,'axes.titlesize':12,'pdf.compression':6})

def style(ax,ylabel='整图 RGB MSE ↓',xlabel=True):
    if xlabel:ax.set_xlabel('权重谱系累计 epoch')
    ax.set_ylabel(ylabel);ax.grid(alpha=.2,linewidth=.65);ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(6))

def smooth(rows,field,offset):
    x=np.asarray([(r['step']+offset)/SPE for r in rows]);y=np.asarray([r[field] for r in rows])
    starts=np.searchsorted(x,x-WINDOW,side='left');cs=np.r_[0.,np.cumsum(y)]
    return x,(cs[1:]-cs[starts])/(np.arange(len(y))+1-starts)

def positions(run):
    out=[]
    for i,s in enumerate(run['segments']):
        if i:out.append((s['start']+s['offset'])/SPE)
        included_end=max(e['step'] for e in s['train']+s['validation'])
        out += [(st+s['offset'])/SPE for st in s['source']['resumes'] if s['start']<=st<=included_end and (st+s['offset'])/SPE<run['end']]
    return sorted(set(x for x in out if x>0))

def marks(ax,r,loss=True):
    for x in positions(r):ax.axvline(x,color='#9AA6B3',lw=.8,ls='--',zorder=0)
    ax.axvline(r['end'],color='#B64747',lw=1,ls=':',zorder=1)
    if loss:
        bx=(r['best']['step']+r['offset'])/SPE
        ax.scatter([bx],[r['best']['full_image_mse']],marker='*',s=110,color='#17865B',edgecolor='white',linewidth=.5,zorder=8)
        for s in r['selected']:
            ax.scatter([(s['checkpoint_step']+r['offset'])/SPE],[s['validation_mse_evaluated_checkpoint']],marker='s',s=100,
                       facecolor='none',edgecolor='#E07720',linewidth=1.7,zorder=9)

def limits_log(ax,low,high):
    ax.set_yscale('log');ax.set_ylim(max(.001,low*.90),high*1.12)
    ticks=[v for v in [.002,.003,.004,.005,.006,.008,.01,.02,.05,.1,.2,.5,1.] if low*.85<=v<=high*1.15]
    if len(ticks)>7:ticks=[v for v in [.003,.005,.01,.02,.05,.1,.2,.5,1.] if low*.85<=v<=high*1.15]
    ax.set_yticks(ticks);ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'));ax.yaxis.set_minor_formatter(NullFormatter())

def lossplot(ax,r,late=False):
    start=max(0,r['end']-35) if late else 0
    if late and len(r['segments'])>1:
        last=r['segments'][-1];boundary=(last['start']+last['offset'])/SPE
        start=max(0,min(start,boundary-2))
    shown=[]
    for i,s in enumerate(r['segments']):
        train=s['train'];vals=s['validation'];off=s['offset'];parent=i<len(r['segments'])-1
        if train:
            x=np.array([(v['step']+off)/SPE for v in train]);y=np.array([v['train_mse'] for v in train]);
            ax.plot(x,y,color='#8290A0',lw=.45,alpha=.22,rasterized=True)
            xx,yy=smooth(train,'train_mse',off);ax.plot(xx,yy,color='#354A5F',lw=1,alpha=.85)
            shown.extend(y[x>=start])
        if vals:
            x=np.array([(v['step']+off)/SPE for v in vals]);y=np.array([v['full_image_mse'] for v in vals])
            ax.plot(x,y,color='#2877B8',lw=.95,ls='--' if parent else '-',marker='o',ms=1.4,alpha=.5 if parent else .9)
            shown.extend(y[x>=start])
    ax.set_xlim(start,r['end']+max(1,r['end']*.015))
    lo=min(shown);hi=max(shown)
    if not late:limits_log(ax,lo,hi)
    else:
        pad=max(.00012,(hi-lo)*.08);ax.set_ylim(max(0,lo-pad),hi+pad)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.4f}'))
    marks(ax,r);style(ax)

def legend(fig,y):
    hs=[Line2D([],[],color='#8290A0',alpha=.4,label='训练原始记录'),Line2D([],[],color='#354A5F',label='训练滑动均值（0.2轮）'),
        Line2D([],[],color='#2877B8',marker='o',ms=3,label='验证原始点'),Line2D([],[],color='#2877B8',ls='--',alpha=.5,label='继承的父训练段'),
        Line2D([],[],ls='',marker='s',mfc='none',mec='#E07720',mew=1.6,ms=8,label='用于下游评估的权重'),
        Line2D([],[],ls='',marker='*',color='#17865B',ms=11,label='本次训练验证最低点'),
        Line2D([],[],color='#9AA6B3',ls='--',label='恢复 / 续训 / 阶段迁移'),Line2D([],[],color='#B64747',ls=':',label='训练结束')]
    fig.legend(handles=hs,loc='upper left',bbox_to_anchor=(.045,y),ncol=4,frameon=False,fontsize=9)

def heading(fig,title,subtitle,legend_y=.91):
    height=fig.get_size_inches()[1]
    fig.text(.055,1-.25/height,title,fontsize=20,weight='bold',va='top')
    fig.text(.055,1-.72/height,subtitle,fontsize=10,va='top',color='#526479')
    if legend_y:legend(fig,legend_y)

def savefig(fig,name,pdf):
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for lg in fig.legends:
        box=lg.get_window_extent(renderer)
        for ax in fig.axes:
            assert not box.overlaps(ax.get_window_extent(renderer)),(name,'legend covers axes')
            for title in [ax.title,ax._left_title,ax._right_title]:
                if title.get_text():assert not box.overlaps(title.get_window_extent(renderer)),(name,'legend covers title')
    for note in fig.texts:
        for ax in fig.axes:
            if ax.get_visible():assert not note.get_window_extent(renderer).overlaps(ax.get_tightbbox(renderer)),(name,'figure text overlaps axes',note.get_text()[:100])
    fig.savefig(OUT/(name+'.png'),dpi=155)
    fig.savefig(OUT/(name+'.pdf'))
    pdf.savefig(fig);FIGURES.append(name);LAYOUT.append({'figure':name,'legend_axes_overlap':False});plt.close(fig)

def getrun(mid):return next(r for r in RUNS if any(s['model_id']==mid for s in r['selected']))

def overview(family,pdf):
    name,title,ids=family;rs=[getrun(i) for i in ids];nr=math.ceil(len(rs)/2)
    height=3.6*nr+3.1
    fig,axs=plt.subplots(nr,2,figsize=(15.8,height),squeeze=False)
    top=1-2.65/height;bottom=.90/height
    fig.subplots_adjust(left=.07,right=.975,top=top,bottom=bottom,hspace=.60,wspace=.23)
    heading(fig,title+' · 完整训练曲线','灰：训练原始记录与短窗均值；蓝：未平滑验证。橙框对应上表权重，绿星是验证最低点。',legend_y=1-1.15/height)
    for ax,r in zip(axs.flat,rs):
        lossplot(ax,r)
        ax.set_title(r['id']+'  '+r['name'],loc='left',weight='bold',fontsize=12,pad=31)
        selected=' / '.join(f"{s['checkpoint_step']/SPE:.2f}" for s in r['selected'])
        cfg=r['config'];note=f"batch {cfg['batch_size']}×{cfg.get('gradient_accumulation',1)}；评估权重本段 e{selected}；本段结束 e{r['completion']['full_epochs_completed']}"
        ax.text(0,1.035,note,transform=ax.transAxes,fontsize=9,color='#526479')
    for ax in list(axs.flat)[len(rs):]:ax.set_visible(False)
    fig.text(.055,.11/height,'全程使用对数纵轴。跨阶段只拼接实际继承的父权重历史；同一训练的多份下游快照共用一条曲线。',fontsize=9,color='#526479')
    savefig(fig,name,pdf)

def compare(pdfs):
    fig,axs=plt.subplots(2,2,figsize=(16.6,11.6));fig.subplots_adjust(left=.065,right=.975,top=.865,bottom=.075,hspace=.45,wspace=.23)
    heading(fig,'17 条训练 · 验证曲线分组对照','使用每一条实际验证记录；各阶段分别绘制。星号=本段最低点，橙色空心方框=下游权重。',legend_y=None)
    colors=['#2460A7','#00856D','#BD6525','#8553A4','#BE486E','#596A7B']
    for ax,(_,title,ids) in zip(axs.flat,FAMILIES):
        ax.set_title(title,loc='left',weight='bold')
        low=math.inf;high=0
        for color,mid in zip(colors,ids):
            r=getrun(mid)
            for i,s in enumerate(r['segments']):
                vals=s['validation'];x=[(e['step']+s['offset'])/SPE for e in vals];y=[e['full_image_mse'] for e in vals]
                if not y:continue
                low=min(low,min(y));high=max(high,max(y))
                ax.plot(x,y,color=color,lw=.85,alpha=.75,ls='--' if i<len(r['segments'])-1 else '-',label=r['id']+' '+r['name'] if i==len(r['segments'])-1 else None)
            ax.scatter([(r['best']['step']+r['offset'])/SPE],[r['best']['full_image_mse']],marker='*',s=75,color=color,edgecolor='white',linewidth=.4,zorder=5)
            for s in r['selected']:ax.scatter([(s['checkpoint_step']+r['offset'])/SPE],[s['validation_mse_evaluated_checkpoint']],marker='s',facecolor='none',edgecolor='#E07720',s=55,linewidth=1,zorder=6)
        limits_log(ax,low,high);style(ax,'验证整图 MSE ↓');ax.legend(fontsize=8,frameon=False,loc='upper right')
    fig.text(.055,.02,'同一256张验证子集；预训练配置及预算不同。该图比较已有训练，不构成严格结构消融。',fontsize=9,color='#526479')
    savefig(fig,'05_validation_comparison',pdfs)

def details(r,pdf):
    fig,axs=plt.subplots(2,2,figsize=(15.8,10.8));fig.subplots_adjust(left=.075,right=.97,top=.745,bottom=.10,hspace=.43,wspace=.24)
    row=r['selected'][0];cfg=r['config']
    note=f"batch {cfg['batch_size']}×{cfg.get('gradient_accumulation',1)}=32；{row['learning_rate_schedule']}；验证256张；seed44 / BF16"
    heading(fig,r['id']+'  '+r['name'],note,legend_y=.905)
    picks='；'.join(f"{s['model_id']}: step {s['checkpoint_step']:,}, MSE {s['validation_mse_evaluated_checkpoint']:.8f}" for s in r['selected'])
    fig.text(.055,.815,'下游权重：'+picks,fontsize=9.1,color='#9E561B')
    if r['offset']:
        fig.text(.055,.787,f"跨阶段横轴：继承父权重 {r['offset']/SPE:.3f} 轮 + 当前阶段 step/5087；当前阶段实际完成 {r['completion']['full_epochs_completed']} 轮。",fontsize=9,color='#526479')
    lossplot(axs[0,0],r);axs[0,0].set_title('完整训练 / 验证（对数纵轴）')
    lossplot(axs[0,1],r,True);axs[0,1].set_title('后期 / 分支局部（线性纵轴）')
    for s in r['segments']:
        tr=s['train'];va=s['validation'];off=s['offset'];cf=s['source']['documents']['config.json']
        vx=[(e['step']+off)/SPE for e in va];tx=[(e['step']+off)/SPE for e in tr]
        fixed=cf.get('fixed_gaussians') or (512 if not cf.get('model_stage') else None)
        vc=[e.get('generated_count_mean',fixed) for e in va]
        if tr and 'expected_count' in tr[0]:axs[1,0].plot(tx,[e['expected_count'] for e in tr],color='#8C9BA9',alpha=.35,lw=.55,rasterized=True)
        axs[1,0].plot(vx,vc,color='#2877B8',lw=1.2)
        axs[1,1].plot(tx,[e.get('learning_rate',cf['lr']) for e in tr],color='#77509C',lw=1.2)
    axs[1,0].set_title('高斯数：蓝=验证生成数；灰=训练期望')
    style(axs[1,0],'每图高斯数');axs[1,1].set_title('实际学习率');style(axs[1,1],'Learning rate')
    axs[1,1].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    for ax in axs[1]:marks(ax,r,loss=False);ax.set_xlim(0,r['end']*1.015)
    if r['fixed']:axs[1,0].set_ylim(r['fixed']*.94,r['fixed']*1.06)
    best=r['best'];end=r['completion']['full_epochs_completed'];last=r['completion']['last_validation']['full_image_mse']
    fig.text(.055,.045,f"本段最低验证 MSE {best['full_image_mse']:.8f} @ e{best['step']/SPE:.3f}；末轮 MSE {last:.8f} @ e{end}。训练原始记录为日志区间均值。",fontsize=9.5,color='#526479')
    savefig(fig,'details/'+r['id'],pdf)

def verify_and_report():
    pdf_path=OUT/'all_17_training_curves.pdf';doc=fitz.open(pdf_path);assert len(doc)==22
    previews=[];pages=[]
    for i,page in enumerate(doc):
        text=page.get_text();assert len(text)>100
        overflow=[]
        for b in page.get_text('dict')['blocks']:
            for line in b.get('lines',[]):
                for span in line['spans']:
                    x0,y0,x1,y1=span['bbox']
                    if x0< -1 or y0< -1 or x1>page.rect.width+1 or y1>page.rect.height+1:overflow.append(span['text'])
        assert not overflow,(i+1,overflow)
        pix=page.get_pixmap(matrix=fitz.Matrix(.55,.55),alpha=False);im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
        tile=Image.new('RGB',(500,370),'#EDF1F5');thumb=ImageOps.contain(im,(480,335));tile.paste(thumb,((500-thumb.width)//2,8));ImageDraw.Draw(tile).text((12,348),f'Page {i+1}',fill='#233348');previews.append(tile)
        pages.append({'page':i+1,'text_chars':len(text),'text_within_page':True})
    contact=Image.new('RGB',(500*3,370*math.ceil(len(previews)/3)),'white')
    for i,p in enumerate(previews):contact.paste(p,((i%3)*500,(i//3)*370))
    contact.save(OUT/'contact_sheet.png')
    for f in FIGURES:
        with Image.open(OUT/(f+'.png')) as im:im.verify()
    pdf_text=' '.join(p.get_text() for p in doc)
    assert all(f"{m['checkpoint_step']:,}" in pdf_text for m in MAPPING)
    sources=[]
    for s in reader.SOURCES.values():
        for p,h in s['sha256'].items():assert reader.sha(Path(p).read_bytes())==h,('source_changed',p)
        log=gzip.decompress((Path(s['dest'])/'events.jsonl.gz').read_bytes());assert reader.sha(log)==s['sha256'][str(Path(s['path'])/'events.jsonl')]
        sources.append({k:v for k,v in s.items() if k not in ['series','documents']})
    write_json('source_audit.json',sources)
    verification={'status':'passed','date_utc':STAMP,'training_runs':17,'downstream_checkpoints':20,'pdf_pages':len(doc),'source_directories':len(sources),
                  'unique_source_train_points':sum(len(s['series']['train']) for s in reader.SOURCES.values()),
                  'unique_source_validation_points':sum(len(s['series']['validation']) for s in reader.SOURCES.values()),
                  'selected_steps_and_mse_match_comparison_table':True,'best_and_terminal_match_receipts':True,'raw_validation_unsmoothed':True,
                  'training_smoothing_window_epochs':WINDOW,'source_files_unchanged':True,'compressed_source_logs_verified':True,
                  'parent_prefix_only':True,'same_256_validation_samples':True,'training_processes_modified':False,'checkpoints_loaded':False,
                  'page_checks':pages,'layout_checks':LAYOUT}
    verification['all_20_checkpoint_steps_present_in_pdf']=True
    verification['figure_sha256']={name+ext:reader.sha((OUT/(name+ext)).read_bytes()) for name in FIGURES for ext in ['.png','.pdf']}
    verification['combined_pdf_sha256']=reader.sha(pdf_path.read_bytes())
    write_json('verification.json',verification)
    html=['<!doctype html><meta charset="utf-8"><title>GMAE全部训练曲线</title><style>body{font:16px/1.7 system-ui,sans-serif;max-width:1500px;margin:30px auto;padding:0 20px;color:#24364b}img{width:100%;height:auto;border:1px solid #dce3ea}a{color:#17618d}details{margin:18px 0}summary{cursor:pointer;font-size:19px}</style>',
          '<h1>20份下游权重对应的17条训练曲线</h1><p>2026-11-25 UTC · 仅从日志生成，未重新训练。灰线=训练原始记录，深灰=最近0.2轮滑动均值，蓝线=未平滑验证，橙框=用于下游评估的权重，绿星=本段验证最低点。</p>',
          '<p><a href="all_17_training_curves.pdf">下载完整22页PDF</a> · <a href="checkpoint_mapping.csv">权重与曲线对应表</a> · <a href="training_curves_and_data.zip">下载曲线与原始数据</a></p>',
          '<p>跨阶段横轴按实际继承的父权重轮数加当前阶段轮数计数；父训练未被继承的后续更新不拼入。首图含原版、S1、S2、Joint B、count_cost=0的A-S2。</p>']
    for name,title,ids in FAMILIES:html += ['<h2>'+title+'</h2>',f'<img src="{name}.png">']
    html += ['<h2>分组验证对照</h2><img src="05_validation_comparison.png"><h2>逐条细节</h2>']
    for r in RUNS:
        html += [f'<details><summary>{r["id"]} · {r["name"]}</summary><p>'+ '；'.join(s['model_id'] for s in r['selected'])+f'</p><img src="details/{r["id"]}.png"></details>']
    (OUT/'index.html').write_text('\n'.join(html))
    rows=['# 上表全部模型的预训练曲线','',f'{STAMP}。20份下游权重，17条独立训练。','',
          '- all_17_training_curves.pdf：22页；4组总览、1页分组验证对照、17页单训练详情。',
          '- index.html：离线浏览所有曲线；details/：逐条PNG/PDF。',
          '- checkpoint_mapping.csv：20份下游权重的step、本阶段epoch、绘图横轴epoch、MSE及训练路径。',
          '- data/：34份训练/验证CSV；data/sources/：原始events.jsonl.gz、配置和完成回执。','',
          '训练原始线是日志记录的区间均值，深灰线是各来源段分别计算的最近0.2轮滑动均值；验证不平滑。全程图用对数纵轴，逐条详情另给线性纵轴的后期放大。','',
          '橙框标出实际用于下游评估的权重，绿星为本次训练的最低验证MSE。两者重叠时显示橙框套绿星。六模型解码器使用末轮last.pt，不能以最低验证点替换这些评估权重。','',
          '同状态续训保留累计step。跨阶段迁移以继承父权重的step/5087作为横轴前缀：Spatial S2为47.57轮S1前缀+S2阶段；A-S2 count_cost=0为18轮S1前缀+S2阶段。该横轴表示权重谱系，不是所有试跑消耗的总epoch。父训练剩余未继承的更新不拼入。','',
          '图中训练与验证设置、采样和dropout可能不同；训练MSE低于验证MSE不单独证明过拟合。现有模型训练预算不一致，曲线不能构成等预算的因果对照。','',
          '|曲线|模型|下游权重step|最低验证MSE|本段最终epoch|','|---|---|---|---:|---:|']
    for r in RUNS:rows.append(f"|{r['id']}|{r['name']}|{' / '.join(str(s['checkpoint_step']) for s in r['selected'])}|{r['best']['full_image_mse']:.8f}|{r['completion']['full_epochs_completed']}|")
    (OUT/'README_ZH.md').write_text('\n'.join(rows)+'\n')
    with zipfile.ZipFile(OUT/'training_curves_and_data.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and p.suffix not in ['.zip','.pyc'] and '__pycache__' not in p.parts:z.write(p,p.relative_to(OUT))
    with zipfile.ZipFile(OUT/'training_curves_and_data.zip') as z:assert z.testzip() is None
    print('VERIFIED',pdf_path,flush=True)

def main():
    prepare();setup()
    with PdfPages(OUT/'all_17_training_curves.pdf') as pdf:
        for family in FAMILIES:overview(family,pdf);print('Plotted',family[0],flush=True)
        compare(pdf)
        for r in RUNS:details(r,pdf);print('Plotted detail',r['id'],flush=True)
    verify_and_report()

if __name__=='__main__':main()

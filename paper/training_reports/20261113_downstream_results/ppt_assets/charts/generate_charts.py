from pathlib import Path
import csv
import json
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path('/personal_fast_storage/GMAE/paper/training_reports/20261113_downstream_results')
OUT = ROOT/'ppt_assets/charts'
BASE = Path('/projects/xts0030/public/cxx/planned_tasks')
EXT = json.loads((BASE/'gmae_downstream_extended_20261113/run/results_summary.json').read_text())
INI = json.loads((BASE/'gmae_downstream_celeba_20261112/run/results_summary.json').read_text())
FONT = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
font_manager.fontManager.addfont(FONT)
FAMILY = font_manager.FontProperties(fname=FONT).get_name()
COLORS = ['#2563A6','#D88328','#188977']
TEXT = '#142B43'
MODELS = ['baseline200','spatial_s1_140','spatial_s2_100']
LABELS = ['原版 GMAE','空间 S1','空间 S2']
CONDS = ['clean','mask25','mask50','mask75','mask90']
MASKS = [0,25,50,75,90]
plt.rcParams.update({'font.family':['DejaVu Sans',FAMILY],'font.size':17,'axes.labelsize':18,'axes.titlesize':19,
                     'axes.edgecolor':'#AAB8C6','axes.labelcolor':TEXT,'text.color':TEXT,'xtick.color':TEXT,
                     'ytick.color':TEXT,'axes.spines.right':False,'axes.spines.top':False,
                     'legend.frameon':False,'figure.facecolor':'white','axes.facecolor':'white',
                     'axes.unicode_minus':False,'pdf.fonttype':42})
manifest = []

def group(model, task, recipe='linear_clean100', condition='clean', initial=False):
    return next(g for g in (INI if initial else EXT)['groups'] if g['model']==model and g['task']==task
                and g['condition']==condition and (g['fraction']==1.0 if initial else g['recipe']==recipe))

def val(model, task, key, recipe='linear_clean100', condition='clean', initial=False):
    return group(model,task,recipe,condition,initial)['metrics'][key]['mean']*100

def base(ax):
    ax.grid(axis='y',alpha=.22,color='#9BAEC0'); ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=9)

def save(fig,name,note):
    fig.savefig(OUT/(name+'.png'),dpi=240,bbox_inches='tight',pad_inches=.16)
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
    manifest.append({'name':name,'png':str(OUT/(name+'.png')),'pdf':str(OUT/(name+'.pdf')),'note':note})

recipes=['linear_clean1','linear_clean10','linear_clean100','mlp_clean100']
xticks=['线性头 · 1%标签','线性头 · 10%标签','线性头 · 100%标签','MLP · 100%标签']
for task,key,name in [('attributes','macro_ap','attr_clean_bars'),('landmarks','nme','landmark_clean_bars')]:
    fig,ax=plt.subplots(figsize=(12.6,5.2),layout='constrained')
    for i,(m,c,l) in enumerate(zip(MODELS,COLORS,LABELS)):
        gs=[group(m,task,r) for r in recipes]
        y=[g['metrics'][key]['mean']*100 for g in gs]
        sd=[g['metrics'][key]['sd']*100 for g in gs]
        x=np.arange(4)+(i-1)*.255
        ax.bar(x,y,width=.235,color=c,label=l,yerr=sd,capsize=3,error_kw={'linewidth':1.2,'ecolor':TEXT})
        for xx,yy in zip(x,y): ax.text(xx,yy+(.8 if task=='attributes' else .13),f'{yy:.2f}',ha='center',va='bottom',fontsize=14)
    ax.set_xticks(np.arange(4),xticks,fontsize=15)
    ax.set_ylabel('属性 macro AP（%）↑' if task=='attributes' else '定位 NME（%）↓')
    if task=='attributes': ax.set_ylim(0,82); ax.legend(loc='upper left',ncols=3,fontsize=16)
    else:
        ax.set_ylim(0,10.1)
        ax.axhline(8.7107,ls='--',lw=1.5,color='#7A8792')
        ax.text(3.37,8.86,'训练均值基线 8.71%',ha='right',fontsize=15,color='#6D7F90')
        ax.legend(loc='upper left',ncols=3,fontsize=16)
    base(ax)
    save(fig,name,'完整测试图；下游三种子均值及样本SD，非预训练多种子。')

for task,key,name in [('attributes','macro_ap','attr_occlusion'),('landmarks','nme','landmark_occlusion')]:
    fig,ax=plt.subplots(figsize=(12.6,5.2),layout='constrained')
    for m,c,l in zip(MODELS,COLORS,LABELS):
        y=[val(m,task,key,condition=cond) for cond in CONDS]
        ax.plot(MASKS,y,'o-',color=c,lw=3.0,markersize=8,label=l)
        ax.annotate(f'{y[-1]:.2f}',(90,y[-1]),xytext=(8,0 if m!='spatial_s2_100' else -11),textcoords='offset points',fontsize=15,color=c)
    ax.set_xticks(MASKS); ax.set_xlim(-3,101)
    ax.set_xlabel('测试图像遮挡比例（%）')
    ax.set_ylabel('属性 macro AP（%）↑' if task=='attributes' else '定位 NME（%）↓')
    ax.set_ylim((38,75) if task=='attributes' else (2.5,11))
    if task=='landmarks':
        ax.axhline(8.7107,ls='--',color='#7A8792',lw=1.4)
        ax.text(1,8.9,'训练均值基线 8.71%',fontsize=14,color='#6D7F90')
    ax.legend(loc='lower left' if task=='attributes' else 'upper left',ncols=3,fontsize=16)
    base(ax)
    save(fig,name,'100%标签，完整输入训练的线性头；固定随机patch缺失，隐藏patch不进入encoder。')

fig,axs=plt.subplots(1,3,figsize=(13.4,4.9),layout='constrained',sharey=True)
for ax,m,c,l in zip(axs,MODELS,COLORS,LABELS):
    for recipe,ls,label in [('linear_clean100','-','线性头'),('mlp_clean100','--','MLP')]:
        y=[val(m,'landmarks','nme',recipe,cond) for cond in CONDS]
        ax.plot(MASKS,y,marker='o',ls=ls,color=c,lw=2.7,markersize=6,label=label)
        ax.annotate(f'{y[-1]:.2f}',(90,y[-1]),xytext=(-2,-14 if recipe=='linear_clean100' else 12),textcoords='offset points',ha='right',color=c,fontsize=14)
    ax.axhline(8.7107,color='#8392A0',ls=':',lw=1.6,label='训练均值基线')
    ax.set_title(l,color=c,pad=12)
    ax.set_xticks([0,50,90]);ax.set_xlim(-3,96);ax.set_ylim(0,15.6)
    ax.set_xlabel('遮挡比例（%）'); base(ax)
axs[0].set_ylabel('定位 NME（%）↓')
axs[1].legend(loc='upper left',fontsize=13)
save(fig,'mlp_vs_linear_occlusion','同模型全量标签；完整图训练，干净验证集选优。90%遮挡下三模型MLP均劣于训练均值基线。')

fig,axs=plt.subplots(1,2,figsize=(13.4,5.2),layout='constrained')
train_recipes=['linear_clean100','linear_mask50_100','linear_mask75_100']
train_labels=['完整图训练','50%遮挡训练','75%遮挡训练']
for ax,task,key in zip(axs,['attributes','landmarks'],['macro_ap','nme']):
    for r,l,c in zip(train_recipes,train_labels,['#8A9BAA','#609FD4','#2563A6']):
        y=[val('baseline200',task,key,r,cond) for cond in CONDS]
        ax.plot(MASKS,y,'o-',lw=2.8,color=c,markersize=6,label=l)
        ax.annotate(f'{y[-1]:.2f}',(90,y[-1]),xytext=(7,0),textcoords='offset points',ha='left',va='center',fontsize=13,color=c)
    ax.set_xticks(MASKS);ax.set_xlim(-3,105);ax.set_xlabel('测试遮挡比例（%）')
    ax.set_ylabel('属性 macro AP（%）↑' if task=='attributes' else '定位 NME（%）↓')
    ax.set_ylim((44,74) if task=='attributes' else (3.1,9.0));base(ax)
    if task=='attributes':ax.legend(loc='lower left',fontsize=14)
save(fig,'mask_training_tradeoff','原版GMAE、100%标签线性头；三个训练输入条件。遮挡缓存固定，不逐epoch重采样。')

fig,ax=plt.subplots(figsize=(12.6,5.2),layout='constrained')
for m,c,l in zip(MODELS,COLORS,LABELS):
    y=[next(r for r in EXT['retrieval'] if r['model']==m and r['condition']==cond)['metrics']['recall_at_1']*100 for cond in CONDS[1:]]
    ax.plot(MASKS[1:],y,'o-',color=c,lw=3,markersize=8,label=l)
    ax.annotate(f'{y[-1]:.3f}%',(90,y[-1]),xytext=(9,0),textcoords='offset points',color=c,fontsize=16,va='center')
ax.set_xticks(MASKS[1:]);ax.set_xlim(22,109);ax.set_ylim(72,103)
ax.set_xlabel('查询图像遮挡比例（%）');ax.set_ylabel('同图检索 Recall@1（%）↑')
ax.legend(loc='lower left',fontsize=16,ncols=3);base(ax)
save(fig,'retrieval_r1','19,962张完整test图作gallery，遮挡版本作query，每query唯一同图正例；不是身份识别，无三seed SD。')

rawattrs=list(csv.DictReader((ROOT/'all_per_attribute_results.csv').open(encoding='utf-8-sig')))
attrs=list(dict.fromkeys(r['attribute'] for r in rawattrs if r['suite']=='extended'))
means=[]
for a in attrs:
    means.append([statistics.mean(float(r['ap'])*100 for r in rawattrs if r['suite']=='extended' and r['recipe']=='linear_clean100' and r['condition']=='clean' and r['model']==m and r['attribute']==a) for m in MODELS])
fig,axs=plt.subplots(1,2,figsize=(13.4,7.4),layout='constrained')
for ax,start in zip(axs,[0,20]):
    block=np.asarray(means[start:start+20])
    ax.imshow(block,cmap='Blues',vmin=0,vmax=100,aspect='auto')
    ax.set_xticks(range(3),['原版','S1','S2'],fontsize=14)
    ax.xaxis.tick_top();ax.tick_params(length=0,pad=8)
    ax.set_yticks(range(20),[a.replace('_',' ') for a in attrs[start:start+20]],fontsize=12)
    for i in range(20):
        for j in range(3):
            ax.text(j,i,f'{block[i,j]:.1f}',ha='center',va='center',fontsize=12,color='white' if block[i,j]>65 else TEXT)
    for sp in ax.spines.values(): sp.set_visible(False)
save(fig,'attr40_heatmap','完整输入、100%标签线性头，40属性AP×100，先逐seed评价再取均值。原版全部40项AP高于S1与S2。')

fig,ax=plt.subplots(figsize=(12.6,5.2),layout='constrained')
for i,(m,c,l) in enumerate(zip(MODELS,COLORS,LABELS)):
    y=[val(m,'landmarks','nme',initial=True),val(m,'landmarks','nme')]
    x=np.array([0,1])+(i-1)*.25
    ax.bar(x,y,width=.23,color=c,label=l)
    for xx,yy in zip(x,y):ax.text(xx,yy+.45,f'{yy:.2f}',ha='center',fontsize=16)
ax.axhline(8.7107,ls='--',lw=1.8,color='#7A8792')
ax.text(1.39,9.05,'训练均值基线 8.71%',ha='right',color='#6D7F90',fontsize=15)
ax.set_xticks([0,1],['首轮：lr=1e-3，随机初始化','扩展轮：lr=1e-4，均值初始化'],fontsize=16)
ax.set_ylabel('完整输入定位 NME（%）↓');ax.set_ylim(0,25.5)
ax.legend(ncols=3,loc='upper right',fontsize=16);base(ax)
save(fig,'initial_vs_extended_landmarks','全量标签线性头；新旧轮还改变训练预算50→200轮及patience10→30，不能把改善单独归因于训练轮数。')

rows=list(csv.DictReader((ROOT/'all_per_seed_results.csv').open(encoding='utf-8-sig')))
fig,ax=plt.subplots(figsize=(12.6,5.2),layout='constrained')
for ri,r in enumerate(['linear_clean100','mlp_clean100']):
    for mi,(m,c,l) in enumerate(zip(MODELS,COLORS,LABELS)):
        selected=[row for row in rows if row['suite']=='extended' and row['task']=='attributes' and row['model']==m and row['recipe']==r and row['condition']=='clean']
        ys=[float(next(x for x in selected if int(x['seed'])==s)['macro_ap'])*100 for s in [17,44,203]]
        xx=ri*4+mi
        ax.scatter([xx-.13,xx,xx+.13],ys,s=90,color=c,zorder=3,label=l if ri==0 else None)
        ax.plot([xx-.25,xx+.25],[statistics.mean(ys)]*2,color=c,lw=2)
        ax.text(xx,statistics.mean(ys)+.65,f'{statistics.mean(ys):.3f} ± {statistics.stdev(ys):.3f}',ha='center',fontsize=13,color=c)
ax.set_xticks([0,1,2,4,5,6],[l+'\n线性头' for l in LABELS]+[l+'\nMLP' for l in LABELS],fontsize=15)
ax.set_ylabel('完整输入属性 macro AP（%）↑');ax.set_ylim(56,74)
base(ax)
save(fig,'attr_seed_scatter','每组3点分别为seed17/44/203；短横线为均值，标签为均值±样本SD。预训练seed固定44。')

(OUT/'manifest.json').write_text(json.dumps({'font':FONT,'colors':dict(zip(MODELS,COLORS)),'charts':manifest},ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'generated':len(manifest),'directory':str(OUT),'charts':[x['name'] for x in manifest]},ensure_ascii=False))

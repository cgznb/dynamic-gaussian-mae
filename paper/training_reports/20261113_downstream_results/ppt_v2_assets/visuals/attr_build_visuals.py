from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

OUT=Path(__file__).resolve().parent
RUN=Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_extended_20261113/run')
DATA=Path('/projects/xts0030/public/cxx/gaussian_mae/celeba')
MODELS=['baseline200','spatial_s1_140','spatial_s2_100']
LABELS=['原版 GMAE','空间 S1','空间 S2']
COLORS=['#2563A6','#D88328','#188977']
INK='#142B43';MUTED='#63758A';PANEL='#F2F5F9';GOOD='#DDEFE7';BAD='#F9DED9'
FONT='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'font.size':15,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
ATTRS=['Smiling','Eyeglasses','Bangs','Mouth_Slightly_Open','Wearing_Hat']
ZH=['微笑','戴眼镜','刘海','嘴微张','戴帽子']
records={}; npzs={}; metrics={}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

for m in MODELS:
    p=RUN/'evaluations'/f'{m}_attributes_mlp_clean100_seed44'/'clean'
    receipt=json.loads((p/'completion.json').read_text())
    assert sha(p/'predictions.npz')==receipt['predictions_sha256']
    assert sha(p/'metrics.json')==receipt['metrics_sha256']
    npzs[m]=dict(np.load(p/'predictions.npz',allow_pickle=False))
    metrics[m]=json.loads((p/'metrics.json').read_text())
    records[m]={'path':str(p),'predictions_sha256':sha(p/'predictions.npz'),'metrics_sha256':sha(p/'metrics.json')}
    assert npzs[m]['predictions'].min()>=0 and npzs[m]['predictions'].max()<=1

base=npzs[MODELS[0]]
NAMES=[x['attribute'] for x in metrics[MODELS[0]]['per_attribute']]
idxs=[NAMES.index(a) for a in ATTRS]
for m in MODELS[1:]:
    assert np.array_equal(base['names'],npzs[m]['names'])
    assert np.array_equal(base['targets'],npzs[m]['targets'])
selected=[];selection=[]
for attr in ['Eyeglasses','Smiling','Wearing_Hat']:
    inds=np.flatnonzero(base['targets'][:,NAMES.index(attr)]==1)
    idx=next(int(i) for i in inds if int(i) not in selected)
    selected.append(idx)
    selection.append({'rule':'first official-order test image positive for '+attr+', excluding already selected images','attribute':attr,'row':idx,'filename':str(base['names'][idx])})

def crop(name):
    with Image.open(DATA/'img_align_celeba'/name) as im:
        assert im.size==(178,218)
        return np.array(im.convert('RGB').crop((1,5,177,213)))

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=220,bbox_inches='tight',pad_inches=.12,facecolor='white')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)

def rounded(ax,xy,w,h,fill):
    ax.add_patch(FancyBboxPatch(xy,w,h,boxstyle='round,pad=0.018,rounding_size=0.06',facecolor=fill,edgecolor='none'))

# Task explanation: a real test image and its official labels, never inferred labels.
idx=selected[0];name=str(base['names'][idx]);target=base['targets'][idx,idxs].astype(int)
fig=plt.figure(figsize=(14,6.2));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,14),ylim=(0,6.2));ax.axis('off')
ax.text(.25,5.88,'输入：一张人脸图像',color=INK,size=22,weight='bold')
im_ax=fig.add_axes([.025,.16,.21,.68]);im_ax.imshow(crop(name));im_ax.axis('off')
ax.text(.35,.62,name+'｜真实测试图',color=MUTED,size=13)
ax.add_patch(FancyArrowPatch((3.4,3.3),(4.35,3.3),arrowstyle='-|>',mutation_scale=27,color=COLORS[0],linewidth=2.5))
rounded(ax,(4.5,2.1),3.1,2.5,PANEL)
ax.text(6.05,3.92,'冻结 encoder',ha='center',size=23,weight='bold',color=INK)
ax.text(6.05,3.25,'＋',ha='center',size=24,color=MUTED)
ax.text(6.05,2.62,'可训练属性头',ha='center',size=23,weight='bold',color=COLORS[0])
ax.add_patch(FancyArrowPatch((7.8,3.3),(8.55,3.3),arrowstyle='-|>',mutation_scale=27,color=COLORS[0],linewidth=2.5))
ax.text(8.8,5.88,'目标：40个独立的“有 / 无”标签',color=INK,size=21,weight='bold')
ax.text(8.8,5.37,'下方展示5项官方标注',color=MUTED,size=14)
for j,(zh,t) in enumerate(zip(ZH,target)):
    y=4.65-j*.75
    rounded(ax,(8.85,y-.17),4.7,.61,GOOD if t else PANEL)
    ax.text(9.08,y+.13,zh,size=19,va='center',color=INK)
    ax.text(12.95,y+.13,'有' if t else '无',size=20,va='center',ha='center',weight='bold',color='#146545' if t else MUTED)
ax.text(4.6,.65,'一张图可以同时有多个属性；不是40类中选1类。',color=INK,size=19,weight='bold')
ax.text(.25,.12,'图像按实验协议中心裁剪为208×176；标签来自官方CelebA标注，此页没有展示模型预测。',color=MUTED,size=12)
save(fig,'attr_task_example')

# Qualitative predictions: official-order, label-selected examples; one fixed probe seed.
fig=plt.figure(figsize=(14,7.25));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,14),ylim=(0,7.25));ax.axis('off')
ax.text(.22,7.02,'真实图像 + 官方标签 → 三模型实际判断',size=21,weight='bold',color=INK)
ax.text(9.0,7.00,'绿色：判断正确    红色：判断错误',size=14,color=MUTED)
col_x=[4.2+j*1.91 for j in range(5)];cw=1.76
for sample_i,idx in enumerate(selected):
    top=6.55-sample_i*2.03;bottom=top-1.79
    name=str(base['names'][idx]);ys=base['targets'][idx,idxs].astype(int)
    imageax=fig.add_axes([.02,(bottom+.15)/7.25,.103,1.6/7.25]);imageax.imshow(crop(name));imageax.axis('off')
    ax.text(1.78,top-.28,name,size=14,weight='bold',color=INK)
    for j,(zh,t) in enumerate(zip(ZH,ys)):
        ax.text(col_x[j]+cw/2,top-.08,zh+'｜真实：'+('有' if t else '无'),ha='center',va='center',size=12.7,color=INK,weight='bold')
    for mi,(m,label,color) in enumerate(zip(MODELS,LABELS,COLORS)):
        y=top-.63-mi*.48
        ax.text(2.25,y+.12,label,color=color,size=13,ha='left',va='center',weight='bold')
        for j,aidx in enumerate(idxs):
            prob=float(npzs[m]['predictions'][idx,aidx]);threshold=float(npzs[m]['thresholds'][aidx]);pred=int(prob>=threshold);correct=pred==ys[j]
            x=col_x[j];rounded(ax,(x,y-.06),cw,.40,GOOD if correct else BAD)
            ax.text(x+.13,y+.17,'有' if pred else '无',size=14,color=INK,weight='bold',va='center')
            ax.text(x+cw-.12,y+.17,f'{prob:.2f}',size=11.5,color=MUTED,ha='right',va='center')
            ax.add_patch(Rectangle((x+.49,y+.04),.75,.045,facecolor='#C9D3DF',edgecolor='none'))
            ax.add_patch(Rectangle((x+.49,y+.04),.75*prob,.045,facecolor=color,edgecolor='none'))
            ax.plot([x+.49+.75*threshold]*2,[y+.005,y+.115],color=INK,lw=1.1)
    if sample_i<2:ax.plot([.2,13.8],[bottom-.1]*2,color='#DCE4EE',lw=1)
ax.text(.22,.24,'全量MLP / seed44 / 完整输入。色条长度=概率；黑线=各模型该属性的验证阈值；p≥阈值判“有”。',size=12,color=MUTED)
ax.text(.22,-.03,'选例规则：依次取官方顺序首个“戴眼镜 / 微笑 / 戴帽子”阳性测试图，排除重复；示例不用于总体排名。',size=11.5,color=MUTED)
save(fig,'attr_prediction_examples')

# Larger single-case versions let the presentation explain the prediction visually.
for number,idx in enumerate(selected,1):
    name=str(base['names'][idx]);ys=base['targets'][idx,idxs].astype(int)
    fig=plt.figure(figsize=(14,4.55));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,14),ylim=(0,4.55));ax.axis('off')
    ia=fig.add_axes([.015,.15,.165,.72]);ia.imshow(crop(name));ia.axis('off')
    ax.text(.3,.35,name+'｜真实测试图',size=12,color=MUTED)
    ax.text(3.0,4.2,'同一张图，比较三套权重的真实预测',size=20,weight='bold',color=INK)
    for j,(zh,t) in enumerate(zip(ZH,ys)):
        ax.text(col_x[j]+cw/2,3.55,zh,ha='center',va='center',size=18,color=INK,weight='bold')
        ax.text(col_x[j]+cw/2,3.13,'官方标注：'+('有' if t else '无'),ha='center',va='center',size=13,color=MUTED)
    for mi,(m,label,color) in enumerate(zip(MODELS,LABELS,COLORS)):
        y=2.45-mi*.73
        ax.text(2.65,y+.23,label,color=color,size=16,ha='left',va='center',weight='bold')
        for j,aidx in enumerate(idxs):
            p=float(npzs[m]['predictions'][idx,aidx]);t=float(npzs[m]['thresholds'][aidx]);pred=int(p>=t);correct=pred==ys[j]
            x=col_x[j];rounded(ax,(x,y-.04),cw,.59,GOOD if correct else BAD)
            ax.text(x+.14,y+.32,'有' if pred else '无',size=18,color=INK,weight='bold',va='center')
            ax.text(x+cw-.13,y+.32,f'{p:.2f}',size=13.5,color=MUTED,ha='right',va='center')
            ax.add_patch(Rectangle((x+.17,y+.055),cw-.34,.065,facecolor='#C9D3DF',edgecolor='none'))
            ax.add_patch(Rectangle((x+.17,y+.055),(cw-.34)*p,.065,facecolor=color,edgecolor='none'))
            ax.plot([x+.17+(cw-.34)*t]*2,[y+.015,y+.17],color=INK,lw=1.4)
    ax.text(3.0,.43,'绿色=判断正确，红色=判断错误；色条=概率，黑线=验证集选定阈值。',size=13,color=INK)
    ax.text(3.0,.05,'全量MLP / seed44 / 完整输入。按官方顺序和标签选例，不依据模型表现挑图。',size=12,color=MUTED)
    save(fig,f'attr_prediction_case_{number}')

# PR curves use all 19,962 held-out predictions and reproduce stored AP exactly.
fig,axes=plt.subplots(1,2,figsize=(14,5.9));fig.subplots_adjust(left=.065,right=.985,bottom=.20,top=.86,wspace=.22)
pr_values={}
for ax,attr,title in zip(axes,['Eyeglasses','Smiling'],['戴眼镜：看不同阈值下能找回多少正例','微笑：正例比例和难度不同']):
    aidx=NAMES.index(attr);ys=base['targets'][:,aidx].astype(int);prevalence=ys.mean()
    pr_values[attr]={'positives':int(ys.sum()),'samples':len(ys),'prevalence':float(prevalence),'models':{}}
    for m,label,color in zip(MODELS,LABELS,COLORS):
        p=npzs[m]['predictions'][:,aidx];order=np.argsort(-p,kind='stable');ys_sort=ys[order];ps=p[order]
        ends=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1]
        tp=np.cumsum(ys_sort)[ends].astype(float);fp=ends+1-tp
        recall=tp/ys.sum();precision=tp/(tp+fp)
        ap=float(np.sum(np.diff(np.r_[0,recall])*precision))
        stored=next(a['ap'] for a in metrics[m]['per_attribute'] if a['attribute']==attr)
        assert abs(ap-stored)<1e-12,(m,attr,ap,stored)
        ax.step(np.r_[0,recall]*100,np.r_[1,precision]*100,where='post',color=color,lw=2.2,label=f'{label}  AP={ap*100:.1f}')
        threshold=npzs[m]['thresholds'][aidx];pred=p>=threshold;tpc=int(np.sum(pred & (ys==1)));fpc=int(np.sum(pred & (ys==0)))
        operating=(tpc/ys.sum()*100,tpc/max(tpc+fpc,1)*100)
        ax.scatter(*operating,s=58,c=color,edgecolor='white',linewidth=1,zorder=5)
        pr_values[attr]['models'][m]={'ap':ap,'threshold':float(threshold),'operating_recall':operating[0]/100,'operating_precision':operating[1]/100}
    ax.axhline(prevalence*100,color='#8E99A9',ls='--',lw=1.2,label=f'阳性率参考：{prevalence*100:.1f}%')
    ax.set(title=title,xlabel='召回率 Recall（%）',ylabel='精确率 Precision（%）',xlim=(0,100),ylim=(0,102))
    ax.set_title(title,fontsize=18,pad=16,color=INK);ax.grid(alpha=.18);ax.legend(fontsize=12.5,loc='lower left',frameon=True,facecolor='white',framealpha=.92)
fig.text(.06,.07,'曲线越靠右上，越能同时减少漏检和误报；圆点表示该模型在干净验证集选定阈值下的实际工作点。',fontsize=15,color=INK)
fig.text(.06,.02,'全量MLP / seed44 / 完整输入；使用全部19,962张测试图。此处展示2项属性；正式macro AP仍为40项属性等权平均、3种子汇总。',fontsize=11.8,color=MUTED)
save(fig,'attr_pr_example')

manifest={'purpose':'Task-first explanation and real qualitative/PR visualizations for revised GMAE presentation',
 'inputs':records,'prediction_semantics':'Stored predictions are sigmoid probabilities, verified against train_probe.py:293 and range checks. Predicted positive iff p>=saved per-attribute clean-validation threshold.',
 'scope':'Frozen encoder, full-label MLP, probe seed44, clean test input. Main aggregate results elsewhere use seeds17/44/203.',
 'test_count':len(base['names']),'crop':[1,5,177,213],'displayed_attributes':[{'english':a,'chinese':z} for a,z in zip(ATTRS,ZH)],
 'selection_rules':selection,'sample_predictions':[], 'pr_validation':pr_values,
 'files':{}}
for idx in selected:
    name=str(base['names'][idx]);manifest['sample_predictions'].append({'filename':name,'image_sha256':sha(DATA/'img_align_celeba'/name),'targets':base['targets'][idx,idxs].astype(int).tolist(),'models':{m:{'probabilities':npzs[m]['predictions'][idx,idxs].astype(float).tolist(),'thresholds':npzs[m]['thresholds'][idxs].tolist(),'predicted_labels':(npzs[m]['predictions'][idx,idxs]>=npzs[m]['thresholds'][idxs]).astype(int).tolist()} for m in MODELS}})
for name in ['attr_task_example','attr_prediction_examples','attr_pr_example','attr_prediction_case_1','attr_prediction_case_2','attr_prediction_case_3']:
    manifest['files'][name]={'png':str(OUT/(name+'.png')),'pdf':str(OUT/(name+'.pdf')),'png_sha256':sha(OUT/(name+'.png'))}
(OUT/'attr_visuals_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps({'selected':selection,'figures':list(manifest['files']),'ap_matches_original':True},ensure_ascii=False))

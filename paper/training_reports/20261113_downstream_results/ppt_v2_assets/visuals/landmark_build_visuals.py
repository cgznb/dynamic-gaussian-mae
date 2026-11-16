from pathlib import Path
import json,hashlib,ast,types
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,patheffects
from matplotlib.lines import Line2D

OUT=Path(__file__).resolve().parent
ROOT=Path('/projects/xts0030/public/cxx/planned_tasks')
EXT=ROOT/'gmae_downstream_extended_20261113'/'run'
OLD=ROOT/'gmae_downstream_celeba_20261112'/'run'
IMAGES=Path('/projects/xts0030/public/cxx/gaussian_mae/celeba/img_align_celeba')
FONT='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'font.size':15,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
MODELS=['baseline200','spatial_s1_140','spatial_s2_100']
LABELS=['原版 GMAE','空间 S1','空间 S2']
COLORS=['#2563A6','#D88328','#188977']
INK='#142B43';GREY='#5D7083'
MAN={'scope':'Actual saved predictions; no new inference or training. Visualization examples use seed44; summary reporting remains mean of three seeds.','crop':{'left':1,'top':5,'right':177,'bottom':213,'width':176,'height':208},'files':[],'verified_predictions':[],'selected_cases':[]}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(model,condition='clean',recipe='mlp_clean100',old=False):
    if old:p=OLD/'evaluations'/f'{model}_landmarks_labels100_seed44'/condition
    else:p=EXT/'evaluations'/f'{model}_landmarks_{recipe}_seed44'/condition
    receipt=json.loads((p/'completion.json').read_text());metric=json.loads((p/'metrics.json').read_text())
    assert receipt['completed'] and sha(p/'predictions.npz')==receipt['artifacts_sha256']['predictions.npz']
    arr=np.load(p/'predictions.npz');t=arr['targets'].astype(np.float64).reshape(-1,5,2)*[176,208];pred=arr['predictions'].astype(np.float64).reshape(-1,5,2)*[176,208]
    e=np.linalg.norm(t-pred,axis=-1);eye=np.linalg.norm(t[:,0]-t[:,1],axis=-1);nme=e.mean(-1)/eye
    assert abs(nme.mean()-metric['nme'])<1e-12
    assert abs(np.mean(nme>.1)-metric['failure_rate'])<1e-12
    MAN['verified_predictions'].append({'directory':str(p),'npz_sha256':sha(p/'predictions.npz'),'mean_nme':float(nme.mean()),'registered_nme':metric['nme'],'failure_rate':float(np.mean(nme>.1))})
    return {'names':arr['names'],'target':t,'pred':pred,'nme':nme,'errors':e,'eye':eye,'metrics':metric}

DATA={m:{c:load(m,c) for c in ['clean','mask90']} for m in MODELS}
names=DATA[MODELS[0]]['clean']['names']
for m in MODELS:
    for c in ['clean','mask90']:
        assert np.array_equal(DATA[m][c]['names'],names)
        assert np.array_equal(DATA[m][c]['target'],DATA[MODELS[0]]['clean']['target'])
avg=np.mean([DATA[m]['clean']['nme'] for m in MODELS],axis=0)
encoder_path=EXT.parent/'source'/'encoder.py'
encoder_sha=sha(encoder_path)
assert encoder_sha==DATA['baseline200']['clean']['metrics']['cache']['identity']['source_sha256']['encoder.py']
mask_node=next(n for n in ast.parse(encoder_path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='make_visible_mask')
mask_env={'np':np,'hashlib':hashlib,'torch':types.SimpleNamespace(as_tensor=lambda a,device=None:a)}
exec(compile(ast.Module(body=[mask_node],type_ignores=[]),str(encoder_path),'exec'),mask_env)
MAN['mask_source']={'file':str(encoder_path),'sha256':encoder_sha,'sha_matches_feature_cache':True,'function':'make_visible_mask','implementation':'AST-extracted sealed function; torch.as_tensor replaced with no-op ndarray wrapper; all sampling arithmetic unchanged','mask_seed':1044,'num_patches':572}
indices=[]
for q in [.5,.9]:
    target=float(np.quantile(avg,q));idx=int(np.argmin(np.abs(avg-target)));indices.append(idx)
    MAN['selected_cases'].append({'filename':str(names[idx]),'row_index':idx,'rule':f'closest sample to quantile {q} of mean clean MLP NME across all three models, seed44','target_quantile_nme':target,'sample_mean_nme':float(avg[idx]),'nme_by_model':{m:float(DATA[m]['clean']['nme'][idx]) for m in MODELS}})

def photo(i,mask=False):
    name=str(names[i]);a=np.array(Image.open(IMAGES/name).convert('RGB').crop((1,5,177,213)))
    if mask:
        patches=26*22
        visible=mask_env['make_visible_mask']([name],'mask90',1044,patches)[0]
        pixel_mask=np.repeat(np.repeat(visible.reshape(26,22),8,0),8,1)
        a[~pixel_mask]=[224,229,235]
    return a

def base_image(ax,i,mask=False):
    ax.imshow(photo(i,mask));ax.set_xlim(-.5,175.5);ax.set_ylim(207.5,-.5);ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values():sp.set_visible(False)

def points(ax,target,pred=None,color=COLORS[0],connect=True):
    if pred is not None and connect:
        for t,p in zip(target,pred):ax.plot([t[0],p[0]],[t[1],p[1]],color=color,lw=1.8,zorder=4)
    # White outer circle plus black ring remains visible on bright and dark faces.
    ax.scatter(target[:,0],target[:,1],s=65,facecolors='none',edgecolors='white',linewidths=3.1,zorder=5)
    ax.scatter(target[:,0],target[:,1],s=65,facecolors='none',edgecolors='#172331',linewidths=1.2,zorder=6)
    if pred is not None:
        line=ax.scatter(pred[:,0],pred[:,1],s=65,c=color,marker='x',linewidths=1.8,zorder=7)
        line.set_path_effects([patheffects.withStroke(linewidth=3,foreground='white')])

def save(fig,name,caption,extra=None):
    fig.savefig(OUT/(name+'.png'),dpi=210,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',facecolor='white')
    plt.close(fig)
    MAN['files'].append({'name':name+'.png','caption':caption,**(extra or {})})

# 1. Explain task visually, using an actual prediction rather than a synthetic error.
i=indices[0];d=DATA[MODELS[0]]['clean'];t=d['target'][i];pred=d['pred'][i]
fig=plt.figure(figsize=(14.4,6.0));gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.35],wspace=.20)
a=fig.add_subplot(gs[0]);base_image(a,i);points(a,t)
a.set_title('输入：一张人脸图像\n标注：双眼、鼻尖、双嘴角',fontsize=19,color=INK,pad=13)
eye_y=min(t[0,1],t[1,1])-22
a.annotate('',xy=(t[0,0],eye_y),xytext=(t[1,0],eye_y),arrowprops={'arrowstyle':'<->','lw':2,'color':'#FAE24E'})
a.text(np.mean(t[:2,0]),eye_y-6,'真实眼间距',ha='center',color='#FFF184',fontsize=14,path_effects=[patheffects.withStroke(linewidth=3,foreground='#26364A')])
a=fig.add_subplot(gs[1]);base_image(a,i);points(a,t,pred)
a.set_title('输出：预测五个位置\n圆圈是真值，蓝色×是预测',fontsize=19,color=INK,pad=13)
a=fig.add_subplot(gs[2]);a.axis('off')
a.text(.04,.93,'怎样算“定位得准不准”？',fontsize=22,weight='bold',color=INK,transform=a.transAxes)
a.text(.04,.75,'① 每个预测点到真值的像素距离\n\n② 五个距离取平均\n\n③ 除以这张图的真实眼间距',fontsize=18,color=INK,linespacing=1.5,transform=a.transAxes,va='top')
a.text(.04,.27,f'这张图的实际预测\n平均点误差：{d["errors"][i].mean():.2f} 像素\n眼间距：{d["eye"][i]:.2f} 像素\nNME = {d["nme"][i]*100:.2f}%',fontsize=17,color=COLORS[0],linespacing=1.5,transform=a.transAxes,va='top')
fig.text(.5,.012,f'真实测试图 {names[i]}；原版全量MLP，seed44。越靠近真实点，NME越小。',ha='center',fontsize=12,color=GREY)
save(fig,'landmark_task_explanation','Actual test image and baseline MLP predictions illustrate 5-point localization and eye-distance normalized error.')

# 2. Two predeclared quantiles, three models on identical images.
fig,axes=plt.subplots(2,3,figsize=(12.7,8.2));fig.subplots_adjust(left=.05,right=.98,top=.91,bottom=.10,wspace=.08,hspace=.24)
for r,idx in enumerate(indices):
    for col,(m,label,color) in enumerate(zip(MODELS,LABELS,COLORS)):
        a=axes[r,col];base_image(a,idx);points(a,DATA[m]['clean']['target'][idx],DATA[m]['clean']['pred'][idx],color)
        a.set_title(f'{label}  |  NME {DATA[m]["clean"]["nme"][idx]*100:.2f}%',fontsize=17,color=color,pad=5)
        if col==0:a.text(-.12,.5,('典型样本（50%分位）' if r==0 else '较难样本（90%分位）')+'\n'+str(names[idx]),transform=a.transAxes,ha='center',va='center',rotation=90,fontsize=14,color=INK)
fig.text(.5,.96,'同一张图，对照真实五点与三个模型的预测',ha='center',fontsize=23,weight='bold',color=INK)
fig.text(.5,.05,'黑边空心圆＝真实标注；彩色×＝预测；连线＝定位误差。\n按三模型平均NME的50% / 90%分位选图；不是挑选原版胜出的样本。全量MLP，seed44。',ha='center',va='center',fontsize=13,color=GREY)
save(fig,'landmark_clean_examples','Two official test images chosen by cross-model mean NME quantiles, shown under all three models; actual predictions.',{'selected_filenames':[str(names[x]) for x in indices]})

# 3. Same image, same three models, clean versus exact 90% patch omission.
# Use the clean-median case; no case selection based on the masking outcome.
idx=indices[0]
fig,axes=plt.subplots(2,3,figsize=(12.7,8.2));fig.subplots_adjust(left=.05,right=.98,top=.91,bottom=.10,wspace=.08,hspace=.25)
for r,condition in enumerate(['clean','mask90']):
    for col,(m,label,color) in enumerate(zip(MODELS,LABELS,COLORS)):
        a=axes[r,col];base_image(a,idx,mask=condition=='mask90');points(a,DATA[m][condition]['target'][idx],DATA[m][condition]['pred'][idx],color)
        val=DATA[m][condition]['nme'][idx]*100
        a.set_title(f'{label}  |  NME {val:.2f}%',fontsize=17,color=color,pad=5)
        if col==0:a.text(-.12,.5,'完整输入' if r==0 else '90% patch缺失',transform=a.transAxes,ha='center',va='center',rotation=90,fontsize=16,color=INK)
fig.text(.5,.96,'输入缺失后，关键点预测如何变化？',ha='center',fontsize=23,weight='bold',color=INK)
fig.text(.5,.05,f'固定同一测试图 {names[idx]}；全量、完整图训练的MLP，seed44。\n灰块标示被移除的patch，模型实际不接收这些token；圆圈是真值，彩色×是预测。',ha='center',va='center',fontsize=13,color=GREY)
save(fig,'landmark_mask_failure','Clean-selected median example under clean and exact mask90 input. Prediction points are actual saved outputs.',{'filename':str(names[idx]),'mask_protocol':'source encoder.make_visible_mask; seed1044; 572 row-major patches; int(.9*572)=514 removed; grey fill only for visualization','nme_by_condition':{c:{m:float(DATA[m][c]['nme'][idx]) for m in MODELS} for c in ['clean','mask90']}})

# 4. Empirical cumulative error distributions derived from all test samples.
fig,axes=plt.subplots(1,2,figsize=(14.3,6.2));fig.subplots_adjust(left=.07,right=.98,top=.83,bottom=.28,wspace=.20)
for ax,c,title in zip(axes,['clean','mask90'],['完整输入','90% patch缺失']):
    for m,label,color in zip(MODELS,LABELS,COLORS):
        n=DATA[m][c]['nme']*100;x=np.sort(n);y=np.arange(1,len(x)+1)/len(x)*100
        f=float(np.mean(n>10)*100)
        ax.plot(x,y,color=color,lw=2.6,label=f'{label}（失败 {f:.2f}%）')
        at=float(np.mean(n<=10)*100);ax.scatter([10],[at],c=color,s=55,zorder=5)
    ax.axvline(10,color='#A94742',ls='--',lw=1.4)
    ax.set_xlim(0,25);ax.set_ylim(0,102);ax.set_title(title,fontsize=21,color=INK,pad=10)
    ax.set_xlabel('每张图的NME（%）',fontsize=16);ax.set_ylabel('误差不超过该值的图像比例（%）',fontsize=15)
    ax.grid(alpha=.2);ax.legend(loc='lower right',frameon=True,fontsize=12.5)
fig.text(.5,.98,'看全部测试图：曲线越靠左上，定位越准确',ha='center',va='top',fontsize=22,weight='bold',color=INK)
fig.text(.5,.055,'虚线 NME=10% 是失败阈值；曲线在虚线处的高度＝通过比例。\n每面板均为19,962张真实测试图；全量MLP、seed44，非三种子均值。横轴显示0–25%，尾部样本仍计入失败率。',ha='center',fontsize=13,color=GREY)
save(fig,'landmark_ced','Empirical CDF of per-image NME for all 19962 test cases, seed44 full-label MLP, clean and mask90. Axes show first25% NME but all samples contribute.')

# 5. Direct visualization of historical probe optimization failure and repair.
old=load('baseline200',old=True);new=load('baseline200',recipe='linear_clean100');idx=indices[0]
assert np.array_equal(old['names'],names) and np.array_equal(new['names'],names)
fig,axes=plt.subplots(1,3,figsize=(12.6,5.8));fig.subplots_adjust(left=.05,right=.98,top=.83,bottom=.25,wspace=.13)
for ax,record,title,color in zip(axes,[None,old,new],['真实标注','首轮：随机输出 / lr=1e−3','扩展：均值初始化 / lr=1e−4'],['#172331','#A64742',COLORS[0]]):
    base_image(ax,idx)
    if record is None:points(ax,t);sub='目标：五点落在标注位置'
    else:points(ax,record['target'][idx],record['pred'][idx],color);sub=f'NME {record["nme"][idx]*100:.2f}%'
    ax.set_title(title,fontsize=16,color=color,pad=12);ax.text(.5,-.07,sub,ha='center',transform=ax.transAxes,fontsize=16,color=color)
fig.text(.5,.97,'同一张测试图：首轮定位失败与扩展轮修正',ha='center',va='top',fontsize=22,weight='bold',color=INK)
fig.text(.5,.045,f'原版全量线性头，seed44，测试图 {names[idx]}；圆圈＝真值，×＝实际预测。\n新旧协议同时改变学习率、初始化和训练预算，不能视为单因素消融。',ha='center',fontsize=13,color=GREY)
save(fig,'landmark_repair','Actual same-case initial and extended full-label linear head predictions, baseline seed44; several protocol factors changed.',{'filename':str(names[idx]),'initial_nme':float(old['nme'][idx]),'extended_nme':float(new['nme'][idx])})

# 6. Same median example, same encoder and test input; change only head training input.
linear_clean=load('baseline200',condition='mask90',recipe='linear_clean100')
linear_mask=load('baseline200',condition='mask90',recipe='linear_mask75_100')
fig,axes=plt.subplots(1,3,figsize=(12.6,5.8));fig.subplots_adjust(left=.05,right=.98,top=.83,bottom=.25,wspace=.13)
for ax,record,title,color in zip(axes,[None,linear_clean,linear_mask],['同一90%缺失输入','完整图训练的线性头','75%缺失训练的线性头'],['#172331','#2563A6','#188977']):
    base_image(ax,idx,mask=True)
    if record is None:points(ax,linear_clean['target'][idx]);sub='圆圈为真实五点位置'
    else:points(ax,record['target'][idx],record['pred'][idx],color);sub=f'NME {record["nme"][idx]*100:.2f}%'
    ax.set_title(title,fontsize=16,color=color,pad=12);ax.text(.5,-.09,sub,ha='center',transform=ax.transAxes,fontsize=16,color=color)
fig.text(.5,.97,'任务头学过缺失输入，定位会怎样变化？',ha='center',va='top',fontsize=22,weight='bold',color=INK)
fig.text(.5,.045,f'原版encoder冻结，全量标签，seed44；固定使用测试图 {names[idx]}。\n测试输入、编码器、真实标注一致，只对照任务头的训练输入；此单图不替代全测试集结论。',ha='center',fontsize=13,color=GREY)
save(fig,'landmark_mask_training_example','Same cross-model clean-median case with baseline clean-trained versus mask75-trained linear heads on mask90 input.',{'filename':str(names[idx]),'clean_trained_nme':float(linear_clean['nme'][idx]),'mask75_trained_nme':float(linear_mask['nme'][idx])})

# Single-row exports are easier to place on a widescreen slide than a 2x3 montage.
for idx,tag,title in [(indices[0],'typical','典型样本：同图比较三个模型'),(indices[1],'hard','较难样本：同图比较三个模型')]:
    fig,axes=plt.subplots(1,3,figsize=(12.6,5.8));fig.subplots_adjust(left=.05,right=.98,top=.83,bottom=.23,wspace=.13)
    for ax,m,label,color in zip(axes,MODELS,LABELS,COLORS):
        base_image(ax,idx);points(ax,DATA[m]['clean']['target'][idx],DATA[m]['clean']['pred'][idx],color)
        ax.set_title(label,fontsize=18,color=color,pad=12);ax.text(.5,-.09,f'NME {DATA[m]["clean"]["nme"][idx]*100:.2f}%',ha='center',transform=ax.transAxes,fontsize=17,color=color)
    fig.text(.5,.97,title,ha='center',va='top',fontsize=22,weight='bold',color=INK)
    q='50%' if tag=='typical' else '90%'
    fig.text(.5,.045,f'图像 {names[idx]}：按三模型平均NME的{q}分位选取；完整图、全量MLP、seed44。\n黑边空心圆＝真实标注；彩色×＝预测；连线＝定位误差。示例不用于推断总体排序。',ha='center',fontsize=13,color=GREY)
    save(fig,'landmark_clean_'+tag,'Single-row comparison for '+tag+' case; same selection rule as clean montage.',{'filename':str(names[idx])})

(OUT/'landmark_manifest.json').write_text(json.dumps(MAN,ensure_ascii=False,indent=2))
print(json.dumps({'selected_cases':MAN['selected_cases'],'files':[x['name'] for x in MAN['files']]},ensure_ascii=False,indent=2))

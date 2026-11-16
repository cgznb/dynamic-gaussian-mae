from pathlib import Path
import ast
import hashlib
import json
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyArrowPatch

OUT = Path(__file__).resolve().parent
RUN = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_extended_20261113/run')
SOURCE = RUN.parent/'source'/'encoder.py'
IMAGES = Path('/projects/xts0030/public/cxx/gaussian_mae/celeba/img_align_celeba')
MODELS = ['baseline200', 'spatial_s1_140', 'spatial_s2_100']
LABELS = ['原版 GMAE', '空间 S1', '空间 S2']
COLORS = ['#2563A6', '#D88328', '#188977']
CONDITIONS = ['clean', 'mask25', 'mask50', 'mask75', 'mask90']
INK = '#142B43'
MUTED = '#63758A'
font_manager.fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'], 'font.size':15,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK})
torch.set_num_threads(2)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

# Execute the exact sealed masking function without loading an encoder or GPU.
tree=ast.parse(SOURCE.read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='make_visible_mask')
namespace={'np':np,'torch':torch,'hashlib':hashlib}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(SOURCE),'exec'),namespace)
make_visible_mask=namespace['make_visible_mask']

def face(name,condition='clean'):
    with Image.open(IMAGES/name) as im:
        assert im.size==(178,218)
        rgb=np.array(im.convert('RGB').crop((1,5,177,213)))
    visible=make_visible_mask([name],condition,1044,572,device='cpu').numpy()[0]
    mask=np.repeat(np.repeat(visible.reshape(26,22),8,axis=0),8,axis=1)
    rgb[~mask]=[210,218,225]
    return rgb,visible

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=200,facecolor='white',bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),facecolor='white',bbox_inches='tight')
    plt.close(fig)

def show_face(ax,name,condition='clean',title='',border=None):
    im,_=face(name,condition);ax.imshow(im);ax.set_xticks([]);ax.set_yticks([])
    ax.set_title(title,fontsize=16,pad=11,color=INK)
    for sp in ax.spines.values():sp.set_visible(bool(border));sp.set_color(border or 'white');sp.set_linewidth(3)

manifest={'scope':'Actual CelebA test images and saved retrieval ranks. No model inference or training rerun. Only 2 selected query feature vectors rescored on CPU against existing clean-gallery features.',
          'mask_source':str(SOURCE),'mask_source_sha256':digest(SOURCE),
          'mask_protocol':'Direct execution of sealed make_visible_mask function; filename seed1044; 572 row-major patches of 8x8 pixels; visible sets nested.',
          'crop':'Original178x218 -> crop box(1,5,177,213) -> width176,height208',
          'display_note':'Gray tiles only illustrate omitted patches. Hidden patch tokens did not enter the encoder.',
          'source_artifacts':{},'figures':{},'examples':[]}
ranks={};names=None
for m in MODELS:
    for c in CONDITIONS[1:]:
        folder=RUN/'retrieval'/m/c
        receipt=json.loads((folder/'completion.json').read_text())
        sha=digest(folder/'ranks.npz')
        assert sha==receipt['artifacts_sha256']['ranks.npz']
        z=np.load(folder/'ranks.npz',allow_pickle=False)
        if names is None:names=z['names'].tolist()
        assert names==z['names'].tolist()
        ranks[(m,c)]=z['ranks'].copy()
        met=json.loads((folder/'metrics.json').read_text())
        assert np.isclose((z['ranks']==1).mean(),met['recall_at_1'])
        manifest['source_artifacts'][str(folder/'ranks.npz')]={'sha256':sha,'receipt':str(folder/'completion.json'),'receipt_sha256':digest(folder/'completion.json')}

rank_array=np.stack([ranks[(m,'mask90')] for m in MODELS])
ordinary=int(np.flatnonzero((rank_array==1).all(0))[0])
meanrank=rank_array.mean(0);p95=float(np.percentile(meanrank,95))
difficult=int(np.argmin(np.abs(meanrank-p95)))
selected=[ordinary,difficult]
assert selected==[0,232]
query_names=[names[i] for i in selected]
top1s={}
for m in MODELS:
    gallery_folder=RUN/'features'/m/'test_clean';query_folder=RUN/'features'/m/'test_mask90'
    for folder in [gallery_folder,query_folder]:
        receipt=json.loads((folder/'completion.json').read_text());names_local=json.loads((folder/'names.json').read_text())
        assert names_local==names
        for f in ['global.npy','names.json']:
            sha=digest(folder/f);assert sha==receipt['files'][f]['sha256']
            manifest['source_artifacts'][str(folder/f)]={'sha256':sha,'receipt':str(folder/'completion.json'),'receipt_sha256':digest(folder/'completion.json')}
    gallery=np.asarray(np.load(gallery_folder/'global.npy'),dtype=np.float32)
    queries=np.asarray(np.load(query_folder/'global.npy',mmap_mode='r')[selected],dtype=np.float32)
    gt=torch.from_numpy(gallery);qt=torch.from_numpy(queries)
    gt=gt/gt.norm(dim=1,keepdim=True);qt=qt/qt.norm(dim=1,keepdim=True)
    with torch.inference_mode():scores=(qt@gt.T).numpy()
    top1s[m]=[]
    for row,index in enumerate(selected):
        order=np.lexsort((np.arange(len(names)),-scores[row]))
        rank=int(np.flatnonzero(order==index)[0]+1)
        assert rank==int(ranks[(m,'mask90')][index]),(m,index,rank,ranks[(m,'mask90')][index])
        top=int(order[0]);top1s[m].append(top)
        manifest['examples'].append({'model':m,'query':names[index],'query_index':index,'condition':'mask90','stored_positive_rank':rank,'cpu_recomputed_positive_rank':rank,'top1_image':names[top],'top1_index':top,'top1_cosine':float(scores[row,top]),'positive_cosine':float(scores[row,index]),'positive_is_top1':top==index})

# A: what does 25/50/75/90 percent masking actually look like?
fig,axes=plt.subplots(1,5,figsize=(14.8,5.2),gridspec_kw={'wspace':.16})
labels=['完整图','遮挡25%','遮挡50%','遮挡75%','遮挡90%']
counts=[]
for ax,c,label in zip(axes,CONDITIONS,labels):
    im,visible=face(query_names[0],c);counts.append(int(visible.sum()))
    ax.imshow(im);ax.axis('off');ax.set_title(label,fontsize=20,pad=14)
    ax.text(.5,-.08,f'可见 {visible.sum()} / 572 个patch',transform=ax.transAxes,ha='center',fontsize=13,color=MUTED)
fig.subplots_adjust(left=.025,right=.99,top=.85,bottom=.18)
fig.text(.5,.035,'同一张图、同一固定随机排序：可见patch集合逐级缩小。灰色只用于示意；隐藏token不进入encoder。',ha='center',fontsize=14,color=INK)
save(fig,'mask_protocol')
manifest['figures']['mask_protocol']={'filename':query_names[0],'conditions':CONDITIONS,'visible_counts':counts,'selection':'First canonical test image where all three models have mask90 rank1.'}

# B: illustrate the task before discussing scores.
candidates=[ordinary,ordinary+2,ordinary+8,ordinary+15,ordinary+27,ordinary+35,ordinary+48,ordinary+65]
# Put the correct answer within the gallery rather than always in first position.
candidates=[candidates[1],candidates[2],candidates[3],candidates[0],*candidates[4:]]
fig=plt.figure(figsize=(14.7,6.0))
ax=fig.add_axes([.025,.26,.19,.58]);show_face(ax,query_names[0],'mask90','输入：90%遮挡query')
fig.text(.123,.13,'目标：找回同一文件的完整原图',ha='center',fontsize=14)
fig.add_artist(FancyArrowPatch((.23,.52),(.31,.52),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=27,linewidth=2.2,color=INK))
for j,idx in enumerate(candidates):
    col=j%4;row=j//4
    ax=fig.add_axes([.33+.165*col,.54-.38*row,.135,.30])
    target=idx==ordinary
    show_face(ax,names[idx],title=('正确原图' if target else f'候选 {j+1}'),border='#159267' if target else None)
    ax.title.set_fontsize(13)
fig.text(.66,.94,'候选库gallery：比较特征相似度并排序',ha='center',fontsize=20,weight='bold')
fig.text(.5,.025,'此处仅展示8张示意候选；正式检索包含19,962张完整测试图。任务是“同图找回”，不是跨照片身份识别。',ha='center',fontsize=13.5,color=MUTED)
save(fig,'retrieval_task')
manifest['figures']['retrieval_task']={'query':query_names[0],'condition':'mask90','display_gallery':[names[i] for i in candidates],'illustrative_gallery_only':True,'actual_gallery_size':len(names),'positive_definition':'same source filename, one positive per query'}

# C: real retrieved top1, with an ordinary and a difficult deterministic query.
fig,axes=plt.subplots(2,5,figsize=(14.4,7.0),gridspec_kw={'wspace':.16,'hspace':.58})
rowlabels=['普通样本：三模型均首位找回','困难样本：平均rank第95分位附近']
for row,index in enumerate(selected):
    name=names[index]
    show_face(axes[row,0],name,'mask90',title='查询图：90%遮挡')
    show_face(axes[row,1],name,title='应找回的原图',border='#159267')
    for j,m in enumerate(MODELS):
        top=top1s[m][row];rank=int(ranks[(m,'mask90')][index]);ok=top==index
        show_face(axes[row,j+2],names[top],title=LABELS[j]+' 的Top1',border=COLORS[j])
        axes[row,j+2].text(.5,-.09,('找回成功' if ok else 'Top1找错了')+f' · 原图rank={rank}',ha='center',va='top',transform=axes[row,j+2].transAxes,fontsize=13,color='#13794D' if ok else '#B2493C',weight='bold')
    axes[row,0].text(.5,-.10,name,ha='center',transform=axes[row,0].transAxes,fontsize=12,color=MUTED)
    fig.text(.025,.985-row*.47,rowlabels[row],fontsize=16,weight='bold',color=INK)
fig.subplots_adjust(left=.025,right=.99,top=.90,bottom=.11)
fig.text(.5,.017,'可复现选例：普通=官方顺序首个三者rank1；困难=三模型平均rank最接近95分位。示例不代替全测试集统计。',ha='center',fontsize=12.5,color=MUTED)
save(fig,'retrieval_actual_examples')
manifest['figures']['retrieval_actual_examples']={'queries':query_names,'ordinary_rule':'First canonical query with all three stored mask90 ranks equal1','difficult_rule':'Earliest canonical query minimizing absolute distance to the empirical95th percentile of mean mask90 rank across the three models','mean_rank_95percentile':p95,'selected_mean_ranks':[float(meanrank[i]) for i in selected],'selected_ranks':rank_array[:,selected].T.tolist(),'cpu_scores_checked_against_stored_ranks':True}

# D: a distribution is more informative than a single almost-saturated score.
fig,axes=plt.subplots(1,2,figsize=(14.8,5.8),gridspec_kw={'width_ratios':[1.25,1]})
bins=[(1,1),(2,5),(6,10),(11,None)]
binlabels=['首位找回','第2–5位','第6–10位','10位以后']
bincolors=['#2563A6','#5A9CC7','#E7B25F','#BD5650']
dist=[]
for m in MODELS:
    a=ranks[(m,'mask90')]
    dist.append([100*np.mean((a>=lo)&((a<=hi) if hi is not None else True)) for lo,hi in bins])
dist=np.array(dist);left=np.zeros(3)
for k,(label,color) in enumerate(zip(binlabels,bincolors)):
    axes[0].barh(np.arange(3),dist[:,k],left=left,color=color,height=.5,label=label)
    for i in range(3):
        if dist[i,k]>8:axes[0].text(left[i]+dist[i,k]/2,i,f'{dist[i,k]:.1f}%',ha='center',va='center',fontsize=13,color='white' if k in [0,3] else INK)
    left+=dist[:,k]
axes[0].set_yticks(range(3),LABELS);axes[0].invert_yaxis();axes[0].set_xlim(0,100);axes[0].set_xlabel('测试query占比（%）');axes[0].set_title('90%遮挡：正确原图落在第几位？',fontsize=18,pad=16)
axes[0].legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,-.39),frameon=False,fontsize=12)
fail=np.array([100*np.mean(ranks[(m,'mask90')]>1) for m in MODELS])
axes[1].bar(range(3),fail,color=COLORS,width=.58)
axes[1].set_xticks(range(3),LABELS);axes[1].set_ylim(0,27);axes[1].set_ylabel('Top1找回失败比例（%）');axes[1].set_title('将接近满分的R@1换成失败比例',fontsize=17,pad=16)
for i,value in enumerate(fail):axes[1].text(i,value+.6,f'{value:.3f}%',ha='center',fontsize=16,weight='bold',color=COLORS[i])
axes[1].grid(axis='y',alpha=.2);axes[1].set_axisbelow(True)
fig.subplots_adjust(left=.09,right=.985,top=.83,bottom=.27,wspace=.32)
fig.text(.5,.025,'全部19,962个测试query；直接统计已保存的rank。三模型中位rank均为1，但尾部失败比例明显不同。',ha='center',fontsize=13,color=MUTED)
save(fig,'retrieval_rank_distribution')
manifest['figures']['retrieval_rank_distribution']={'condition':'mask90','models':MODELS,'rank_bin_percent':dict(zip(MODELS,dist.tolist())),'rank_bins':binlabels,'top1_failure_percent':dict(zip(MODELS,fail.tolist())),'query_count':len(names)}

displayed_names=sorted(set(query_names+[names[i] for i in candidates]+[names[i] for values in top1s.values() for i in values]))
for name in displayed_names:
    manifest['source_artifacts'][str(IMAGES/name)]={'sha256':digest(IMAGES/name)}
(OUT/'retrieval_visuals_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps({'created':list(manifest['figures']),'selected_images':query_names,'mask_visible_counts':counts,'verified_selected_ranks':rank_array[:,selected].T.tolist()},ensure_ascii=False))

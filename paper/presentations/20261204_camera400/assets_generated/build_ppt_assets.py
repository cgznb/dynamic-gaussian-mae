from pathlib import Path
import csv,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent
ROOT=Path('/projects/xts0030/public/cxx/gaussian_mae')
V=['fixed','camera_head','camera_token']
L=dict(zip(V,['Fixed','Camera Head','Camera Token']))
C=dict(zip(V,['#64748B','#087F8C','#8B5CF6']))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':13,'axes.labelcolor':'#475569','text.color':'#18293B','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#CBD5E1','xtick.color':'#64748B','ytick.color':'#64748B','figure.facecolor':'white','axes.facecolor':'white','legend.frameon':False,'savefig.facecolor':'white'})
sources=[]
def read(p):
 sources.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
 with p.open() as f:return list(csv.DictReader(f))
def style(ax):
 ax.grid(axis='y',color='#E5EAF0',lw=.8);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
training={v:[r for r in read(ROOT/'runs/imagenet1k_vitb_camera_ddp_20261130'/f'{v}_vitb_mask75_sf1_b4096_seed44'/'metrics.csv') if r['kind']=='val'] for v in V}
probes={v:read(ROOT/'evals/imagenet1k_vitb_camera_20261202/online_linear_probe_90ep'/v/'metrics.csv') for v in V}
for v in V:assert len(training[v])==400 and len(probes[v])==90

fig,ax=plt.subplots(figsize=(6.2,3.8));fig.subplots_adjust(left=.145,right=.97,bottom=.17,top=.95);style(ax)
ins=ax.inset_axes([.54,.43,.44,.55]);style(ins)
for v in V:
 x=np.array([int(r['epoch']) for r in training[v]]);y=np.array([float(r['val_masked_mse']) for r in training[v]])
 ax.plot(x,y,color=C[v],lw=1.8,marker='.',ms=1.5,label=L[v])
 mask=x>=100;ins.plot(x[mask],y[mask],color=C[v],lw=1.25,marker='.',ms=1.1)
ax.set_xlim(1,400);ax.set_ylim(.017,max(float(r['val_masked_mse']) for rows in training.values() for r in rows)*1.03)
ax.set_xticks([1,100,200,300,400]);ax.set_xlabel('Pretraining epoch');ax.set_ylabel('Validation masked MSE',labelpad=8)
ax.legend(loc='upper left',bbox_to_anchor=(.09,.97),fontsize=11,handlelength=1.6,borderaxespad=0)
ins.set_xlim(100,400);ins.set_xticks([100,250,400]);ins.set_yticks([.019,.021,.023]);ins.set_ylim(.0185,.0230);ins.tick_params(labelsize=10,pad=3);ins.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
ins.text(.04,.96,'Epochs 100–400',transform=ins.transAxes,ha='left',va='top',fontsize=10.5,color='#475569')
fig.savefig(OUT/'pretrain_val_mse_ppt.png',dpi=250);plt.close(fig)

fig,ax=plt.subplots(figsize=(6.2,3.8));fig.subplots_adjust(left=.125,right=.98,bottom=.17,top=.95);style(ax)
for v in V:
 x=[int(r['epoch']) for r in probes[v]];y=[float(r['lars_mean_cls_val_top1']) for r in probes[v]]
 ax.plot(x,y,color=C[v],lw=2,marker='.',ms=2,label=L[v]);ax.scatter([90],[y[-1]],color=C[v],s=24,zorder=4)
 label_y={'fixed':41.2,'camera_head':45.3,'camera_token':37.0}[v]
 ax.annotate(f'{y[-1]:.2f}%',xy=(90,y[-1]),xytext=(94,label_y),ha='left',va='center',color=C[v],fontsize=12,fontweight='bold',arrowprops=dict(arrowstyle='-',color=C[v],lw=.8))
ax.set_xlim(1,111);ax.set_ylim(0,48);ax.set_xticks([1,30,60,90]);ax.set_yticks([0,10,20,30,40]);ax.set_xlabel('Linear-probe epoch');ax.set_ylabel('Validation Top-1 (%)',labelpad=8)
ax.legend(loc='lower right',fontsize=12,handlelength=1.8)
fig.savefig(OUT/'online_lars_mean_cls_top1_ppt.png',dpi=250);plt.close(fig)
manifest={'protocol':'Old 20261130 ImageNet 400ep camera suite; raw validation points, no smoothing. PPT-oriented 6.2 by 3.8 inch, 250 dpi charts.','sources':sources,'assets':{}}
for name in ['pretrain_val_mse_ppt.png','online_lars_mean_cls_top1_ppt.png']:
 manifest['assets'][name]={'size':list(Image.open(OUT/name).size),'sha256':hashlib.sha256((OUT/name).read_bytes()).hexdigest()}
(OUT/'ppt_assets_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(manifest['assets'],indent=2))

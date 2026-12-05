from pathlib import Path
import csv,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent
ROOT=Path('/projects/xts0030/public/cxx/gaussian_mae')
REPORT=Path('/personal_fast_storage/GMAE/paper/training_reports/20261202_imagenet1k_camera_full_analysis')
VARIANTS=['fixed','camera_head','camera_token']
LABELS={'fixed':'Fixed','camera_head':'Camera Head','camera_token':'Camera Token'}
COLORS={'fixed':'#64748B','camera_head':'#087F8C','camera_token':'#8B5CF6'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':13,'axes.labelcolor':'#475569','text.color':'#18293B','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#CBD5E1','xtick.color':'#64748B','ytick.color':'#64748B','axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','legend.frameon':False,'savefig.facecolor':'white'})
sources=[];manifest={'protocol':'Old 20261130 400epoch ImageNet camera suite; original validation points, no smoothing','sources':sources,'assets':{}}
def source(path):
 sources.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
def save(fig,name):
 fig.savefig(OUT/name,dpi=220,bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
 manifest['assets'][name]={'size':Image.open(OUT/name).size}
def style(ax):
 ax.grid(axis='y',color='#E5EAF0',lw=.8);ax.set_axisbelow(True);ax.tick_params(length=0,pad=7)
def read(p):
 source(p)
 with p.open() as f:return list(csv.DictReader(f))
training={};probes={}
for v in VARIANTS:
 training[v]=[r for r in read(ROOT/'runs/imagenet1k_vitb_camera_ddp_20261130'/f'{v}_vitb_mask75_sf1_b4096_seed44'/'metrics.csv') if r['kind']=='val']
 probes[v]=read(ROOT/'evals/imagenet1k_vitb_camera_20261202/online_linear_probe_90ep'/v/'metrics.csv')
 assert len(training[v])==400 and len(probes[v])==90

fig,axs=plt.subplots(1,2,figsize=(10,3.05),gridspec_kw={'width_ratios':[1.35,1]},constrained_layout=True)
for ax in axs:style(ax);ax.set_xlabel('Pretraining epoch')
for v in VARIANTS:
 x=np.array([int(r['epoch']) for r in training[v]]);y=np.array([float(r['val_masked_mse']) for r in training[v]])
 axs[0].plot(x,y,color=COLORS[v],lw=1.6,marker='.',ms=1.5,label=LABELS[v])
 keep=x>=100;axs[1].plot(x[keep],y[keep],color=COLORS[v],lw=1.5,marker='.',ms=1.5)
axs[0].set_ylabel('Validation masked MSE');axs[0].set_xlim(1,400);axs[0].set_ylim(.0175,max(float(r['val_masked_mse']) for rows in training.values() for r in rows)*1.03)
axs[0].set_xticks([1,100,200,300,400]);axs[0].legend(loc='upper right',fontsize=10)
axs[1].set_xlim(100,400);axs[1].set_xticks([100,200,300,400]);axs[1].ticklabel_format(axis='y',style='plain',useOffset=False)
axs[1].text(.05,.96,'Epochs 100–400',transform=axs[1].transAxes,va='top',color='#64748B',fontsize=10)
save(fig,'pretrain_val_mse.png')

fig,ax=plt.subplots(figsize=(8.6,3.1),constrained_layout=True);style(ax)
for v in VARIANTS:
 x=[int(r['epoch']) for r in probes[v]];y=[float(r['lars_mean_cls_val_top1']) for r in probes[v]]
 ax.plot(x,y,color=COLORS[v],lw=2,marker='.',ms=2.7,label=LABELS[v])
 ax.scatter([x[-1]],[y[-1]],color=COLORS[v],s=25,zorder=3)
 label_y={'fixed':41.2,'camera_head':44.5,'camera_token':37.8}[v]
 ax.annotate(f'{y[-1]:.2f}%',xy=(90,y[-1]),xytext=(92.5,label_y),color=COLORS[v],va='center',fontsize=10.5,fontweight='bold',arrowprops=dict(arrowstyle='-',color=COLORS[v],lw=.8))
ax.set_xlim(1,103);ax.set_ylim(0,46);ax.set_xticks([1,30,60,90]);ax.set_xlabel('Linear-probe epoch');ax.set_ylabel('Validation Top-1 (%)');ax.legend(loc='lower right',fontsize=11)
save(fig,'online_lars_mean_cls_top1.png')

fig,ax=plt.subplots(figsize=(7.5,2.8),constrained_layout=True);style(ax)
for v in VARIANTS:
 x=[int(r['epoch']) for r in training[v]];y=[float(r['val_focal_mean']) for r in training[v]]
 ax.plot(x,y,color=COLORS[v],lw=1.8,marker='.',ms=1.5,label=LABELS[v])
ax.set_xlim(1,400);ax.set_xticks([1,100,200,300,400]);ax.set_xlabel('Pretraining epoch');ax.set_ylabel('Orthographic focal parameter');ax.legend(loc='upper right',fontsize=10)
save(fig,'pretrain_focal.png')

recon=REPORT/'layer1_recon_visual_grid.png';source(recon);im=Image.open(recon)
crops={
 'reconstruction_first3_rows.png':(20,114,1380,1132),
 'reconstruction_shark_row.png':(20,114,1380,466),
 'reconstruction_dogs_row.png':(20,809,1380,1127),
 'input_shark.png':(30,151,341,462),
 'reconstruction_shark_fixed.png':(373,151,684,462),
 'reconstruction_shark_head.png':(716,151,1027,462),
 'reconstruction_shark_token.png':(1060,151,1371,462),
}
for name,box in crops.items():
 im.crop(box).save(OUT/name)
 manifest['assets'][name]={'size':Image.open(OUT/name).size,'source':str(recon),'crop_xyxy':box,'selection':'first source row or first three source rows, not selected by model score; source pick_ids [100,3500,9200]','columns':'Ground Truth | Fixed | Camera Head | Camera Token; individual file suffix identifies column','mask_ratio':0.0}
layer2=REPORT/'layer2_voc_bsds_visuals.png';source(layer2);im=Image.open(layer2)
crops={
 'voc_first_row_with_labels.png':(15,102,1675,376),
 'voc_first_row.png':(15,133,1675,374),
 'bsds_fish_row.png':(15,1620,1675,1835),
 'bsds_first_row_with_labels.png':(15,1267,1675,1570),
}
for name,box in crops.items():
 im.crop(box).save(OUT/name)
 manifest['assets'][name]={'size':Image.open(OUT/name).size,'source':str(layer2),'crop_xyxy':box,'selection':'VOC first source example (val list index 10); BSDS fish is second preselected source example, first row is first preselected source example','columns':'Input | Ground Truth | Fixed | Camera Head | Camera Token','layers':16,'mask_ratio':0.0,'note':'BSDS colormaps use independent per-panel normalization as original source; compare spatial location, not absolute brightness. VOC white denotes predicted foreground.'}
(OUT/'assets_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(manifest['assets'],indent=2))

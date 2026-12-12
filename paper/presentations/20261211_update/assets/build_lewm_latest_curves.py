from pathlib import Path
import csv, io, hashlib, json
from datetime import datetime, timezone
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

repo=Path('/personal_fast_storage/GMAE')
out=repo/'paper/presentations/20261211_update/assets'
base=Path('/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_lewm_3d_20261209')
fonts=repo/'paper/presentations/20261112_gmae_improvements/assets/fonts'
for f in fonts.glob('NotoSansCJKsc-*.otf'): fm.fontManager.addfont(str(f))
plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'axes.titlesize':12,'axes.labelsize':11,'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#73849A','axes.labelcolor':'#102B43','text.color':'#102B43','xtick.color':'#102B43','ytick.color':'#102B43','pdf.fonttype':42,'axes.unicode_minus':False})
models=[('Head','lewm3d_s1_fix/camera_head_seed44','#2763ED'),('Head + S3Hard','lewm3d_s1_fix_canon_hard/camera_head_seed44','#7A42EB'),('Token','lewm3d_s1_fix/camera_token_seed44','#109D91')]
rows=[]; series={}; sources=[]
fields=['model','epoch','step','time','val_wm_pred_mse','val_wm_null_mse','val_masked_mse','val_wm_action_shuffle_delta','val_wm_z_eff_rank','val_wm_z_std_min','val_cf_delta_mse','source']
for label,rel,col in models:
 path=base/rel/'metrics.csv'; blob=path.read_bytes()
 raw=list(csv.DictReader(io.StringIO(blob.decode())))
 vals=[r for r in raw if r.get('kind')=='val' and all(r.get(k) for k in ['epoch','val_wm_pred_mse','val_wm_null_mse','val_masked_mse'])]
 bystep={r['step']:r for r in vals}; vals=sorted(bystep.values(),key=lambda r:float(r['epoch']))
 series[label]=vals
 for r in vals: rows.append({**{k:r.get(k,'') for k in fields},'model':label,'source':str(path)})
 sources.append({'model':label,'source':str(path),'sha256':hashlib.sha256(blob).hexdigest(),'val_rows':len(vals),'last_val':{k:vals[-1].get(k)for k in fields if k not in ['model','source']}})
with (out/'lewm_latest_curves.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(2,1,figsize=(6.8,4.81),dpi=240)
fig.subplots_adjust(left=.13,right=.98,bottom=.12,top=.84,hspace=.40)
handles=[Line2D([0],[0],color=c,lw=2.3,label=f'{l}（ep{int(float(series[l][-1]["epoch"]))}）')for l,r,c in models]
fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.52,1.005),frameon=False,handlelength=1.45,columnspacing=.8,handletextpad=.35)
fig.text(.52,.89,'实线：动作预测    虚线：沿用 A 特征',ha='center',va='center',fontsize=11)
for label,rel,c in models:
 v=series[label];x=[float(r['epoch'])for r in v]
 axs[0].plot(x,[float(r['val_wm_pred_mse'])for r in v],color=c,lw=1.7,marker='o',ms=1.7)
 axs[0].plot(x,[float(r['val_wm_null_mse'])for r in v],color=c,lw=1.45,ls=(0,(4,2)),alpha=.65)
 axs[1].plot(x,[float(r['val_masked_mse'])for r in v],color=c,lw=1.7,marker='o',ms=1.7)
axs[0].set_ylabel('特征预测 MSE ↓');axs[0].set_ylim(0,.43);axs[0].set_yticks([0,.1,.2,.3,.4])
axs[1].set_ylabel('遮挡重建 MSE ↓');axs[1].set_ylim(.015,.05);axs[1].set_yticks([.02,.03,.04,.05]);axs[1].set_xlabel('预训练轮次（原始验证点）')
for ax in axs:
 ax.set_xlim(0,102);ax.set_xticks([0,20,40,60,80,100]);ax.grid(color='#DCE4F0',linewidth=.7);ax.set_axisbelow(True)
fig.savefig(out/'lewm_latest_curves.png',dpi=280,facecolor='white')
fig.savefig(out/'lewm_latest_curves.pdf',facecolor='white')
plt.close(fig)
receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'sources':sources,'kind':'validation_only','smoothing':'none','duplicate_step_rule':'last row in metrics.csv','files':['lewm_latest_curves.png','lewm_latest_curves.pdf','lewm_latest_curves.csv'],'null_definition':'val_wm_null_mse: use source latent as target prediction (identity baseline), not a predictor receiving zero action'}
(out/'lewm_latest_curves_provenance.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(receipt,ensure_ascii=False,indent=2))

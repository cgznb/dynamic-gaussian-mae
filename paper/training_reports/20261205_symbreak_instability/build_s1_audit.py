from pathlib import Path
import csv,json,hashlib,math,collections
from datetime import datetime, timezone
import numpy as np
O=Path(__file__).resolve().parent
B=Path('/personal_fast_storage/GMAE/paper/training_reports/20261205_all_imagenet_audit/raw_curves/imagenet1k_vitb_pe2_cam_symbreak_20261203/s1_dual_crop/camera_head_seed44')
R=Path('/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_cam_symbreak_20261203/s1_dual_crop/camera_head_seed44')
sources={}
def read(p):
 s=p.read_bytes();sources[str(p)]=hashlib.sha256(s).hexdigest();return s
cfg=json.loads(read(B/'config.json'));read(B/'metrics.csv')
rows=list(csv.DictReader((B/'metrics.csv').open()))
def conv(r):
 d={}
 for k,v in r.items():
  if not v:continue
  try:d[k]=float(v)
  except ValueError:d[k]=v
 return d
rows=[conv(r)for r in rows];train=[r for r in rows if r['kind']=='train'];val=[r for r in rows if r['kind']=='val'];vi={int(r['epoch']):r for r in val}
ev=[json.loads(x)for x in read(R/'events.jsonl').decode().splitlines()]
for f in ['src/paper_exact_gmae.py','training/train_cam_symbreak_ddp.py']:
 p=R/'source'/f;read(p);assert sources[str(p)]==cfg['source_sha256'][f]
assert len(set((r['kind'],r['step'])for r in rows))==len(rows)
keys=['train_loss','train_masked_mse','train_full_mse','train_visible_mse','train_xview_mse','train_equiv_loss','train_anchor_loss','train_cam_sup_loss','train_canon_loss','train_camera_energy']
epochs=[]
for e in range(1,44):
 ts=[r for r in train if int(r['epoch'])==e]
 d={'epoch':e,'step':e*312,'train_logged_point_count':len(ts),'validation':vi[e]}
 d['logged_means']={k:float(np.mean([r[k]for r in ts]))for k in keys};d['logged_min']={k:float(min(r[k]for r in ts))for k in keys};d['logged_max']={k:float(max(r[k]for r in ts))for k in keys}
 if e>10:
  x=d['logged_means'];parts={'primary':x['train_masked_mse'],'weighted_xview':.5*x['train_xview_mse'],'weighted_equiv':.1*x['train_equiv_loss'],'weighted_anchor':.001*x['train_anchor_loss']};d['weighted_loss_components']=parts;assert abs(sum(parts.values())-x['train_loss'])<1e-6
 epochs.append(d)
ei={d['epoch']:d for d in epochs}
low=cfg['focal_length']*math.exp(-cfg['camera_max_log_focal_delta']);high=cfg['focal_length']*math.exp(cfg['camera_max_log_focal_delta'])
result={'audited_at_utc':datetime.now(timezone.utc).isoformat(),'scope':'Read-only CPU audit of frozen CSV and saved source/events; no checkpoint loading or new inference','config':cfg,'source_sha256':sources,'source_hashes_match_config':True,'duplicates':0,'lifecycle':[e for e in ev if e.get('event',e.get('kind'))not in ('train','validation')],'epoch_summaries':epochs,'window_train_rows':[r for r in train if 20<=r['epoch']<=40],'window_validation_rows':[r for r in val if 15<=r['epoch']<=43],'focal_bounds':[low,high],'camera_saturation_fraction':None,'gradient_norm_available':False,'interpretation':{
 'strongest_observation':'Primary reconstruction worsens ep24->26 while total training objective decreases because weighted cross-view and equivariance losses improve more than primary worsens.',
 'geometry_association':'Focal increases and Gaussian spatial radius decreases; the product of their aggregate means changes much less. This is consistent with camera/geometry scale compensation, but not a per-image causal or true-depth test.',
 'not_canonical_constraint_failure':'S1 canonical_mode=none; canonical loss is zero, so geometry gauge is not directly normalized by canonical priors.',
 'no_global_upper_saturation_evidence':'Mean focal remains far below upper bound. Min/max/raw logits/tail saturation rates were not logged, so per-sample saturation cannot be ruled out.',
 'excluded_direct_events':['No resumed event or duplicated step','Cross-view ramp is finished by epoch10; LR warmup finished at epoch20; neither switches at epoch25-26','Canonical and camera supervision losses are zero; no new term starts at epoch26'],
 'logging':'Train points represent current optimizer step (8 microbatches x64 images x8GPUs=4096 paired examples), sampled every20 steps plus epoch end. Epoch summaries are logged-point means. Primary MSE averages the two crop reconstructions. Camera energy uses raw pre-tanh camera parameters from crop A, not physical focal variance or mean of both crops.',
 'limits':'No per-module gradient norms, update norms, focal quantiles/saturation rates, visibility/offscreen mass, or paired per-image counterfactuals were logged.'}}
(O/'s1_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
for name,rr in [('s1_train_window.csv',result['window_train_rows']),('s1_val_window.csv',result['window_validation_rows'])]:
 with (O/name).open('w',newline='')as f:
  w=csv.DictWriter(f,list(rr[0]),extrasaction='ignore');w.writeheader();w.writerows(rr)
md=[]
def p(s=''):md.append(s)
def table(h,rs):
 p('| '+' | '.join(h)+' |');p('| '+' | '.join(['---']*len(h))+' |')
 for r in rs:p('| '+' | '.join(map(str,r))+' |')
 p()
p('# S1 dual-crop Camera Head：ep20–40波动审计');p()
p('最强的观测不是所有loss同时爆炸，而是：ep24→26主重建MSE恶化，跨视角和等变目标却下降，总训练目标仍下降；与此同时焦距上升、高斯空间范围缩小。这符合多目标竞争和相机/几何共同调整的轨迹，但没有梯度干预证据可把某一项指定为唯一原因。');p()
p('使用2026-12-05总审计的固定CSV快照（43轮、707个train日志点、43个val点）及原始events。源码哈希匹配config，无重复step，events只有started、train、validation，无resumed。全部分析只读CPU，没有加载checkpoint、推理或训练。');p()
p('## 先分清曲线');p()
p('训练总目标（epoch≥10）：L = primary masked MSE + 0.5×cross-view MSE + 0.1×equivariance loss + 0.001×camera anchor loss。S1 canonical_mode=none，所以canonical loss始终0；也没有camera标签监督。primary是两张crop各自重建MSE的平均，cross-view是在重叠区域把一张crop的高斯用另一张crop相机渲染后计算的误差；equiv要求相机随已知裁剪变换保持一致。');p()
p('train日志每20步采样当前optimizer step，8个microbatch×64图×8GPU=4096个paired examples；下表是日志点均值，不是完整epoch所有图的均值。validation主指标是固定4096图的单视图CenterCrop、mask75；512图的相机干预使用全图MSE，不能与4096图masked MSE混为一项。');p()
table(['ep','主重建','0.5×xview','0.1×equiv','0.001×anchor','训练total','val masked'],[[e,*[f"{ei[e]['weighted_loss_components'][k]:.7f}"for k in ['primary','weighted_xview','weighted_equiv','weighted_anchor']],f"{ei[e]['logged_means']['train_loss']:.7f}",f"{vi[e]['val_masked_mse']:.7f}"]for e in [20,24,25,26,27,28,29,30,34,36,38,40,43]])
p('ep24→26，主重建日志均值0.028829→0.032365（+12.27%），验证masked MSE0.023017→0.031123（+35.22%）；但加权xview下降0.002083、加权equiv下降0.003653，超过主重建上升0.003536，故total反而由0.108703降到0.106703。模型在整体目标上仍得到改进，单一重建曲线却会出现峰。该加和是从CSV逐项核对的数值事实；它不能证明对应梯度在参数空间的夹角。');p()
p('## 尖峰发生前后');p()
idx={int(r['step']):r for r in train}
table(['ep/step','UTC','主MSE','xview','equiv','anchor raw','raw camera energy','total'],[[f"{int(idx[s]['epoch'])}/{s}",idx[s]['time'],*[f"{idx[s][k]:.6f}"for k in ['train_masked_mse','train_xview_mse','train_equiv_loss','train_anchor_loss','train_camera_energy','train_loss']]]for s in [7720,7760,7780,7800,7820,7860,7880,7920,7980,8112,8240,8424,9360]])
p('可见持续相机偏移信号先在ep25末变强：step7780→7800，anchor从0.0371升到0.1216，raw camera energy从0.0553升到0.0927；ep26多个日志点持续偏高，主MSE随后出现0.033–0.037范围峰。该窗口没有每步完整日志，也没有训练focal分布，不能据20步采样确定严格的因果先后。');p()
p('注意camera energy计算的是crop A相机网络未过tanh限制的原始三个输出的平方均值；anchor计算的是两crop有效相机参数的batch均值平方和。两者定义不同，也都不是物理焦距误差。anchor raw从0.00415升到0.20341，看起来约49倍，但乘0.001后仅0.00000415→0.00020341，在total中仍很小。');p()
p('## 相机与高斯几何共同漂移');p()
table(['ep','focal mean±SD','focal CV','shift RMS','centroid xy RMS','|centroid z|','rxy','高斯scale','mean(f)×mean(rxy)'],[[e,f"{vi[e]['val_focal_mean']:.2f}±{vi[e]['val_focal_std']:.2f}",f"{100*vi[e]['val_focal_cv']:.2f}%",f"{vi[e]['val_shift_rms']:.4f}",f"{vi[e]['val_gauss_centroid_xy_rms']:.4f}",f"{vi[e]['val_gauss_centroid_z_abs']:.4f}",f"{vi[e]['val_gauss_rxy_mean']:.4f}",f"{vi[e]['val_gauss_gscale_mean']:.4f}",f"{vi[e]['val_focal_mean']*vi[e]['val_gauss_rxy_mean']:.2f}"]for e in [20,24,25,26,27,28,29,30,34,40,43]])
p('ep24→26，focal498.62→766.51（+53.73%），rxy1.76861→1.19966（−32.17%），二者均值乘积881.87→919.56（+4.27%）。这与“焦距放大投影、点云缩小补偿”相符。均值乘积仅为描述性近似，忽略逐图相关、深度、透明度与协方差，不能作为投影不变的证明。S1没有规范化约束，rxy/gscale等偏移不是违反已启用约束；这也是S1与S13软规范、S3硬规范必须分开解释的原因。');p()
p(f'有效focal理论边界为560×exp(±1.2)，即{low:.2f}–{high:.2f}；有效shift各分量范围±1.5。ep24–40的focal均值约499–880，标准差约99–193，shift RMS约0.095–0.121，没有整体贴上界的证据。但是日志没有focal min/max、分位数或tanh饱和比例，所以无法排除少量样本/训练crop接近边界。不能把raw energy增加直接叫做上界饱和。');p()
p('## 验证与相机干预');p()
table(['ep','val masked/full','dual xview','dual logf MAE','dual shift MAE','dual focal corr','CF原生full MSE','CF均值full MSE','CF均值−原生','CF打乱−原生'],[[e,f"{vi[e]['val_masked_mse']:.6f}/{vi[e]['val_full_mse']:.6f}",f"{vi[e]['val_dual_xview_mse']:.6f}",f"{vi[e]['val_dual_logf_mae']:.6f}",f"{vi[e]['val_dual_shift_mae']:.6f}",f"{vi[e]['val_dual_focal_corr']:.6f}",f"{vi[e]['val_cf_pred_cam_mse']:.6f}",f"{vi[e]['val_cf_mean_cam_mse']:.6f}",f"{vi[e]['val_cf_delta_mse']:.6f}",f"{vi[e]['val_cf_shuffle_delta_mse']:.6f}"]for e in [20,24,25,26,27,29,30,34,40,43]])
p('ep26原生相机CF全图MSE0.030871，替换全局均值0.047950，损失0.017079；相机依赖仍然存在，没有像旧版相机那样退化为几乎可被常数替代。dual logf MAE改善0.19524→0.17732、corr0.8263→0.8512；但shift MAE和验证dual xview在ep26略变差，因此不是所有验证约束一起改善。dual corr是相机log-f变化对已知裁剪缩放的相关性，不是物理相机真值精度。');p()
p('ep26后并非持续数值发散：val MSE总体回落，中间ep30/34/36/38仍有反复；ep43降到0.022224，首次低于峰前ep24的0.023017。至快照最后43轮可说“已经恢复并超过峰前重建水平”，不能从仅43轮推断完整400轮收敛。');p()
p('## 排除项与剩余不确定性');p()
p('该run无恢复事件、无重复step。cross-view权重在ep10达到0.5，主LR在ep20热身结束后连续余弦下降；ep24/25/26 LR分别0.001599562/0.001599316/0.001599015，相机参数组乘0.1。ep26没有新的约束项突然启用。clip_grad_norm=1.0已开启，但未记录裁剪前梯度范数或裁剪频率，因此不能说完全没有梯度冲突/异常，也不能凭结果断言应继续加大裁剪。');p()
p('最有针对性的后续取证是同时保存各loss对共享encoder、相机、高斯模块的梯度范数/夹角，相机分位数与饱和率、高斯可见率和offscreen比例；固定同一checkpoint做相机/几何受控替换。若做新训练对照，可单独改变xview/equiv权重或分支LR，或补相同预算S1+规范化，检验权衡是否缓和。现在没有启动这些实验，也没有从当前相关性宣称已定位唯一根因。');p()
p('完整epoch聚合、窗口原始记录、生命周期事件、config与源文件SHA256见 `s1_audit.json`；窗口CSV为 `s1_train_window.csv`、`s1_val_window.csv`。')
(O/'s1_audit.md').write_text('\n'.join(md)+'\n')
print(json.dumps({'output':str(O),'source_hashes_match':True,'epochs':len(val),'train_points':len(train),'lifecycle':result['lifecycle'],'max_loss_decomposition_error':max(abs(sum(e['weighted_loss_components'].values())-e['logged_means']['train_loss'])for e in epochs if 'weighted_loss_components'in e)},ensure_ascii=False,indent=2))

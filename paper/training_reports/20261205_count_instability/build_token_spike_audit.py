import csv,json,hashlib,collections,math
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
B=Path('/personal_fast_storage/GMAE/paper/training_reports/20261205_all_imagenet_audit/raw_curves/imagenet1k_vitb_count_only_camera_ddp_20261202')
R=Path('/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_count_only_camera_ddp_20261202')
O=Path(__file__).resolve().parent
out={'audited_at_utc':datetime.now(timezone.utc).isoformat(),'scope':'CPU read-only audit of frozen CSV, saved source, and lifecycle events; no checkpoint loading, inference, or training','runs':{},'sources_sha256':{}}
def track(p):
 raw=p.read_bytes();out['sources_sha256'][str(p)]=hashlib.sha256(raw).hexdigest();return raw

def conv(r):
 d={}
 for k,v in r.items():
  if not v:continue
  try:d[k]=float(v)
  except ValueError:d[k]=v
 return d
for tag,bounds in [('camera_token_max1024',(40,65)),('camera_head_max512',(115,170))]:
 p=next(B.glob(tag+'*/metrics.csv'));track(p);rows=[conv(r)for r in csv.DictReader(p.open())];cfg=json.loads(track(p.parent/'config.json'));events=[json.loads(x)for x in track(R/p.parent.name/'events.jsonl').decode().splitlines()]
 source=R/p.parent.name/'source/training/train_imagenet_count_only_camera_ddp.py';track(source)
 assert out['sources_sha256'][str(source)]==cfg['source_sha256']['training/train_imagenet_count_only_camera_ddp.py']
 lifecycle=[e for e in events if e['kind']not in ['train','validation']]
 grouped=collections.defaultdict(list)
 for r in rows:grouped[(r['kind'],int(r['step']))].append(r)
 duplicates=[{'kind':k[0],'step':k[1],'records':v}for k,v in grouped.items()if len(v)>1]
 # Preserve last emitted record for replayed steps. No duplicated steps in focal audit windows.
 unique=sorted([v[-1]for v in grouped.values()],key=lambda r:(r['step'],r['kind']))
 train=[r for r in unique if r['kind']=='train'];val=[r for r in unique if r['kind']=='val']
 per_epoch=[]
 for v in val:
  e=int(v['epoch']); ts=[r for r in train if int(r['epoch'])==e]
  d={'epoch':e,'step':int(v['step']),'val':v,'train_log_point_count':len(ts)}
  for key in ['train_masked_mse','train_full_mse','train_visible_mse','train_total_loss','train_expected_count','train_sampled_count_mean','train_policy_loss','train_cardinality_penalty','train_camera_energy']:
   a=np.asarray([r[key]for r in ts]);d[key+'_logged_mean']=float(a.mean());d[key+'_logged_max']=float(a.max());d[key+'_logged_min']=float(a.min());d[key+'_logged_maxabs']=float(abs(a).max())
  per_epoch.append(d)
 lo,hi=bounds
 windows=[(45,49),(50,51),(52,56)]if 'token'in tag else [(120,126),(142,150),(151,160),(180,190),(290,312)]
 phase=[]
 for a,z in windows:
  t=[r for r in train if a<=int(r['epoch'])<=z];v=[r for r in val if a<=int(r['epoch'])<=z]
  phase.append({'epochs':[a,z],'train_log_points':len(t),'validation_points':len(v),'means':{k:float(np.mean([r[k]for r in rr]))for k,rr in [('train_masked_mse',t),('train_policy_loss',t),('train_expected_count',t),('train_camera_energy',t),('val_masked_mse',v),('val_expected_count',v),('val_focal_mean',v),('val_focal_std',v),('lr',v)]}})
 tw=[r for r in train if lo<=r['epoch']<=hi];vw=[r for r in val if lo<=r['epoch']<=hi]
 corr={'train_logged_mse_vs_expectedK':float(np.corrcoef([r['train_masked_mse']for r in tw],[r['train_expected_count']for r in tw])[0,1]),'val_mse_vs_expectedK':float(np.corrcoef([r['val_masked_mse']for r in vw],[r['val_expected_count']for r in vw])[0,1]),'val_mse_vs_focal':float(np.corrcoef([r['val_masked_mse']for r in vw],[r['val_focal_mean']for r in vw])[0,1]),'note':'Descriptive only; trends, adaptation, and unobserved gradients confound correlations'}
 out['runs'][tag]={'run_dir':str(R/p.parent.name),'config':cfg,'lifecycle':lifecycle,'duplicate_steps':duplicates,'window_epoch_bounds':[lo,hi],'window_train_rows':tw,'window_validation_rows':vw,'all_epoch_summaries':per_epoch,'phase_summaries':phase,'descriptive_correlations':corr,'source_hash_matches_config':True,'last_frozen_validation':val[-1]}
 fields=['epoch','step','val_masked_mse','val_expected_count','val_generated_count_mean','val_generated_count_std','val_generated_count_min','val_generated_count_max','val_focal_mean','val_focal_std','val_tx_mean','val_tx_std','val_ty_mean','val_ty_std','val_camera_energy','lr','time']
 with (O/(tag+'_window_validation.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,fields,extrasaction='ignore');w.writeheader();w.writerows(vw)
 with (O/(tag+'_window_train.csv')).open('w',newline='')as f:
  fields=list(tw[0]);w=csv.DictWriter(f,fields,extrasaction='ignore');w.writeheader();w.writerows(tw)

out['interpretation']={
 'token_primary_observation':'At logged step15460/epoch50, expected K rises 124.38->392.56 while masked train MSE rises .0248357->.0356977; sampled K closely follows expected K. Validation also worsens at epoch50 and recovers by epoch51-52.',
 'head_primary_observation':'Train and validation MSE both progressively worsen after epoch125, peaking near epoch155-160, with increasing expected K and gradual focal drift. No resume event exists. Partial recovery by epoch312 does not beat best epoch125.',
 'supported_exclusions':['not only validation noise: fixed-image/fixed-mask deterministic-count validation changes too','not merely a positive policy-loss spike: raw reconstruction MSE itself rises','token spike does not coincide with recorded resume','neither window coincides with LR reset or warmup end','token spike is earlier than epoch50 checkpoint milestone; saving happens after validation','counts remain far below maximum at token spike, with sampled mean tracking predicted expectation','head has no recorded restart and no duplicated step'],
 'not_excluded':['unlogged gradient spike','shared-encoder effects of score-function count gradient','camera/Gaussian adaptation and changing active query prefix','training batch / augmentation / image-composition effects as initiating trigger','numerical or optimizer-state effects not exposed by aggregate finite-loss telemetry'],
 'logging_semantics':'Each train CSV point is the current optimizer step: 4 microbatches x 128 images x 8 GPUs =4096, logged every20 steps plus epoch end. It is not an average over20 steps. Per-epoch training means here average logged points, not all training images.',
 'scientific_limit':'Observed simultaneous count movement is an association; the logs do not isolate whether count-policy change caused reconstruction degradation or responded to it. Policy-loss scalar size is not gradient norm.'}
(O/'token_spike_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
md=[]
def p(s=''):md.append(s)
def table(h,rows):
 p('| '+' | '.join(h)+' |');p('| '+' | '.join(['---']*len(h))+' |')
 for row in rows:p('| '+' | '.join(map(str,row))+' |')
 p()
p('# Count-only Token短峰与Head512长段退化审计');p()
p('采用2026-12-05总审计保存的冻结CSV，配合各run的原始events.jsonl和已封存训练源码。训练源码哈希与各自config记录一致。本次没有加载checkpoint、GPU推理、启动训练或改动现有任务。');p()
p('最清晰的差异：Token max1024在ep50发生伴随预测K跳升的短暂重建尖峰，ep51–52恢复；Head max512在ep125后训练和验证一起持续退化数十轮，后面缓慢恢复但截至冻结ep312仍未超过ep125。它们不是同一种时间尺度的波动。');p()
p('## 日志口径');p()
p('train点每20 optimizer steps记录一次，另外记录epoch末尾；每点是当前step的4个microbatch×128图×8GPU=4096图平均，不是最近20step平均。因此下文“训练日志点均值”不是完整epoch的全样本均值。验证每epoch用同一4096张图、同一val_seed1044生成的固定mask、确定性count，验证MSE不含policy或count penalty。');p()
p('目标函数为 masked RGB MSE + REINFORCE surrogate + 0.003×E[K]/512。计数采用有上限Poisson分布，推理为确定性K；decoder只激活查询前缀[:K]。相机、高斯、计数通过共享特征与重建目标共同适应。policy标量可正可负，不能把标量大小当成梯度范数。');p()
p('## Token：step15460的短峰');p()
x=out['runs']['camera_token_max1024'];tr={int(r['step']):r for r in x['window_train_rows']};va={int(r['epoch']):r for r in x['window_validation_rows']}
table(['step','epoch','train MSE','E[K]','sampled K均值','K范围','policy','count penalty','camera energy','LR'],[[s,int(tr[s]['epoch']),f"{tr[s]['train_masked_mse']:.8f}",f"{tr[s]['train_expected_count']:.3f}",f"{tr[s]['train_sampled_count_mean']:.3f}",f"{int(tr[s]['train_sampled_count_min'])}–{int(tr[s]['train_sampled_count_max'])}",f"{tr[s]['train_policy_loss']:+.7f}",f"{tr[s]['train_cardinality_penalty']:.7f}",f"{tr[s]['train_camera_energy']:.6f}",f"{tr[s]['lr']:.8f}"]for s in [15420,15440,15460,15480,15500,15580,15600,15680,15912,16224]])
p('首个捕获到的大峰为ep50/step15460，2026-12-03 01:38:33 UTC。相较step15440，train MSE升43.74%，预测E[K]从124.38升到392.56（3.16倍），抽样均值392.38紧贴预测均值。它不是只有抽样噪声偏大而预测K未变的情况；最大单图K540也未接近上限1024。前一日志与该峰之间有20步缺口，无法定位具体哪一步首先触发。');p()
p('count penalty从0.0007288升至0.0023002，但原始MSE本身就由0.02484升至0.03570，因此“只是正则项把total loss抬高”可排除。峰值policy约+4.29e-5，没有对应的大标量尖峰；这不能排除未记录的policy梯度突变。训练camera energy仅从0.02779到0.02866，并非相机输出量级崩溃。');p()
table(['ep','step','val MSE','val K mean±SD','K min–max','focal mean±SD','tx','ty','camera energy'],[[e,int(va[e]['step']),f"{va[e]['val_masked_mse']:.8f}",f"{va[e]['val_generated_count_mean']:.3f}±{va[e]['val_generated_count_std']:.3f}",f"{int(va[e]['val_generated_count_min'])}–{int(va[e]['val_generated_count_max'])}",f"{va[e]['val_focal_mean']:.3f}±{va[e]['val_focal_std']:.3f}",f"{va[e]['val_tx_mean']:.6f}",f"{va[e]['val_ty_mean']:.6f}",f"{va[e]['val_camera_energy']:.6f}"]for e in [47,48,49,50,51,52,53,55]])
p('val ep49→50 MSE增加14.79%，并伴随K均值152.95→199.43和跨图K离散度升高；ep51回到0.0263937/K132.94±1.57，ep52降至0.0257132，比ep49更好。训练ep51前半仍高，epoch末验证恢复，符合先震荡后适应的时序。相机focal只112.313→112.908→112.487，tx/ty均约千分之一量级，没有持续几何参数失控。');p()
p('Token有两次恢复：step9500（2026-12-02 17:32 UTC）、step12800（2026-12-03 00:27 UTC）。后者到峰值隔2660步=8.53epoch，峰不是恢复后的第一批。因重放有4个重复train step：9520/9540/9560/12820，均不在ep50尖峰窗口；本审计全程统计按kind/step保留最后记录，窗口内部无重复。');p()
p('LR在step15440→15460为9.85216e-5→9.85152e-5，平滑下降；warmup早在ep20结束。ep50里程碑checkpoint保存在step15600验证之后，尖峰已经发生，不能把额外checkpoint保存当作触发原因。');p()
p('## Head512：ep125后持续优化退化');p()
x=out['runs']['camera_head_max512'];ee={d['epoch']:d for d in x['all_epoch_summaries']}
table(['ep','train MSE日志均值','val MSE','train K日志均值','val K','focal','tx','ty','camera energy','policy日志均值'],[[e,f"{ee[e]['train_masked_mse_logged_mean']:.7f}",f"{ee[e]['val']['val_masked_mse']:.7f}",f"{ee[e]['train_expected_count_logged_mean']:.2f}",f"{ee[e]['val']['val_expected_count']:.2f}",f"{ee[e]['val']['val_focal_mean']:.3f}",f"{ee[e]['val']['val_tx_mean']:.6f}",f"{ee[e]['val']['val_ty_mean']:.6f}",f"{ee[e]['val']['val_camera_energy']:.6f}",f"{ee[e]['train_policy_loss_logged_mean']:+.7f}"]for e in [120,125,130,135,140,142,145,150,155,160,170,180,190,250,300,312]])
p('ep125为冻结曲线最优val0.0220043。ep155 val0.0270789（+23.06%）；对应训练日志点均值0.020721→0.025693（+23.99%）。训练和验证一起恶化，不符合典型“训练继续变好、只有验证变差”的过拟合模式。ep125–155不是一个瞬时batch噪声事件。');p()
p('从ep120–126到ep151–160，训练日志平均K由136.06升到183.72，valK由125.31升到172.97；focal均值115.97→117.12，camera energy下降0.02213→0.02044。policy均值从−0.000317到−0.000186，绝对量级没有随MSE上升而爆发。计数与投影缓慢迁移和重建变差同时存在，但没有证据把其中某一项定为唯一原因。');p()
p('关键反证：ep155→312时valK约190.61→190.84，几乎相同，focal却继续117.17→125.32，而valMSE恢复0.02708→0.02244。因此“高斯越多就一定越差”或“focal上升就一定越差”均不能解释整个轨迹；高斯参数对当前K与投影的适应程度很关键。截至ep312仍比ep125最优差约1.99%。');p()
p('Head512 events只有started，无resumed，无重复step；窗口内LR平滑下降，无warmup切换，无新任务/训练配置切换证据。没有grad-norm或各参数组更新范数日志，无法据有限MSE排除梯度波动。clip_grad_norm=null说明当前未启用梯度裁剪。');p()
p('## 可支持的判断与下一步取证');p()
p('最强的直接证据是Token的预测计数突变与重建尖峰同步，并在一两轮恢复；Head512则是计数/相机/高斯共同适应过程中的长期重建退化。它们都不是仅policy标量造成的假峰，也不只出现在随机训练样本上。日志可以排除紧邻恢复、学习率硬切换、checkpoint里程碑触发等解释，但不能单凭相关性区分“计数先坏导致重建坏”与“共享特征/高斯先变、计数跟随”。');p()
p('后续诊断应保存分模块grad norm、update norm，计数分位数/饱和比例、每样本MSE与K联合分布、相机梯度，并对同一checkpoint/同一验证图固定K与固定相机做受控推理。若要改训练，优先单独测试count head较小LR或更新速率、稳定计数约束、梯度裁剪，保留原实验对照；当前尚未执行这些实验，不能承诺改善。');p()
p('所有窗口原始CSV、完整epoch日志聚合、重启事件、source哈希均见 `token_spike_audit.json` 与四份 `*_window_*.csv`。')
(O/'token_spike_audit.md').write_text('\n'.join(md)+'\n')
print('wrote',O/'token_spike_audit.md')
print(json.dumps({k:v['descriptive_correlations']for k,v in out['runs'].items()},ensure_ascii=False))

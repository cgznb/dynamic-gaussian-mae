from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, json

OUT = Path(__file__).resolve().parent
BASE = Path('/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet1k_vitb_camera_20261202')
PROBE = BASE / 'online_linear_probe_90ep'
VARIANTS = ('fixed', 'camera_head', 'camera_token')
NAMES = {'fixed':'Fixed', 'camera_head':'Camera Head', 'camera_token':'Camera Token'}
HEADS = ('lars_mean','lars_cls','lars_mean_cls','adamw_mean','adamw_cls')
sources = {}
def read_json(path):
    raw = path.read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)
layers = {f'layer{i}':read_json(BASE/f'layer{i}_summary.json') for i in (1,2,3)}
online = read_json(PROBE/'suite_summary.json')
rows_by_variant = {}
checks = []
completions = {}
manifests = {}
for v in VARIANTS:
    completions[v] = c = read_json(PROBE/v/'completion.json')
    manifests[v] = read_json(PROBE/v/'run_manifest.json')
    p=PROBE/v/'metrics.csv'
    sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    rows = list(csv.DictReader(p.open()))
    rows_by_variant[v] = rows
    assert len(rows)==90 and [int(r['epoch']) for r in rows]==list(range(1,91))
    assert c['epochs_completed']==90 and c['global_step']==28080 and c['status']=='completed'
    for h in HEADS:
        s=online['variants'][v]
        assert s['final_val'][h]==c['final_val'][h]
        for metric in ('val_loss','val_top1','val_top5'):
            assert abs(float(rows[-1][h+'_'+metric])-s['final_val'][h][metric])<1e-8
        assert max(float(r[h+'_val_top1']) for r in rows)==s['best_val'][h]['val_top1']
    checks.append(f'{v}: summary/completion/90 CSV rows agree; 5 heads x 90 epochs; 28,080 steps')

voc_baseline=read_json(OUT/'voc_all_foreground_baseline.json')
old_manifest=read_json(Path('/personal_fast_storage/GMAE/paper/training_reports/20261203_imagenet1k_camera_result_analysis/source_manifest.json'))
old_matches=[]
for source, expected in old_manifest['sources_sha256'].items():
    actual=hashlib.sha256(Path(source).read_bytes()).hexdigest()
    old_matches.append({'path':source,'matches_20261203_manifest':actual==expected})
    assert actual==expected

# Flatten all reported numeric metrics without recomputing model inference.
flat=[]
def flatten(obj, path=()):
    if isinstance(obj,dict):
        for k,v in obj.items(): flatten(v,path+(str(k),))
    elif isinstance(obj,(int,float)):
        flat.append({'metric_path':'/'.join(path),'value':obj})
for k,v in layers.items(): flatten(v,(k,))
flatten(online,('online_linear_probe',))
with (OUT/'downstream_metrics_flat.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['metric_path','value']);w.writeheader();w.writerows(flat)

curve_rows=[]
for v,rows in rows_by_variant.items():
    for r in rows:
        for h in HEADS:
            curve_rows.append({'variant':v,'head':h,'epoch':int(r['epoch']),
                **{k:float(r[h+'_'+k]) for k in ('lr','train_loss','train_top1','val_loss','val_top1','val_top5')}})
with (OUT/'downstream_online_curves_raw.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(curve_rows[0]));w.writeheader();w.writerows(curve_rows)

coverage={
 'imagenet1k_vitb_camera_ddp_20261130':{'variants':list(VARIANTS),'evaluated':True,'suite':str(BASE),'tasks':['ImageNet mask0 reconstruction','camera intervention (head/token only)','ImageNet kNN','cached linear probe','online linear probe','VOC binary foreground','VOC object localization','BSDS boundaries']},
 'imagenet1k_vitb_count_only_camera_ddp_20261202':{'evaluated':False,'meaning':'No downstream results or completion receipts found in current shared evals / run directories; training metrics alone are not downstream evaluations'},
 'imagenet1k_vitb_paper_exact_v2_pinhole_20261202':{'evaluated':False,'meaning':'No downstream results or completion receipts found in current shared evals / run directories'},
 'imagenet1k_vitb_pe2_cam_symbreak_20261203':{'evaluated':False,'meaning':'No downstream results or completion receipts found in current shared evals / run directories'}
}
result={'audited_at_utc':datetime.now(timezone.utc).isoformat(),'scope':'Read-only audit of existing results, no new training or GPU inference; absence scoped to inspected local/shared experiment roots',
 'coverage':coverage,'voc_all_foreground_baseline':voc_baseline,'checks':checks,'prior_report_sources_match':old_matches,'sources_sha256':sources,'layers':layers,'online_linear_probe':online,'online_completions':completions,'online_manifests':manifests,
 'uncertainty':{'pretraining_seeds':1,'probe_seeds':1,'across_seed_sd':None,'paired_predictions_available':False,'paired_significance':None},
 'fit_counts':{'cached_train_holdout_lr_fits':27,'cached_full_training_fits':12,'online_heads':15,'total_heads_fit':54,'independent_pretraining_seeds':1}}
(OUT/'downstream_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')

md=[]
def p(s=''): md.append(s)
def table(headers,rows):
    p('| '+' | '.join(headers)+' |');p('| '+' | '.join(['---']*len(headers))+' |')
    for row in rows:p('| '+' | '.join(map(str,row))+' |')
    p()
def pair(d):return f"{d['val_top1']:.3f} / {d['val_top5']:.3f}"
def cachedpair(d):return f"{d['top1']:.3f} / {d['top5']:.3f}"
p('# ImageNet 下游评估审计（2026-12-05）');p()
p('当前共享目录仅确认旧版 `imagenet1k_vitb_camera_ddp_20261130` 三模型完成正式下游。新 count-only、Paper-Exact v2、camera symmetry-breaking 三条家族未发现下游结果回执。此结论限定本次检查的仓库和共享实验根，不等价于对所有外部存储做穷举。');p()
p('旧版三个 backbone 为同一预训练 seed44，均完成400轮；评测用 best.pt 分别为 Fixed ep396、Head ep394、Token ep377。54个拟合的分类头不代表54个预训练种子。单seed无跨seed SD；当前没有逐样本预测表可支持配对显著性检验。');p()
p('本次重读原始 layer1/2/3 JSON、在线 suite_summary、三个 completion、run_manifest 和270条 epoch CSV；所有旧报告列出的16份源文件哈希均未改变。每模型5头均90轮、28,080步，最后完成时间为2026-12-03 03:54:05 UTC。未重新加载或重算大checkpoint。');p()
p('## 已做哪些任务、怎么评价');p()
table(['任务','数据/分母','是否拟合下游头','指标与解释'],[
['重建','ImageNet val 50,000；mask0','否','MSE↓、逐图PSNR均值↑、SSIM↑、本地rFID↓。属于重建泛化评测，不能替代表征评测。'],
['相机干预','ImageNet val子集4,096；mask0/mask75','否','原生相机、均值相机、强制(150,0,0)的MSE；干预后不重新适应高斯。'],
['kNN','ImageNet train1,281,167→val50,000；mask0','否','k=1/10/20，余弦加权T=0.07；Top-1/Top-5。'],
['缓存线性探测','同上，Resize256+CenterCrop224单视图','是，仅BN+Linear','90轮LARS；3读出；训练集内10K holdout选择LR，不用val选LR。'],
['在线线性探测','同上，训练RandomResizedCrop+翻转','是，仅BN+Linear','每模型5头各90轮；LARS Mean/CLS/Mean+CLS及AdamW Mean/CLS；最终与最佳分开。'],
['VOC前景分割','VOC2012 val1,449；mask0','否','逐图二值前景IoU/Dice及pooled指标；不是VOC21类mIoU。'],
['VOC定位','全1,449 / 单物体695；mask0','否','预测前景外接框与GT框的最佳IoU、CorLoc@.5；不是多类检测mAP。'],
['BSDS边缘','BSDS500 test200；mask0','否','ODS：全数据集最佳统一阈值F1；OIS：每图最佳阈值；AP：PR曲线积分。']])
p('尚未确认做过：这些 ImageNet 新家族的任何冻结probe；标准端到端ImageNet分类fine-tuning；COCO标准box/mask AP；VOC21类语义分割；有真实深度标签的深度误差；多seed复现。数据集已下载不等于任务已经评测。');p()
p('所有已有分类probe均冻结encoder；它们回答“特征是否可被简单分类器使用”。零样本VOC/BSDS回答“无需任务训练的高斯层次是否对齐物体/边缘”。两种问题不能用同一个指标代替。');p()
p('## 在线90轮结果');p()
p('数字为Top-1 / Top-5（%），N=50,000；最终第90轮是固定训练预算结果。最佳以验证Top-1选轮，所列Top-5取同一轮，不独立选优。');p()
table(['头','Fixed final','Head final','Token final','Head−Fixed Top-1 pp','Token−Fixed Top-1 pp'],[
[h,*[pair(online['variants'][v]['final_val'][h]) for v in VARIANTS],f"{online['variants']['camera_head']['final_val'][h]['val_top1']-online['variants']['fixed']['final_val'][h]['val_top1']:+.3f}",f"{online['variants']['camera_token']['final_val'][h]['val_top1']-online['variants']['fixed']['final_val'][h]['val_top1']:+.3f}"] for h in HEADS])
table(['头','Fixed best','Head best','Token best'],[[h,*[pair(online['variants'][v]['best_val'][h])+f" @ep{online['variants'][v]['best_val'][h]['epoch']}" for v in VARIANTS]] for h in HEADS])
p('Head的CLS提升在LARS与AdamW均约3.1–3.2pp，Mean+CLS提升1.582pp；Mean基本持平。Token五头均低于Fixed。Mean+CLS维度1536，单读出768；拼接相对单读出的优势包含更多维度和分类头参数。');p()
table(['模型','Mean+CLS ep70','ep80','ep90','80→90 pp','best−final pp'],[[NAMES[v],*[f"{float(rows_by_variant[v][e-1]['lars_mean_cls_val_top1']):.3f}" for e in (70,80,90)],f"{float(rows_by_variant[v][89]['lars_mean_cls_val_top1'])-float(rows_by_variant[v][79]['lars_mean_cls_val_top1']):.3f}",f"{online['variants'][v]['best_val']['lars_mean_cls']['val_top1']-online['variants'][v]['final_val']['lars_mean_cls']['val_top1']:.3f}"]for v in VARIANTS])
p('15头80→90轮提升0.026–0.236pp，最大best−final仅0.114pp，当前调度末期已平稳。余弦LR接近0可导致平台，平台不证明换学习率延训没有收益；但没有证据说当前主要结论只是头未训够。原始所有训练loss/top1、验证loss/top1/top5和LR见 `downstream_online_curves_raw.csv`。');p()
p('## 缓存分类完整结果');p()
rows=[]
for v in VARIANTS:
    x=layers['layer3']['results'][v]
    for r in ('cls','mean','mean_cls'):
        t=x['linear_probe_holdout_selected'][r]
        rows.append([NAMES[v],r,*[cachedpair(x['knn'][r][k]) for k in ('k1','k10','k20')],cachedpair(x['linear_probe_standard_blr01'][r]),cachedpair(t)+f"; blr={t['blr']}"])
table(['模型','读出','kNN1','kNN10','kNN20','缓存LP blr=.1','holdout选LR'],rows)
p('缓存单视图的Mean+CLS先分别L2归一化再拼接；在线直接拼接后BN，协议差异不仅是数据增强。k=1时Top-5含4个零投票并列类别，其额外命中受topk并列处理影响，不宜把它作为主结论。所有缓存LP指标均是训练90轮后的最终评测，无逐epoch验证选优。');p()
p('## 重建、相机行为');p()
table(['模型','mask0 MSE↓','逐图PSNR↑','平均MSE换算PSNR↑','SSIM↑','本地rFID↓'],[[NAMES[v],f"{layers['layer1']['reconstruction_50k_mask0'][v]['mean_mse']:.8f}",f"{layers['layer1']['reconstruction_50k_mask0'][v]['mean_per_image_psnr']:.4f}",f"{layers['layer1']['reconstruction_50k_mask0'][v]['global_psnr_from_mean_mse']:.4f}",f"{layers['layer1']['reconstruction_50k_mask0'][v]['mean_ssim']:.6f}",f"{layers['layer1']['reconstruction_50k_mask0'][v]['rFID']:.4f}"]for v in VARIANTS])
p('Head的mask0 MSE仅比Fixed低0.07984%；Fixed逐图PSNR、SSIM、本地rFID均更好。PSNR的log与平均顺序不同，排序可不同；rFID采用torchvision Inception-v3、299双线性resize、ImageNet归一化、BF16特征，不能与clean-fid等实现的绝对值混用。');p()
rows=[]
for v in ('camera_head','camera_token'):
    for mask,a in layers['layer1']['counterfactual_camera_ablation'][v].items():
        native=a['native']['masked_mse'];mean=a['locked_global_mean_camera']['masked_mse']
        rows.append([NAMES[v],mask,f"{a['mean_camera'][0]:.5f} ± {a['focal_std']:.5f}",f'{native:.8f}',f'{mean:.8f}',f"{a['locked_base_fixed_150']['masked_mse']:.8f}",f'{100*(mean/native-1):+.5f}%'])
table(['模型','输入mask','投影焦距mean±SD','原生MSE','均值相机MSE','强制150 MSE','均值替换相对变化'],rows)
p('相机按图片的变化对当前像素重建的额外贡献很小；mask0替换均值仅损失0.018%–0.020%。强制150同时更改焦距和位移，且高斯参数未重新适应，不能把约5倍劣化解释为可学习相机比独立训练Fixed好5倍。此4096子集由均匀索引选取，不能直接认作训练验证子集。');p()
p('## VOC：所有层数与补集');p()
p('把512个高斯按z分成L组逐步累积渲染；像素层号取最后一次RGB平均绝对变化>0.02的层。前景规则为归一化层号>0.5；这不是物理深度真值。排除标签255。');p()
table(['模型','方法','逐图IoU%','逐图Dice%','pooled IoU%','pooled Dice%'],[[NAMES[v],method,*[f'{100*d[k]:.4f}'for k in ('mean_image_iou','mean_image_dice','pooled_iou','pooled_dice')]]for v in VARIANTS for method,d in layers['layer2']['voc2012'][v]['methods'].items()])
p('本次重新只读解码1449张VOC验证标签，得到全前景逐图IoU=27.2149919%、Dice=38.8096783%；有效像素244,886,857、真实前景65,340,659，完整CPU复核回执见 `voc_all_foreground_baseline.json`。L64较此基线仅Fixed +0.592pp、Head −0.030pp、Token +0.924pp；这是前景预测退化而非成熟语义分割证据。');p()
table(['模型','全1449框IoU%','全1449 CorLoc%','单物体N','单物体框IoU%','单物体CorLoc%'],[[NAMES[v],f"{100*(d:=layers['layer2']['voc2012'][v]['detection_L16'])['mean_best_box_iou_all']:.4f}",f"{100*d['corloc_at_50_all']:.4f}",d['single_object_count'],f"{100*d['single_object_mean_box_iou']:.4f}",f"{100*d['single_object_corloc_at_50']:.4f}"]for v in VARIANTS])
p('## BSDS：所有层数与对照');p()
table(['模型','方法','ODS/F1','OIS/Recall','AP/Precision','ODS阈值'],[[NAMES[v],method,f"{d.get('ods',d.get('f1')):.6f}",f"{d.get('ois',d.get('recall')):.6f}",f"{d.get('ap',d.get('precision')):.6f}",str(d.get('ods_threshold','固定Canny25/51'))]for v in VARIANTS for method,d in layers['layer2']['bsds500'][v]['methods'].items()])
p('BSDS采用py-bsds500边界匹配（容差0.0075×图像对角线，细化），在200张test上扫99阈值并插值。ODS为测试集最佳统一阈值；OIS按图选择最佳阈值后汇总匹配计数，不应解读为已部署的固定阈值表现。层号图的四邻域最大归一化差值提供边缘强度。AP为当前脚本对101个recall点积分，比较其他实现时需对齐细节。');p()
p('Head/Token L64 ODS约为Fixed的2倍，但低于random_L16和重建Sobel。更严格的同层对照中，各模型depth_L16均远低于自身random_L16。随机对照只随机高斯加入的组顺序，仍保留同一训练模型和渲染器；不是随机权重模型。当前结果支持“层次边缘响应改变”，不支持“学到可靠语义深度”。');p()
p('## 科学解释与下一步');p()
p('三种评测的目标不同：低MSE衡量像素拟合，probe衡量语义可读出性，VOC/BSDS衡量空间结构能否迁移。MSE小幅获益无需伴随语义增强，边缘响应增强也无需伴随分类改善。应保留这个多轴结论，不选择一个统一赢家。');p()
p('旧Head直接从encoder CLS预测相机，而主Gaussian decoder丢弃最终CLS，因而增加一条CLS直接参与重建的路径，这与约3pp CLS收益一致。Fixed CLS仍可经encoder自注意力影响patch；Token也没有detach，梯度可反传encoder。结构与结果相符不等于机制因果已被隔离。三模型总参数111.79M/119.70M/121.38M，额外容量亦是混杂因素。');p()
p('建议优先给已收敛的新家族补完全一致的mask0冻结probe、mask75重建和相同seed/数据视图；先判断升级是否改善表征，再决定是否扩大成本。比较count-only时同时报告实际K均值/分位数、MSE/分类/吞吐/显存，使用质量—成本曲线，不只看一个loss。');p()
p('机制实验优先级：共享可学习常数相机对照→CLS detach受控消融→匹配容量对照和多seed；验证Head收益来自全局校准、CLS梯度路径还是图像条件相机。若主张几何，先给层图增加全前景与同层random基线、检查前景覆盖率，再做真实深度/相机标签及跨裁剪一致性。仅提高相机方差不能证明可辨识性。');p()
p('统计上预先固定主读出（建议Mean+CLS和CLS并列）、最终epoch及训练预算，保存逐图预测，对同图做paired bootstrap/McNemar；跨seed报告mean±SD。对holdout用于参数选择与最终评测集的角色保持分离。标准COCO检测、21类分割与端到端微调需独立协议，当前不能宣称已经完成。');p()
p('## 源文件');p()
for source in sources:p(f'- `{source}`')
p();p('机器可读完整数值、源文件SHA256与验证结果见 `downstream_metrics.json`；全部数值路径展开见 `downstream_metrics_flat.csv`。')
(OUT/'downstream_audit.md').write_text('\n'.join(md)+'\n')
print(json.dumps({'output':str(OUT),'checks':checks,'flat_metrics':len(flat),'raw_curve_rows':len(curve_rows),'all_16_old_sources_match':all(x['matches_20261203_manifest'] for x in old_matches)},ensure_ascii=False,indent=2))

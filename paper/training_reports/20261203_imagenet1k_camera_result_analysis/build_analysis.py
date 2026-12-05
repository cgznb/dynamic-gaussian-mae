"""Build an analysis supplement from completed receipts; no inference or training."""
import csv
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = Path('/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet1k_vitb_camera_20261202')
TRAIN = Path('/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_camera_ddp_20261130')
VARIANTS = ['fixed', 'camera_head', 'camera_token']
LABELS = ['Fixed', 'Camera Head', 'Camera Token']
HEADS = ['lars_mean', 'lars_cls', 'lars_mean_cls', 'adamw_mean', 'adamw_cls']
sources = {}


def read_json(path):
    raw = path.read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


layer1 = read_json(ROOT / 'layer1_summary.json')
layer2 = read_json(ROOT / 'layer2_summary.json')
layer3 = read_json(ROOT / 'layer3_summary.json')
online = read_json(ROOT / 'online_linear_probe_90ep/suite_summary.json')
curves = {}
configs = {}
for variant in VARIANTS:
    done = read_json(ROOT / 'online_linear_probe_90ep' / variant / 'completion.json')
    assert done['status'] == 'completed' and done['epochs_completed'] == 90
    assert done['final_val'] == online['variants'][variant]['final_val']
    path = ROOT / 'online_linear_probe_90ep' / variant / 'metrics.csv'
    sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open() as stream:
        curves[variant] = list(csv.DictReader(stream))
    assert [int(row['epoch']) for row in curves[variant]] == list(range(1, 91))
    for head in HEADS:
        for metric in ['val_loss', 'val_top1', 'val_top5']:
            assert abs(float(curves[variant][-1][f'{head}_{metric}']) - done['final_val'][head][metric]) < 1e-6
    run = TRAIN / f'{variant}_vitb_mask75_sf1_b4096_seed44'
    configs[variant] = read_json(run / 'config.json')
    pretrain = read_json(run / 'completion.json')
    assert pretrain['status'] == 'completed' and pretrain['full_epochs_completed'] == 400

parts = [
    '# 400-epoch 相机三模型结果分析补充（2026-12-03）',
    '本补充基于已完成的原始 JSON/CSV，不进行新的训练或 GPU 推理。三模型均完成 400 轮预训练；各 5 个在线线性探测头均完成 90 轮。在线套件最后完成时间为 2026-12-03 03:54:05 UTC。它补充 12 月 2 日报告中尚未完成的在线结果，并收敛其中过强的因果解释。',
    '**最有证据支持的发现：Camera Head 改善 CLS 分类表征，Mean+CLS 同样受益；Camera Token 的分层边缘响应更强，但没有带来更好的分类表征或全面的重建改善。当前推理相机几乎可由全局常数替代。**',
    '统一背景：ImageNet-1K 预训练，ViT-Base，512 个高斯，224×224，patch16，mask75，seed44，有效 batch4096，400 轮。重建、VOC、BSDS、分类表征的主要评测输入均为 mask0；不要与旧 CelebA mask75 套件混合。编码器权重分别为 best epoch396/394/377，而非三者都取 epoch400。',
]

parts += ['**在线分类：最终与最佳都支持 CLS 收益；Mean 单独基本持平。**',
          '每项完整验证集 N=50,000。表内为最终第90轮 Top-1 / Top-5（%）；模型编码器完全冻结，仅训练非仿射 BN+Linear。']
rows = []
for head in HEADS:
    row = [head]
    for variant in VARIANTS:
        m = online['variants'][variant]['final_val'][head]
        row.append(f"{m['val_top1']:.3f} / {m['val_top5']:.3f}")
    fixed = online['variants']['fixed']['final_val'][head]['val_top1']
    row += [f"{online['variants'][v]['final_val'][head]['val_top1'] - fixed:+.3f}" for v in VARIANTS[1:]]
    rows.append(row)
parts.append(table(['头', *LABELS, 'Head−Fixed (pp)', 'Token−Fixed (pp)'], rows))
rows = []
for head in HEADS:
    row = [head]
    for variant in VARIANTS:
        m = online['variants'][variant]['best_val'][head]
        row.append(f"{m['val_top1']:.3f} / {m['val_top5']:.3f} @ ep{m['epoch']}")
    rows.append(row)
parts += ['各头按验证 Top-1 选择的最佳轮次及该轮 Top-5；Top-5 并非独立选取最高值：',
          table(['头', *LABELS], rows),
          'Head 的 CLS 提升在 LARS 和 AdamW 下分别为 +3.126 和 +3.212 个百分点；Mean+CLS 提升 +1.582。Token 五种在线读出均低于 Fixed。Mean 的差异只有 −0.024/−0.068 个百分点，不支持实质提升。最佳轮次与最终轮次不改变这个判断。']

rows = []
for readout in ['mean', 'cls', 'mean_cls']:
    fixed = layer3['results']['fixed']
    head = layer3['results']['camera_head']
    rows.append([readout,
                 f"{head['knn'][readout]['k20']['top1'] - fixed['knn'][readout]['k20']['top1']:+.3f}",
                 f"{head['linear_probe_standard_blr01'][readout]['top1'] - fixed['linear_probe_standard_blr01'][readout]['top1']:+.3f}",
                 f"{online['variants']['camera_head']['final_val']['lars_'+readout]['val_top1'] - online['variants']['fixed']['final_val']['lars_'+readout]['val_top1']:+.3f}"])
parts += ['Head−Fixed 的 Top-1 差值（百分点）：', table(['读出', 'kNN20', '缓存 LARS', '在线 LARS'], rows),
          'CLS 在不同协议下都改善约3个百分点，方向一致性较强。Mean 上的小幅改善没有在在线探测中保留。缓存 Mean+CLS 会先分别 L2 归一化再拼接，在线版直接拼接后 BN，因此两者差值不能全部归因于在线数据增强。Mean+CLS 维度1536，单读出768；拼接相对单读出的优势包含更多特征与头参数的影响。相同读出下三模型维度一致。']
rows = []
for variant, label in zip(VARIANTS, LABELS):
    values = [float(curves[variant][e-1]['lars_mean_cls_val_top1']) for e in [70, 80, 90]]
    best = online['variants'][variant]['best_val']['lars_mean_cls']['val_top1']
    rows.append([label, *[f'{x:.3f}' for x in values], f'{values[2]-values[1]:+.3f}', f'{best-values[2]:.3f}'])
parts += [table(['LARS Mean+CLS', 'ep70', 'ep80', 'ep90', '80→90增益', 'best−final'], rows),
          '全部15头在80→90轮的增益为0.026–0.236个百分点，best−final最大0.114个百分点。当前余弦退火协议末期已平稳，没有依据认为只是探测头少训练几轮导致主要结论。但学习率接近0的平台不等于证明任何延长训练都无效。',
          '[90轮验证曲线 PNG](./online_probe_validation_curves.png) · [PDF](./online_probe_validation_curves.pdf)']

parts += ['**重建：Head 的 MSE 优势很小，Fixed 的其余主要重建指标更好。**']
rows = []
for variant, label in zip(VARIANTS, LABELS):
    m = layer1['reconstruction_50k_mask0'][variant]
    rows.append([label, f"{layer1['models'][variant]['best_val_masked_mse']:.8f}", f"{m['mean_mse']:.8f}", f"{m['mean_per_image_psnr']:.4f}", f"{m['global_psnr_from_mean_mse']:.4f}", f"{m['mean_ssim']:.6f}", f"{m['rFID']:.4f}"])
parts += [table(['模型', '预训练best masked MSE↓ (4096)', 'mask0 MSE↓ (50K)', '逐图PSNR均值↑', '由平均MSE换算PSNR↑', 'SSIM↑', '本地rFID↓'], rows),
          'Head 的 mask0 MSE 相对 Fixed 仅降低0.07984%，预训练best masked MSE降低0.1573%；Token 的mask0 MSE反而增加2.285%。平均PSNR与平均MSE的模型排序可以不同，因为 log 与平均的运算顺序不同。没有逐图配对误差或多seed结果，不能把极小MSE差距当作明确重建突破。',
          'rFID由torchvision ImageNet Inception-v3 pool3特征计算，使用299双线性resize、ImageNet归一化和BF16特征提取。它支持本套件内部比较；不能直接与TF/pytorch-fid/clean-fid的绝对数值混用。']

parts += ['**相机行为：当前输出主要表现为全局投影校准，逐图变化的额外收益很小。**']
rows = []
for variant, label in zip(VARIANTS[1:], LABELS[1:]):
    m = layer1['counterfactual_camera_ablation'][variant]['mask_0.0']
    rows.append([label, f"{m['mean_camera'][0]:.4f} ± {m['focal_std']:.5f}", f"{m['native']['full_mse']:.8f}", f"{m['locked_global_mean_camera']['full_mse']:.8f}", f"{m['locked_base_fixed_150']['full_mse']:.8f}"])
parts += [table(['模型', '投影焦距均值±SD', '原生相机MSE', '全局均值相机MSE', '强制(150,0,0) MSE'], rows),
          '以上消融N=4096、mask0。相机替换为本模型的全局均值后，Head/Token的MSE仅增加0.01789%/0.02015%；mask75下甚至出现极小改善。因此当前逐图相机调整的边际像素收益很有限。',
          '强制(150,0,0)的约4.9–5倍劣化发生在已适应另一相机的高斯输出上，且同时改变焦距与平移，没有重新训练。它说明相机与高斯参数共同适应，不能解读为Head相对独立训练Fixed好5倍，也不足以将收益精确归因于焦距单因素。正交相机的焦距实际上控制投影缩放；输出z_std更大不等于物理深度更准确。']

parts += ['**VOC/BSDS：有边缘响应差异，但前景分割接近全前景基线。**',
          'VOC的IoU/Dice是二值前景指标，逐图计算后平均，并非标准VOC 21类mIoU。有效像素排除label255。BSDS ODS为在测试集阈值扫描得到的最佳数据集F1，不是部署时已选阈值的分数。']
rows = []
for variant, label in zip(VARIANTS, LABELS):
    vm = layer2['voc2012'][variant]['methods']
    bm = layer2['bsds500'][variant]['methods']
    rows.append([label, f"{100*vm['depth_L16']['mean_image_iou']:.3f}", f"{100*vm['depth_L64']['mean_image_iou']:.3f}", f"{100*vm['depth_L64']['mean_image_dice']:.3f}", f"{bm['depth_L64']['ods']:.4f} / {bm['depth_L64']['ois']:.4f} / {bm['depth_L64']['ap']:.4f}", f"{bm['random_L16']['ods']:.4f}", f"{bm['reconstruction_sobel']['ods']:.4f}"])
parts += [table(['模型', 'VOC L16 IoU%', 'VOC L64 IoU%', 'VOC L64 Dice%', 'BSDS L64 ODS/OIS/AP', 'random L16 ODS', 'RGB Sobel ODS'], rows),
          'VOC N=1449；BSDS N=200。只读核查原始VOC标签，全前景逐图平均IoU=27.2149919%、Dice=38.8096783%。L64相对全前景：Fixed +0.592、Head −0.030、Token +0.924个百分点。由pooled IoU及补集IoU反解，L64预测前景覆盖分别约95.02%、87.04%、90.22%，说明mask大面积接近全前景。',
          'Token L64 ODS为Fixed的2.01倍，Head为1.97倍，但仍低于随机分组和RGB Sobel。随机分组仍使用同模型训练出的高斯及原生渲染，随机的是加入分层的组顺序，不是随机训练模型；random控制当前只有L16，和L64的比较同时改变层数。最强的同层对照证据是三个模型的depth_L16 ODS也都低于各自random_L16。因而可以说分层边缘响应更强，不能据此说学到了可靠语义深度。']

parts += ['**机制解释与证据边界。**',
          '源码中Head直接使用encoder最终CLS预测相机，而主解码路径移除了最终CLS；这为CLS增加了直接通向重建损失的用途，与CLS下游提升相符。Fixed的CLS仍可通过编码器内部自注意力影响patch，不能称其完全没有重建梯度。Token读取decoder可见特征，没有detach，梯度仍可反传到encoder；旧报告“梯度主要停留在解码器”缺少依据。',
          '当前只支持结构与观测一致的解释，尚未隔离相机全局校准、额外分支容量和CLS直接梯度的各自贡献。三模型总参数为111.79M/119.70M/121.38M，Head和Token比Fixed分别约多7.08%/8.59%；冻结编码器探测本身不运行相机分支。预训练预算和基本配置相同，不等于所有容量因素已控制。',
          '单个预训练seed44与单个探测seed没有提供跨seed SD；五个探测头不是五次独立复现实验。现有结果汇总不含逐样本预测，不能给出配对显著性检验。当前实现也未完成论文基线的严格对齐，不能把与论文61.9%的差距归因于某一个已定位原因；仅挑最佳探测轮次或更换LARS/AdamW并不能消除差距。',
          '**后续判断优先级。** 若目标是冻结编码器分类表征，Head最值得继续验证，重点使用CLS和Mean+CLS；若目标是重建，当前Fixed仍是有竞争力且更简单的基线。建议先做统一预算的“共享可学习相机常数”对照，区分全局校准与图像条件预测；再用Head输入CLS detach的受控消融检验直接梯度路径，并补多seed。若要主张几何能力，先解决VOC前景退化并补相同层数的随机分组对照。这里只提出分析建议，没有启动这些实验。',
]

parts += ['**完整数值附表。**']
for title, group in [('VOC二值前景（百分比）', 'voc2012'), ('BSDS边缘', 'bsds500')]:
    rows = []
    for variant, label in zip(VARIANTS, LABELS):
        for method, m in layer2[group][variant]['methods'].items():
            if group == 'voc2012':
                rows.append([label, method, *[f"{100*m[k]:.4f}" for k in ['mean_image_iou', 'mean_image_dice', 'pooled_iou', 'pooled_dice']]])
            else:
                if 'ods' in m:
                    rows.append([label, method, f"{m['ods']:.6f}", f"{m['ois']:.6f}", f"{m['ap']:.6f}", f"{m['ods_threshold']:.6f}"])
                else:
                    rows.append([label, method, f"F1={m['f1']:.6f}", f"R={m['recall']:.6f}", f"P={m['precision']:.6f}", 'fixed Canny'])
    headers = ['模型', '方法'] + (['mean IoU', 'mean Dice', 'pooled IoU', 'pooled Dice'] if group == 'voc2012' else ['ODS/F1', 'OIS/Recall', 'AP/Precision', 'ODS阈值'])
    parts += [title, table(headers, rows)]
rows = []
for variant, label in zip(VARIANTS, LABELS):
    d = layer2['voc2012'][variant]['detection_L16']
    rows.append([label, f"{100*d['mean_best_box_iou_all']:.3f}", f"{100*d['corloc_at_50_all']:.3f}", d['single_object_count'], f"{100*d['single_object_mean_box_iou']:.3f}", f"{100*d['single_object_corloc_at_50']:.3f}"])
parts += ['VOC框定位（不是标准多类检测mAP）：', table(['模型', '全1449平均框IoU%', '全1449 CorLoc@.5%', '单物体N', '单物体框IoU%', '单物体CorLoc@.5%'], rows)]
rows = []
for variant, label in zip(VARIANTS, LABELS):
    for readout in ['cls', 'mean', 'mean_cls']:
        d = layer3['results'][variant]
        row = [label, readout]
        for k in ['k1', 'k10', 'k20']:
            row.append(f"{d['knn'][readout][k]['top1']:.3f} / {d['knn'][readout][k]['top5']:.3f}")
        for key in ['linear_probe_standard_blr01', 'linear_probe_holdout_selected']:
            m = d[key][readout]
            row.append(f"{m['top1']:.3f} / {m['top5']:.3f} (blr={m['blr']})")
        rows.append(row)
parts += ['缓存特征完整Top-1/Top-5（%）：', table(['模型', '读出', 'kNN1', 'kNN10', 'kNN20', '缓存LP标准', '缓存LP训练集holdout选LR'], rows)]
parts += ['**来源与复核。**',
          '源文件路径及其SHA256见 [source_manifest.json](./source_manifest.json)。这是本次分析读取的小型JSON/CSV哈希，不是重新哈希所有大checkpoint。数据表由脚本生成；在线summary与completion以及CSV第90轮均一致。',
          'VOC全前景基线读取 `/projects/xts0030/public/datasets/voc2012/VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt` 中1449个ID及 `SegmentationClass/{ID}.png`。有效像素244886857，前景65340659。设t为全体前景比例，a为预测pooled IoU，b为互补预测pooled IoU，i=[t−b(1+t)]/[1−b/a]，预测前景比例p=i(1+a)/a−t；上述覆盖率由此反解。',
          '机制依据：`versions/imagenet_camera_ddp_20261130/src/imagenet_camera_gmae.py` 的forward、CameraHeadImageNetGMAE、CameraTokenImageNetGMAE及rasterize。Fixed与Head保存的源码差异已检查：变化涉及Fixed不使用的相机注意力与相机变换实现；当前不能仅因源码hash不同就认为Fixed主干不同。',
]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'REPORT_ZH.md').write_text('\n\n'.join(parts) + '\n')
(OUT / 'source_manifest.json').write_text(json.dumps({'analysis_date_utc': '2026-12-03', 'sources_sha256': sources, 'scope': 'existing completed receipts and CPU analysis; no new training or GPU inference'}, indent=2) + '\n')
print(json.dumps({'report': str(OUT / 'REPORT_ZH.md'), 'sources': len(sources), 'online_heads_checked': 15, 'epochs_per_head': 90}, ensure_ascii=False))

# PE2 Camera Symmetry Breaking（2026-12-03 隔离版）

本包完整复制自 `versions/imagenet_paper_exact_v2_20261202/`，只在副本内升级。
原运行包、原启动入口及原训练目录均不修改。设计依据为仓库
`docs/PE2_Camera_Symmetry_Breaking_Design_ZH.md`；原有 9 项论文对齐保持。

## 入口与隔离目录

```bash
bash scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh --check-only baseline_v2
bash scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh --check-only s1_dual_crop camera_head
bash scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh s3_canon_hard camera_head
bash scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh --status
```

标准运行根目录为
`/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_cam_symbreak_20261203`，
每个 preset/variant/seed 单独目录。`GMAE_RUN_ROOT` / `GMAE_RUN_DIR` 可重定向。
训练入口自动 `--auto-resume`，支持原启动器的节点地址/端口环境变量。
`launch_2x8.sh` 自动根据单/双视图计算累积步数，保持有效 batch=4096。

| preset | 方案 | 单卡源图 batch | 1×8 累积 |
|---|---|---:|---:|
| baseline_v2 | 所有破缺开关关闭，旧版 Step-0 回归 | 128 | 4 |
| s1_dual_crop | 同图双裁剪交叉重投影与相对等变 | 64 | 8 |
| s2_weak_sup | EXIF / 离线教师弱监督 | 128 | 4 |
| s3_canon_soft | 不透明度加权 3D 质心、半径、尺度软先验 | 128 | 4 |
| s3_canon_hard | 硬规范化 3D 质心、半径与平均尺度 | 128 | 4 |
| s13_dual_canon_soft | ①+③软先验 | 64 | 8 |

`--check-only <preset>` 默认检查全部三变体；可指定单个变体。
弱监督预设必须提供真实存在且索引完全对齐的缓存，不会静默退化成无监督。

```bash
bash scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh --check-only s2_weak_sup camera_token \
  --cam-sup-cache /path/imagenet1k_camera_labels_exif_v1.npz
# 任意单/双视图方案叠加弱监督和规范约束：
bash scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh s1_dual_crop camera_head \
  --cam-sup-cache /path/imagenet1k_camera_labels_hybrid_exif_geocalib_v1.npz \
  --canonical-mode hard --cam-sup-detach-encoder
```

以上为使用说明；交付验收只执行本机有界测试，不提交集群正式训练。
完整克隆带入的旧 trainer 文件名保留为本包新 trainer 的转发入口；旧 Zenith
提交辅助脚本已禁用，防止从新包意外指向原运行套件。

## 离线相机缓存

训练环境不新增 pip 依赖。EXIF 工具仅使用现有 NumPy/PIL/标准库。
GeoCalib/MoGe 只在独立教师环境延迟导入，训练阶段仅读 `.npz`。

```bash
.venv/bin/python versions/imagenet_paper_exact_v2_cam_symbreak_20261203/tools/extract_imagenet_exif_camera.py \
  --data-root /projects/xts0030/public/datasets/imagenet \
  --index-cache /projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz \
  --output /path/imagenet1k_camera_labels_exif_v1.npz --workers 16
# 在单独的、已安装教师依赖的环境运行：
/path/teacher-venv/bin/python versions/imagenet_paper_exact_v2_cam_symbreak_20261203/tools/extract_imagenet_teacher_camera.py \
  --teacher geocalib --index-cache /path/imagenet1k_index_v1.json.gz \
  --data-root /projects/xts0030/public/datasets/imagenet --output /path/geocalib.npz
```

工具支持 `--shard-rank`、`--num-shards`、`--merge-shards` 和混合合并，详见各工具 `--help`。
`--teacher mock` 仅为确定性测试标签，不能作物理相机标注或正式实验结论。
两 split 严格按索引每行 `path\tlabel\n` 的 SHA-256 校验；读取真实图像时再校验原图尺寸。
缓存内容 SHA-256 也写入配置和续训不变量，防止相同路径换缓存。
若 EXIF 缓存没有任何有效训练焦距，必须显式指定 `--cam-sup-focal-ref`。

Tracked 训练变换记录 RandomResizedCrop 与翻转，将焦距按裁剪面积缩放并精确更新主点。
缺失焦距的样本仍可监督已知裁剪主点。`full` RandAug 与主点监督冲突时拒绝运行；
仅监督焦距可用 `--cam-sup-shift-weight 0 --cam-sup-randaug full`。
双裁剪组合始终使用其纯光度/无增强管线。

## 几何与数值实现说明

所有相机量逐元素解析折叠进 FP32 均值与协方差，gsplat 的 `Ks` 和 `viewmat`
始终不带梯度。A100 上使用逐元素 FP32 FMA（`addcmul`）累加三项外积，
复现旧版 CUDA 协方差的舍入顺序，从而同时满足 IEEE FP32 与 Step-0 逐 bit 对齐；
不使用小矩阵 `@` 或 TF32。CPU 用逐元素外积求和。batched/逐图渲染均可选。

以下是设计参考公式需要明确的数学边界：

- `hard` 半径归一化不采用参考片段的 `clamp(min=0.1)`，否则小半径云不能严格达到 r0。
  非退化云按实际加权半径归一化；完全零半径云用确定性环形参考方向作为奇点处的规范选择，
  同样按不透明度去心并归一化；hard 要求至少 2 个高斯。
- `hard` 中心化后 z 在 (−2,2)，与 `dolly_zoom` 组合时有效相机距离下限为 2.5，
  防止参考公式下限 1.5 把高斯移到相机背后。
- 精确双裁剪等变要求同一光心，因此拒绝 `dual_crop+dolly_zoom`。
  ②默认的 `ratio_wide_xy` 与①、③完全可叠加；②`dolly_zoom` 可与③单图组合。
- 验证 CenterCrop 使用实际整数 resize/crop 尺寸；奇数尺寸造成的半像素主点偏移被保留。
- opacity 加权使低透明度干扰点影响很小，并非对任意数目/任意距离干扰点严格零影响。
  `coupled_with_rxy` 锁定位置/尺度的共同缩放；只有 `independent_s0` 严格锁定 gscale=s0。

## 指标与恢复

主验证保持单图 CenterCrop、固定 mask；`best.pt` 始终按 `masked_mse` 选取。
额外固定分层子集默认 512 图，每轮计算反事实平均相机和错配相机重建增量。
平均相机来自整个该子集（跨 DDP rank 聚合），错配采用整个子集确定性循环，
因此单张尾 batch 也不会错配回自身。三种反事实 MSE 使用相同 FP32 像素归约。

`val_focal_cv`、`val_shift_rms` 衡量跨图相机变化；`val_cf_delta_mse`、
`val_cf_shuffle_delta_mse` 衡量这种变化是否有助于匹配图像；仅较大方差不能证明几何有意义。
相关系数在零方差或没有有效标签时为 null/空 CSV 单元格，不伪造为 0。
双裁剪验证和监督验证使用独立附加字段，不改变主验证选择口径。
监督训练标签按相机范围限幅；监督验证保留原始物理焦距目标，避免截断标签掩盖超界误差。

全部新增 CLI 设置自动纳入 `RESUME_INVARIANT_KEYS` 和配置，指标注册表统一 CSV 字段。
训练变换按 seed/epoch/sample 无状态采样；模型随机流按 rank/epoch/micro-step 重建，
支持多 worker 预取情况下跨步/跨轮准确恢复。中途恢复须保持 world size、单卡 batch、累积步数一致。

## 验收

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  versions/imagenet_paper_exact_v2_cam_symbreak_20261203/tests/test_cam_symbreak.py
```

六项主验收包含真实 A100 gsplat、CPU/DDP、真实 ImageNet EXIF、40 步合成图破缺测试、
全量 ViT-B 容量测试、CLI 恢复状态与数值对照及全部 6×3 preset 预检。
40 步合成机制测试使用所有图像共享的可见高斯初态：means 头权重缩至 0.1、
means bias=0，scale 头权重=0/bias=logit(0.2)；相机仍零增量，所有参数均训练。
这避免小样本随机初始化经 Adam 更新后整体离屏、失去渲染梯度的吸收态。
使用固定均匀 mask75、4 次相机迭代，①评估八张源图的 A+B 全部 16 视图。
这些仅是机制测试设置，不能据此宣称生产 Xavier 初态在 40 步内必然破缺。
生产默认初始化及真实 ImageNet 容量测试均不采用该设置。
最终配置的两方案分别重复 3 次验证稳定性，记录于 `toy_stability_final.json`。
原始日志与 JSON 回执位于 `work/cam_symbreak_acceptance_20261203/`。
最终验收数值见本包 `validation_report.json`；源码 SHA-256 见 `source_seal.json`。
真实 GeoCalib/MoGe 权重下载和全量教师推理不属于本次 mock/EXIF 验收证据。

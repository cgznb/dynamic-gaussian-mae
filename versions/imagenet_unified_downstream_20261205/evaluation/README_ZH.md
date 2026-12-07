# 已停止 ImageNet 模型的冻结权重评估

本目录仅提供 `count` 与 `symbreak` 两个模型族的推理评估和冻结特征缓存探测。选择范围由上级 manifest 固定为 7 条已停止实验各自已选定的 best 权重，不能把它们称为完成 400 轮训练的模型。输入 checkpoint、源码和 epoch 均严格核验；不会续训编码器或改写训练实验。

入口在已分配的单 GPU worker 中运行：

```bash
python -m evaluation.run_suite --manifest MANIFEST --model-id MODEL_ID --output-root RESULTS --smoke-test
python -m evaluation.run_suite --manifest MANIFEST --model-id MODEL_ID --output-root RESULTS --stages layer1,layer2,layer3
```

调用方将 `versions/imagenet_unified_downstream_20261205` 以及隔离依赖目录放入 `PYTHONPATH`，由上级 launcher 分配 GPU。默认重建 batch64、特征 batch256、DataLoader workers4、BSDS workers4、CPU threads4，可通过 CLI 调整。`--bsds-vendor` 默认读取 `GMAE_BSDS_VENDOR`；`--torch-home` 默认读取 `TORCH_HOME`。实际入口必须有 CUDA；CPU 验证使用 `evaluation.cpu_tests`。

## 输出与续跑

输出统一为 `RESULTS/<model_id>/evaluation/<stage>/`。7 个阶段分别是：

| 阶段 | 内容 | 原始输出 |
|---|---|---|
| reconstruction | val50K、mask0 的 MSE、平均单图 PSNR、由平均 MSE 得到的 PSNR、SSIM、本地 torchvision rFID、相机和 Gaussian 统计 | per_image.npz、预测 Inception 统计、预览图 |
| camera | 4096 张验证图，mask0/mask75，native / 实际相机算术均值 / 配置基准相机 | 两个 mask 的逐图配对误差与相机 |
| voc | VOC2012 val1449，L4/8/16/32/64，前景及补集、random_L16、全前景/全背景控制；L16 单框定位 | 逐图计数、IoU/Dice、box IoU/CorLoc |
| bsds | BSDS500 test200，深度层边缘、random_L16、重建 RGB Sobel/Canny 控制；99 阈值 | 各图各阈值原始匹配计数、ODS/OIS/AP |
| features | 全 train1,281,167 与 val50K，Resize256+CenterCrop224，mask0 冻结 CLS 与 mean-patch 特征 | float16 mmap .npy、标签、部分提取进度 |
| knn | CLS、mean、分别 L2 归一化后拼接 mean+CLS；全训练库精确余弦 kNN，k1/10/20，T0.07 | 各图 top5 预测 |
| cached_probe | 三种读出；训练集每类10张 holdout；BLR0.05/0.1/0.2；90轮 LARS BN+Linear；全量标准 BLR0.1 及 holdout 选中 BLR | 每轮曲线/CSV、最终 head、含优化器与 RNG 的可恢复 checkpoint |

每个阶段均写 `contract.json`、`summary.json`、`completion.json`。仅模型、协议、运行环境与评估源码一致，且完成产物大小/SHA 全部匹配，才会跳过。更换评估协议需使用新输出根。可以通过 `--stages reconstruction,camera,voc,bsds,features,knn,cached_probe` 单独选择；kNN/探测依赖有效完成的 features 阶段。

VOC 按图缓存结果，BSDS 按图缓存推理与 CPU 评分，特征按批次落盘并保存偏移，缓存探测按完整 head epoch 保存状态。中断后的未完成部分允许重新计算；不会将缺失的 completion 当成完成。固定相机模型仍有 camera/completion.json，其 summary 明确 `applicable=false`、`status=not_applicable`。

上级收集器可调用 `evaluation.common.verify_stage_completion(stage_root, model_entry)`，验证模型条目、contract digest、每个声明产物的大小及 SHA；不存在 completion 返回 False，污染或不匹配会抛出异常。

## 公平比较与实现约束

- 使用 checkpoint 内模型配置和独立封存源码，严格 `load_state_dict(strict=True)`。每进程只加载一个来源，避免历史 `src` 包相互污染。
- count 模型使用确定性 `round(E[K])`，保留 padding key mask，只渲染有效前缀；K=0 为白图。硬规范化模型先解码并规范化完整 Gaussian 集，再作分层切片。原生针孔/正交、相机位移语义、相机边界全部由原模型实现保留。
- 继承旧套件的统计估计器；`estimators.py` 的 SSIM、Inception、FID、VOC/BSDS 指标、LARS 和 holdout 代码来自旧三层脚本。分层切点扩展为 `floor(j*K/L)`，K512 时与旧 8/32 间隔一致，重复/零切点合法。该分层是颜色变化位置，不是真实深度。
- 重建与特征提取沿用 bf16；几何/VOC/BSDS 沿用旧脚本的 FP32。外部变换提供 RGB[0,1]；symbreak 的 ImageNet 标准化由 encoder 内部进行。
- 相机均值按每个 mask 单独估计。第二遍对每批仅解码一次，三种相机共享原封不动的 Gaussian；先核对均值遍与配对遍相机一致。子集明确为旧脚本的等间隔索引，不能称作训练的分层抽样子集。未定义相关系数输出 null。
- Gaussian 几何同时报告按图等权与按有效 Gaussian 汇总，K=0 的几何统计用缺失值；与旧版未加权批均值不同，必须按字段比较。
- 本地 rFID 保留旧 torchvision Inception_V3_Weights.IMAGENET1K_V1、transform_input 默认行为、299 双线性 resize、显式 ImageNet norm 与 bf16。不是另一种 FID 实现的可互换数值。旧 GT 缓存没有足够协议凭据，因此本套件按数据/权重/变换身份计算并共享新的 GT 缓存。
- 缓存线性探测报告固定第90轮；每轮验证最佳值只作描述，不用于选择 head 或 BLR。BLR 仅按训练 holdout 第90轮成绩选择。多个读出/优化器不是多个预训练种子。
- 在线增强的 5 个线性头由上级独立模块负责。本目录不实现标准 COCO 监督任务、VOC 21 类监督语义分割、标准检测 mAP；不能因本套件完成而宣称这些任务已覆盖。

## 验证状态

CPU 机制测试使用真实模型源码的小型网络和自定义 CPU 渲染器，覆盖 count 的三种相机×两种 mask×三种数量场景，以及 symbreak 的三种相机×none/hard×两种 mask。另测 K0/3/512 分层、真实 BSDS C++ 匹配、产物损坏检测、缓存 head 中断恢复与不中断结果逐元素一致。验证收据见 `cpu_validation.json`。

CPU 通过不代表真实 checkpoint 在 CUDA/gsplat 上已经通过。每个模型必须先执行 `--smoke-test`：真实权重原生前向与适配器对照、mask0/75、相机干预不改 Gaussian、count 零/变 K、分层、CLS/mean 维度、Inception/SSIM、BSDS 二进制，以及配置 batch 的显存容量。成功才写 smoke/completion.json。所有正式指标均需等待平台实际执行回执。

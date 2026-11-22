# S1＋S2 方案 B：有界 Poisson 总数与可微连续位置

本版本在 `SpatialIntensityGMAE(model_stage="dual_ca")` 中实现设计文档的
`transport_score`。代码母版是 `../fixed_count_b_20261115/`；这里使用动态总数，
`fixed_gaussians=None`。`source_origin.json` 保存母版路径、工作区提交及原文件哈希。

当前交付是独立源码、CPU 验收和受保护的运行入口。正式预训练尚未启动；CPU/mock
结果不代表真实 gsplat CUDA 渲染、训练效果或速度已通过验收。实际执行范围以
`validation/` 下的回执为准。

## 模型与概率语义

S1 继续从可见 patch 预测 8×8 正强度。令 `Lambda=sum(rates)`，
`w=rates/Lambda`：

- 总数 `K` 仍服从 `Poisson(Lambda) | K <= max_gaussians`，允许 K=0。
- 固定、归一化的截断 Gaussian 空间基以 w 为权重，并混入均匀密度。
  w 是重叠基的权重，不等于原网格区域的概率质量。
- 连续坐标先采 y 的边缘逆 CDF，再采给定 y 的 x 条件逆 CDF。噪声与坐标顺序均为 `(x,y)`。
- 前向使用二分求根；反向使用隐式一阶导数，保留 y 对条件 x 的作用。
  这不是正确的二阶微分实现。
- S2 按连续坐标读取可见特征，后接原 dynamic query、decoder、局部残差与渲染。
  不增加可学习参数；渲染实际 K 个高斯，batch 内按最大 K 补齐。

训练目标是全图 RGB MSE、仅总数的 REINFORCE 和原有界数量期望成本：

```text
mean(MSE)
+ mean(stopgrad(MSE - baseline) * log q(K))
+ count_cost * mean(E[K]) / reference_budget
```

空间分配通过坐标路径学习；没有旧网格分配的 score 项。microbatch 多于一张时
使用 leave-one-out baseline，单张时使用上一 optimizer group 的 EMA；EMA 每组
更新一次。保留按实际样本数加权的梯度累积。

仅支持 `legacy_joint_score` 和 `transport_score`。A 的事件门控和 A＋B 的 CDF
软门控没有实现，也不接受相应模式参数。新模式只支持随机联合初始化，以及自身
checkpoint 的完整恢复；不支持旧模式 checkpoint 的直接 resume 或静默权重迁移。

## 文件入口

| 文件 | 职责 |
|---|---|
| `src/continuous_density.py` | 无参数密度基、边缘／条件采样、隐式一阶梯度、Sobol 验证点列 |
| `src/poisson_relaxation.py` | 本轮只实现有界总数采样及总数 log probability |
| `src/sampling_types.py` | 连续坐标、有效前缀、硬数量和统计量；不伪造来源 cell |
| `src/spatial_gmae.py` | 新模式路由、坐标 Query、共享 decoder 和渲染 |
| `training/reparam_objectives.py` | 总数 score 目标与两种 rates 梯度诊断 |
| `training/reparam_runtime.py` | 配置契约、count/position 独立 RNG |
| `training/train_dynamic.py` | 训练、验证、日志、严格 checkpoint 恢复 |
| `scripts/launch_s12_reparam.sh` | 真实导入路径检查、空闲 GPU 检查、锁、UUID 绑定 |

采样统计和连续密度使用关闭 autocast 的 FP32；数学测试允许 FP64。模型主体可用
BF16，真实渲染沿用母版的 FP32 边界。复用仓库 `.venv`，不需要升级依赖。

## 验证与恢复

确定性验证使用 `K=round(E[K])` 和固定 scramble、固定 seed 的 Sobol 前缀，经
相同密度映射后产生位置；mask 和图像集合沿用原验证协议。另有独立随机硬采样
验证，默认每次 1 次，结果不用于选择 best。随机验证与确定性验证都不消耗训练 RNG。
best 仍由确定性硬推理的全图 MSE 选择，并额外报告加入数量成本后的目标。

checkpoint 保存独立 count/position generator 的完整状态。模式、密度配置、
位置序列版本和 seed、源码哈希均进入恢复契约；参数或源码变化会拒绝 resume。

日志区分原始强度、基权重和 detached anchors 直方图，记录求根残差、最小 PDF、
条件权重归一化误差、坐标边界命中比例、padding 和 Kpad。默认每 1000 次更新及
第一次更新分别测量重建位置路径与总数 score 对 rates 的梯度范数。
由于强度头末层权重初始为零，第一次更新的 S1 reader 梯度可以为零；后续更新
才是判断该 reader 是否断图的依据。

## 执行入口

两张卡分别训练 `count_cost=0.001` 和 `count_cost=0` 的成对实验：

```bash
bash /personal_fast_storage/GMAE/versions/s12_poisson_reparam_20261117/launch_2gpu.sh
```

默认物理 GPU 0 跑 `transport_cost001`，GPU 1 跑 `transport_cost0`。两组都是
seed44 从零联合训练，BF16、物理 batch4／累积8、有效 batch32，固定学习率
1e-4，最多200轮，按完成轮次计数的早停耐心10。每组使用独立进程和输出目录。

输出根目录：
`/projects/xts0030/public/cxx/gaussian_mae/experiments/s12_transport_countcost_2gpu_20261117/`。
各组的正式模型在 `<组名>/joint_s12/`，日志为 `<组名>/training.log`。

这条命令在前台运行，先检查两张卡空闲并持有 GPU 锁，再依次完成两卡的真实
CUDA 检查、两组真实数据的2次更新短测，全部通过后才并行启动正式训练。短测
与正式训练使用不同输出目录，正式训练重置模型、优化器和随机状态。占用中的
GPU 会导致入口退出，不会自动排队或抢占。

同一入口支持 `--check-only`（只读预检）、`--status`（查看状态）、`--resume`
（恢复各组 last.pt，跳过已验证完成的阶段）。需要更换物理卡时可用
`--gpus 0 1` 或两张卡的 UUID，但已启动套件的恢复要求原 UUID、数据、源码与
训练配方不变。现有输出目录须显式使用 `--resume`，不会覆盖旧训练。

以下检查只执行 CPU 测试，每次使用新的输出目录。测试子进程明确设置
`CUDA_VISIBLE_DEVICES=''`，包含真实小模型加 mock renderer 的恢复对照：

```bash
/personal_fast_storage/GMAE/.venv/bin/python \
  /personal_fast_storage/GMAE/versions/s12_poisson_reparam_20261117/scripts/run_cpu_checks.py \
  --outdir /tmp/s12_transport_cpu_new
```

只检查代码导入路径和 GPU 状态，不运行 CUDA：

```bash
bash /personal_fast_storage/GMAE/versions/s12_poisson_reparam_20261117/scripts/launch_s12_reparam.sh \
  --check-only
```

真实 CUDA 验收通过同一个入口，在空闲 GPU 上执行 FP32/BF16 三次更新短测和
完整尺寸、最大 K 的容量测试。使用合成图像，容量阶段强制 K 为上限；这些更新
不产生正式预训练 checkpoint。`--output` 必须是新文件：

```bash
bash /personal_fast_storage/GMAE/versions/s12_poisson_reparam_20261117/scripts/launch_s12_reparam.sh \
  --cuda-check --gpu auto -- \
  --output /tmp/s12_transport_cuda_new.json \
  --precision both --capacity-batch-size 4 --max-gaussians 1024
```

launcher 要求 GPU 没有计算进程、利用率不超过 5%、空闲显存至少 90%；获取现有
GMAE launcher 使用的 GPU 锁后再次检查，再以完整 UUID 绑定单卡。它不会自动
等待、抢占 GPU 或启动正式训练。GPU 被占用时立即退出。

正式训练使用显式 `--train`；以下是供后续选择对照配方时使用的模板，当前未执行。
变量必须指向实际数据和新输出目录，数量成本应与选定对照一致：

```bash
bash /personal_fast_storage/GMAE/versions/s12_poisson_reparam_20261117/scripts/launch_s12_reparam.sh \
  --train --gpu auto -- \
  --image-dir "$S12_IMAGE_DIR" --partition-file "$S12_PARTITION_FILE" \
  --outdir "$S12_NEW_RUN_DIR" \
  --epochs 200 --batch-size 4 --gradient-accumulation 8 --precision bf16 \
  --warmup-epochs 0 --lr 1e-4 --min-lr 1e-4 \
  --initial-expected-count 512 --max-gaussians 1024 \
  --count-cost 0.001 --reference-budget 512 \
  --seed 44 --val-seed 1044 --val-samples 256 \
  --val-every 1000 --save-every 500
```

launcher 设置 `dual_ca`、`joint_s12_from_scratch`、`transport_score` 和单卡设备。
先用全新目录加 `--train-limit 64 --max-steps 2` 做真实数据入口短测。恢复时保持
原配置并添加 `--resume /absolute/new_run/last.pt`；旧模式 checkpoint 不兼容。

## 科学边界

B 保留总数量分布，但空间分布已改变，不能称为原模型的完全等价替换。隐式采样
梯度对光滑目标的数学检查不代表 gsplat 的筛选、深度排序和 CUDA 梯度已经通过。
重建更好、梯度方差更小、下游更好或速度更快，都需要匹配训练与资源预算的实验。
若要单独归因于梯度估计，应增加“相同连续密度、空间仍用 score”的独立对照；
本轮没有实现该实验分支。

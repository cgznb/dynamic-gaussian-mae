# S3：追加动作的重建收益预测

S3a 冻结完整 S2 教师，只训练 `ReconstructionGainPredictor`。S3b 使用同一个预测器进行最多 4 轮追加推理；无需另起主模型训练。教师保持 `eval()`、全部参数 `requires_grad=False`、FP32，不使用逐图优化或 GT 颜色拟合。

## 动作和监督的精确定义

基础 anchors 只由 S2 的确定性条件 Poisson 数量与最大余数分配生成一次。每个动作向选定网格追加固定 8 个二维 anchors；旧 anchors 原样保留。新增位置只由 cell ID、该 cell 当前数量、ordinal 和保存的动作版本 `cell_kronecker_v1` 决定，不依赖 target、训练 RNG 或候选计算顺序。`make_append_action` 保存具体追加位置，`apply_append_action` 执行同一组位置；标签和正式推理都使用这套 helper。

追加后全部 Queries 一起经过冻结 decoder。由于联合 self-attention，已有 Gaussian 属性也可能改变，因此标签是执行整个追加动作的整体重建收益：

```text
Delta_j = mean_pixels((base_reconstruction - target)^2
                      - (candidate_reconstruction_j - target)^2)
```

每张图独立求 full-image MSE 差，正值表示改善，负值表示变差，零值保持为零。每个候选均从同一当前 placement 和重建出发，不将候选串联。候选逐个在 `torch.no_grad()` 下解码，标签 detach；不同时保留所有候选的计算图。`training/gain_supervision.py` 是唯一接收 target 的收益模块；target 不进入控制器。

## 预测器能看到的内容

图像分支固定为 10 通道：当前重建 RGB、可见 RGB、bool 可见 mask 转浮点、仅可见位置的 RGB 残差。隐藏位置的可见 RGB 与残差严格为零。两层 stride-2 卷积产生 64 通道二维状态，再在网格中心双线性采样。

每个 cell 拼接冻结的 intensity-reader 特征、全局特征、18 维 Fourier 坐标、64 维状态、归一化 `log1p(cell_count)` 和总数。默认维度为 852→384，再经过单层 8-head self-attention 与 384→128→1 输出头。无 BatchNorm、dropout、sigmoid、softplus 或 ReLU 输出限制，预测收益可为负。cell count 按 anchor 来源统计，不按解码偏移后的位置重新分箱。

`forward(context, reconstruction, placement, cell_features=...)` 输出 `[B,J]` 归一化收益。`predicted_gain(...)` 乘已保存的 `gain_scale`，恢复 full-image MSE 单位。输入上下文、当前图和教师特征均 detach，只有收益头接收梯度。

## 训练状态、尺度和恢复

尺度只用固定训练子集的真实标签计算 `gain_scale=max(sqrt(mean(Delta_train^2)),1e-6)`，默认前 256 张训练图、固定 mask seed、每状态 4 个候选。不减均值，保留真实零点。pilot RNG 与正式训练分离，保存样本标识和配置；resume 使用 checkpoint 中的尺度，不重新估计。

每个训练 batch 从基础状态开始，抽取 rollout depth `t∈[0,max_rounds-1]`。前缀动作以 50% 均匀随机、50% 当前预测 argmax 混合选择，允许负预测动作以覆盖停止边界，不读取真实收益选动作。每次追加后重新解码。最终状态均匀无放回抽 4 个候选，分别生成标签，只监督这些有效索引；无候选时跳过更新并记录。损失为候选上的归一化收益 MSE。

optimizer 只包含收益头参数。训练回执和 checkpoint 保存教师 hash、动作版本与配置、尺度、收益头、optimizer、scheduler、scaler、RNG、数据位置、step 与 best metric。修改教师、动作定义或阶段后不能用同阶段 resume 接续。

## 正式推理

`predict_with_gain(context, teacher, gain_predictor, config)` 不接收 target。每个样本独立维护数量与停止状态；每轮只执行预测最高的一个 cell，分数相同选最小 cell ID。预测收益必须严格大于 `count_cost*block_size/reference_budget` 才追加，否则停止；容量不足完整 8 个也停止。默认阈值为 `0.001*8/512=0.000015625`。

不会因真实目标误差变差而撤回动作。GT 只在控制器返回后用于评价。`max_rounds=0` 与 S2 基础推理完全一致。

| 输出 | 含义 |
|---|---|
| `base_expected_count` | S2 条件分布的基础数量期望，不包含追加 |
| `base_count` | 实际基础数量 |
| `added_count` | 实际追加数，等于 `8*rounds_used` |
| `final_count` / `counts` | 实际最终数量，等于 base+added |
| `selected_cells` | 每轮执行的 cell，未执行为 -1 |
| `selected_predicted_gains` | 被执行动作的预测收益，full-image MSE 单位 |
| `stop_reason` | `predicted_gain`、`capacity` 或 `max_rounds` |

这里没有“最终数量概率”；原有 Poisson log probability 仅属于基础数量，S3 不把控制器输出送入旧 `count_objective`。

## 运行示例

先执行 [S1/S2 文档](SPATIAL_ATTENTION.md) 中的数据路径设置与阶段训练。下面命令读取相应阶段产出的 checkpoint；当前交付没有替代这些训练的正式权重。

```bash
.venv/bin/python training/train_gain.py \
  --image-dir "$IMAGE_DIR" --partition-file "$PARTITION_FILE" \
  --outdir /projects/xts0030/public/cxx/gaussian_mae/experiments/s3_gain \
  --teacher-checkpoint /projects/xts0030/public/cxx/gaussian_mae/experiments/s2_dual_ca/best.pt \
  --gain-block-size 8 --gain-max-rounds 4 \
  --gain-candidates-per-state 4 --gain-exploration-prob .5 \
  --gain-scale-pilot-images 256 \
  --epochs 20 --warmup-epochs 2 --lr 1e-4 \
  --batch-size 8 --precision fp32 --teacher-precision fp32

.venv/bin/python scripts/eval_gain.py \
  --image-dir "$IMAGE_DIR" --partition-file "$PARTITION_FILE" \
  --teacher-checkpoint /projects/xts0030/public/cxx/gaussian_mae/experiments/s2_dual_ca/best.pt \
  --gain-checkpoint /projects/xts0030/public/cxx/gaussian_mae/experiments/s3_gain/best.pt \
  --outdir /projects/xts0030/public/cxx/gaussian_mae/experiments/s3_gain/evaluation \
  --split validation --val-samples 256 --val-seed 1044

.venv/bin/python tests/gain_checks.py
.venv/bin/python tests/gain_runner_checks.py
.venv/bin/python scripts/verify_cuda.py --model-stage gain --precision both \
  --output /path/to/gain_cuda_smoke.json
```

教师结构从父 checkpoint 读取。block size 是标签定义的一部分，不能作为任意推理旋钮；动作或推理参数覆盖必须记录。训练仅使用官方训练集，验证用于 checkpoint 选择，测试不参与尺度、阈值和 best 选择。验证 best 指标为 `mean(final_mse+count_cost*final_count/reference_budget)`，并单独报告 MSE 与数量。

## 成本与验证边界

训练约为一次基础 decode、t 次前缀 decode 和 m 次候选 decode，encoder 每图运行一次。正式推理最多基础加 4 次 decode/render，只渲染选定动作，不枚举 64 个候选。此实现是可选增量推理，不是单次前向加速方案，也不保证预测动作真正改善重建。

CPU 测试检查追加不动旧点、候选顺序独立、正负零标签、隐藏内容隔离、教师不变、候选索引梯度、阈值平局、逐样本停止、容量和零轮次等价。训练器测试使用实际微型 S2 与收益头、合成图像及 mock renderer，验证 6 次更新的直接训练与断点恢复在权重、优化器、日程、RNG 和数据位置上逐项相同，并覆盖 pilot 隔离、独立评价入口和元数据拒绝条件。真实 CUDA smoke 使用 S2 FP32/BF16 反向及 FP32 冻结教师的两个真实候选标签、收益头反向和闭环有限值检查。测试不等于收益校准良好或重建质量提升，仍需要按真实数据完整训练与评价。

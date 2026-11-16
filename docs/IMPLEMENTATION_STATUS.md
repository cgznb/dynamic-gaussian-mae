# Dynamic GMAE 全阶段交付

已按用户追加要求实现 S1、S2、S3a 和 S3b。代码、CPU 验收与微型真实 CUDA 检查已完成；没有启动全量阶段训练，也没有新的收敛权重或重建质量结论。既有 `src/gmae.py`、`src/intensity_gmae.py`、`repro/` 入口及环境未因本次实现而改写。

## 新增文件清单

| 文件 | 作用 |
|---|---|
| `src/spatial_reader.py` | 真实 patch 坐标、FP32 Fourier、位置条件交叉注意力、query 分块与 padding 隔离 |
| `src/spatial_gmae.py` | S1/S2、VisibleContext/GaussianPlacement/DecodeResult、只编码可见内容、固定上下文复用 |
| `src/gain_predictor.py` | 10 通道可观测状态、逐 cell 有符号收益预测、训练尺度 buffer |
| `src/gain_controller.py` | 可复用确定性追加动作、旧 anchors 保持、逐样本多轮推理与停止 |
| `training/__init__.py` | 训练模块包入口 |
| `training/checkpoint_loading.py` | 共享初始化、legacy→S1、S1→S2 的严格模型参数迁移 |
| `training/train_dynamic.py` | legacy/S1/S2 训练、完整恢复、数量策略目标、数据与源码记录 |
| `training/gain_supervision.py` | 同一当前状态的独立候选标签，保留正负收益及有效监督 mask |
| `training/train_gain.py` | 冻结 S2、训练集 pilot、追加状态采样、收益训练、固定验证、完整恢复 |
| `scripts/eval_gain.py` | 独立闭环评价、checkpoint 默认配置、覆盖记录、评价源码哈希 |
| `scripts/verify_cuda.py` | 保留 legacy 默认检查，扩展 S1/S2/gain 自动选卡微型 smoke |
| `tests/spatial_reader_checks.py` | 坐标、分块前向/梯度、padding、BF16 算术检查 |
| `tests/spatial_model_checks.py` | S1/S2 语义、内容隔离、梯度、独立 reader、数量边界 |
| `tests/gain_checks.py` | 动作、标签、冻结、输入隔离、控制器和停止边界 |
| `tests/runner_checks.py` | 迁移白名单、S1→S2 深拷贝、同阶段完整恢复与错误配置拒绝 |
| `tests/gain_runner_checks.py` | 实际微型模块的 S3 pilot、6 次更新恢复、独立评价入口与元数据拒绝 |
| `docs/SPATIAL_ATTENTION.md` | S1/S2 接口、形状、初始化与可启动命令 |
| `docs/GAIN_PREDICTOR.md` | S3 标签、尺度、训练、推理、评价命令及成本 |

## 使用顺序

先按 [SPATIAL_ATTENTION.md](SPATIAL_ATTENTION.md) 设置本地 CelebA 与共享初始化路径，运行 S1，再从 S1 checkpoint 迁移运行 S2。然后按 [GAIN_PREDICTOR.md](GAIN_PREDICTOR.md) 使用 S2 checkpoint 训练 S3 收益头，最后用独立评价入口执行闭环推理。各阶段使用独立输出目录；S3 不更新教师，也不以 target 决定接受、撤回或停止动作。

S1/S2 支持 BF16；S3 的教师、标签和收益训练统一使用关闭 autocast 与 TF32 的 FP32。默认动作每次追加 8 个，最多 4 轮，阈值为 `count_cost*8/reference_budget`。动作尺寸改变需要重新训练。固定验证探测与当前预测器无关；闭环 best 以 `mean(final_mse+count_cost*final_count/reference_budget)` 选择。

## 已执行验证

5 个新增 CPU 检查脚本均通过。S3 训练器测试在合成图像与 mock renderer 下使用实际微型模型，验证中断恢复与连续训练的收益头、优化器、scaler、日程、全局/rollout RNG 和 sampler 逐项相同；pilot 只用训练集、恢复不重算尺度，零轮次独立评价等于 S2 基础结果。

原有 `cpu_checks.py`、`intensity_model_checks.py`、`intensity_math_checks.py`、`intensity_runner_checks.py` 和 `paper200_runner_checks.py` 回归检查通过。

真实 CUDA 检查已在自动选择的 A100 上完成，使用 2% allocator 上限：S1/S2 FP32 与 BF16 前后向有限且梯度非零；S3 每图两个真实追加候选标签有限并保留负值，收益头反向有效，教师参数逐项不变。相关本地回执：

- `.cache/dynamic_gmae_implementation_checks.json`：检查清单及源码哈希。
- `.cache/s1_cuda_verification.json`：S1 FP32/BF16。
- `.cache/gain_cuda_verification.json`：S2 FP32/BF16、候选收益、收益头反向与闭环有限值。

这些验证不等于真实数据上的重建质量改善或目标 batch 的容量验证。S3 训练每状态包含基础、前缀和候选多次解码；正式推理最多基础加 4 次解码。收益可视化保存可见图、基础图、当前固定探测状态、最终图、标明诊断用途的 target、强度图和有符号收益图，以及动作序列与数量。

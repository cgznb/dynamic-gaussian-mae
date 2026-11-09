# 强度驱动 Gaussian MAE：从两轮续训到累计50轮

2026-11-05 用户要求继续训练50轮。本次采用累计50轮的含义，从已经完成的
变体 epoch2 / next_batch0 / step10174 接续，再训练48轮，目标 step254350。
编码器在变体首次试验前曾从两轮基线热启动；这里的轮数是变体自身的累计轮数。

## 延续的配置

继续使用 seed44、batch32、BF16、固定学习率1e-4、AdamW、weight decay0.01、
75% masking、208×176中心裁剪、8×8强度网格、原始初始预算512、数量上限1024、
REINFORCE＋leave-one-out/历史EMA基线、count_cost0.001、reference_budget512。
固定256张官方validation及验证seed/频率一致，test不参与。

恢复模型、157组优化器状态、scaler、数据位置、Python/NumPy/Torch/CUDA RNG、
计数EMA；不重新初始化任何模型参数。CUDA渲染器不保证逐bit确定性。
三份runtime源码哈希与原checkpoint一致，本次不修改模型或训练入口。

## 已完成的准备

- `last.pt` SHA256：`34d67ed04127f56ff97d332f82da9b2b9b51ba6936e433d9b44fc67a1cd524ac`。
- 原优化器全部step10174，计数EMA updates10174。
- 历史最优`best.pt`（验证MSE0.0192980）与最后检查点均复制并校验哈希。
- 官方数据manifest和精确train/validation文件清单延续，配方仅将epochs从2改成50。
- 原两轮目录、checkpoint、完成回执及配对评估保留。
- GPU0用于本变体，GPU1的原始50轮基线继续运行。

新目录：

```
/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105/intensity_50ep_seed44_b32_v1/
```

来源及参数变化记录在`lineage.json`；原两轮父目录为
`pilot_2ep_seed44_b32_v1/`。配置、日志、checkpoint及后续可视化均在新目录。
大文件继续放在`/projects/xts0030/public/cxx/gaussian_mae/`。

## 启动和观察

```bash
.venv/bin/python -u repro/run_intensity_50ep.py
```

只启动/恢复训练：

```bash
bash repro/continue_intensity_50ep.sh
```

控制器状态使用独立`controller_50ep.json`，不能用原`pilot_controller.json`
判断本次50轮训练是否完成。运行时应看到`resumed step10174`及更高的`train`
step；完成需要50完整epochs、step254350和最终对比记录。

结束后控制器会冻结最终权重并生成`comparison_50ep_final/`。其中对照为冻结的
原两轮父模型；训练预算不同，不能据此把差异归因于架构。与原50轮模型的
比较应另核对各自训练来源与评估口径。

## 启动实测

北京时间20:13:30，日志确认从 epoch2 / next_batch0 / step10174 恢复。
20:13:38 已推进至 step10200，即第3轮；强度梯度非零，实际训练MSE有限。
完整核验见新目录 `continuation_verification.json`。原基线PID及受保护源码
哈希均未改变，GPU1训练继续推进。

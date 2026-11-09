# 2026-11-05：可变数量 Gaussian MAE 首轮试验

所有时间为北京时间。实现说明见 [INTENSITY_GMAE.md](INTENSITY_GMAE.md)。

## 已完成的验证

- 条件泊松概率归一化、截断期望、score 梯度与独立枚举/有限差分一致。
- Query、Gaussian head 和强度头可获得梯度，padding 和被遮挡内容不泄漏。
- CPU mock 检查模型/优化器/RNG/EMA 断点恢复与连续执行一致。
- GPU0 上 batch32/BF16 完成真实训练、256 张验证图评估、保存和恢复。
- 接近 1024 数量上限时，实测采样范围 963–1023，张量分配峰值 18.83 GiB，
  allocator 保留峰值 21.38 GiB。常规 512 预算短测的张量分配峰值 8.43 GiB。
- 原 `src/gmae.py`、原 runner 和 launcher 的 SHA256 与启动前一致；原训练
  PID 和启动时间未变，日志继续推进。完整审计写在实验目录 `audit/`。

## 200 步结果

19:26 完成了首 200 步（6400 张训练图，尚不足一轮），配置为
seed44 / batch32 / BF16 / 8×8 强度网格 / 初始预算512 / 上限1024。
从已经完成的原两轮 checkpoint 转移兼容模型权重，使用新优化器，动态
Query 和强度头为新参数。

训练入口自身的固定256张 validation 子集：新模型初始化 MSE 为
**0.07615993**，200步后为 **0.03169902**。确定性生成数量 522–526，
平均523.27；当前数量和区域强度的差异仍小，不能声称已形成成熟的内容自适应分配。

另做相同图像、相同遮挡的配对评估，结果如下：

| 模型 | 全图RGB MSE | Gaussian数量 |
| --- | ---: | ---: |
| 冻结的原两轮父模型 | 0.02600744 | 512 |
| 新变体，新增200步 | 0.03207026 | 平均523.30，范围522–526 |

**新变体目前尚未优于冻结父模型。** 两者的 Query 初始化及额外训练预算不同，
这也不是等训练预算的消融结论。此配对评估逐 batch 重置 mask 种子，所以与
训练入口的验证值略有差别；两套值不可混作同一口径。官方 test 未使用。

重建对比图按“原图、遮挡、父模型、新变体、相对强度”排列。目前新变体
仍偏模糊，强度图也接近均匀；这些现象需要后续训练结果验证。

## 后续执行与产物

根目录：

```
/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105/
```

- `pilot_2ep_seed44_b32_v1/`：模型、日志、源码快照及强度图。
- `comparison_step200/`：200步配对指标、逐图CSV和五列重建图。
- `snapshots/dynamic_step00000200.pt`：配对评估所用的不可变快照。
- `cuda_preflight.json`、`runner_cpu_checks.json`：检查记录。
- `pilot_controller.json`：后续两轮试验及最终对比的状态。
- `comparison_final/`：两轮完成后自动产生的最终配对结果，未生成前不算完成。

已安排从200步 checkpoint 恢复，训练至本变体累计2个完整 epochs；结束后
自动冻结最终权重，再运行相同256张验证图/遮挡的对比评估。原 GPU1 上的
50轮基线继续运行。仅有 controller 进程或旧 completion 文件不代表本次
两轮训练完成；应查新 `resumed` / `train` 事件、进度和最终 comparison receipt。

19:30:27 已实测恢复成功并推进至 **step400**：固定256张验证图 MSE
**0.03100762**，确定性数量 **544–556**、平均549.60；强度梯度仍非零。
原训练 PID 未变，已从本次操作前的 step83000 推进至至少 step89200。

正常启动/恢复并自动对比：

```bash
.venv/bin/python -u repro/run_intensity_pilot.py
```

只启动/恢复训练：

```bash
bash repro/launch_intensity_celeba.sh
```

正交相机下 z 仅作潜在层序，不应解释为从RGB恢复了真实三维深度。

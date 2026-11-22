# 旧版 B：实际 batch size 32，三个独立实验

双卡分配运行：

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_legacy_b_batch32_20261118/launch_2gpu.sh
```

单卡分配运行：

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_legacy_b_batch32_20261118/launch_1gpu.sh
```

| 入口 | GPU | 实验 | 实际 batch | 累积 | 每次优化更新样本数 |
|---|---|---|---|---|---|
| 双卡 | 0 | 旧固定512 B | 32 | 1 | 32 |
| 双卡 | 1 | 旧固定1024 B | 32 | 1 | 32 |
| 单卡 | 0 | 动态 countcost0 B | 32 | 1 | 32 |

双卡入口启动两次独立训练，每卡一个模型，不使用 DDP；每个模型的有效 batch 都是 32。
两个入口分别要求 `nvidia-smi` 能看到恰好 2 张和 1 张物理 GPU。请在对应的资源分配/容器中执行；仅设置 `CUDA_VISIBLE_DEVICES` 不会隐藏 `nvidia-smi` 中的其他 GPU。

三组均从 seed44 随机初始化、从 epoch0 联合训练 S1+S2（`dual_ca`），BF16；AdamW、固定学习率 1e-4、无 warmup、weight decay 0.05、betas=(0.9,0.95)、count_cost=0。上限 200 轮，按已完成 epoch 判定早停，patience=10、min_delta=0。每轮 5087 次优化更新。官方 CelebA 划分，固定 256 张验证图像，val_seed1044，按验证集全图 RGB MSE 选择 best.pt。每 1000 步验证、500 步存盘、20 步记录。

这是旧版 8×8 网格分配模型，源代码来自已封存的 fixed_count_b_20261115。动态 B 保留 bounded Poisson 总数和 multinomial 空间分配；固定512/1024只移除总数采样，仍保留分配 REINFORCE。三组 max_gaussians=1024，初始期望数和参考预算均为512。没有引入新的连续坐标/transport 模型。

默认输出目录分别为：

- 双卡：`/projects/xts0030/public/cxx/gaussian_mae/experiments/spatial_legacy_b_fixed_batch32_20261118/{b_fixed512,b_fixed1024}/joint_s12`
- 单卡：`/projects/xts0030/public/cxx/gaussian_mae/experiments/spatial_legacy_b_dynamic_batch32_20261118/b_countcost0/joint_s12`

已隔离源码、计划、缓存、日志和 checkpoint。启动器校验源码及官方划分的 SHA256；非空且不匹配的输出目录会拒绝使用。GPU UUID 在第一次真实启动时绑定，执行后不得自动更换设备。

启动前等待对应 GPU 空闲，再执行真实渲染、反向和两步 AdamW 容量预检。预检同样使用实际 batch32/累积1：固定模型分别使用512/1024个高斯，动态模型按最大1024个高斯测试。容量不足时退出并保留失败信息，不自动降低 batch。CPU 验证不代表 GPU 容量已通过。

默认前台运行；追加 `--background` 可分离 supervisor；追加 `--check-only` 仅校验源码、参数和 GPU 清单；`--prepare-only` 只写计划；`--status` 查询状态。中断后在同一 GPU 分配重跑同一命令可接续自己的状态；失败重试需检查日志后追加 `--retry-failed`。

每组所有训练达到200轮或合法早停、且 terminal receipt 与 checkpoint 哈希通过后，才写 suite 的 `completion.json`。不包含后续下游评估。

准备阶段仅进行 CPU 检查；训练尚未启动。

# Count-only max512/max1024：去掉数量惩罚，同卡并行从零训练

用户授权在 Zenith 资源区5提交一个单卡任务，在同一张卡上训练两个模型。
每个模型独立训练；不使用DDP，也不共享优化器或梯度。

| 配置 | 两组共同设置 |
|---|---|
| 数量上限 | 分别512、1024 |
| 初始化 | 从零随机初始化，seed44；共享部分权重及前512个查询的初始化对齐 |
| 数量惩罚 | `count_cost=0`，保留REINFORCE policy loss |
| batch | 每组32×1，有效batch各32 |
| 学习率 | 恒定1e-4，无warmup |
| 优化器 | AdamW，betas=(0.9,0.95)，weight_decay=0.05 |
| 训练精度 | BF16 |
| 输入 | CelebA，208×176，patch8，每次随机75%遮挡 |
| 初始泊松总率 | 512；reference_budget=512 |
| 验证 | 每轮结束，固定256张，seed1044，按整图MSE选择best |
| 训练预算 | 完整200轮，关闭早停（early_stop_patience=0），仍保存最佳验证权重 |
| 资源 | 一张A100 80GB，同卡两个进程，每个PyTorch分配上限40% |

科学代码直接复制自 `versions/count_only_prefix_20261120`，逐文件验证哈希。
执行顺序：两个分支并行做真实CUDA梯度与最大K容量检查，再做独立两步真实数据检查，
都通过后启动两组正式训练。检查产生的模型不用于正式训练初始化。
源码、CPU检查、CUDA检查、训练配置、来源和完成回执分别保存。

CPU检查：

```bash
bash /personal_fast_storage/GMAE/versions/countonly_countcost0_1gpu_20261125_r2/launch_1gpu.sh --check-only
```

Zenith任务入口：

```bash
bash /personal_fast_storage/GMAE/versions/countonly_countcost0_1gpu_20261125_r2/launch_1gpu.sh
```

输出：`/projects/xts0030/public/cxx/gaussian_mae/experiments/countonly_countcost0_1gpu_zenith_20261125_r2`

仅两个分支的正式training完成回执均通过核验后，整个任务才退出成功。

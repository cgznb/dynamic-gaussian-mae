# B 固定高斯总数：双卡独立预训练

GPU0 跑 `b_fixed512`，GPU1 跑 `b_fixed1024`。每张卡一个独立训练进程，不使用 DDP。
两组均为 S1+S2 联合结构，从 seed44 的相同随机参数初始化开始，不读取旧预训练检查点。

每张图严格生成512或1024个高斯。8×8区域强度网络、空间读取、区域内坐标和高斯属性生成沿用当前 B。
训练时按归一化强度进行多项分布分配；验证时使用最大余数法。
保留空间分配的 REINFORCE，删除总数采样和其对数概率，`count_cost=0`。
`initial_expected_count=512` 仅用于维持两组一致的强度网络初始化；实际数量由 `fixed_gaussians` 决定。

参数：最多200轮，固定学习率1e-4，无warmup，AdamW betas=(0.9,0.95)，weight_decay=0.05；
BF16，物理batch4，梯度累积8，有效batch32；75%遮挡；每1000步验证、500步存盘，早停耐心10轮。
使用官方CelebA训练集与固定256张验证图，按验证全图RGB MSE选best；不使用测试集选模。
本入口只做预训练，不自动运行下游评估。

启动：

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_fixed_count_b_2gpu_20261115/launch_2gpu.sh
```

默认前台等待；可添加 `--background` 脱离终端运行。`--check-only` 仅检查，`--status` 查看状态。
准备节点的GPU UUID是暂定信息，首次正式启动时绑定实际分配的两张卡，并保存原计划及绑定回执。
仅允许尚未开始的实验调整GPU索引、UUID和锁路径；训练参数变化或已有运行记录会明确报出具体差异。
每组等待对应GPU无计算任务后，先执行真实CUDA容量检查，再从零开始正式训练。
容量检查的优化更新会丢弃，正式训练重置随机状态。准备及CPU检查不会启动GPU任务。
失败后检查日志，可使用同一入口加 `--retry-failed` 从本组原子last.pt恢复；参数、数据和源码哈希必须一致。

结果目录：`/projects/xts0030/public/cxx/gaussian_mae/experiments/spatial_fixed_count_b_2gpu_20261115/`。
每组训练日志为 `<组名>/controller_logs/joint_s12.training.log`，控制器日志为 `<组名>/controller.log`。
每组训练目录含 `config.json`、`manifest.json`、`lineage.json`、`progress.json`、`best.pt`、`last.pt`、`completion.json`。
总状态在 `suite_status.json`；只有两组均有验证通过的终止回执，才写总 `completion.json`。
`seal.json` 的准备状态为静态元数据，运行状态以结果目录的回执为准。

原版200轮、原B103轮和countcost0 B下游快照的训练预算不一致，只作为历史参照。
后续比较应同时报告相同训练步数的检查点与各自验证最优检查点。

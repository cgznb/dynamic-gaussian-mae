# 旧版 B batch32 三实验：冻结最佳 checkpoint 起点，学习率减半续训

把旧版 batch32 三组实验（动态 countcost0 B、固定512 B、固定1024 B）各自从**冻结的当前最佳 checkpoint** 继续训练，学习率由固定 `1e-4` 降为固定 **`5e-5`**，无 warmup，累计上限仍是 200 轮。

## 资源分配与命令

双卡分配运行（GPU0 固定512，GPU1 固定1024，两个独立模型，非 DDP）：

```bash
bash /personal_fast_storage/GMAE/versions/legacy_b_batch32_halflr_20261120/launch_2gpu.sh
```

单卡分配运行（GPU0 动态 countcost0 B）：

```bash
bash /personal_fast_storage/GMAE/versions/legacy_b_batch32_halflr_20261120/launch_1gpu.sh
```

两个入口分别要求 `nvidia-smi` 能看到恰好 2 张和 1 张物理 GPU。请在对应的资源分配/容器中执行；仅设置 `CUDA_VISIBLE_DEVICES` 不会隐藏 `nvidia-smi` 中的其他 GPU。

上述入口调用已封存的 `/projects/xts0030/public/cxx/planned_tasks/gmae_legacy_b_batch32_halflr_20261120/` 包；也可直接运行该包中同名的两个入口。两个命令合计运行三个实验，每卡一个模型，每个模型实际 batch32、梯度累积1。

## 续训机制

- 每个实验从父任务**当前最佳 checkpoint**（best.pt）开始：继承模型、AdamW 状态、随机数状态、采样器位置、累计 step 和 count baseline，并从当时的优化器更新边界继续。
- 学习率 `1e-4 → 5e-5`（min_lr 同步为 `5e-5`）。保持实际 batch32、累积1、有效 batch32、BF16、seed44、`dual_ca` joint S1+S2、count_cost=0、patience=10、min_delta=0。
- 按用户要求，三个实验均只在每个完整 epoch 结束时验证一次：`--val-every 0` 关闭轮内定步数验证，续训初始化时也不额外验证。固定256张验证图、val_seed1044和全图 RGB MSE 指标不变；best.pt 只由新产生的 epoch 末验证改善更新。每500步保存恢复用的 last.pt，每20步记录训练日志，存盘和记录不会触发验证。
- 早停以父最佳 MSE 为初始参照重新累计；累计 200 轮上限包含父模型已训练部分。若续训没有超过父最佳，仍保留父最佳模型供最终选择。
- 固定512/1024 保持各自固定总数（分配 REINFORCE 不变）；动态 B 保持 bounded Poisson 总数与 multinomial 空间分配。

若在一个 epoch 中间中断，重跑入口会先恢复本分支 last.pt，再完成该 epoch 并验证；不会重新从父最佳点开始，也不会重复已经保存的 epoch 末验证。第一次从父最佳点分支时保留父最佳权重；早停重置只发生在第一次分支，重启恢复本分支时保留计数。

## 冻结父 checkpoint

准备时对三个父任务的最佳 checkpoint 各冻结一份副本，并在部署时封存其 SHA256：

- 动态 countcost0 B：最佳验证 MSE 见 `parents/b_countcost0_metadata.json`
- 固定512 B：见 `parents/b_fixed512_metadata.json`
- 固定1024 B：见 `parents/b_fixed1024_metadata.json`

父任务之后产生的新最佳点不会自动替换这些起点；原任务继续运行不受影响。新任务使用独立源码、缓存、日志、计划和 checkpoint，默认输出：

```text
/projects/xts0030/public/cxx/gaussian_mae/experiments/spatial_legacy_b_fixed_batch32_halflr_20261120/{b_fixed512,b_fixed1024}/joint_s12
/projects/xts0030/public/cxx/gaussian_mae/experiments/spatial_legacy_b_dynamic_batch32_halflr_20261120/b_countcost0/joint_s12
```

## 启动器行为

- 默认前台运行；追加 `--background` 分离 supervisor。
- `--check-only`：只读校验与 GPU 清单，不启动 CUDA 任务。
- `--prepare-only`：仅写封存计划，不绑定执行节点。
- `--status`：查看 suite 与训练链状态。
- 同一 GPU 分配重跑同一命令可从本分支 checkpoint 接续；检查失败原因后可追加 `--retry-failed`。

启动器校验源码、父 checkpoint、数据划分与入口的 SHA256；GPU UUID 在第一次真实启动时绑定。启动前等待对应 GPU 空闲，并以实际 batch32/累积1 执行真实渲染、反向与两步 AdamW 容量预检（固定模型用各自 K=512/1024，动态模型按最大 1024 高斯）。容量不足会退出并保留失败信息，不自动降低 batch。

每组训练达到累计 200 轮或合法早停、且 terminal receipt 与 checkpoint 哈希通过后，才写 suite 的 `completion.json`。不包含下游评估。CPU 验证不代表目标 GPU 容量已通过。

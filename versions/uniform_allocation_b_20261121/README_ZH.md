# 均匀 cell 分配的三任务实验

三个任务从 seed44 随机初始化开始，不继承旧的 rate-proportional allocation checkpoint：

| 任务 | 总高斯数 | cell 分配 | GPU |
|---|---:|---|---|
| `dynamic_uniform_countcost0` | 有界 Poisson，`K <= 1024` | 64 个 cell 都是 `p=1/64` | 第一张自动选中的卡 |
| `fixed512_uniform` | 固定 `K=512` | 64 个 cell 都是 `p=1/64` | 第一张自动选中的卡 |
| `fixed1024_uniform` | 固定 `K=1024` | 64 个 cell 都是 `p=1/64` | 第二张自动选中的卡 |

三个任务都是 `dual_ca` 联合 S1+S2，物理 batch 4、梯度累积 8、有效 batch 32，BF16，AdamW，学习率 `1e-4`，无 warmup，最多 200 epoch，早停 patience 10。

训练集有 162770 张图，每个 epoch 是 5087 个 optimizer step。因此命令统一使用 `--val-every 5087`，并在 epoch 边界执行一次完整验证；验证使用固定 256 张官方 validation 图和确定性 allocation。第一张卡上的两个进程各自把 CUDA allocator 上限设为 40%，第二张卡上的单进程设为 80%。

只检查、不启动训练：

```bash
bash /personal_fast_storage/GMAE/versions/uniform_allocation_b_20261121/launch_2gpu.sh --check-only
```

准备计划、不启动训练：

```bash
bash /personal_fast_storage/GMAE/versions/uniform_allocation_b_20261121/launch_2gpu.sh --prepare-only
```

正式运行三条训练链：

```bash
bash /personal_fast_storage/GMAE/versions/uniform_allocation_b_20261121/launch_2gpu.sh --foreground
```

也可以用 `--background` 脱离终端；状态查看使用同一 launcher 加 `--status`。输出目录默认是 `/projects/xts0030/public/cxx/gaussian_mae/experiments/uniform_allocation_b_20261121_2gpu_3tasks/`。launcher 只选择两张当前空闲卡，不会停止或覆盖已有任务；不足两张空闲卡时直接退出。

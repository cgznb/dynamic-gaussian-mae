# Uniform retry3 单卡恢复入口

本入口在新目录恢复 retry3 中未完成的 dynamic、fixed512；新目录默认顺序执行，可用 `--parallel` 同卡并行。fixed1024 已完成，不包含在恢复任务中。准备与检查不会启动训练，也不会创建 CUDA context。

原训练源码、原计划和原输出保持不变。每项任务复制完整 `last.pt`、`best.pt`、manifest、config、lineage，另保留哈希保护的只读输入副本。新的日志从保存检查点开始，不混入原运行未保存的 epoch 日志；原日志位置记在 `resume_provenance.json`。模型、优化器、随机状态、计数基线与 early stopping 均由原封存 trainer 的 `--resume` 恢复。

2026-11-25 准备时的恢复位置为 dynamic 完成 epoch 58（step 295046），下一轮 59；fixed512 完成 epoch 70（step 356090），下一轮 71。实际位置以预检输出及 provenance 为准。总训练上限仍为 200 epoch，patience 仍为 10，学习率、batch=4、accumulation=8、有效 batch=32、BF16、seed=44 均保持原值；不是额外训练 200 epoch。

只读全面预检：

```bash
bash /personal_fast_storage/GMAE/versions/uniform_allocation_b_resume_20261125/launch_1gpu.sh --check-only
```

准备隔离输出与输入副本（尚未运行训练）：

```bash
bash /personal_fast_storage/GMAE/versions/uniform_allocation_b_resume_20261125/launch_1gpu.sh --prepare-only
```

前台恢复两项任务（已有目录沿用已记录的并行或顺序模式）：

```bash
bash /personal_fast_storage/GMAE/versions/uniform_allocation_b_resume_20261125/launch_1gpu.sh --foreground
```

仅恢复一项可追加 `--variant dynamic` 或 `--variant fixed512`。检查失败原因后重试，可追加 `--retry-failed`；重试自动使用新工作目录中最近的 `last.pt`，不会重新复制原检查点。已完成任务验证完成回执后跳过。

允许与其他任务共享 GPU 时，追加 `--allow-shared-gpu`。该选项只允许在首次启动前将 GPU 空闲要求改为共享，并写入授权记录；每个任务的 40% 显存上限、容量 profile 和显存余量检查继续生效。共享授权保存在续跑目录中，后续重启沿用。

```bash
bash /personal_fast_storage/GMAE/versions/uniform_allocation_b_resume_20261125/launch_1gpu.sh --allow-shared-gpu --foreground
```

两项同时恢复：

```bash
bash /personal_fast_storage/GMAE/versions/uniform_allocation_b_resume_20261125/launch_1gpu.sh --parallel --allow-shared-gpu --foreground
```

2026-11-25 已按用户要求把默认续跑目录切换为并行监督，动态训练进程保持不变，固定 512 使用独立执行锁启动；接管记录在输出目录的 `parallel_handoff.json`。并行模式持久保存在该目录中，之后重启自动沿用。每项任务由独立 controller 负责恢复、容量检查和完成校验。

```bash
bash /personal_fast_storage/GMAE/versions/uniform_allocation_b_resume_20261125/launch_1gpu.sh --status
```

默认输出为 `/projects/xts0030/public/cxx/gaussian_mae/experiments/uniform_allocation_b_20261121_retry3_local_1gpu_resume_20261125`，可用 `--outdir` 指定另一个新目录。原套件固定为 `uniform_allocation_b_20261121_2gpu_3tasks_retry3`。首次准备后 GPU 绑定和计划固定，已有输出不会被重新复制覆盖；更换硬件须指定新的输出目录。数据 manifest 比较包含数据与 partition 文件的解析后绝对路径，当前容器继续使用原数据位置。

`--check-only` 和 `--prepare-only` 不运行容量 profile，不需要 GPU 当前空闲，回执列出占用状态。只有一张可见 GPU 时可以先绑定并准备；正式运行默认等待 GPU 空闲，已通过 `--allow-shared-gpu` 授权时按显存余量执行容量检查并共享运行。容量检查通过后才启动训练。若多张 GPU 均繁忙且尚未绑定，则拒绝猜测设备。无模式参数时默认执行只读预检。

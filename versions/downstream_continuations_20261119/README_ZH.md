# 两个续训模型的 MLP 下游评估

准备日期：2026-11-19。使用动态 B 学习率减半续训、原版 GMAE 75→200 轮续训的当前验证最优 checkpoint。两个预训练任务仍在运行；本套件固定准备时的副本，后续原任务产生新的 best.pt 不会替换本次评估模型。具体 step、重建验证 MSE、累计轮数、保存时间和 SHA256 见 `suite.json`。

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_downstream_continuations_mlp_20261119/launch_2gpu.sh --gpus 0,1
```

`0,1` 为目标机器的两张物理 GPU，也可填写两个 GPU UUID。两张卡并行处理独立下游任务，实际并发量在正式启动时测定。启动器拒绝使用已有计算进程的卡。追加 `--check-only` 只进行 CPU 预检查，不启动 GPU 任务；正式运行输出位于本套件 `run/`。完成回执和配置一致时可以重复执行同一命令恢复。

## 75% 遮挡与下游输入

两个模型的 GMAE 预训练遮挡率均为 75%。此次下游阶段冻结编码器，用完整图像提取特征，只训练 MLP 属性/定位预测头。测试分别使用完整图像及 25%/50%/75%/90% 遮挡图像。下游完整图像训练不会修改预训练的遮挡设置或编码器权重。

## 今天的 MLP 协议

与 `gmae_downstream_fixed512_mlp_20261119` 的修订一致：全部标签、完整图像训练和验证，隐藏层 256 维 MLP。

- 40 属性分类：mean、CLS、mean+CLS 三种读出。
- 五点定位：上述三种读出以及 4×4 空间池化。
- 三个下游种子：17、44、203；每个模型 21 个头，合计 42 个头。
- 每个头在 clean/mask25/mask50/mask75/mask90 测试，共 210 次评估。
- mean、CLS、mean+CLS 同图检索，四档遮挡，共 24 组。

最多训练 200 个下游 epoch，patience=30，batch=1024，AdamW、weight_decay=0.01。属性学习率 0.001，BCE 损失，clean 验证集 macro AP 选模；F1 阈值只用验证集确定。定位学习率 0.0001，SmoothL1 损失，clean 验证集 NME 选模，最后一层由训练集平均坐标初始化。这个 200 轮上限属于下游 MLP，与父模型预训练的 200 轮目标分开记录。

使用 CelebA 官方 train162770/val19867/test19962；全部 42 个头完成验证选模后才开放测试特征提取和检索。固定文件名+seed1044 嵌套遮挡，在模型间一致。编码器 FP32、关闭 TF32，特征缓存 FP16；mean/CLS 各 384 维、拼接 768 维、空间 6144 维。MLP 输入标准化只拟合训练集。

记录完整任务指标和逐种子结果，汇总均值及样本 SD，不跨种子平均预测概率。检索是同图匹配，不是身份识别。预训练各只有 seed44，且当前预算不完全相同，下游 seed SD 仅表示下游随机性的差异。重建 checkpoint 使用的验证 MSE 来自官方验证集的固定 256 张子集；下游选模使用完整官方验证集。

## 快照与结果

`snapshots/` 保存完整 checkpoint、配置、谱系、进度采样和日志前缀；`checkpoints/` 保存独立编码器导出。打开原 best.pt 后通过同一文件描述符复制和核验，允许父训练原子替换路径；只接受内容稳定的完整副本。全部编码器张量严格匹配，并在一张训练图的 clean/mask75/mask90 条件核验特征逐值相等且有限。原训练目录只读。

当前原版续训模型单独标记为 `original_75to200_snapshot`，与历史已完成 `baseline200` 保持各自身份。引用封存的 `gmae_downstream_extended_20261113`、`gmae_downstream_joint_b_20261115`、`gmae_downstream_readouts_20261115` 结果，按相同任务、头、读出和输入条件比较；重叠设置优先使用读取方式套件。

`checks/` 为 CPU 预检查；正式运行后 `run/matrix.json` 保存进度，`run/logs/` 保存日志，`run/launch_verification.json` 保存 GPU 容量记录。完整结果为 `run/results_per_seed.csv`、`run/results_summary.json`、`run/comparison_summary.json`，所有任务完成后才写 `run/completion.json`。

准备或 CPU 检查通过不表示下游训练已启动。一次双卡命令将调度两个模型的全部任务。

# 主套件 B 与 countcost0 B：四卡下游评估

在能访问项目共享路径的四卡机器执行：

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_downstream_joint_b_20261115/launch_4gpu.sh
```

默认前台运行。CPU 预检追加 `--check-only`；指定四张物理 GPU 可追加 `--gpus 0,1,2,3`。同一命令可恢复中断的队列，完成任务会核验回执与产物后跳过。`GMAE_PYTHON` 可指定兼容的 Python 环境，默认使用 `/personal_fast_storage/GMAE/.venv/bin/python`。启动时要求四张无其他计算进程占用的 GPU，然后分别实测特征提取、线性头和 MLP 的容量。

## 模型与实验

本次评估两个编码器。主套件 B 从零联合训练 S1+S2，103 轮正常早停，选中 step469000，重建验证 MSE 0.006736877010553144；原始 checkpoint 的 SHA256 是 `10f0056102d10007a552e049f50b7c3e38a5fe8915b7d8ab296e3b582fc31413`。

新增 countcost0 B 的当前最优权重快照。该预训练仍在进行；快照的准确 step、MSE、时间和哈希见 `countcost0_b_snapshot_verification.json`。完整原始快照保存在 `snapshots/`，导出的编码器保存在 `checkpoints/countcost0_b_snapshot.pt`。下游训练始终读取固定副本，后续预训练产生更好的权重不会自动替换本次评估对象。两者的预训练阶段和预算不同，不能把比较当作完整的等预算 count cost 消融。

完全沿用 `gmae_downstream_extended_20261113` 的数据、特征、遮挡、任务头、学习率、选模及指标计算代码。既有原版/S1/旧S2结果作为后续比较参照，本次不重复训练它们。各模型的预训练预算不同。

任务为 40 属性多标签分类、5 个对齐关键点定位，以及同图遮挡检索。属性使用 384 维全局特征，定位使用 6144 维空间特征；推理 FP32、TF32 关闭，特征缓存 float16。

| 设置 | 任务头 | 标注比例 | 训练输入 |
|---|---|---:|---|
| linear_clean100 | 线性 | 100% | 完整 |
| linear_clean10 | 线性 | 10% | 完整 |
| linear_clean1 | 线性 | 1% | 完整 |
| mlp_clean100 | MLP | 100% | 完整 |
| linear_mask50_100 | 线性 | 100% | 遮挡 50% |
| linear_mask75_100 | 线性 | 100% | 遮挡 75% |

2 模型 × 2 任务 × 6 设置 × 3 种子（17、44、203）= **72 个任务头**。每个头在 clean/mask25/mask50/mask75/mask90 下测试，共 **360 项测试**；另有 **8 项同图遮挡检索**。

任务头上限 200 轮，patience=30；batch1024，AdamW，weight_decay0.01。属性 lr0.001、BCE、干净验证集 macro AP 选优；定位 lr0.0001、SmoothL1、干净验证集 NME 选优。定位头从所选训练子集的平均坐标初始化。所有头选优完成并封存后才访问测试图像；F1 阈值也仅由干净验证集选定。

官方划分 train162770/val19867/test19962。遮挡由文件名与 seed1044 固定、跨 GPU/模型一致且集合嵌套。与既有实验使用相同测试集，不能作为全新的独立盲测。下游种子 SD 不等于预训练多种子不确定性。

## 四卡调度与产物

每个模型的各训练条件特征分 4 片提取；两模型合计 24 个训练分片、2 个验证提取、6 个合并任务和 10 个测试提取。共 **482 个队列任务**。分片合并会核验名单无重叠、无缺失。四卡并行处理独立任务，每卡并发按目标机器实测容量选择。建议为保留分片和完整缓存预留约 60GB 空间。

输出目录为本入口下的 `run/`：`logs/` 保存逐任务日志，`matrix.json` 保存进度，`launch_verification.json` 保存 GPU 与容量验证，`probes/`、`evaluations/`、`retrieval/` 保存详细结果。全部完成后生成 `results_per_seed.csv`、`results_summary.json`、`completion.json`。

`--check-only` 只做 CPU 检查，不代表目标四卡的容量或训练已经验证。`export_verification.json` 保存主套件 B 的导出校验，`countcost0_b_snapshot_verification.json` 保存新增快照及本次扩展的代码封存变更记录，`preparation_verification.json` 保存当前两模型套件的准备检查。原单模型准备记录归档于 `revisions/`。

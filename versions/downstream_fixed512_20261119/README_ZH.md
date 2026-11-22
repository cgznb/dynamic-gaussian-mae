# 两个固定512模型的下游评估

2026-11-19 修订：两个编码器冻结，使用完整图像及全部标签训练 MLP 预测头，保留遮挡测试和同图检索。独立输出目录与此前包含线性头的版本分开。

默认双卡入口（物理卡 0、1）：

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_downstream_fixed512_mlp_20261119/launch_2gpu.sh --gpus 0,1
```

两个 GPU 并行处理独立任务。`--gpus` 可以指定物理卡号或 GPU UUID；启动器会拒绝使用已有计算进程的卡。追加 `--check-only` 只做 CPU 预检查。正式启动时会测量特征提取和 MLP 的并发容量。

## 固定检查点

| 模型 | 早停轮数 | 所选 best.pt step | 最佳重建验证 MSE |
|---|---:|---:|---:|
| 旧固定512 B | 137 | 641000 | 0.006349650397169171 |
| 连续密度 REINFORCE 固定512 | 98 | 444000 | 0.006895683996845037 |

完整 best.pt 复制到本套件 `snapshots/`，只导出编码器到 `checkpoints/`。导出核验全部编码器张量相等，并在一张训练图的 clean/mask75/mask90 条件核验特征相等、有限。两个父任务的 best/last、日志、配置及完成回执在准备前后校验哈希；原训练目录不修改。

## 任务和既有协议

- 40属性多标签分类：macro AP、F1等完整指标和逐属性结果。
- 5点定位：双眼间距归一化的 NME，以及完整定位指标和训练均值常数基线。
- 全标注 clean 训练：属性使用 mean/CLS/mean+CLS，定位另加4×4空间池化；每种读出训练隐藏256维MLP。上一版10%/1%标签仅配线性头，本版不运行。
- 每个头在clean/mask25/mask50/mask75/mask90条件测试。
- 同图遮挡检索：mean/CLS/mean+CLS各做四种遮挡；报告Recall@1/5/10、MRR、median rank。不是身份识别。

每个模型包含9个属性头、12个定位头，共21个头。两个模型共42个头、210次测试评估、24组检索；包含特征提取/合并后总队列298项。

官方划分 train162770/val19867/test19962。编码器冻结；FP32推理、关闭TF32、缓存float16。全局mean/CLS各384维，拼接768维，空间6144维。probe按所选训练子集拟合逐维标准化；检索沿用向量L2和余弦相似度。拼接顺序为mean后CLS。

三个下游种子17/44/203，batch1024，AdamW、weight_decay0.01，最多200轮、patience30。属性lr0.001、BCE、clean验证macro AP选优，F1阈值只由clean验证集选定；定位lr0.0001、SmoothL1、clean验证NME选优，最后一层从所选训练子集平均坐标初始化。训练及验证均使用完整图像；测试遮挡由文件名+seed1044固定、跨模型一致、嵌套。

全部42个头完成验证选模后才开放测试特征提取和检索，生成 `validation_selection_complete.json`。这不是全模型微调，不直接评估解码器或数量控制器。既有官方测试集已经复用；预训练轮数不匹配且各只有seed44，下游seed SD不能解释为预训练多种子不确定性。

## 对照与输出

封存引用以下已完成套件，按相同任务、读出、头、标注比例、训练遮挡和测试条件比较：

- `gmae_downstream_extended_20261113`：原版baseline200、空间S1、旧S2。
- `gmae_downstream_joint_b_20261115`：主套件B、旧countcost0 B固定step280000。
- `gmae_downstream_readouts_20261115`：原版、主套件B、上述countcost0 B快照的读取方式对照。

不重复训练历史对照，也不把最近仍在训练的原版75→200续训分支混入历史baseline200。历史结果引用及哈希在 `suite.json`。

## 原始配置已经完成的下游实验

下表只统计原版 `baseline200`，不是每个套件的全部模型。三轮使用同一个重建验证选出的 `best.pt`（step977000，原检查点SHA256为 `7cbbdd35c16a78f96deedc11e17f198393a686f6c6ac18fee768995acfa6ce4e`）。三轮均冻结编码器，种子为17/44/203；完成回执及基线任务回执哈希已核对，详见 `source/baseline_history_audit.json`。

| 历史套件 | 原版完成的内容 | 原版头训练 / 测试评估 / 检索 |
|---|---|---:|
| `gmae_downstream_celeba_20261112` 基础轮 | 属性mean、定位4×4空间池化；线性头；100%/10%标签；完整图像训练，测试完整/50%/75%遮挡 | 12 / 36 / 0 |
| `gmae_downstream_extended_20261113` 扩展轮 | 两个任务均增加1%标签、全标注MLP和50%/75%遮挡训练；测试完整/25%/50%/75%/90%遮挡；mean同图检索 | 36 / 180 / 4 |
| `gmae_downstream_readouts_20261115` 读取对照轮 | 全标注完整图像训练；属性mean/CLS/mean+CLS，定位另加空间池化；线性+MLP；五档测试；三种全局读出的同图检索 | 42 / 210 / 12 |

基础轮最多50轮、patience10；后两轮最多200轮、patience30。多轮之间包含重复设置，不能把上述数量当成互不重叠的实验条件。`gmae_downstream_joint_b_20261115` 只新评估两个改进模型，原版结果从历史套件引用，未另跑一轮原版。

历史扩展轮的遮挡训练保留为既有结果；本次两个固定512模型只运行完整图像训练，并只与训练条件一致的历史行比较。这些是本项目为原版编码器实际运行的CelebA评估协议。

`checks/`保存CPU检查；`run/matrix.json`和`run/logs/`保存正式队列和日志；`run/launch_verification.json`保存实际GPU容量验证；`run/results_per_seed.csv`保留逐种子结果，`run/results_summary.json`按模型/任务/设置/条件报告均值及样本SD；`run/comparison_summary.json`按完全相同设置与历史模型比较各指标，重叠历史设置预先规定优先使用读取方式套件。所有任务完成才写`run/completion.json`。

准备和CPU检查通过不表示GPU任务已经启动。已有输出通过回执和哈希核验后恢复，配置不同则拒绝复用。单卡/双卡/四卡/八卡只改变调度，不改变实验范围。

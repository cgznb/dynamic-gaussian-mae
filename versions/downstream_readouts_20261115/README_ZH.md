# 固定 GMAE 权重的特征读取对照

推荐在四张空闲 GPU 的节点运行：

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_downstream_readouts_20261115/launch_4gpu.sh
```

两卡入口为同目录的 `launch_2gpu.sh`。两者科学协议完全相同，共用同一输出锁，支持续跑与完成结果验证。四卡把独立任务分配到更多 GPU，通常总完成时间更短；CPU、存储和节点配置也影响速度，尚未实测本套件的两卡/四卡加速比。单个任务头不做 DDP。

准备检查不会启动 GPU 工作。运行前自动核对源码、权重、数据和写入能力，拒绝已被计算进程占用的选定 GPU；启动后在目标 GPU 上实测提取 batch 和线性/MLP 并发，不复制旧节点的容量结论。

## 模型和实验

- 原版 `baseline200`：step977000；主套件 B `joint_s12_b103`：step469000。
- `countcost0_b_snapshot`：固定 step280000，与上一轮下游一致；后续预训练更新不影响此次对照。
- 属性：patch mean 384维、CLS 384维、mean＋CLS 768维。
- 关键点：上述三种读取，另保留原4×4空间池化6144维对照。
- 一次编码器前向同时缓存四种特征，供所有任务头复用。准备时核对原有mean/spatial/CLS输出与旧编码器在同一训练图、三种遮挡下逐值一致。

编码器冻结；只训练线性和256隐藏维MLP任务头。全标注、完整输入训练，种子17/44/203，最多200轮、patience30，学习率与上一轮一致。共126个头（属性54＋关键点72）。关键点mean/CLS/concat属于新增的全局读取对照；原spatial控制单独标记。

全部126个头先在clean validation上完成检查点选择，随后才开放测试提取、评估和检索。测试条件clean/mask25/mask50/mask75/mask90，共630次评估；三种全局读取各做4种同图遮挡检索，共36组。训练提取分4片，即使使用两卡也不改变分片。总队列825项。

拼接顺序为`[patch_mean, CLS]`。probe按各自训练集逐维标准化；retrieval沿用整向量L2＋余弦相似度，不额外对两个拼接分支分别归一化。拼接增大输入维数及任务头参数量，其增益不能全部归因于信息内容。

结果按读取方式完整报告，不用test选择读取方法。`run/results_summary.json`按model/task/readout/head/condition汇总均值和样本SD；`run/results_per_seed.csv`保留逐种子数据。SD只反映下游种子。三个模型预训练时长和学习率仍不同，本套件不是匹配预算的架构消融；官方测试集也已被多轮实验复用。

## 检查和输出

- 只做CPU检查：在启动命令末尾加`--check-only`。
- 指定GPU：加`--gpus 0,1,2,3`，也可使用UUID或提前设置`CUDA_VISIBLE_DEVICES`。
- `checks/`和`export_verification.json`：准备检查及固定权重、读出一致性。
- `run/launch_verification.json`：实际GPU容量测量；`run/matrix.json`和`run/logs/`：队列与逐任务日志。
- `run/validation_selection_complete.json`：全部头验证选模完成；`run/completion.json`：正式全部完成。

开发源码在`/personal_fast_storage/GMAE/versions/downstream_readouts_20261115`，执行时使用本套件内封存的`source/`。旧套件、训练目录和原始检查点保持原状。

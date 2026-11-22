# 原版 baseline200：补充空间池化属性分类

只补原版已完成预训练的 baseline200（选定 best.pt step977000）。4×4空间池化6144维特征，40项属性分类，线性头和隐藏256维MLP，三个下游种子17/44/203，共6个头、30次测试。两个固定512模型不在本任务中。

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_downstream_baseline_spatial_20261119/launch_1gpu.sh
```

默认共用本地 GPU UUID `GPU-7ae1393c-5e61-02c5-5a1f-8bc0e3762198`（当前GPU0）；可用 `--gpu` 指定GPU UUID。用户已明确允许与现有任务共用GPU并接受减速。每次只运行一个工作进程，PyTorch CUDA分配器上限8 GiB，开始每个任务前要求至少12 GiB可用显存。CUDA上下文等非PyTorch分配不计入该分配器上限。容量检查使用训练缓存和合成目标，测试实际6144→40线性头和6144→256→40 MLP，检查权重随后丢弃；不读取验证/测试特征。

完整图像、100%训练标签，冻结编码器，直接只读复用历史读取对照套件的同一编码器特征缓存。所有科学工作代码与该历史套件逐文件哈希一致，不重提编码器特征。

batch1024，AdamW，lr0.001，weight_decay0.01；最多200轮、patience30，BCE损失。标准化仅拟合训练集；按完整验证集macro AP选头，F1阈值只从验证集选择。训练和验证不遮挡；六个头全部选定后才测试clean/mask25/mask50/mask75/mask90。

`--check-only` 进行CPU预检查。运行记录在 `run/matrix.json`、`run/logs/`；容量检查和启动核验分别是 `run/capacity_check.json`、`run/launch_verification.json`。每个头保存best/last、完整history及完成回执，支持同协议恢复。套件全部完成后保存 `run/completion.json`、`results_summary.json`、`results_per_seed.csv`，并将历史三种全局特征与本次空间特征整理到 `readout_comparison.json`。报告全部预先规定的读取方式，不用测试集选优。

父套件为 `gmae_downstream_readouts_20261115`；其历史数据、缓存、结果均不修改。本任务是已用过官方测试集上的补充分析。

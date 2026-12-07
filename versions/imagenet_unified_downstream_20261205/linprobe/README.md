# 七条阶段性 ImageNet 权重的在线冻结探测

此目录独立于旧评估代码。输入是根任务冻结的 manifest；每次启动仅处理一个模型。每条输入必须提供 `id/family/variant/checkpoint/checkpoint_sha256/checkpoint_epoch/source_root/source_sha256/run_dir`，源代码采用独立 Python 命名空间加载，模型 `strict=True` 加载。模型输入为 RGB `[0,1]`，Paper-Exact 家族的内部归一化保持在其封存实现中。

正式命令（由根目录四卡 launcher 调用）：

```bash
/personal_fast_storage/GMAE/.venv/bin/torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  /personal_fast_storage/GMAE/versions/imagenet_unified_downstream_20261205/linprobe/train_imagenet_linear_probe_ddp.py \
  --manifest /projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/inputs/manifest.json \
  --model-id count_head512 \
  --output-root /projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/results \
  --auto-resume
```

默认每 GPU 的 encoder microbatch=512；连续两批冻结特征拼为1024，再做一次 GlobalBatchNorm、五头 forward/backward 和 optimizer 更新。4卡的 BN 与 optimizer 有效 batch 均为4096，ImageNet 每轮312次更新。没有对512样本单独执行BN，也没有普通梯度累积。

五个独立头为 LARS Mean/CLS/Mean+CLS 和 AdamW Mean/CLS；学习率分别1.6、0.0016，90轮、10轮warmup，之后cosine。所有编码器参数冻结、eval、mask0，训练使用随机裁剪/翻转，验证中心裁剪。每轮验证全部50000图。主结果是第90轮，最佳验证结果为次要报告。训练预算不足的预训练权重始终标为 `stopped_partial_checkpoint`。

输出为 `OUTPUT_ROOT/MODEL_ID/online_linear_probe_90ep/`，含epoch checkpoint、五个best-head权重、原始训练/验证曲线CSV/JSON及PDF/PNG、final逐图预测、进度与完成回执。逐图NPZ含索引、路径、标签以及每头top5、top5概率和交叉熵，便于同图配对比较；不保存全部1000类概率。只有90轮训练、全量验证和输出校验完成后才能据回执判定完成。

`--smoke-test` 使用相同4卡/4096批次，仅2步更新和512张验证图，输出独立 `online_linear_probe_90ep_smoke/` 与 `smoke_completion.json`。正式结果不会被smoke覆盖。`--check-only` 进行CPU strict-load和索引/协议检查，不运行前向或训练。

恢复在epoch边界执行；采样及增强随机状态按epoch/rank重置，workers每epoch重建。checkpoint含完整指标历史，恢复时重写曲线避免重复/断档。改变输入哈希、总训练预算、批次、数据索引、workers等协议会拒绝恢复。五头构建前显式设seed44，使初始化不受不同backbone构造消耗随机数影响。4rank及epoch增强流与旧8rank persistent-workers运行不保证逐图随机裁剪或浮点结果相同；预算和统计评估协议可比，不宣称位级复现。`--stop-after-epoch N` 可在保持原总训练schedule下停止以测试恢复，不写完成回执。

根任务可调用 `verify_completion(entry, outdir)`：默认严格要求90轮/312步每轮/50K验证、五头覆盖、冻结输入身份、协议digest、全部关键产物哈希、逐图索引无重复/遗漏，以及预测统计与汇总一致。小型CPU测试可显式修改expected_epochs/steps/samples；正式collector应使用默认值。

运行依赖 torch、torchvision、numpy、Pillow、einops，以及根任务隔离的matplotlib及其依赖。CPU测试：

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/runtime/python_deps \
/personal_fast_storage/GMAE/.venv/bin/python \
/personal_fast_storage/GMAE/versions/imagenet_unified_downstream_20261205/linprobe/test_cpu.py
```

测试覆盖GlobalBN与PyTorch全batch一致性，4rank特征拼批/梯度/LARS及AdamW更新等价，两个真实模型族的小配置strictload，2rank无重复尾批处理与21例验证，连续训练与epoch恢复权重逐元素一致，以及最后epoch checkpoint后中断的完成恢复。测试禁用CUDA；实际4卡/bf16容量仍需新Zenith任务内smoke确认。

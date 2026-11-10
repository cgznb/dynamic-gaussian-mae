# dynamic32 无预热版本

这是旧 `IntensityGMAE` 的独立对照实验。使用与原 dynamic32 相同的
seed44、第 0 步未训练初始化、物理 batch32、BF16、AdamW
`betas=(0.9, 0.95)`、weight decay `0.05`，训练 200 轮。

训练日程的变化为：`warmup_epochs: 20 → 0`。学习率从约 `1e-4`
直接开始，在完整 200 轮内余弦下降到 `0`，共 1,017,400 次更新。
它不是固定学习率版本，也不继承已训练模型的权重或优化器。

先查看完整配方（不写文件、不访问 GPU）：

```bash
bash repro/launch_dynamic32_no_warmup.sh --dry-run
```

启动一个新的实验：

```bash
bash repro/launch_dynamic32_no_warmup.sh
```

启动器自动选择没有计算进程、且显存足够的 GPU；没有合适 GPU 时直接退出。
默认输出为 projects 存储下带时间戳的新目录。训练前封存原模型、训练器、
学习率调度源码及未训练初始化，后续训练从该快照执行。
需要指定物理显卡时可加 `--gpu 1`；指定卡不可用时直接退出，不切换到其他卡。

本次已经准备好的版本可直接这样启动：

```bash
bash repro/launch_dynamic32_no_warmup.sh \
  --outdir /projects/xts0030/public/cxx/gaussian_mae/experiments/dynamic32_no_warmup_seed44_20261109
```

只准备源码和初始化、不启动训练：

```bash
bash repro/launch_dynamic32_no_warmup.sh --prepare-only --outdir /path/to/new_run
```

恢复此版本自己的最近检查点：

```bash
bash repro/launch_dynamic32_no_warmup.sh --resume --outdir /path/to/this_run
```

原 dynamic32 的检查点属于有预热配方，不能用于这个版本的断点恢复。
验证沿用固定 256 张官方验证图、相同遮挡种子；不使用测试集。
训练输出的 `events.jsonl`、`progress.json`、`best.pt`、`last.pt` 和
`completion.json` 与原训练器含义一致。

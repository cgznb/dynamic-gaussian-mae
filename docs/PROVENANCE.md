# 来源与整理范围

## 上游实现

- 仓库：<https://github.com/darshanmakwana412/gaussian-mae>
- 基准提交：[3c0648030d6d4f3c34d8f161d423dd211d07b222](https://github.com/darshanmakwana412/gaussian-mae/tree/3c0648030d6d4f3c34d8f161d423dd211d07b222)
- 许可：MIT，保留 `Copyright (c) 2025 Darshan Makwana`。
- 相关论文：[Gaussian Masked Autoencoders](https://arxiv.org/abs/2501.03229)。该仓库是第三方实现，不能把本项目的 CelebA 设置称为论文官方 ImageNet 复现。

## 本项目的改动

`src/intensity_gmae.py` 在共享编码器和 Gaussian 渲染骨架上，加入可见特征场、空间强度预测、有界条件 Poisson 数量分配、共享动态 Query 生成和带 padding mask 的 decoder。训练入口加入数量的 score-function 梯度与期望数量正则项。

`src/gmae.py` 保留已用于本地实验的基础修正：图像高宽与 RGB 张量排列、可见 token 对应位置嵌入、FP32 渲染边界、`packed=False` 和显式损失归约。固定查询基线和改进模型共用这些修正。

发布整理仅复制以下经过使用的实现，并调整入口名称、导入、源码哈希路径和来源元数据：

| 原实验文件 | 发布文件 |
| --- | --- |
| `src/gmae.py` | `src/gmae.py`，核心源码保持一致 |
| `src/intensity_gmae.py` | `src/intensity_gmae.py`，核心源码保持一致 |
| `repro/train_celeba_paper200.py` | `training/train_baseline.py` |
| `repro/train_intensity_celeba_paper200.py` | `training/train_dynamic.py` |
| `repro/paper_schedule.py` | `training/schedule.py` |
| 原数学、模型与恢复检查 | `tests/` 中对应检查 |

发布目录不包含数据、训练结果、checkpoint、演示文稿、参考论文或任何疗效/性能结论。环境安装记录通过官方 wheel URL 与 SHA256 固定；这些 wheel 本身不随源码分发。

## 断点恢复边界

发布版的训练脚本名称和源码哈希发生变化。因此历史实验的精确恢复应继续使用其原始源码与原运行目录。新发布版应使用新 `--outdir` 开始训练；此后通过同一发布源码的 `--resume` 恢复。

训练配置中的 `upstream_commit` 固定记录上述上游版本，`source_commit` 记录当前发布仓库的提交；无 Git 元数据的源码压缩包中后者为 `null`。每次运行还保存实际源码 SHA256、数据划分清单、随机状态、优化器、调度器及数量控制基线状态。

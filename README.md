# Dynamic Gaussian MAE

基于空间强度场的动态高斯 Masked Autoencoder。模型从可见图像特征预测高斯数量与空间分配，再通过共享网络生成每个高斯的 Query，用可微 Gaussian Splatting 重建图像。

本项目基于 [Darshan Makwana 的 Gaussian MAE 实现](https://github.com/darshanmakwana412/gaussian-mae)，保留固定 Query 基线，并加入 `IntensityGMAE`、空间交叉注意力和收益驱动的高斯追加。训练配方借鉴 Gaussian MAE 论文，在 CelebA 上进行重建实验；这里不声称完成论文的 ImageNet 复现，也不将代码发布视为模型效果提升的证据。

## 2026-11-16 开发版同步

`main` 已合并开发提交 `33fd0ad`、`c8b7644`、`bc7a674`，并保留最初发布提交 `1176648` 的历史。当前代码与报告入口如下：

| 内容 | 入口 |
| --- | --- |
| S1/S2 空间交叉注意力、阶段迁移与恢复 | [空间注意力说明](docs/SPATIAL_ATTENTION.md) |
| S3 收益预测、确定性追加与闭环评价 | [收益预测器说明](docs/GAIN_PREDICTOR.md) |
| 联合 S1/S2/S3 训练 | [联合训练版本](versions/joint_s123_20261110/) |
| 固定学习率阶段训练 | [启动脚本](scripts/launch_spatial_fixed_lr.sh) |
| 固定高斯数量对照 | [固定数量版本](versions/fixed_count_b_20261115/README_ZH.md) |
| CelebA 冻结编码器下游评估 | [初始套件](versions/downstream_celeba_20261112/README_ZH.md)、[遮挡与检索扩展](versions/downstream_extended_20261113/README_ZH.md) |
| 联合模型与特征读取对照 | [联合模型套件](versions/downstream_joint_b_20261115/README_ZH.md)、[读取方式套件](versions/downstream_readouts_20261115/README_ZH.md) |
| 技术报告、演示文稿与分析脚本 | [演示文稿](paper/presentations/)、[报告分析脚本](paper/training_reports/) |

下文的动态数量示例使用 `legacy` 模式；S1/S2/S3 和独立实验版本请使用上表的对应入口。`versions/` 与 `repro/` 中的实验快照保留原始路径配置，使用前需按各自说明配置数据、检查点和输出目录。各次实验的状态说明与结果保留其记录时点，不代表所有实验采用相同训练预算。

## 改进内容

| 部分 | 固定 Query 基线 | `IntensityGMAE` |
| --- | --- | --- |
| 高斯数量 | 每张图固定 512 个 | 从有上限的条件 Poisson 分布采样，允许 0 个 |
| 空间分配 | 由固定 Query 解码预测 | 从可见特征预测空间强度，再分配到网格 |
| Query | 可学习的固定 Query 参数表 | 局部特征、全局特征和位置编码经过共享 MLP 生成 |
| 数量学习 | 无 | REINFORCE 重建项与期望数量惩罚 |
| 验证 | 固定数量 | 确定性的数量和空间分配 |

默认强度网格为 `8×8`，初始未截断总强度为 512，高斯数量上限为 1024。强度是每个网格的非负计数尺度，不是概率。方法、公式和张量形状见 [METHOD.md](docs/METHOD.md)。

## 项目结构

```text
src/
  gmae.py                    # 固定 Query 基线、Transformer、渲染器
  intensity_gmae.py          # 强度场、条件 Poisson、动态 Query
training/
  train_baseline.py          # CelebA 固定 Query 训练
  train_dynamic.py           # CelebA 动态模型训练与数量目标
  schedule.py               # 按 optimizer step 执行 warmup / cosine
scripts/
  setup_env.sh              # 安装固定版本环境
  create_initialization.py  # 为成对实验创建共享随机初始化
  verify_cuda.py            # 实际 CUDA 渲染与反向传播检查
tests/                     # 数学、空间模型、收益控制与断点恢复检查
repro/                     # 原实验训练入口、调度器与复现工具
versions/                  # 联合训练、固定数量与下游评估的独立版本
paper/                     # 已提交的演示文稿与报告分析脚本
docs/                      # 方法、阶段训练、来源和上传说明
```

## 安装

运行环境为 Linux x86_64、Python 3.10、NVIDIA CUDA GPU。固定环境使用 PyTorch `2.1.0+cu121`、gsplat `1.5.3+pt21cu121` 和 NumPy `1.26.4`，主要 wheel 的来源与 SHA256 记录在 [installation/wheels-cu121.json](installation/wheels-cu121.json)。实际图像渲染需要 CUDA；CPU 检查使用数学计算或替代渲染器。

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
python scripts/verify_cuda.py
```

如需指定 Python 3.10 解释器，运行 `GMAE_PYTHON=/path/to/python3.10 bash scripts/setup_env.sh`。`verify_cuda.py` 会实际占用 GPU，只验证小规模渲染和梯度。

## 数据与训练

自行准备 CelebA 的 `img_align_celeba/` 和官方 `list_eval_partition.txt`。数据不包含在仓库中，请遵循数据集使用条款。

训练器校验官方划分：训练 162,770 张、验证 19,867 张、测试 19,962 张。输入经过 `208×176` 中心裁剪，RGB 值缩放到 `[0,1]`；patch 为 `8×8`，遮挡比例为 75%。重建损失计算整张 RGB 图像的 MSE，包含可见区域和遮挡区域。

默认验证只使用按文件名排序的前 256 张官方验证图像，测试集不参与训练或模型选择。完整验证集可通过 `--val-samples 19867` 指定；不同验证范围的结果应分别报告。

先创建一次共享的未训练初始化。两个模型会加载其中形状一致的公共参数，动态模型新增的强度与 Query 参数单独初始化：

```bash
python scripts/create_initialization.py \
  --output runs/shared_initialization.pt --seed 44
```

训练动态模型：

```bash
python training/train_dynamic.py \
  --image-dir /path/to/img_align_celeba \
  --partition-file /path/to/list_eval_partition.txt \
  --outdir runs/dynamic_seed44 \
  --init-from runs/shared_initialization.pt \
  --epochs 200 --warmup-epochs 20 \
  --batch-size 32 --precision bf16 --memory-fraction 0.75 \
  --seed 44 --val-seed 1044 \
  --lr 1e-4 --weight-decay 0.05 --optimizer-betas 0.9 0.95 \
  --val-every 1000 --save-every 1000 \
  --intensity-grid 8 8 --initial-expected-count 512 \
  --max-gaussians 1024 --count-cost 0.001 --reference-budget 512
```

训练匹配的固定 Query 基线：

```bash
python training/train_baseline.py \
  --image-dir /path/to/img_align_celeba \
  --partition-file /path/to/list_eval_partition.txt \
  --outdir runs/baseline_seed44 \
  --init-from runs/shared_initialization.pt \
  --epochs 200 --warmup-epochs 20 \
  --batch-size 32 --precision bf16 --memory-fraction 0.75 \
  --seed 44 --val-seed 1044 \
  --lr 1e-4 --weight-decay 0.05 --optimizer-betas 0.9 0.95 \
  --val-every 1000 --save-every 1000
```

两条命令均采用 AdamW、20 轮线性 warmup 和后续 cosine decay，学习率峰值为实际 `1e-4`，不自动按 batch size 缩放。每个进程使用 `--device cuda:0` 指定的一张可见 GPU；这些训练入口不实现 DDP。根据显存调整 `--batch-size` 和 `--memory-fraction`；相同 batch size 与训练日程有助于比较。

输出目录保存配置、数据划分摘要、源文件哈希、`metrics.csv`、`events.jsonl`、重建可视化，以及 `last.pt` / `best.pt`。训练使用预设轮数，没有早停。恢复时重复原命令，将 `--init-from ...` 替换为 `--resume runs/dynamic_seed44/last.pt`，并保留相同输出目录与训练设置。恢复会检查配置、数据摘要、源码和学习率日程；发布版请使用新的输出目录，原目录生成的历史检查点可能因路径或源码哈希变化而被拒绝。

先检查安装与数据时，可在上述命令中使用新的输出目录，并追加 `--train-limit 64 --max-steps 2` 进行短程运行。其 `completion.json` 中的 `execution_kind=bounded_training_probe` 仅表示限定运行结束；是否训练完全部轮数，应同时核对 `full_epochs_completed`、`requested_epochs` 和 `train_limit`。

## 在代码中使用

动态模型的普通返回值是重建损失。训练离散数量时，需要 `return_aux=True` 并加入数量学习目标；下面展示完整的一步更新：

```python
from types import SimpleNamespace
import torch
from src.intensity_gmae import IntensityGMAE
from training.train_dynamic import MODEL_CONFIG, count_objective, update_baseline

model = IntensityGMAE(
    **MODEL_CONFIG, intensity_grid=(8, 8),
    initial_expected_count=512, max_gaussians=1024,
).cuda().train()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95))
objective_args = SimpleNamespace(count_cost=0.001, reference_budget=512)
baseline_state = {"value": 0.0, "updates": 0}
images = torch.rand(2, 3, 208, 176, device="cuda")

optimizer.zero_grad(set_to_none=True)
aux = model(images, return_aux=True, count_mode="sample")
loss, diagnostics = count_objective(aux, objective_args, baseline_state)
loss.backward()
optimizer.step()
update_baseline(baseline_state, aux["reconstruction_loss_per_image"], decay=0.95)
```

验证时使用 `model.eval()` 和 `torch.no_grad()`，并按需请求 `return_imgs=True`、`return_mask=True`。`.eval()` 默认采用确定性的数量分配，但 patch 遮挡仍然随机；需要固定随机种子才能复现相同遮挡。正式训练入口已用独立验证随机数上下文实现这一点。

动态高斯数量减少不直接等于推理加速：当前 decoder 按 batch 内最大数量补齐，仍执行 dense attention。应通过相同设备、batch size 和计时设置测量速度。正交渲染的深度参数也不能直接解释为真实三维深度。

## 检查

```bash
CUDA_VISIBLE_DEVICES="" python tests/intensity_math_checks.py
CUDA_VISIBLE_DEVICES="" python tests/intensity_model_checks.py
CUDA_VISIBLE_DEVICES="" python tests/runner_checks.py
CUDA_VISIBLE_DEVICES="" python tests/spatial_reader_checks.py
CUDA_VISIBLE_DEVICES="" python tests/spatial_model_checks.py
CUDA_VISIBLE_DEVICES="" python tests/gain_checks.py
CUDA_VISIBLE_DEVICES="" python tests/gain_runner_checks.py
```

数学检查使用枚举和有限差分校验条件 Poisson 概率与梯度；模型检查使用替代渲染器；训练器检查使用小型合成数据和模型验证参数迁移、随机数状态及断点恢复。各独立版本还包含自己的 `tests/`。这些检查不验证实际 CUDA 渲染质量，也不构成模型效果评估。实际渲染检查使用 `python scripts/verify_cuda.py`。

本次发布整理的检查结果与范围见 [VALIDATION.md](docs/VALIDATION.md)。

## 来源、许可与上传

代码保留上游 MIT 许可，原始版权属于 Darshan Makwana。上游基线来自提交 [`3c064803`](https://github.com/darshanmakwana412/gaussian-mae/tree/3c0648030d6d4f3c34d8f161d423dd211d07b222)。本项目的改进与兼容性修正见 [PROVENANCE.md](docs/PROVENANCE.md)，上传自己的 GitHub 仓库见 [UPLOADING.md](docs/UPLOADING.md)。

相关研究：

```bibtex
@misc{rajasegaran2025gaussianmaskedautoencoders,
  title={Gaussian Masked Autoencoders},
  author={Jathushan Rajasegaran and Xinlei Chen and Rulilong Li and Christoph Feichtenhofer and Jitendra Malik and Shiry Ginosar},
  year={2025},
  eprint={2501.03229},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2501.03229}
}
```

# ImageNet-1K 论文标准 ViT-Base 相机三变体 2×8 DDP 预训练套件

本套件针对论文 [*Gaussian Masked Autoencoders* (arXiv:2501.03229v1)](../../paper/2501.03229v1.pdf) 在全量 **ImageNet-1K** 上对比 **Fixed Camera / Camera Head / Camera Token** 三个变体，支持 **2 机 × 8 卡（共 16 张 GPU）DDP** 分布式预训练与断点自动续训。

> 为保证历史 CelebA 实验检查点的 `source_sha256` 封存校验完全不受影响，本套件采用与 `versions/` 下其他实验一致的独立目录隔离设计，同时在仓库根目录提供便捷入口 [scripts/launch_imagenet_camera_ddp_2x8.sh](../../scripts/launch_imagenet_camera_ddp_2x8.sh)。

---

## 1. 与论文配置逐项对齐

| 配置项 | 本套件默认值 | 对应论文依据 |
| :--- | :--- | :--- |
| **数据集** | `/projects/xts0030/public/datasets/imagenet`（`1,281,167` train / `50,000` val，`1,000` 类） | Section 4.1 / 4.2 |
| **输入与 Patch** | `224 × 224`，`patch_size = 16`（`14×14 = 196` patches） | ViT-Base/16 标准输入 |
| **遮挡率** | 训练与验证 `masking_ratio = 0.75`（保留 `49` 个可见 patch，遮挡 `147` 个）；推理支持任意 `masking_ratio ∈ [0, 1)`（含 `0.0` 全图可见） | Section 4.1 Table 1b & Fig. 5 |
| **Encoder** | **ViT-Base**：`dim = 768, depth = 12, heads = 12, dim_head = 64` | Section 4.1 |
| **Decoder** | 轻量 ViT 解码器：`dim = 512, depth = 8, heads = 16, dim_head = 32` + 空间位置编码 `decoder_pos_embedding` | Section 3.2 & MAE 标准轻量解码器 |
| **高斯数量与尺度** | `num_gaussians = 512`，**`scale_factor = 1.0`**（`c · sigmoid(s)`） | Section 4.1 Fig. 3 & **Table 1a 最优 `c = 1.00`** |
| **预训练损失** | **`loss_target = "masked"`**（仅对原始被遮挡 patch 像素计算未归一化 RGB MSE；同时零额外渲染开销记录 `full_image_mse` 与 `visible_mse` 诊断项） | Section 3.2 & **Table 1c 最优 `Masked`** |
| **优化器与调度** | `AdamW(lr = 1e-4, min_lr = 0.0, betas = (0.9, 0.95), weight_decay = 0.05)`，`20` epochs 线性 Warmup + `400` epochs Cosine Decay（排除 1D Norm/Bias/LayerScale 与位置/Query Token 的权重衰减） | Appendix A **Table 5** |
| **2×8 批大小** | `world_size = 16`，`per_gpu_batch_size = 128`，`grad_accum_steps = 2` → **`effective_batch_size = 4096`**（每轮 `312` 步，`400` 轮共 `124,800` 步） | Appendix A **Table 5 (`batch size = 4096`)** |
| **相机三变体** | `fixed` / `camera_head` / `camera_token`（可学习相机零初始化最后一层线性残差，无任何人为范围截断或相机先验正则；Step 0 与 `fixed` 输出严格一致） | 对齐现有 [src/gmae_camera.py](../../src/gmae_camera.py) |

---

## 2. 快速预检（无需占用 16 张 GPU）

在提交多机任务前，可在任意开发机执行 `--check-only`，完成源码哈希、数据集完整性（1,281,167 / 50,000 张）、缓存索引构建以及 2×8 批大小与步数契约校验：

```bash
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_camera_ddp_2x8.sh --check-only
```

---

## 3. 提交 2×8（2 机 × 8 卡）分布式训练

启动脚本自动识别 **火山引擎 MLP 分布式任务环境变量**（`MLP_WORKER_NUM`、`MLP_ROLE_INDEX`、`MLP_WORKER_GPU`、`MLP_WORKER_0_HOST`、`MLP_WORKER_0_PORT`），同时也兼容 `PET_*`、`SLURM_*` 或手动指定环境变量。

### 方式 A：火山引擎 MLP 自定义分布式任务（2 实例 × 8 卡）
在创建 PyTorch 分布式任务（Worker 数量 `2`，每实例 `8` 张 GPU）时，入口命令直接填写以下三条之一即可（Node 0 和 Node 1 使用完全相同的命令，且默认开启 `--auto-resume` 支持抢占/重启自动续训）：

```bash
# 实验 1：Fixed Camera
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_camera_ddp_2x8.sh fixed

# 实验 2：Camera Head
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_camera_ddp_2x8.sh camera_head

# 实验 3：Camera Token
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_camera_ddp_2x8.sh camera_token
```

### 方式 B：手动在两台 8 卡节点启动
```bash
# Node 0 (Master):
NNODES=2 NODE_RANK=0 NPROC_PER_NODE=8 MASTER_ADDR=<node0_ip> MASTER_PORT=29500 \
  bash /personal_fast_storage/GMAE/scripts/launch_imagenet_camera_ddp_2x8.sh fixed

# Node 1 (Worker):
NNODES=2 NODE_RANK=1 NPROC_PER_NODE=8 MASTER_ADDR=<node0_ip> MASTER_PORT=29500 \
  bash /personal_fast_storage/GMAE/scripts/launch_imagenet_camera_ddp_2x8.sh fixed
```

> **显存调节说明**：80GB A100 上默认 `GMAE_PER_GPU_BATCH=128 GMAE_GRAD_ACCUM=2`（`16 × 128 × 2 = 4096`）。若在 32GB/40GB 显卡运行，可设置环境变量 `GMAE_PER_GPU_BATCH=64 GMAE_GRAD_ACCUM=4`，有效批大小保持 `4096` 完全不变。

### 查看三个变体运行进度
```bash
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_camera_ddp_2x8.sh --status
```

默认输出根目录：
`/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_camera_ddp_20261130/`

每个变体输出目录包含：
- `config.json` / `manifest.json` / `progress.json` / `completion.json`
- `metrics.csv` / `events.jsonl`（含 `masked_mse`、`full_image_mse`、`visible_mse`、PSNR、相机 `focal/tx/ty` 均值与标准差、全局吞吐 `samples_per_sec_global`）
- `best.pt`（按验证集 `masked_mse` 选优）、`last.pt`（每轮原子更新，供 `--auto-resume` 恢复）、`checkpoints/epoch_0050.pt` 等里程碑权重（已解包 DDP `module.` 前缀，可直接单卡加载做下游 Linear Probing / Fine-tuning / VOC2012 & BSDS500 零样本评测）
- `visualizations/epoch_XXXX_step_XXXXXXXX.png`（原图 / 75% 遮挡输入 / 遮挡区域填补合成 / 全图高斯渲染四联对比图）

---

## 4. 单元测试与单卡容量基准

```bash
# CPU 数学、Step-0 对齐、mask=0 推理与双进程 DDP + 断点续训测试
CUDA_VISIBLE_DEVICES="" /personal_fast_storage/GMAE/.venv/bin/python \
  /personal_fast_storage/GMAE/versions/imagenet_camera_ddp_20261130/tests/model_and_ddp_checks.py

# 单卡真实 CUDA gsplat 显存与吞吐基准
/personal_fast_storage/GMAE/.venv/bin/python \
  /personal_fast_storage/GMAE/versions/imagenet_camera_ddp_20261130/scripts/check_cuda_capacity.py \
  --batch-size 128 --precision bf16
```

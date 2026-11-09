# S1/S2：位置条件交叉注意力

实现提供 S1（`intensity_ca`）、S2（`dual_ca`）及可复用的观测、放置和解码接口。`legacy` 继续使用原模型。收益预测训练与闭环推理见 [GAIN_PREDICTOR.md](GAIN_PREDICTOR.md)。这些接口和测试不代表已经完成阶段训练。

S1 的强度网格中心直接向可见编码 token 交叉注意。每个位置的 query 由自身 Fourier 坐标和全局特征生成；除最后一个非局部 head 外，各 head 使用可学习的距离偏置。没有硬窗口。默认 reader 为 384 维、8 heads、1 层、FFN ratio 4、dropout 0、query chunk 128，Fourier bands 为 4。只允许 depth=1。注意力 score、空间差、softmax 和加权和在关闭 autocast 的 FP32 区域计算；K/V 在一次 forward 内只投影一次。

S1 的 Gaussian Query 仍读取原有 5×5 可见特征场，这是本阶段的定义。S2 为每个 Gaussian anchor 配备独立的 `query_reader`，直接读取原始可见编码 token，完整前向不调用特征池化场或其插值函数。S2 的 query reader 从 intensity reader 深拷贝初始化，之后参数独立训练；仍复用原有 dynamic query MLP，没有固定 Gaussian Query 参数表。

两个阶段的 decoder 都接收原始可见 token 和动态 Gaussian Queries。可见 token 的额外位置来自真实 patch 坐标，不再使用随随机可见列表序号变化的 `feat_pos_emb` 表；新增位置投影初始为零。离散数量仍使用原有有界 Poisson、确定性最大余数分配与 `count_objective`，不是只优化重建损失。

## 输入与输出

模型输入为 `[B,3,H,W]`。`encode_visible(image, visible_indices=...)` 先取可见原始 patch 再做 embedding，可显式传入合法且无重复的 `[B,Nv]` int64 索引；每张图至少保留一个 patch，同一 batch 的 Nv 相同。坐标统一为 `(x,y)`、FP32、范围 `[0,1]`。

| 接口 | 输出与含义 |
|---|---|
| `encode_visible` | `VisibleContext`：`features [B,Nv,D]`、全局特征、可见索引和坐标、严格遮零的可见 RGB、bool 像素 mask、隐藏索引与图像尺寸；不保存 target |
| `predict_intensity_from_context` | `rates [B,J]` 与 `cell_features [B,J,D]`；rates 是计数强度，J 为网格单元数 |
| `make_base_placement` | `GaussianPlacement`：FP32 anchors `[B,Kpad,2]`、有效 mask、来源 cell IDs、cell counts 与总数；padding cell ID 为 -1 |
| `make_gaussian_queries` | `[B,Kpad,D]`；padding 输出为零 |
| `decode_and_render` | `DecodeResult`：重建 `[B,3,H,W]`、原始 14 维参数、三维均值与颜色；只接收 context 和 placement，不读取 target、不重新编码或抽样 |
| `forward(..., return_aux=True)` | 原有数量/重建 aux，另含 `model_stage`、逐图 `visible_mse` 与 `masked_mse`；可按需返回 cell features |

`visible_mse` 与 `masked_mse` 以实际像素数乘颜色通道数为分母。`expected_count` 是条件分布期望，`counts` 是本次实际数量。训练初始的 intensity head 输出层权重为零，因此第一次反向的 reader 梯度可能恰好为零；这不代表后续步骤断图。

## 初始化、迁移与恢复

新增入口为 `training/train_dynamic.py`，适配本地 `repro/` 的 CelebA 数据、warmup/cosine 配方和随机数处理，不修改旧训练入口。`--init-from`、`--transfer-from`、`--resume` 互斥：前者仅接受 step0/epoch0 初始化；迁移仅加载白名单中的模型参数并重建优化器与日程；恢复要求同阶段、相同配置和源码，并恢复优化器、日程、RNG、数据遍历位置和数量基线。

迁移会记录父 checkpoint SHA256、加载/跳过键和数据摘要。旧 `feat_pos_emb` 与固定 Gaussian bank 的跳过有明确记录；其他键或 shape 不匹配会报错。S1→S2 逐项加载所有公共参数，只增加从 intensity reader 深拷贝的 query reader；backbone 和已有强度头不会被重置。跨阶段必须使用新 outdir。reader 配置、阶段与模型格式版本写入 checkpoint。

## 启动示例

使用现有 `.venv`，无需升级环境。下列本地数据与共享初始化路径已检查；数据划分继续使用官方 CelebA train/validation/test。大文件输出放在项目已有的公共存储目录。若输出目录已存在，应指定新的目录。

```bash
export IMAGE_DIR=/projects/xts0030/public/cxx/gaussian_mae/celeba/img_align_celeba
export PARTITION_FILE=/projects/xts0030/public/cxx/gaussian_mae/celeba/list_eval_partition.txt
export INITIALIZATION=/projects/xts0030/public/cxx/gaussian_mae/experiments/paper_recipe_200ep_20261107/fresh_initialization.pt

.venv/bin/python training/train_dynamic.py \
  --image-dir "$IMAGE_DIR" --partition-file "$PARTITION_FILE" \
  --outdir /projects/xts0030/public/cxx/gaussian_mae/experiments/s1_intensity_ca \
  --model-stage intensity_ca --init-from "$INITIALIZATION" \
  --reader-heads 8 --reader-depth 1 --reader-chunk-size 128 \
  --epochs 200 --warmup-epochs 20 --lr 1e-4 \
  --batch-size 32 --precision bf16 \
  --intensity-grid 8 8 --initial-expected-count 512 \
  --max-gaussians 1024 --count-cost .001 --reference-budget 512
```

若从已训练的 legacy dynamic checkpoint 迁移，替换为 `--transfer-from /path/to/parent.pt`。同阶段续训使用相同配置与 outdir，并替换为 `--resume /path/to/last.pt`。示例是可启动配方，不表示已经启动或已经收敛。

```bash
.venv/bin/python training/train_dynamic.py \
  --image-dir "$IMAGE_DIR" --partition-file "$PARTITION_FILE" \
  --outdir /projects/xts0030/public/cxx/gaussian_mae/experiments/s2_dual_ca \
  --model-stage dual_ca \
  --transfer-from /projects/xts0030/public/cxx/gaussian_mae/experiments/s1_intensity_ca/best.pt \
  --reader-heads 8 --reader-depth 1 --reader-chunk-size 128 \
  --epochs 50 --warmup-epochs 5 --lr 5e-5 \
  --batch-size 32 --precision bf16 \
  --intensity-grid 8 8 --initial-expected-count 512 \
  --max-gaussians 1024 --count-cost .001 --reference-budget 512
```

## 验证与边界

共享 GPU 容量不足以容纳物理 batch32 时，可使用 `--batch-size 4 --gradient-accumulation 8` 保持有效 batch32；`--gradient-accumulation` 默认 1。每个 microbatch 独立前向与反向，不保留跨 microbatch 计算图。最后不足一个完整组时，损失按各 microbatch 的真实图像数占当前组总图像数的比例加权。优化器、学习率 step 和 EMA 数量基线每组更新一次，日程按每 epoch 的优化器更新次数计算。数量策略仍使用 microbatch 内的 leave-one-out 基线，保持无偏，但其随机实现与方差不等同于一次物理 batch32 的估计。

配置、manifest 和日志同时记录物理 microbatch、累积次数、有效 batch 和实际组样本数。检查点仅在优化器更新边界保存；`next_batch` 记录已消费的物理 microbatch，恢复要求累积配置、sampler 状态和源码一致。梯度累积只降低同时在显存中的样本数，仍须单独验证最大 Gaussian 数量下的实际容量。

```bash
.venv/bin/python tests/spatial_reader_checks.py
.venv/bin/python tests/spatial_model_checks.py
.venv/bin/python tests/runner_checks.py
.venv/bin/python tests/accumulation_checks.py
.venv/bin/python repro/tests/intensity_model_checks.py
.venv/bin/python repro/tests/intensity_math_checks.py

# 仅在已确认空余 GPU 容量时运行；使用真实 renderer。
.venv/bin/python scripts/verify_cuda.py --model-stage intensity_ca \
  --precision both --output /path/to/s1_cuda_smoke.json
.venv/bin/python scripts/verify_cuda.py --model-stage dual_ca \
  --precision both --output /path/to/s2_cuda_smoke.json
```

CPU 模型测试使用可微 mock renderer，检查隐藏内容隔离、接口复用、数量策略梯度、S2 query 梯度及不读取旧特征场、padding（包括无效位置的 NaN/Inf 哨兵）、零数量和混合数量；真实 CUDA 检查另外覆盖 FP32/BF16 前向与反向。测试通过只能证明这些实现条件，不能证明重建质量改善。CUDA smoke 默认自动选择可见 GPU 中空闲显存最多者，要求至少 2 GiB 空闲，并将本进程 allocator 上限设为 2%；此检查仍应在确认训练容量允许后执行。默认 `scripts/verify_cuda.py` 保留既有两个 Gaussian 的 renderer 检查；旧 `repro/verify_env.py` 也保持可用。S1/S2 默认回执分别为 `.cache/s1_cuda_verification.json`、`.cache/s2_cuda_verification.json`，与 legacy 回执分开。

reader 对每个查询读取全部可见 token；分块降低临时注意力矩阵占用，数学上仍是稠密交叉注意力，计算量约为 `O(B*heads*Q*Nv*head_dim)`。强度 reader 的 Q 为网格单元数，S2 query reader 的 Q 为 padded Gaussian 数量。S1 的 Query 分支仍有原特征场成本。未实施稀疏 attention 或池化消融，也不会自动启动长训练。S1→S2 的训练时长和初始化不同，数值差异不能直接视为严格因果消融结果。

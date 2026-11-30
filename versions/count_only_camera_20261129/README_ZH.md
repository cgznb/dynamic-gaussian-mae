# Count-only + Camera（Fixed / Head / Token）12 任务隔离版本

本目录将 **S1 有界泊松动态高斯前缀（Count-only）** 融入现有 **Fixed Camera / Camera Head / Camera Token** 三变体，构成 $3 \times 2 \times 2 = 12$ 个独立预训练任务：

- **Camera 变体（3）**：`fixed`、`camera_head`、`camera_token`
- **查询库上限 `max_gaussians`（2）**：`512`、`1024`
- **数量惩罚 `count_cost`（2）**：`0`、`0.001`

## 12 个任务清单

| # | 任务名 | Camera 变体 | `max_gaussians` | `count_cost` |
|---:|---|---|---:|---:|
| 1 | `fixed_max512_cc0` | Fixed Camera | 512 | 0 |
| 2 | `fixed_max512_cc0001` | Fixed Camera | 512 | 0.001 |
| 3 | `fixed_max1024_cc0` | Fixed Camera | 1024 | 0 |
| 4 | `fixed_max1024_cc0001` | Fixed Camera | 1024 | 0.001 |
| 5 | `camera_head_max512_cc0` | Camera Head | 512 | 0 |
| 6 | `camera_head_max512_cc0001` | Camera Head | 512 | 0.001 |
| 7 | `camera_head_max1024_cc0` | Camera Head | 1024 | 0 |
| 8 | `camera_head_max1024_cc0001` | Camera Head | 1024 | 0.001 |
| 9 | `camera_token_max512_cc0` | Camera Token | 512 | 0 |
| 10 | `camera_token_max512_cc0001` | Camera Token | 512 | 0.001 |
| 11 | `camera_token_max1024_cc0` | Camera Token | 1024 | 0 |
| 12 | `camera_token_max1024_cc0001` | Camera Token | 1024 | 0.001 |

## 统一训练契约

- **模型融合**：
  - `S1` 保持 8×8 强度读取器，仅用总率 $\Lambda$ 定义有界泊松分布 $K \le K_{\max}$，解码器启用前 $K$ 个可学习 query，批内 padding 在自注意力 `key_mask` 中屏蔽，保证 `decoded_tokens[:, :visible_count]` 不受 padding 污染。
  - `Fixed Camera`：固定正交投影。
  - `Camera Head`：从 Encoder 的 CLS 全局特征接入 VGGT 风格迭代精修头（零初始化，无相机监督/正则）。
  - `Camera Token`：从带 padding mask 的 Decoder 输出中的可见 patch 特征接入独立 `CameraContextReader` 与迭代精修头。
- **优化器（沿用 Camera 三变体配方）**：`AdamW(lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01)`，`batch_size=32`（累积 1），`bf16`。
- **学习率调度**：`MultiStepLR(milestones=[100, 200], gamma=0.5)`：
  - Epoch 1–100：`1e-4`
  - Epoch 101–200：`5e-5`（降 50%）
  - Epoch 201–300：`2.5e-5`（相对初始降 75%）
- **预算与早停**：最多 `300` epoch，**真正生效的 epoch 末早停 `patience=25`**（连续 25 个 epoch 验证全图 RGB MSE 无改善即终止外层训练循环并写出 `completion.json`）。
- **REINFORCE**：`initial_expected_count=512`、`reference_budget=512`、batch 内 leave-one-out 基线（`batch=1` 时退化为历史 EMA）；策略梯度中的 `per_image_mse` 已 `detach()`，确保 Camera 分支只接收平滑渲染 MSE 梯度。
- **初始化对齐**：12 个任务共享相同的主干/S1/Decoder 与前 512 个 `gaussian_tokens` 初始化；建模后立即重置 `seed=44` 保证数据与遮挡序列完全对齐。

## 常用命令

```bash
# 查看 12 个任务清单（纯 CPU）
bash /personal_fast_storage/GMAE/versions/count_only_camera_20261129/launch.sh --list

# 仅做源码封存、导入、参数解析、数据文件与 GPU 状态核对（不创建 CUDA 上下文与输出目录）
bash /personal_fast_storage/GMAE/versions/count_only_camera_20261129/launch.sh --check-only

# 查询当前进度
bash /personal_fast_storage/GMAE/versions/count_only_camera_20261129/launch.sh --status

# 示例：在指定多卡上按动态队列调度全部 12 个任务（每卡并发 1 个，或 A100 80GB 上 --slots-per-gpu 2 --memory-fraction 0.40）
bash /personal_fast_storage/GMAE/versions/count_only_camera_20261129/launch.sh --gpus 0 1 --slots-per-gpu 2 --memory-fraction 0.40

# 示例：仅运行指定子集，或断点恢复
bash /personal_fast_storage/GMAE/versions/count_only_camera_20261129/launch.sh --tasks fixed_max512_cc0 camera_head_max512_cc0 --gpus 0 --resume
```

默认输出根目录：`/projects/xts0030/public/cxx/gaussian_mae/experiments/count_only_camera_12tasks_20261129`

## CPU 单元测试

```bash
CUDA_VISIBLE_DEVICES='' /personal_fast_storage/GMAE/.venv/bin/python /personal_fast_storage/GMAE/versions/count_only_camera_20261129/tests/model_checks.py
CUDA_VISIBLE_DEVICES='' /personal_fast_storage/GMAE/.venv/bin/python /personal_fast_storage/GMAE/versions/count_only_camera_20261129/tests/runner_checks.py
```

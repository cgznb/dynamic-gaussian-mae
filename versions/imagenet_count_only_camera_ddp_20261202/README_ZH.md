# ImageNet-1K ViT-Base Count-only 动态高斯 + Camera（1×8 DDP 隔离版本）

本目录将 **S1 有界泊松动态高斯前缀（Count-only）** 集成到 ImageNet-1K 论文标准 **ViT-Base (768d-12L) + masked-only MSE + `scale_factor=1.0`** 架构中，用于四组核心 `1×8`（8 × A100-80GB）实验：

1. `fixed_max1024`：Fixed Camera + 动态高斯（`max_gaussians=1024`）
2. `camera_head_max1024`：Camera Head + 动态高斯（`max_gaussians=1024`）
3. `camera_head_max512`：Camera Head + 动态高斯（`max_gaussians=512`）
4. `camera_token_max1024`：Camera Token + 动态高斯（`max_gaussians=1024`）

## 与固定 512 基线的对齐契约
- **等效批大小完全一致**：`1 × 8` GPUs × `per_gpu_batch_size=128` × `grad_accum_steps=4` = `effective_batch_size=4096`（与 `2×8` 固定 512 基线一致，每轮 `312` step，400 epoch 共 `124,800` step）。
- **目标函数**：`masked_mse` + `REINFORCE`（batch 内 LOO 基线，`per_image_mse` 已 `detach()`，确保相机与高斯渲染分支只接收平滑重建梯度）+ `count_cost * E[K] / 512`。
- **正交相机无崩溃修复**：将 `(zoom, tx, ty)` 等价变换到高斯坐标空间，向 `gsplat` 传入常值 `viewmat`（`requires_grad=False`），彻底规避 `gsplat 1.5.3` 正交反向 warp divergence 崩溃。
- **低优抢占恢复**：默认开启 `--auto-resume`，每 100 step 与每 epoch 末原子写出 `last.pt`，每 50 epoch 保存 milestone。

## 常用命令
```bash
# 纯 CPU 预检全部 4 个预设
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_count_only_camera_ddp_1x8.sh --check-only

# 查看 4 个预设进度
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_count_only_camera_ddp_1x8.sh --status

# 启动单个 1x8 任务
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_count_only_camera_ddp_1x8.sh camera_head_max1024
```

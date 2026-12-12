# CamDecouple-GMAE

本目录从 `imagenet_pe2_lewm_3d_20261209` 的 PE2 基座独立派生，训练和评测均使用本目录的源码。B1、B2 共用固定 512 个高斯、224×224 输入、16×16 patch、75% 遮挡、共享光度增强的双裁剪，以及 3 轮相机头。每轮读取的视觉上下文为同一组可见 patch 的 L8、L12 和归一化中心坐标。

| 预设 | 几何到语义梯度系数 | 解码器 | 相机采样 | 规范化 |
| --- | ---: | --- | --- | --- |
| B1 | 0 | PE2 | 全程自预测 | `none` |
| B2 | 0.05 | 二阶射线嵌入和 8 层六路 AdaLN | 前 20 轮从 0.8 线性衰减至 0 | `soft` |

训练时逐样本选择 B 相机。B 的解码条件、自重建和 A→B 渲染共用该选择。三轮等变损失和最后一轮相机 SIGReg 始终使用原始预测。评估时全程自预测。`fov_pp_rot2` 旋转先作用于高斯中心和协方差因子，再执行固定深度平移、主点剪切和缩放。gsplat 始终接收常量内参和单位视图矩阵。

## 启动

```bash
cd /personal_fast_storage/GMAE/versions/imagenet_pe2_camdecouple_20261212
bash launch_1x8.sh --check-only B1
bash launch_1x8.sh --check-only B2
```

`--check-only` 在 CPU 构建模型，检查优化器分组和计划步数。显式加 `--check-data` 才会读取 ImageNet 索引。启动脚本默认 1×8 卡、每卡 64 对图像、梯度累积 8 次、有效 batch 4096 对、BF16、400 轮、学习率预热 20 轮、seed 44。每轮 312 次优化器更新，完整日程共 124800 步。

复现历史 100 轮对照时，保留 400 轮余弦日程，在第 31200 步停止。按需选择对应预设的命令。

```bash
bash launch_1x8.sh B1 --max-steps 31200
bash launch_1x8.sh B2 --max-steps 31200
```

使用相同配置和输出目录运行 `bash launch_1x8.sh B1` 或 `bash launch_1x8.sh B2`，启动脚本会从对应的 `last.pt` 自动续训至 400 轮。首次运行就要保留 400 轮日程，续训会校验总轮数和损失设置。

两个预设的 `--camera-max-shift` 默认均为 1.5。`--xview-warmup-epochs` 默认 10，跨视角损失权重按每个微批次的小数轮次从 0 线性升至 `--xview-loss-weight`（默认 0.10）。预热轮数设为 0 时直接使用目标权重。`metrics.csv` 中的 `train_xview_loss_weight` 是该次优化器更新各微批次的平均权重。

`GMAE_DATA_ROOT` 指定 ImageNet 根目录。`GMAE_RUN_ROOT` 默认为 `/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_camdecouple_20261212`，各预设分别写入 `<预设>/seed<种子>/`。`GMAE_INDEX_CACHE` 默认为 `/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz`。启动脚本将 `TMPDIR` 设为 `/tmp/gmae_cd_n0`，可通过 `GMAE_TMPDIR` 覆盖。

可用 `--geo-to-sem-grad-scale`、`--[no-]decoder-cam-modulation`、`--[no-]ray-embed-enabled`、`--cam-sched-sample-epochs`、`--canonical-mode` 和 `--camera-dof-mode` 覆盖预设。新增消融请设置独立的 `GMAE_RUN_DIR`，避免与标准预设共用 checkpoint。

## 本地验证

在本版本目录执行。共享虚拟环境缺少 pytest 时，可用 `python -m pip install --target .tmp/pytest-deps pytest==8.4.2` 在本版本目录安装测试依赖。本次本地验证已准备该目录。

```bash
export TORCH_EXTENSIONS_DIR=/personal_fast_storage/GMAE/.cache/torch_ext_camdecouple_20261212
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.tmp/pytest-deps${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/.tmp" CUDA_CACHE_PATH="$PWD/.tmp/cuda-cache"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR" validation
/personal_fast_storage/GMAE/.venv/bin/python -m pytest -vs --basetemp="$PWD/.tmp/test-run" \
    --junitxml=validation/contract_tests.xml tests
```

DDP 测试用动态端口、两个 Gloo 进程和可微替代光栅器，另用完整 ViT-B 在单卡上串行验证两种预设的真实 gsplat 前反向。训练器测试用小宽度、4 张随机训练图和 2 张随机验证图覆盖 `fov_pp_rot2`、保存和恢复。相机末层初始为零，测试先确认恒定输出，再做一次优化器更新以检查视觉扰动和相机梯度。

## 下游接口

评测入口仍为 `src/paper_exact_gmae.py` 的 `build_paper_exact_gmae_model`。使用同一版本快照的 `src/` 和 checkpoint 中的 `variant`、`config.model_config`、`config.camera_config` 建模，再严格加载 `model` 权重。`encode_visible` 返回 `(encoded_tokens, gt_patches, masked_indices, unmasked_indices)`。遮挡 75% 时语义序列长度 50，无遮挡时长度 197。CLS 取 `encoded_tokens[:, 0]`，Mean 取 `encoded_tokens[:, 1:].mean(1)`。几何 token 不进入这两种特征。

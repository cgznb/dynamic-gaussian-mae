# VarGMAE-PE2 方向一隔离包

本目录对应 `GMAE_Dual_Direction_Upgrade_Plan_20261212.md` 第三章和第五章的方向一实现。
基础编码器来自 PE2 ViT-B，固定 Pinhole 相机为 `focal=560.0`、`camera_z=5.0`。目录内没有空间读取外挂，也不会修改历史版本目录。

## 组件

- `src/var_gmae.py` 提供块因果 decoder、Tier 0..3 锚点残差高斯头、连续门控、VarGMAE 损失、体素融合和推理硬裁剪。
- `src/paper_exact_gmae.py`、`src/sigreg.py`、`src/world_model.py` 保留 PE2 基础实现及 DDP 均值算子。
- `training/train_vargmae_ddp.py` 提供 A1、A2、A3 的 DDP 训练入口。
- `launch_1x8.sh` 是 1x8 启动脚本，默认运行根目录为 `/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_pe2_vargmae_20261212`。
- `tests/test_vargmae_contracts.py` 覆盖前缀零漂移、门控梯度、体素可微、DDP 两步和 GPU 两步冒烟。

## 启动

```bash
# 结构归因，固定全开 512 球
bash launch_1x8.sh A1

# 主力方案，门控、预算、LOD 和二值化正则
bash launch_1x8.sh A2

# 体素融合备选方案
bash launch_1x8.sh A3
```

可用 `GMAE_DATA_ROOT`、`GMAE_INDEX_CACHE`、`GMAE_RUN_ROOT`、`GMAE_PER_GPU_BATCH`、`GMAE_EPOCHS` 和 `GMAE_OUTDIR` 重定向数据和输出。脚本会设置独立的 `TORCH_EXTENSIONS_DIR`。

## 本地验证

```bash
cd /personal_fast_storage/GMAE/versions/imagenet_pe2_vargmae_20261212
PYTHONPATH=.pytest_vendor \
TORCH_EXTENSIONS_DIR=/personal_fast_storage/GMAE/.cache/torch_ext_vargmae_20261212 \
  /personal_fast_storage/GMAE/.venv/bin/python -m pytest -q tests/test_vargmae_contracts.py
```

当共享 `.venv` 未提供 pytest 时，目录内的最小测试入口仅用于执行本文件所需的 pytest 子集，不会改写共享虚拟环境。

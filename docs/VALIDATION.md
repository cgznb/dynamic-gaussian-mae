# 发布整理验证记录

## 2026-11-16 开发版同步检查

在独立发布目录中合并开发提交 `bc7a67494a515b1883a7aa57433fa35cb3ea54c4` 后执行：

| 检查 | 结果 |
| --- | --- |
| 开发文件完整性 | 399 个文件全部纳入；396 个文件的 Git 内容和权限保持一致，仅 README、包配置、忽略规则调整 |
| 语法与格式 | 242 个 Python 文件、26 个 shell 文件、18 个 JSON 文件通过解析；修改的发布元数据通过空白检查 |
| 根目录 CPU 检查 | 9 个脚本通过：数量数学、动态模型、空间 reader、空间模型、迁移恢复、收益控制、收益训练恢复、梯度累积、阶段控制器 |
| 联合训练 CPU 检查 | `joint_model_checks.py`、`joint_runner_checks.py` 通过 |
| 固定数量 CPU 检查 | `fixed_count_checks.py` 通过 |
| 下游读取 CPU 检查 | `downstream_readouts_20261115/tests/test_encoder_extended.py` 通过 |
| 包构建 | `dynamic_gaussian_mae-0.2.0-py3-none-any.whl` 构建成功；包含当前训练器需要的 `src`、`training`、`repro` |

共 13 个现有 CPU 检查脚本通过。检查使用隐藏 GPU 的现有 Python 3.10 环境；wheel 使用独立构建环境生成。未执行新的 GPU 训练或数据集评估，也未重新从空环境安装全部运行依赖。此处为代码合并与打包检查，不能据此推断模型性能。

## 2026-11-08 初始发布检查

以下记录对应初始提交 `1176648` 和包版本 `0.1.0`；其中的训练器检查描述的是当时的文件内容。

### 已验证

| 检查 | 结果 |
| --- | --- |
| `tests/intensity_math_checks.py` | 4 项测试通过；独立枚举、有限差分验证条件 Poisson 联合概率、期望和梯度 |
| `tests/intensity_model_checks.py` | 动态 Query 梯度、数量采样、padding 隔离、遮挡内容隔离、零高斯检查通过 |
| `tests/runner_checks.py` | 基线与动态训练器的优化器、学习率、随机状态、数量 EMA、断点恢复检查通过 |
| 共享随机初始化 | 实际两个模型的加载器均接受；147 个公共张量完全一致；已有初始化文件拒绝覆盖 |
| 包构建 | `dynamic_gaussian_mae-0.1.0-py3-none-any.whl` 构建成功，包含 `src` 与 `training` |
| 安装入口 | shell 语法与训练/初始化 CLI 检查通过 |
| 核心源码 | 两个模型文件与整理时的实验源码逐字节一致 |

上述模型及训练器检查均使用 CPU；没有启动 CUDA 渲染或训练。运行环境为 Python 3.10.22、PyTorch 2.1.0+cu121，检查时隐藏 GPU。

复核命令：

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tests/intensity_math_checks.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tests/intensity_model_checks.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tests/runner_checks.py
bash -n scripts/setup_env.sh
python -m pip wheel --index-url https://pypi.org/simple --no-deps --wheel-dir dist .
```

### 验证范围

本次整理使用已有环境执行 CPU 检查，没有从空环境重新下载全部依赖，也没有在发布目录重新开展 CelebA 完整训练。实际 GPU 安装完成后，可用 `python scripts/verify_cuda.py` 验证 CUDA 渲染和反向传播，再用 README 中的限定步数示例检查数据与训练入口。

此记录不提供任何模型效果提升、推理加速或论文指标复现结论。

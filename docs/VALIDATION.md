# 发布整理验证记录

验证日期：2026-11-08（北京时间）。

## 已验证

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

## 验证范围

本次整理使用已有环境执行 CPU 检查，没有从空环境重新下载全部依赖，也没有在发布目录重新开展 CelebA 完整训练。实际 GPU 安装完成后，可用 `python scripts/verify_cuda.py` 验证 CUDA 渲染和反向传播，再用 README 中的限定步数示例检查数据与训练入口。

此记录不提供任何模型效果提升、推理加速或论文指标复现结论。

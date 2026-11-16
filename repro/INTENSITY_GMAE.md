# 强度驱动的可变数量 Gaussian MAE

本实验新增 `src/intensity_gmae.py` 和独立训练入口，原始
`src/gmae.py`、`repro/train_celeba.py` 及正在运行的训练保持原样。
这是 CelebA 上的探索性重建实验，不是 ImageNet 论文复现，也不预设优于基线。

## 模型

先按原协议遮挡 75% 图像块，再将可见块送入原编码器。只有这些可见块的
编码特征参与局部特征场和全局特征计算；遮挡区域的真实像素不输入强度头
或动态 Query 网络。完整图像仅用于最后的 RGB MSE 监督。

默认将归一化图像划分为 8×8 个区域，共享 MLP 预测每个区域的
`lambda_j = softplus(MLP(local_feature, Fourier_position, global_feature))`。
这里的 lambda 是一个区域内的原始期望数量参数；若解释为单位面积的连续
强度密度，需要除以区域面积。它与高斯的颜色及不透明度是不同的变量。

采样位置 p 处的 Query 由共享 MLP 根据局部特征、Fourier 位置编码和全局特征
动态计算。没有每个 Gaussian 独立存储的可学习 Query bank。解码器用 key
padding mask 处理不同图片的不同数量，padding 不对应可学习 Query。
Gaussian head 共享权重，二维均值以采样位置为锚点并预测有界残差；尺度、
旋转、颜色、不透明度仍由网络预测。强度对应生成锚点的分布；高斯中心可
在锚点附近移动，因此强度图不等于最终中心位置的精确直方图。

## 数量分布与梯度

不受计算限制时，独立的 `N_j ~ Poisson(lambda_j)` 满足
`E[K] = sum(lambda_j)`。本实现为控制显存，明确将总数限制在
`0 <= K <= K_max`（默认 1024），采用**条件分布**，而非采样后直接裁剪：

1. 令 `Lambda = sum_j lambda_j`，从 `Poisson(Lambda) | K <= K_max` 采样总数。
2. 给定 K，根据 `Multinomial(K, lambda / Lambda)` 分配区域数量。
3. 每个区域内均匀采样二维位置。

这一采样过程等价于独立区域 Poisson 在总数不超过上限条件下的联合分布：

```
log P(n) = sum_j [n_j log(lambda_j) - log(n_j!)]
           - log sum_{k=0}^{K_max} Lambda^k / k!
```

实际截断期望由归一化的总数分布计算：
`E[K] = sum_k k P(K=k)`，`E[N_j] = lambda_j / Lambda * E[K]`。
因此日志同时记录原始 `Lambda` 和实际 `E[K]`，不将前者冒充截断后的实际期望。
K=0 合法，此时输出白色背景。K_max 是计算边界，不是固定 Query 数量。

训练保留重建误差对 Query、编码器、解码器和 Gaussian 参数的普通反向传播，
并用 score-function / REINFORCE 给离散数量选择提供梯度：

```
L_surrogate = mean(reconstruction_mse)
            + mean(stop_gradient(reconstruction_mse - baseline) * log P(n))
            + count_cost * mean(E[K]) / reference_budget
```

这里的加号对应最小化损失。batch > 1 时 baseline 是其它图片误差的均值
（leave-one-out）；batch=1 时使用更新前的历史 EMA。baseline 不包含当前
样本的随机动作。默认 `count_cost=0.001`，参考预算 512；这是一项新增的
数量代价，需要与纯 RGB MSE 分开报告。策略项的数值不是验证 MSE。

推理/验证默认使用确定性分配：总数取实际 E[K] 的四舍五入，按 lambda
比例用最大余数法分配到区域，并使用确定性的区域内位置。也可显式选择
随机采样；两种结果必须区分。

## 相机与深度限制

沿用基线的 `camera_model='ortho'`、FP32 gsplat 渲染及 `packed=False`。
正交相机下，Gaussian 中心的 z 通常不会通过投影位置获得连续的 RGB
光度梯度，主要影响深度排序/裁剪。因此这里预测的 z 只应称作潜在层序；
不能声称仅凭这个重建目标恢复了真实三维深度。改成透视相机需要另做实验。

## 训练与实验边界

数据划分、208×176 中心裁剪、75% masking、BF16、batch32、seed44、
学习率 1e-4、AdamW 与原训练一致。新增强度头、动态 Query、采样和数量代价
属于模型/训练目标变化，不称作完全相同配方。

首轮试验从已经完成的原两轮模型初始化兼容的 encoder、decoder 和 Gaussian
head；强度和 Query MLP 是新参数，优化器、步数与 RNG 从新实验开始。
冻结父权重的副本在：

```
/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105/parent/baseline_2ep_last.pt
```

原运行中的 50 轮训练不会被加载、改写或停止。新 checkpoint、日志和可视化
都写在 `/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105/`。
使用独立实验锁，不占用原训练的项目锁。

```bash
bash repro/launch_intensity_celeba.sh
```

默认选择 GPU0、2 个新增 epochs。可以通过 `GMAE_INTENSITY_GPU` 和
`GMAE_INTENSITY_RUN_DIR` 指定设备和输出目录。同一目录有 checkpoint 时会
恢复本变体；续训校验源码、数据和关键配置，不绕过原模型的恢复校验。
只有在设备可用且真实 CUDA 完整训练/验证/保存短测通过后才启动正式试验。

`repro/compare_intensity_celeba.py` 会重新评估冻结父模型与变体，使用相同
验证图、相同遮挡，输出每图 MSE、数量和五列对比图（原图、遮挡、父模型、
变体、强度）。它比较的是“冻结父模型”与“额外训练后的变体”，不是等训练
预算的优劣结论。当前训练中的 50 轮基线也不能与这个短试验直接比较。

验证结果只覆盖固定官方 validation 子集，test 不参与训练或选择模型。
概率梯度方差、数量塌缩、边界截断率和重建质量都需要从日志检查；数学定义
更灵活本身并不能保证更好的重建或速度。

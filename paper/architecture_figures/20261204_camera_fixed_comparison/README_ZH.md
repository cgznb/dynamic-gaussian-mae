# Fixed、Camera Head、Camera Token 结构对照

本图于 2026-12-04 根据实际源码和三个运行配置绘制。主图采用 **ImageNet Paper-Exact v2，2026-12-02 基础三变体**，便于把三种网络放在同一套尺寸下比较。版本差异见下表。

- [两页 PDF](camera_fixed_architecture.pdf)：第 1 页整体框架；第 2 页相机分支放大。
- [整体 PNG](01_architecture_overview.png) / [整体 SVG](01_architecture_overview.svg)。
- [相机分支 PNG](02_camera_branch_detail.png) / [相机分支 SVG](02_camera_branch_detail.svg)。
- [源码和配置 SHA256 清单](source_manifest.json)。

## 先看懂三种网络

三者都先把可见图像编码，再通过 Gaussian Decoder 生成 512 个三维高斯，最后用相机把这些高斯渲染成重建图像。共同主干指结构一致；三个模型各自训练，参数并不跨实验共享。

| 网络 | 相机由谁决定 | 相机分支的起点 | 容易混淆的地方 |
|---|---|---|---|
| Fixed | 固定常量：f=560，tx=ty=0 | 无预测分支 | 固定的是相机；主干和高斯参数仍参与训练 |
| Camera Head | 相机网络逐图预测 | Encoder 输出的 CLS 全局摘要 | 分支在 Gaussian Decoder 之前取特征 |
| Camera Token | 相机网络逐图预测 | Decoder 输出的 CLS + 49 个可见 patch 特征 | 独立 query 只在 Camera Reader 中使用，没有插入主 Encoder 或 Gaussian Decoder |

这里“逐图预测”描述函数的输入输出机制，并不表示已经验证模型学到了有意义的逐图相机差异。可学习相机可能学到相近的输出；本次结构图不作实验效果或物理相机恢复的结论。

## 图中符号

- **CLS**：随可见 patch 一起进入 Encoder 的全局摘要 token；通过注意力汇总可见内容。
- **Gaussian token**：可训练的高斯查询向量，经过 Decoder 后再由参数头转换成一个高斯。
- **14 维高斯参数**：中心位置 3 + 四元数 4 + 尺度 3 + 不透明度 1 + RGB 3；图中参数头包含后续参数解码这一抽象步骤。
- **Q / K / V**：查询 / 键 / 值。Camera Reader 用一个可学习 Q，从 50 个上下文位置的 K/V 汇总成一个相机特征。
- **a、tx、ty**：相机分支输出的 3 个数；f = 560 × exp(a)，tx、ty 控制平移。PE2 基础版固定相机深度偏移 z=5 和旋转，没有预测完整六自由度相机。
- **4 层 × 4 次**：同一组 4 层 Transformer 循环使用 4 次；不是 16 组互不共享权重的层。每次用上一次相机代码作条件，MLP 预测增量，再累加。
- **MSE**：重建图像与目标图像的像素均方误差；本版仅在遮挡的 patch 位置计算训练目标。目标仍是原图 RGB [0,1]，Encoder 输入使用 ImageNet 归一化。

两个相机分支只通过渲染重建获得监督。渲染梯度同时训练高斯分支和相机分支。末层零初始化让相机初始值与 Fixed 相同；这不是训练时固定相机或额外相机先验。

Gaussian Decoder 对上下文与高斯 token 的拼接序列做联合自注意力。因此 Camera Token 读取的上下文输出已经与高斯 token 发生过信息交互；Reader 并不直接把 512 个高斯输出当作 K/V。

## 不同实验版本的具体差异

| 配置 | CelebA 2026-11-22 / 11-24 续训 | ImageNet 2026-11-30 | 本图：ImageNet PE2 2026-12-02 |
|---|---|---|---|
| 输入 H×W / patch | 208×176 / 8×8 | 224×224 / 16×16 | 224×224 / 16×16 |
| 遮挡率 / 可见 patch 数 | 75% / 143 | 75% / 49 | 75% / 49 |
| Encoder | 6 层，384 维 | 12 层，768 维 | 12 层，768 维 |
| Gaussian Decoder | 6 层，384 维 | 8 层，512 维 | 8 层，512 维 |
| Decoder 输入 | 143 visible + 512 Gaussian = 655 | 49 visible + 512 Gaussian = 561 | 1 CLS + 49 visible + 512 Gaussian = 562 |
| Camera Head 输入 | Encoder CLS，384 维 | Encoder CLS，768 维 | Encoder CLS，768 维 |
| Camera Token 上下文 | Decoder 的 143 个 visible 输出 | Decoder 的 49 个 visible 输出 | Decoder 的 CLS + 49 个 visible 输出 |
| Camera Reader / Refiner | reader 1 层；384 维；trunk 4 层、迭代 4 次 | 同规模 | 同规模，但调制实现有差异 |
| 投影 | 正交 | 正交 | 透视 pinhole |
| 初始 / 固定焦距参数 | 150 | 150 | 560 |
| 训练重建损失 | 全图 MSE | 遮挡区域 MSE | 遮挡区域 MSE |

三代的分支位置及概念差别一致。不能将 PE2 的 50-token reader、透视相机、遮挡区域损失直接套到 CelebA。12 月 3 日的 `cam_symbreak` 扩展另外加入规范化、双裁剪、相机约束等可选项；本图采用基础三变体，不混入这些扩展。Count-only 也是单独的数量预测架构，不属于这里的固定 512 高斯三模型。

## 当前核对证据

主要源码：[Paper-Exact v2 模型](../../../versions/imagenet_paper_exact_v2_20261202/src/paper_exact_gmae.py)。

- `CameraPoseRefinementHead.forward`，第 372 行：条件反馈 detach、4 次迭代、增量累加。
- `PaperExactGMAEBase.forward`，第 804 行：保留 CLS、拼接高斯 token、decoder 分流；第 865–875 行：masked MSE。
- `CameraHeadPaperExactGMAE._predict_camera_parameters`，第 978 行：Encoder CLS 输入。
- `CameraTokenPaperExactGMAE._predict_camera_parameters`，第 1034 行：Decoder 前 50 个上下文 token 输入。
- `decode_gaussian_params`，第 627 行：14 维参数分解。

已读取并校验来源的实际配置：

```text
/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_paper_exact_v2_pinhole_20261202/
  fixed_vitb_pinhole560_pe2_b4096_seed44/config.json
  camera_head_vitb_pinhole560_pe2_b4096_seed44/config.json
  camera_token_vitb_pinhole560_pe2_b4096_seed44/config.json
```

可通过 `python3 build_figures.py` 重新生成 PDF、PNG、SVG 和来源清单。绘图不加载 checkpoint、不运行 GPU。

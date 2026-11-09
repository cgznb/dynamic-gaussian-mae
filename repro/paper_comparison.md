# 复现范围与论文核对

核对日期：2026-11-04。源代码固定起点：`3c0648030d6d4f3c34d8f161d423dd211d07b222`。

2026-11-05 更新：首阶段已完整训练 2 epochs（step 10174），固定 256 张验证图初始 MSE 为 0.09879616，最佳 MSE 为 0.02472990，最终 MSE 为 0.02540466。依据用户延长训练的要求，沿用第三方仓库 `configs/gmae.yaml` 的 50 epochs 目标，从 last checkpoint 延续到累计 50 epochs（新增 48），模型、数据划分、全图 MSE、batch32、BF16、seed44、固定学习率 1e-4 和优化器状态保持一致。原 2 轮目录保留；新阶段输出位于 `/projects/xts0030/public/cxx/gaussian_mae/runs/celeba_50ep_seed44_b32_v1/`，从本地 `runs/celeba_50ep_seed44_b32_v1/` 可访问。

阅读材料：

- `paper/2501.03229v1.pdf`，主文，尤其第 4–7 页与附录。
- `paper/Gaussian_Masked_Autoencoders_OpenReview_Supplementary.pdf`，3 页，印刷页码 14–16。

用户选择先训练当前第三方仓库的 CelebA 模型，检查重建是否学会；这一步不等于完成论文 ImageNet 表征学习实验。`darshanmakwana412/gaussian-mae` 不能认定为作者官方实现。论文项目页为 <https://brjathu.github.io/gmae/>，核查时 Code 按钮指向 GitHub 首页。

| 项目 | 论文 | 本次 CelebA 训练 |
|---|---|---|
| 数据 | ImageNet-1k | 原始 aligned CelebA；官方 train/validation/test 划分，test 不参与训练或选 checkpoint |
| Encoder | ViT-Base | 上游仓库 384 维、6 层、8 heads，每 head 64 维 |
| Decoder | 未充分公开层数、维度 | 上游仓库 384 维、6 层、8 heads |
| 图像 / patch | 文中没有明确给出输入尺寸与 patch size | 中心裁剪 H=208、W=176，patch=8 |
| Gaussian / mask | 512 / 75% | 512 / 75% |
| 重建损失 | 仅 masked pixels 的 MSE | 保留上游 full-image MSE，训练入口对 batch 取均值 |
| 优化器 | AdamW，betas=(0.9,0.95)，weight decay=0.05 | 保留上游 AdamW 默认 betas=(0.9,0.999)、weight decay=0.01、lr=1e-4 |
| 训练规模 | batch=4096，400 epochs，warmup=20，cosine | 先短程前后向与保存/恢复验证，再完整官方训练划分 2 epochs；batch 依现场显存实测 |
| 渲染 | fixed camera projection，细节未充分公开 | 沿用仓库 orthographic、focal length=150、scale factor=0.15、白背景、camera z=5 |

本地实现修复会记录在代码差异中，包括 H/W 渲染轴统一、AMP 下渲染器使用 float32、固定种子和本地输出。它们会与上游未经修复代码产生差异，应当随结果报告。

补充材料第 14 页表 5 确认：AdamW、base lr=1e-4、minimum lr=0、weight decay=0.05、betas=(0.9,0.95)、batch=4096、cosine、warmup=20、400 epochs；表中还列出 RandAug(9,0.5)。第 15 页提供更多 ImageNet 可视化。第 16 页 A.2 提出 residual Gaussians：预训练 N 个 Gaussian 后，使用 k 个零初始化 MLP 残差头生成 k×N 个 Gaussian；这不是本次先跑通基础模型所需的步骤。

补充材料没有补齐输入尺寸、patch size、decoder 结构或相机参数。主文 fine-tuning 描述 100 epochs，与附录表 6 的 90 epochs 存在差异，正式 ImageNet 复现时应单独说明。

CelebA 数据与下载缓存固定放在 `/projects/xts0030/public/cxx/gaussian_mae/celeba/`。不能以短程 loss 下降、少量重建图或这次 CelebA 训练宣称复现 ImageNet top-1、零样本分割或论文全部结论。

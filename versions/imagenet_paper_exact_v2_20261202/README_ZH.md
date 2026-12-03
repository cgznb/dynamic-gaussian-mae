# ImageNet-1K Paper-Exact v2 透视相机套件（Fixed / Camera Head / Camera Token）

本目录为完全独立、封存隔离的 **Paper-Exact v2** ImageNet-1K ViT-Base 预训练套件，一次性补齐此前审计出的全部 9 项论文 / MAE 差异，并同时支持 **`fixed`、`camera_head`、`camera_token`** 全部三个相机变体（Step 0 严格逐 bit 一致）。

## 全部 9 项对齐清单

| 编号 | 项目 | Paper-Exact v2 实现 |
|---|---|---|
| #1 (P0) | 峰值学习率 | `--lr 1e-4 --lr-scaling mae256` → 在 `B=4096` 下主干 **`peak_lr = 1.6e-3`**；相机分支自动施加 `--camera-lr-scale 0.1`（`1.6e-4`）并配合 `--clip-grad-norm 1.0`，实测三变体在 `1.6e-3` 下全程无发散、无任何焦距截断 |
| #2 (P0) | 输入与 `PatchEmbed` | 编码器输入采用标准 **ImageNet 均值/方差归一化** + 单层 **`Conv2d(3, 768, 16, 16)`**（去除前置逐块 `LayerNorm`）；重建目标保持 `[0, 1]` RGB |
| #3 (P0) | 预训练数据增强 | `RandomResizedCrop(224, (0.2, 1.0))` + `HFlip` + **`RandAug(m=9.0, mstd=0.5)`**（ImageNet 均值填充） |
| #4 (P0) | Decoder 保留 `CLS` | 编码器 `CLS` 连同可见 patch token 一起投影并送入 Decoder，三变体均获直接重建梯度 |
| #5 (P1) | 位置编码 | Encoder 与 Decoder 均为**固定不可学习 2D Sin-Cos 位置编码** |
| #6 (P1) | 透视投影与焦距 | **`camera_model="pinhole"`、`z=5.0`、`fx=560.0`**（`z=0` 处 `[-1,1]` 严格对齐 `224×224`，`z=-1/+1` 具有 1.5× 透视缩放，白底 `[1,1,1]`）；采用精确 `covars` 等价形式（与原生 `Ks(focal)` 误差 `1.2e-6`）让 `gsplat 1.5.3` 对 `focal / tx / ty` 全解析反传梯度 |
| #7 (P1) | 四元数激活 | 默认 **`--quat-activation sigmoid`**（先 `sigmoid` 再 L2 归一化，对齐论文 Sec 4.1；保留 `raw` 开关） |
| #8 (P2) | 初始化与 Norm | MAE 标准 **`xavier_uniform_`**（Linear / PatchEmbed）+ `normal_(0.02)`（Token）+ 全局 **`LayerNorm(eps=1e-6)`** |
| #9 (P2) | 精度与笔误 | 保留 A100 原生 **`bf16`**（渲染内部 `fp32`）；忽略论文 Table 5 复制笔误 `label smoothing` |

## 快速预检与启动命令

```bash
# 预检三个变体（1×8 默认 eff_batch=4096）
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_paper_exact_v2_1x8.sh --check-only

# 1×8 (8卡) DDP 启动
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_paper_exact_v2_1x8.sh fixed
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_paper_exact_v2_1x8.sh camera_head
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_paper_exact_v2_1x8.sh camera_token

# 2×8 (16卡) DDP 启动
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_paper_exact_v2_2x8.sh fixed
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_paper_exact_v2_2x8.sh camera_head
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_paper_exact_v2_2x8.sh camera_token

# 查看状态
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_paper_exact_v2_1x8.sh --status
```

# GMAE 双方向代码级架构升级计划（可变高斯数量 & 可学习相机参数）

- **文档版本**：`2026-12-12 v1.0`
- **适用代码仓库**：`/personal_fast_storage/GMAE`
- **统一基准底座**：Paper-Exact v2 Pinhole（`versions/imagenet_pe2_lewm_3d_20261209/src/paper_exact_gmae.py`）
- **参考代码审计范围**：`/personal_fast_storage/GMAE/refcode/` 全部 9 个开源项目（`AnySplat`、`GaussianDiT`、`NoPoSplat`、`PF3plat`、`SelfSplat`、`SPFSplat`、`VGGT`、`VicaSplat`、`YoNoSplat`）
- **核心策略**：**先独立验证、后正交融合**——方向一（`VarGMAE-PE2`，可变高斯数量）与方向二（`CamDecouple-GMAE`，解耦双流相机参数）各自形成完全独立、零耦合的代码升级包；单方向分别通过 100ep 验收门控后，再按本文第五章的统一接口零冲突合并为 `VarCam-GMAE`。

---

## 一、现有实验全景复盘与代码级根因诊断

### 1.1 截至 2026-12-11 全量实测结果汇总

汇总 `/projects/xts0030/public/cxx/gaussian_mae/evals/` 下 `imagenet_p0_lewm3d_s3hard_and_s1fix_fixed_20261211`、`imagenet_local_downstream_20261211`、`imagenet_ep100_decision_20261210` 及 `count_head512_causal_diag_20261207` 的实测数据：

| 模型（除 Count-only 外均基于 PE2 Pinhole） | 轮次 | m0 MSE / rFID | cf_delta / focal_mae / shift_px / r | VOC21 mIoU / VOC L16 | k-NN@20 (cls / mean / mc) | Cached LP (mc) | Mean 有效秩 (top1%) | CLS 有效秩 (top1%) | 核心诊断结论 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `pe2_fixed_100ep` | 100ep | — | 固定 / 0.347 / 15.89 / — | **35.30%** / — | 19.84 / 14.92 / 17.38 | 45.69% | 11.44 (39.8%) | **59.39** (12.2%) | 100ep 固定相机基准 |
| `pe2_head_100ep` | 100ep | — | 0.000 / 0.347 / 15.89 / — | 34.29% / — | 16.65 / 11.90 / 13.94 | 46.24% | 8.31 (45.7%) | 35.19 (15.6%) | 相机坍塌为全局常数 470.7 px |
| `s1fix_fixed_100ep` | 100ep | 0.0171 / **49.52** | 固定 / 0.347 / 15.89 / — | **35.01%** / 30.01% | 18.05 / 13.68 / 14.96 | **49.28%** | 10.55 (39.8%) | 29.88 (16.5%) | **关键上界**：纯双裁剪自带 +3.59 pp LP 红利 |
| `s1fix_fixed_200ep` | 200ep | — | 固定 | 已测 | **23.08** / 16.87 / 18.76 | **54.83%** | — | — | 200ep 领先 `pe2_fixed_200ep` (51.49%) +3.34 pp |
| `s1fix_head_100ep` | 100ep | 0.0107 / 69.66 | +0.0667 / 0.0807 / 11.34 / — | 30.03% / 31.15% | 9.42 / 12.98 / 11.47 | 44.15% | 18.80 (26.3%) | **9.75** (39.9%) | CLS 相机头倒扣 **-5.13 pp LP**、**-4.98 pp VOC21** |
| `lewm_head_100ep` | 100ep | — | — / **0.0516** / 12.22 / **0.767** | 30.44% / — | — | 45.03% | — | — | **未通过 `expansion_gate`**：VOC21 仅 +0.41 pp，LP 仍落后 `s1fix_fixed` 4.25 pp |
| `lewm3d_s1fix_s3hard_head_100ep` | 100ep | **0.0106** / 87.64 | +0.0391 / — | — / **33.64%** | 10.79 / **18.64** / 13.38 | 46.55% | **31.33** (18.2%) | **11.84** (34.9%) | VOC L16 新高，但 CLS 仍被挤压、rFID 仍高 |
| `s1fix_token_100ep` | 100ep | — | — / 0.0919 / 11.44 / 0.557 | — | 17.79 / 12.92 / 15.96 | 43.78% | — | — | 移出 CLS 后 CLS k-NN 立刻反弹 +8.37 pp |
| `lewm_token_100ep` | 100ep | — | — / 0.0716 / 12.12 / 0.730 | — | **18.76 / 15.12 / 17.70** | 45.44% | — | — | **关键正向信号**：mc k-NN 反超 `pe2_fixed` 与 `s1fix_fixed`，LP 超 `lewm_head` |
| `s1fix_s2_head_100ep` | 100ep | — | — / 0.0548 / **10.67** / 0.739 | — | — | 46.51% | — | — | 弱监督加持下主点平移误差最低 |
| `count_head512_cc0003` (v1) | 312ep | rFID **109–118** | 0.000（常数坍塌） | — | — | Online LP **35.6–40.9%** | — | — | 有效球数压至 135.7±9.7；前缀漂移 `xyz_l2=0.061–0.112` |

---

### 1.2 方向一（可变高斯数量）的 4 个代码级根因

对应现有源码：`versions/imagenet_count_only_camera_ddp_20261202/src/imagenet_count_only_camera_gmae.py`（L580-606, L725-794, L947-989）与 `src/spatial_gmae.py`。

1. **空间读取捷径掏空编码器语义**（`imagenet_count_only_camera_gmae.py:725-753`）
   - `predict_intensity()` 在 $8\times 8$ 规则网格上运行 `SpatialCrossAttentionReader`（含 2D RBF 局部空间偏置与傅里叶编码）。前置 CelebA 消融已证实，只要解码端拥有此类显式 2D 空间查询，即便固定 $K=512/1024$，冻结编码器属性 AP 仍从 70.5% 掉至 58–61%，Mean 有效秩从 32.0 塌缩到 11.4。
2. **双向全注意力导致“伪前缀”干扰**（`imagenet_count_only_camera_gmae.py:967-980`）
   - `self.decoder(all_decoder_tokens, key_mask=key_mask)` 仅屏蔽尾部 padding，**所有已激活的高斯 `[0..K-1]` 与可见 patch 之间仍是双向全注意力**。
   - `count_head512_causal_diag_20261207` 的 `exp_d_prefix_interference` 实测：仅将 $K$ 从 128 改为 192，前 128 个高斯的 3D 中心平均偏移 `xyz_l2_mean = 0.0612`（ep125）→ `0.1116`（ep150），`opacity_l1_mean = 0.0740`。新增高斯反过来改写前序高斯的 3D 坐标，导致模型没有学出“粗骨架 + 细残差”的嵌套结构。
3. **REINFORCE 零阶高方差 + 绝对数量惩罚 `count_cost` 击穿表达容量**（`imagenet_count_only_camera_gmae.py:769-794`）
   - 离散泊松采样 + `count_log_prob * detached_mse` 使数量决定完全游离于像素重建一阶可微梯度之外；而线性惩罚 `count_cost * E[K] / budget` 无差别向下压数量，把 ImageNet 平均球数压垮到 `135.7 ± 9.7`（全集范围 98–160），造成严重欠拟合（rFID 109–118）。
4. **底座滞后于 PE2 Pinhole 配方**
   - 现有可变数量实现仍绑定 v1 底座（`patch_to_emb` 的 LN-Linear-LN、`ortho` 正交相机、`focal=150`、Decoder 丢弃 CLS），本身即与 PE2 存在量级代差。

---

### 1.3 方向二（可学习相机参数）的 4 个代码级根因

对应现有源码：`versions/imagenet_pe2_lewm_3d_20261209/src/paper_exact_gmae.py`（L369-447, L867-954, L988-1034, L1187-1299, L1311-1409）。

1. **核心冲突：Encoder 语义不变性 vs. 相机裁剪等变性（导致 LP 跌 4–5 pp、VOC21 跌 5 pp）**
   - `s1fix_fixed_100ep`（49.28% LP / 35.01% VOC21）证明双裁剪本身极大增强语义表征；但把 `equiv` 与 `xview` 梯度直接反传进 ViT Encoder，等于迫使 CLS 与 Patch 特征记忆裁剪框尺度/偏移（裁剪等变），与分类/分割所需的尺度与平移不变性正面冲突。
   - `CameraHeadPaperExactGMAE`（`L1347`）直接拿 `encoded_tokens[:, 0]`（CLS）喂相机头，把 CLS 有效秩从 `29.88` 压扁到 `9.75`；即使加了 LeWM3D，`lewm_head_100ep` 在 `decision_e100` 上依然未通过 `expansion_gate`（LP 45.03% 仍比 `s1fix_fixed` 低 4.25 pp，VOC21 30.44% 仍低 4.57 pp）。
   - `CameraTokenPaperExactGMAE`（`L1402-1409`）避开直击 CLS 后，`lewm_token_100ep` 的 mc k-NN 立即可达 **17.70%**（反超 `pe2_fixed` 和 `s1fix_fixed`），但梯度仍未阻断地经 `decoded_tokens[:, :visible_count_with_cls] -> decoder -> enc_to_dec -> encoded_tokens` 回灌整个编码器。
2. **明确代码 Bug：单图场景下 `CameraPoseRefinementHead` 的 4 层 Self-Attention 数学退化**（`paper_exact_gmae.py:426-447`）
   - VGGT 原版 `CameraHead` 处理多视角张量 `[B, S, C]`（$S$ 为帧数），`trunk` 里的 Self-Attention 用于跨帧几何聚合。
   - 单图 GMAE 中 `camera_tokens` 被 `unsqueeze(1)` 变成 `[B, 1, 384]`（$N = 1$）。对序列长度 1 做 Attention 时，$\text{softmax}(q k^\top / \sqrt{d}) \equiv [1.0]$ 恒为标量 1，4 层 `CameraTransformerBlock` 的 `q`、`k` 投影完全退化为空转；4 轮迭代只是把同一个静态特征向量反复喂进 MLP，**无法依据当前焦距/主点假设重新检索图像不同区域的透视线索**。
3. **解码器对相机“失明”（Blind Decoding）引发 S3Hard rFID 飙升**（`paper_exact_gmae.py:1007-1029`）
   - 当前先跑完 8 层 `self.decoder` 生成 512 个 3D 高斯，事后才预测相机并只在 `rasterize()` 里乘变换矩阵。解码器生成高斯时根本不知道相机视场与主点位置；叠加 S3Hard 硬商空间后高斯失去尺度补偿自由度，50K rFID 恶化至 `87.64–95.87`。
4. **相机自由度与训练初期稳定性不足**
   - 缺少物理 FoV 边界与向 Pitch/Roll/SE(3) 旋转扩展的统一解析折入；训练早期随机初始化的预测相机直接参与 `xview` 渲染，缺乏渐进式 Scheduled Sampling 与异常值软截断保护。

---

## 二、`/personal_fast_storage/GMAE/refcode` 9 个开源代码库深度审计

逐仓查阅源码后，剔除仅适用于多视角有监督 NVS 的重型组件（如 DPT 像素级 65,536 高斯、冻结深度/匹配教师网络），提炼出对单图 ViT-B GMAE 具有直接工程迁移价值的设计清单：

| 参考项目 | 审读核心源码与行号 | 可直接迁移的核心机制 | 迁移目标与优先级 |
| :--- | :--- | :--- | :--- |
| **`GaussianDiT`** | `vae/model.py:195-288`<br>`vae/attention.py:230-280`<br>`vae/loss.py:219-250` | 1. **层级锚点 + 有界残差坐标**：`means = center + size * (rel + 0.25 * tanh(delta))`；<br>2. **负偏置不透明度初始化**：`sigmoid(raw - 2.0) * active`，防止冗余槽位抢占画面；<br>3. **条件槽位与掩码注意力（`SlotLayer`）**；<br>4. **MM-DiT 双流 `JointLayer`**（独立 QKV/FFN 权重隔离）。 | **方向一（核心）**：层级锚点残差 + 负偏置不透明度；<br>**方向二（辅助）**：双流权重隔离。 |
| **`AnySplat`** | `encoder/anysplat.py:289-326, 460-531`<br>`loss/loss_lod.py:26-64` | 1. **置信度加权可微体素融合（`voxelizaton_with_fusion`）**：按 3D 体素网格对候选高斯做 `scatter_max` + softmax 权重 + `scatter_add` 合并，自然按几何复杂度决定数量；<br>2. **多层级 LOD 渲染监督（`LossLOD`）**：对不同粗细子集同步监督，强制粗到细嵌套；<br>3. **不透明度阈值 + 比例保底剪枝（`gs_prune`）**。 | **方向一（核心）**：Matryoshka/LOD 多前缀监督 + 3D 可微体素融合备选路线。 |
| **`YoNoSplat`** | `decoder/prune.py:6-68`<br>`loss/loss_opacity.py`<br>`backbone/backbone_local_global.py:110-217`<br>`encoder/encoder_yonosplat.py:100-133, 253-267`<br>`layers/camera_head.py:74-93` | 1. **不透明度排序 Top-K + 推理期硬阈值裁剪（`prune_gaussians`）**；<br>2. **5 个可学习 `register_token`（`std=1e-6`）**；<br>3. **零初始化内参射线嵌入注入解码器（`intrinsics_embed_layer` 零初始化）**；<br>4. **Scheduled Sampling 相机混合（`gt_pose_sampling_decay`）**：早期混用精确几何相机，平稳过渡到纯自预测相机；<br>5. **9D SVD 正交化旋转矩阵**。 | **方向一（重要）**：推理期硬裁剪；<br>**方向二（核心）**：零初始化射线注入 + Register Tokens + Scheduled Sampling。 |
| **`VGGT`** | `models/aggregator.py:128-140, 216-233`<br>`heads/camera_head.py:19-149`<br>`utils/pose_enc.py:11-124` | 1. **专用 `camera_token` + 4 个 `register_token`（`std=1e-6`）**，彻底不复用语义 CLS；<br>2. **物理有界 FoV 相机编码（`absT_quaR_FoV`）**：用 $f = \frac{W/2}{\tan(\text{FoV}/2)}$ 替代无界焦距；<br>3. **AdaLN-Zero 迭代相机精修与多迭代深度监督**。 | **方向二（核心）**：专用相机/寄存器 token + 有界 FoV 编码。 |
| **`VicaSplat`** | `backbone/backbone_vica.py:57-335, 397-430`<br>`encoder/vicasplat.py:118-209`<br>`geometry/camera_emb.py:7-29` | 1. **双流 `MixDecoderBlock` + 零初始化 Camera AdaLN-Zero 调制**：视觉流与相机流独立 `norm/mlp`，相机流经 `AdaLNModulation`（零初始化）逐层调制视觉/高斯流；<br>2. **2 阶实球谐射线嵌入（`rsh_cart_2`）**；<br>3. **FoV 偏置物理中心初始化**。 | **方向二（核心）**：逐层 Camera AdaLN-Zero 调制彻底解决盲解码与 rFID 退化。 |
| **`SPFSplat`** | `heads/pose_head.py:22-111`<br>`loss/loss_reproj.py:26-156`<br>`misc/intrinsics_utils.py:33-109` | 1. **6D 连续旋转（单位阵偏置 `[1,0,0,0,1,0]`）+ 齐次平移头**；<br>2. **动态软截断重投影损失（`dyntanh`）**：`weight * tanh(err / weight)` 抑制极端离群样本炸梯度；<br>3. **Weiszfeld 迭代重加权最小二乘焦距估计**（用于零参数几何自洽检验）。 | **方向二（重要）**：`dyntanh` 鲁棒等变损失 + 6D 旋转扩展 + 几何自洽诊断。 |
| **`PF3plat`** | `encoder/encoder_costvolume.py:92-120` | 1. **迭代相机细化中的 `pose_cross_attn`**：每一轮更新相机假设后，用新相机嵌入调制 query 并通过 Cross-Attention 重读图像特征。 | **方向二（核心）**：修复单图 `N=1` Self-Attn 退化 Bug 的直接蓝本。 |
| **`NoPoSplat`** & **`SelfSplat`** | `NoPoSplat/.../backbone_croco.py:56-105`<br>`SelfSplat/.../encoder_self.py:190-250` | 1. 将内参条件注入位点推迟到 Decoder 侧以保护 Encoder 语义不变性；<br>2. View-A 规范坐标系与归一化射线图构造。 | **方向二（佐证）**：确认 Encoder 语义不变 / Decoder 相机条件化的分层架构边界。 |

---

## 三、方向一独立升级方案：层级块因果全可微可变高斯（`VarGMAE-PE2`）

> **独立实施前提**：保持 PE2 Pinhole 固定相机（`focal=560.0, camera_z=5.0`）、单图重建训练，直接对标 `pe2_fixed_100ep`（Cached LP `45.69%`）。  
> **新建版本目录**：`/personal_fast_storage/GMAE/versions/imagenet_pe2_vargmae_20261212/`  
> **核心模块文件**：`src/var_gmae.py`（继承 `PaperExactGMAEBase`，完整复用其 `patch_embed`、`pos_embed`、`encoder`、`rasterize`）。

### 3.1 总体架构图

```text
输入图像 img [B, 3, 224, 224] (75% 随机掩码 -> N_vis=49)
  │
  ▼ [完全保留原版 PE2 ViT-B Encoder: 12L, 768d, 12H —— 彻底删除 SpatialCrossAttentionReader!]
encoded_tokens [B, 50, 768]  ──► 下游 k-NN / LP 唯一特征接口（零空间捷径污染）
  │
  ▼ enc_to_dec: Linear(768 -> 512) + 2D sin-cos decoder_pos_embed
vis_dec [B, 50, 512]   (dec_cls [1] + dec_vis [49])
  │
  ▼ [BlockCausalDecoder: 8L, 512d, 16H, dim_head=32]
  拼接输入: [vis_dec (50) | Tier0 (64) | Tier1 (64) | Tier2 (128) | Tier3 (256)] -> L = 562
  ★ 静态块因果 SDPA 掩码:
    - vis_dec 只能 attend vis_dec
    - Tier l 只能 attend [vis_dec, Tier 0 .. Tier l]（严禁 attend Tier > l）
  │
  ▼ [AnchorResidualGaussianHead (FP32, 借鉴 GaussianDiT)]
  - Tier 0 (64) : 绝对 3D 骨架, δ_0=1.00, scale_bias= 0.0, opa_bias= 0.0, gate ≡ 1.0
  - Tier 1 (64) : 绑定 Tier 0 (1->1), δ_1=0.50, scale_bias=-0.5, opa_bias=-0.5, 可微门控 g_i
  - Tier 2 (128): 绑定 Tier 1 (1->2), δ_2=0.25, scale_bias=-1.0, opa_bias=-1.5, 可微门控 g_i
  - Tier 3 (256): 绑定 Tier 2 (1->2), δ_3=0.12, scale_bias=-1.5, opa_bias=-2.5, 可微门控 g_i
  │
  ▼ [全可微自适应数量引擎（二选一配置）]
  • 模式 V1 (主力): eff_opacities = base_opacities * gates (连续可微 / 后期 STE)
                    + Batch-Mean 预算锚定 + Matryoshka LOD 多前缀监督 + 二值化正则
  • 模式 V2 (备选): DifferentiableVoxelFusion (3D 置信度加权体素合并，零 count loss)
  │
  ▼ [PE2 Pinhole gsplat Rasterizer (f=560, z=5.0)]
  推理期按 eff_opacities > 0.01 硬裁剪 -> 每张图真实动态高斯数 K_b ∈ [64, 512]
```

---

### 3.2 逐层网络设计与代码级实现规格

#### 3.2.1 第 1 层：`BlockCausalTransformer`（替换 `PaperExactGMAEBase.decoder`）

- **网络规格**：8 层 Pre-LN Transformer，`dim=512, heads=16, dim_head=32, mlp_dim=2048, qkv_bias=True`。
- **关键改动**：在 `Attention.forward` 的 `F.scaled_dot_product_attention` 中接入静态布尔掩码 `attn_mask: [1, 1, V + K_max, V + K_max]`（PyTorch SDPA 约定 `True = 允许 attend`，`False = 屏蔽`），同时为每个高斯槽位添加层级身份嵌入 `self.tier_embed = nn.Embedding(len(tier_sizes), 512)`。
- **结构硬保证**：只前向计算前 `V + 128` 个 token 与全量计算 `V + 512` 个 token 后切片前 128 个高斯，两者数值误差 `< 1e-6`，从数学上永久将前缀漂移 `xyz_l2` 从 `0.061–0.112` 清零为 `0.0000`。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def build_block_causal_mask(
    num_visible: int,
    tier_sizes: tuple[int, ...] = (64, 64, 128, 256),
    device: torch.device | None = None,
) -> torch.Tensor:
    """构建 [1, 1, L, L] 布尔块因果掩码 (True=attend, False=mask out)。
    - 可见区 [0:V] 仅自注意，绝不读取高斯 token。
    - Tier l 仅注意 [0:V] 及 Tier 0..l，严禁注意后续 Tier。
    """
    k_total = sum(tier_sizes)
    L = num_visible + k_total
    mask = torch.zeros((L, L), dtype=torch.bool, device=device)
    mask[:num_visible, :num_visible] = True
    offset = num_visible
    for sz in tier_sizes:
        end = offset + sz
        mask[offset:end, :end] = True
        offset = end
    return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, L, L]


class MaskedAttention(nn.Module):
    def __init__(
        self,
        dim: int = 512,
        heads: int = 16,
        dim_head: int = 32,
        dropout: float = 0.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.dropout_p = float(dropout)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=qkv_bias)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        ) if not (heads == 1 and dim_head == dim) else nn.Identity()

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class BlockCausalTransformer(nn.Module):
    def __init__(
        self,
        dim: int = 512,
        depth: int = 8,
        heads: int = 16,
        dim_head: int = 32,
        mlp_dim: int = 2048,
        dropout: float = 0.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                MaskedAttention(dim, heads, dim_head, dropout, qkv_bias),
                nn.Sequential(
                    nn.LayerNorm(dim, eps=1e-6),
                    nn.Linear(dim, mlp_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(mlp_dim, dim),
                    nn.Dropout(dropout),
                ),
            ])
            for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        for attn, ff in self.layers:
            x = x + attn(x, attn_mask=attn_mask)
            x = x + ff(x)
        return self.norm(x)
```

---

#### 3.2.2 第 2 层：`AnchorResidualGaussianHead`（替换 `to_gaussians` + `decode_gaussian_params`）

- **设计要点**（借鉴 `GaussianDiT/vae/model.py:257-288`）：
  1. **树状父子锚点绑定**：
     - Tier 0 (`0..63`) 预测绝对 3D 骨架坐标；
     - Tier 1 (`64..127`) 1-to-1 绑定 Tier 0 父锚点，残差半径 $\delta_1 = 0.50$；
     - Tier 2 (`128..255`) 1-to-2 分裂绑定 Tier 1 父锚点，残差半径 $\delta_2 = 0.25$；
     - Tier 3 (`256..511`) 1-to-2 分裂绑定 Tier 2 父锚点，残差半径 $\delta_3 = 0.12$。
  2. **父锚点梯度阻尼**：`anchor = 0.2 * parent_m + 0.8 * parent_m.detach()`，防止深层海量细节槽位把粗骨架拽离物体主体轮廓。
  3. **层级负偏置初始化**：
     - `scale_bias = (0.0, -0.5, -1.0, -1.5)`（高层级天然偏小、负责边缘与高频纹理）；
     - `opa_bias = (0.0, -0.5, -1.5, -2.5)`（高层级默认近透明，只在父骨架残差大时被像素梯度唤醒）。
  4. **连续全可微存活门控 `gate_head`**：
     - 末层零初始化，配合静态偏置 `gate_bias = (+10.0, +0.8, +0.4, 0.0)`；
     - Tier 0 强制 `gates[:, :64] = 1.0` 保底；
     - 输出 `eff_opacities = base_opas * gates`，100% 端到端流经 `gsplat` 光栅化器。

```python
class AnchorResidualGaussianHead(nn.Module):
    """层级锚点残差 3D 高斯解码头 + 全可微连续存活门控。"""

    def __init__(
        self,
        decoder_dim: int = 512,
        tier_sizes: tuple[int, ...] = (64, 64, 128, 256),
        tier_offset_radii: tuple[float, ...] = (1.0, 0.50, 0.25, 0.12),
        tier_scale_bias: tuple[float, ...] = (0.0, -0.5, -1.0, -1.5),
        tier_opa_bias: tuple[float, ...] = (0.0, -0.5, -1.5, -2.5),
        tier_gate_bias: tuple[float, ...] = (10.0, 0.8, 0.4, 0.0),
        xy_bound: float = 1.0,
        quat_activation: str = "sigmoid",
        parent_grad_scale: float = 0.2,
    ):
        super().__init__()
        assert len(tier_sizes) == len(tier_offset_radii) == len(tier_scale_bias)
        assert len(tier_sizes) == len(tier_opa_bias) == len(tier_gate_bias)
        self.tier_sizes = tuple(int(s) for s in tier_sizes)
        self.num_gaussians = sum(self.tier_sizes)
        self.tier_offset_radii = tuple(float(r) for r in tier_offset_radii)
        self.xy_bound = float(xy_bound)
        self.quat_activation = str(quat_activation)
        self.parent_grad_scale = float(parent_grad_scale)

        # 14D 原始高斯参数头: means(3), quats(4), scales(3), opacity(1), colors(3)
        self.to_gaussians = nn.Linear(decoder_dim, 14)

        # 轻量全可微存活门控头 (末层严格零初始化)
        self.gate_head = nn.Sequential(
            nn.LayerNorm(decoder_dim, eps=1e-6),
            nn.Linear(decoder_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.zeros_(self.gate_head[-1].bias)

        # 注册按槽位展开的静态偏置 buffer
        scale_b, opa_b, gate_b = [], [], []
        for sz, sb, ob, gb in zip(self.tier_sizes, tier_scale_bias, tier_opa_bias, tier_gate_bias):
            scale_b.append(torch.full((sz, 3), sb, dtype=torch.float32))
            opa_b.append(torch.full((sz,), ob, dtype=torch.float32))
            gate_b.append(torch.full((sz,), gb, dtype=torch.float32))
        self.register_buffer("scale_bias", torch.cat(scale_b, dim=0), persistent=False)  # [K, 3]
        self.register_buffer("opa_bias", torch.cat(opa_b, dim=0), persistent=False)      # [K]
        self.register_buffer("gate_bias", torch.cat(gate_b, dim=0), persistent=False)    # [K]

    def forward(
        self,
        decoded_gaussians: torch.Tensor,  # [B, K_cur, 512], K_cur <= K_max
        scale_factor: float = 1.0,
        gate_temp: float = 1.0,
        hard_ste: bool = False,
        gate_threshold: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=decoded_gaussians.device.type, enabled=False):
            h = decoded_gaussians.float()
            k_cur = h.shape[1]
            raw = self.to_gaussians(h)  # [B, K_cur, 14]
            raw_m, raw_q, raw_s, raw_o, raw_c = torch.split(raw, [3, 4, 3, 1, 3], dim=-1)

            # 1) 层级锚点残差 3D 坐标（自动支持任意前缀截断 K_cur）
            means_parts = []
            offset = 0
            prev_m = None
            for idx, (sz, rad) in enumerate(zip(self.tier_sizes, self.tier_offset_radii)):
                if offset >= k_cur:
                    break
                take = min(sz, k_cur - offset)
                rm = raw_m[:, offset : offset + take]
                if idx == 0:
                    m_xy = self.xy_bound * torch.tanh(rm[..., :2] / self.xy_bound)
                    m_z = torch.tanh(rm[..., 2:3])
                    m = torch.cat((m_xy, m_z), dim=-1)
                else:
                    assert prev_m is not None
                    rep = sz // self.tier_sizes[idx - 1]
                    parent_m = prev_m.repeat_interleave(rep, dim=1)[:, :take]
                    pg = self.parent_grad_scale
                    anchor = pg * parent_m + (1.0 - pg) * parent_m.detach()
                    m = anchor + rad * torch.tanh(rm)
                means_parts.append(m)
                prev_m = m
                offset += take
            means = torch.cat(means_parts, dim=1)  # [B, K_cur, 3]

            # 2) 其余 3DGS 属性
            quats = torch.sigmoid(raw_q) if self.quat_activation == "sigmoid" else raw_q
            quats = quats / (torch.norm(quats, dim=-1, keepdim=True) + 1e-8)
            scales = float(scale_factor) * torch.sigmoid(raw_s + self.scale_bias[:k_cur])
            base_opas = torch.sigmoid(raw_o.squeeze(-1) + self.opa_bias[:k_cur])
            colors = torch.sigmoid(raw_c)

            # 3) 连续存活门控 (Tier 0 永远锁定为 1.0)
            gate_logits = (self.gate_head(h).squeeze(-1) + self.gate_bias[:k_cur]) / max(float(gate_temp), 1e-3)
            soft_gates = torch.sigmoid(gate_logits)
            t0 = min(self.tier_sizes[0], k_cur)
            if t0 > 0:
                soft_gates = torch.cat([torch.ones_like(soft_gates[:, :t0]), soft_gates[:, t0:]], dim=1)

            if hard_ste:
                hard_gates = (soft_gates > float(gate_threshold)).float()
                gates = hard_gates - soft_gates.detach() + soft_gates
            else:
                gates = soft_gates

            eff_opacities = base_opas * gates

        return dict(
            means=means,
            quats=quats,
            scales=scales,
            opacities=eff_opacities,
            base_opacities=base_opas,
            colors=colors,
            gates=gates,
            soft_gates=soft_gates,
        )
```

---

#### 3.2.3 第 3 层：全可微自适应数量损失函数（模式 V1 主力）

$$\mathcal{L}_{\text{VarGMAE}} = \mathcal{L}_{\text{recon}}^{\text{full}} + \lambda_{\text{lod}}\,\mathcal{L}_{\text{recon}}^{\text{prefix}(K_m)} + \lambda_{\text{budget}}\,\mathcal{L}_{\text{budget}}(g) + \lambda_{\text{bin}}\,\mathcal{L}_{\text{bin}}(g)$$

```python
from .sigreg import _DDPAllReduceMean  # 复用已验证的 DDP AVG-forward / Identity-backward 算子


def compute_vargmae_losses(
    model,
    gs: dict[str, torch.Tensor],
    gt_patches_f32: torch.Tensor,
    masked_indices: torch.Tensor,
    unmasked_indices: torch.Tensor,
    *,
    epoch: float,
    focal_length: float = 560.0,
    target_active_ratio: float = 0.60,   # 目标全局平均激活比例 (60% ≈ 307 球)
    lod_choices: tuple[int, ...] = (64, 128, 256),
    lod_weight: float = 0.15,
    budget_weight: float = 0.02,
    budget_warmup_epochs: float = 15.0,
    bin_weight: float = 0.005,
    bin_start_epoch: float = 20.0,
    tier0_size: int = 64,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    # 1) 全量 512 槽位 (带 eff_opacities) 主重建损失
    pred_full = model.render_view_batch(
        gs["means"], gs["quats"], gs["scales"], gs["opacities"], gs["colors"],
        focal_length=focal_length,
    )
    m_full = model.compute_patch_mse_metrics(pred_full, gt_patches_f32, masked_indices, unmasked_indices)
    loss_recon = m_full["loss"]

    # 2) Matryoshka 多前缀 LOD 监督（借鉴 AnySplat/loss_lod.py）：每步随机抽 1 个前缀切点
    k_m = int(lod_choices[int(torch.randint(0, len(lod_choices), (1,)).item())])
    pred_prefix = model.render_view_batch(
        gs["means"][:, :k_m],
        gs["quats"][:, :k_m],
        gs["scales"][:, :k_m],
        gs["opacities"][:, :k_m],
        gs["colors"][:, :k_m],
        focal_length=focal_length,
    )
    m_prefix = model.compute_patch_mse_metrics(pred_prefix, gt_patches_f32, masked_indices, unmasked_indices)
    loss_lod = m_prefix["loss"]

    # 3) Batch-Mean 预算锚定：仅约束跨卡全局均值，允许简单图(80~160)与复杂图(450~512)按像素误差自由重分配
    per_img_ratio = gs["gates"].mean(dim=-1)          # [B]
    global_mean_ratio = _DDPAllReduceMean.apply(per_img_ratio.mean())
    loss_budget = F.smooth_l1_loss(
        global_mean_ratio,
        torch.full_like(global_mean_ratio, float(target_active_ratio)),
        beta=0.05,
    )
    w_budget = float(budget_weight) * min(max(epoch / max(budget_warmup_epochs, 1e-6), 0.0), 1.0)

    # 4) 二值化熵惩罚（仅作用于 Tier 1..3）：推动门控逼近 {0, 1}，保证推理期硬裁剪无损
    tail_g = gs["soft_gates"][:, tier0_size:]
    loss_bin = (4.0 * tail_g * (1.0 - tail_g)).mean()
    w_bin = float(bin_weight) if epoch >= bin_start_epoch else 0.0

    total = loss_recon + float(lod_weight) * loss_lod + w_budget * loss_budget + w_bin * loss_bin
    aux = dict(
        loss_recon=loss_recon.detach(),
        loss_lod=loss_lod.detach(),
        loss_budget=loss_budget.detach(),
        loss_bin=loss_bin.detach(),
        active_k_mean=gs["gates"].sum(dim=-1).mean().detach(),
        active_k_std=gs["gates"].sum(dim=-1).std().detach(),
        hard_active_k_mean=(gs["opacities"] > 0.01).float().sum(dim=-1).mean().detach(),
    )
    return total, aux
```

- **温度退火与推理硬裁剪约定**：
  - 门控温度 `gate_temp` 从 ep 0–20 保持 `1.0`，ep 20–80 余弦退火至 `0.25`，ep 80–100 开启 `hard_ste=True`。
  - **推理期物理可变数量输出**（借鉴 `YoNoSplat/src/model/decoder/prune.py:20-40`）：对单图按 `mask = eff_opacities[b] > 0.01`（若需保底则至少保留 Tier 0 的 64 球）直接索引切片后送入 `gsplat`，每张图真实渲染数量 $K_b \in [64, 512]$ 随场景复杂度自适应变化。

---

#### 3.2.4 可选纯几何变体（模式 V2）：`DifferentiableVoxelFusion`（借鉴 `AnySplat`）

若希望完全不引入 `budget_loss` / `gate_head`，可直接挂接在 `AnchorResidualGaussianHead` 输出端，用 3D 体素网格对重叠冗余高斯做置信度加权可微合并（纯 PyTorch，无需外部 `torch_scatter` 依赖）：

```python
class DifferentiableVoxelFusion(nn.Module):
    """借鉴 AnySplat/anysplat.py:289-326 的 3D 置信度加权可微体素融合层。"""

    def __init__(self, voxel_size: float = 0.04, conf_beta: float = 5.0):
        super().__init__()
        self.voxel_size = float(voxel_size)
        self.conf_beta = float(conf_beta)

    @staticmethod
    def _pack3(ijk: torch.Tensor) -> torch.Tensor:
        c = ijk.long() + (1 << 19)
        return (c[..., 0] << 40) | (c[..., 1] << 20) | c[..., 2]

    def fuse_single(
        self,
        means: torch.Tensor,      # [N, 3]
        quats: torch.Tensor,      # [N, 4]
        scales: torch.Tensor,     # [N, 3]
        opacities: torch.Tensor,  # [N]
        colors: torch.Tensor,     # [N, 3]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = means.device
        ijk = torch.floor(means.detach() / self.voxel_size).long()
        keys = self._pack3(ijk)
        uniq, inv = torch.unique(keys, return_inverse=True)
        m = uniq.numel()

        # 体素内稳定 softmax 权重 (由不透明度决定置信度)
        scores = self.conf_beta * opacities
        max_s = torch.full((m,), -1e9, device=device, dtype=scores.dtype)
        max_s.scatter_reduce_(0, inv, scores, reduce="amax", include_self=True)
        exp_s = torch.exp(scores - max_s[inv])
        sum_exp = torch.zeros((m,), device=device, dtype=scores.dtype).index_add_(0, inv, exp_s)
        w = exp_s / (sum_exp[inv] + 1e-8)  # [N]

        # 1) 均值与颜色加权融合
        w3 = w.unsqueeze(-1)
        f_means = torch.zeros((m, 3), device=device, dtype=means.dtype).index_add_(0, inv, means * w3)
        f_colors = torch.zeros((m, 3), device=device, dtype=colors.dtype).index_add_(0, inv, colors * w3)

        # 2) 二阶矩守恒尺度融合: sqrt(sum w_i (s_i^2 + (mu_i - mu_c)^2))
        var_term = scales.square() + (means - f_means[inv]).square()
        f_scales = torch.zeros((m, 3), device=device, dtype=scales.dtype).index_add_(0, inv, var_term * w3)
        f_scales = (f_scales + 1e-8).sqrt()

        # 3) 主四元数选取（取体素内不透明度最高者的四元数，避免 q/-q 反号平均退化）
        order = torch.argsort(opacities.detach(), descending=True)
        inv_sorted = inv[order]
        # 保留每个体素排序后的第一个索引
        first_idx = torch.full((m,), order.shape[0], device=device, dtype=torch.long)
        pos = torch.arange(order.shape[0], device=device, dtype=torch.long)
        first_idx.scatter_reduce_(0, inv_sorted, pos, reduce="amin", include_self=True)
        dom_idx = order[first_idx]
        f_quats = quats[dom_idx]

        # 4) 概率并集不透明度: 1 - prod(1 - alpha_i)
        log_trans = torch.log((1.0 - opacities).clamp_min(1e-6))
        sum_log_trans = torch.zeros((m,), device=device, dtype=opacities.dtype).index_add_(0, inv, log_trans)
        f_opas = (1.0 - torch.exp(sum_log_trans)).clamp(0.0, 1.0)
        return f_means, f_quats, f_scales, f_opas, f_colors
```

---

## 四、方向二独立升级方案：解耦双流相机条件化 GMAE（`CamDecouple-GMAE`）

> **独立实施前提**：固定 512 个 3D 高斯，基于 PE2 Pinhole + `s1_fix` 共享光度双裁剪，直接对标 `s1fix_fixed_100ep`（49.28% LP / 35.01% VOC21 / rFID 49.52）与 `lewm_head_100ep` / `lewm_token_100ep`。  
> **新建版本目录**：`/personal_fast_storage/GMAE/versions/imagenet_pe2_camdecouple_20261212/`  
> **核心模块文件**：`src/cam_decouple_gmae.py`。

### 4.1 总体架构图

```text
双裁剪视图 (I_A, I_B) + crop_meta (α, β_x, β_y)  [共享光度增强]
  │
  ▼ [两段式 ViT-B Encoder (12L, 768d, 12H)]
  ├─ Layers 0..7 (前 8 层): 100% 原版 PE2 ViT-B，仅处理 x_sem = [CLS, vis_1..vis_49] (50 tokens)
  │    └── 缓存 L8 可见特征 h_l8_vis [B, 49, 768]
  │
  ├─ 第 8 层出口注入专用几何查询组 (借鉴 VGGT / YoNoSplat):
  │    x_geo = [cam_token (1) | register_tokens (4)] -> [B, 5, 768] (init std=1e-6)
  │
  └─ Layers 8..11 (后 4 层 — AsymmetricEncoderBlock 物理语义防火墙!):
       • 语义流 x_sem [B, 50, 768]: 严格仅内部自注意（绝不 attend x_geo）
       • 几何流 x_geo [B, 5, 768]:  独立 geo_norm / geo_qkv / geo_mlp (LayerScale=0.01)
                                    attend 到 [x_geo, GradScale(x_sem, γ=0.0 或 0.05)]
       ★ 彻底终结相机梯度对 CLS / Patch 语义空间的低秩挤压!
  │
  ├───────────────────────┬───────────────────────────────────────────────┐
  ▼ [纯语义表征输出]       ▼ [IterativeCrossAttnCameraHead]                 ▼ [解码器入口]
  CLS + Mean (768d)       (修复 N=1 Self-Attn 退化 Bug!)                   enc_to_dec(x_sem) [B, 50, 512]
  (下游评测唯一接口)       ├─ 输入: x_geo [B,5,768] + 多层视觉上下文       + Zero-Init 2阶球谐射线嵌入
                           │        concat(L8_vis, L12_vis) + 2D坐标        RayConditionedPatchEmbed(c_cond)
                           ├─ 3 轮迭代: AdaLN-Zero -> 5-token Self-Attn            │
                           │            -> Cross-Attn 重读视觉透视线索             ▼
                           ├─ 有界 FoV + 主点 (+ 可选 Pitch/Roll/6D Rot)  [CameraModulatedDecoder (8L, 512d)]
                           └─ 输出 [pred^(1), pred^(2), pred^(3)]         每层由 cam_cond 经 Zero-Init AdaLN
                                                                          调制 512 高斯 (借鉴 VicaSplat)
                                                                                   │
                                                                                   ▼
                                                                          512 高斯 + 轻量 SoftCanon
                                                                                   │
                                                                                   ▼
                                                                          Scheduled-Sampling 双裁剪光栅化
```

---

### 4.2 逐层网络设计与代码级实现规格

#### 4.2.1 第 1 层：`GradScale` + `AsymmetricEncoderBlock`（Encoder 第 8–11 层物理防火墙）

- **前 8 层（Layers `0..7`）**：与原版 `PaperExactGMAEBase.encoder` 100% 相同，无新增参数、零改动。
- **后 4 层（Layers `8..11`）**：引入独立几何查询 `[cam_token (1), register_tokens (4)]`（共 5 个 token，借鉴 `VGGT/aggregator.py:130-138` 与 `YoNoSplat/backbone_local_global.py:112-115`，`std=1e-6` 初始化）。
- **单向信息流与可控梯度阻尼**：
  - 语义流 `x_sem` 只做内部自注意，对 `x_geo` 完全不可见；
  - 几何流 `x_geo` 读取经 `grad_scale(k_sem, gamma)` 与 `grad_scale(v_sem, gamma)` 阻尼后的语义键值：
    - `gamma = 0.0`（B1 纯防火墙模式）：100% 切断相机/几何损失向编码器主干的回传，保底 CLS 有效秩与 `s1fix_fixed` 持平；
    - `gamma = 0.05`（B2 温和反哺模式）：允许极轻量（5%）的几何梯度温和校准高层特征，同时绝对不挤压 CLS。

```python
class _GradScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.scale == 0.0:
            return torch.zeros_like(grad_output), None
        return grad_output * ctx.scale, None


def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 0.0:
        return x.detach()
    if scale == 1.0:
        return x
    return _GradScaleFn.apply(x, scale)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 0.01):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init_values)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class AsymmetricEncoderBlock(nn.Module):
    """后 4 层双流非对称编码块：语义流严格隔离，几何流单向只读语义 KV。"""

    def __init__(
        self,
        dim: int = 768,
        heads: int = 12,
        mlp_ratio: float = 4.0,
        geo_mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        layer_scale_init: float = 0.01,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout_p = float(dropout)

        # ---- 1) 语义流（与 PE2 ViT-B Block 参数完全对齐）----
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.to_qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )

        # ---- 2) 独立几何/相机流（借鉴 VicaSplat/MixDecoderBlock 权重隔离）----
        self.geo_norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.geo_qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.geo_out = nn.Linear(dim, dim)
        self.geo_ls1 = LayerScale(dim, layer_scale_init)
        self.geo_norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.geo_mlp = nn.Sequential(
            nn.Linear(dim, int(dim * geo_mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * geo_mlp_ratio), dim),
        )
        self.geo_ls2 = LayerScale(dim, layer_scale_init)

    def forward(
        self,
        x_sem: torch.Tensor,           # [B, 1+N_vis, 768]
        x_geo: torch.Tensor,           # [B, 5, 768]
        geo_to_sem_grad_scale: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 语义流：严格内部自注意（绝不读取 x_geo）
        sem_h = self.norm1(x_sem)
        qs, ks, vs = self.to_qkv(sem_h).chunk(3, dim=-1)
        qs = rearrange(qs, "b n (h d) -> b h n d", h=self.heads)
        ks = rearrange(ks, "b n (h d) -> b h n d", h=self.heads)
        vs = rearrange(vs, "b n (h d) -> b h n d", h=self.heads)
        sem_attn = F.scaled_dot_product_attention(
            qs, ks, vs, dropout_p=self.dropout_p if self.training else 0.0
        )
        sem_attn = rearrange(sem_attn, "b h n d -> b n (h d)")
        x_sem = x_sem + self.to_out(sem_attn)
        x_sem = x_sem + self.mlp(self.norm2(x_sem))

        # 几何流：查询 [x_geo, GradScale(x_sem)]
        geo_h = self.geo_norm1(x_geo)
        qg, kg, vg = self.geo_qkv(geo_h).chunk(3, dim=-1)
        qg = rearrange(qg, "b n (h d) -> b h n d", h=self.heads)
        kg = rearrange(kg, "b n (h d) -> b h n d", h=self.heads)
        vg = rearrange(vg, "b n (h d) -> b h n d", h=self.heads)

        ks_vis = grad_scale(ks, geo_to_sem_grad_scale)
        vs_vis = grad_scale(vs, geo_to_sem_grad_scale)
        k_all = torch.cat([kg, ks_vis], dim=2)  # [B, H, 5 + 1 + N_vis, D]
        v_all = torch.cat([vg, vs_vis], dim=2)
        geo_attn = F.scaled_dot_product_attention(
            qg, k_all, v_all, dropout_p=self.dropout_p if self.training else 0.0
        )
        geo_attn = rearrange(geo_attn, "b h n d -> b n (h d)")
        x_geo = x_geo + self.geo_ls1(self.geo_out(geo_attn))
        x_geo = x_geo + self.geo_ls2(self.geo_mlp(self.geo_norm2(x_geo)))
        return x_sem, x_geo
```

---

#### 4.2.2 第 2 层：`IterativeCrossAttnCameraHead`（彻底修复单图 `N=1` Self-Attn 退化 Bug）

- **对比旧版 `CameraPoseRefinementHead` 的 3 项实质升级**：
  1. **修复 $N=1$ 退化**：输入 5 个几何查询（1 个 `cam_token` + 4 个 `register_tokens`），让 `self_block` 真正发挥多 token 协同作用；
  2. **迭代视觉 Cross-Attention 重查**（借鉴 `PF3plat/encoder_costvolume.py:92-120`）：每轮迭代根据上一轮的相机估计 `pred.detach()` 调制 5 个查询后，通过 `cross_block` 重新检索**带 2D 归一化坐标编码的多层视觉特征** `concat(L8_vis, L12_vis)`（`[B, N_vis, 1536]`），按新相机假设动态聚焦消失点、地平线与画面边缘裁剪线索；
  3. **多迭代全列表返回**：返回 `[pred^(1), pred^(2), pred^(3)]`，用于 VGGT 风格的渐进加权深度监督。

```python
class IterativeCrossAttnCameraHead(nn.Module):
    """修复单图 N=1 退化的迭代 Cross-Attention 相机精修头。"""

    def __init__(
        self,
        enc_dim: int = 768,
        cam_dim: int = 384,
        heads: int = 6,
        iterations: int = 3,
        num_params: int = 3,   # 3: (dfov, px, py); 5: (+pitch, roll); 9: (+6D rot, 3D t)
        layer_scale_init: float = 0.01,
    ):
        super().__init__()
        self.iterations = int(iterations)
        self.num_params = int(num_params)
        self.heads = heads
        self.head_dim = cam_dim // heads

        # 输入投影：几何查询 [B, 5, 768] 与多层视觉上下文 [B, N_vis, 1536 + 2]
        self.geo_proj = nn.Sequential(nn.LayerNorm(enc_dim, eps=1e-6), nn.Linear(enc_dim, cam_dim))
        self.ctx_proj = nn.Sequential(nn.LayerNorm(2 * enc_dim + 2, eps=1e-6), nn.Linear(2 * enc_dim + 2, cam_dim))

        # 迭代条件嵌入 + 零初始化 AdaLN-Zero
        self.empty_cam_emb = nn.Parameter(torch.zeros(1, 1, cam_dim))
        self.embed_cam = nn.Sequential(
            nn.Linear(num_params, cam_dim),
            nn.SiLU(),
            nn.Linear(cam_dim, cam_dim),
        )
        self.adaln_norm = nn.LayerNorm(cam_dim, elementwise_affine=False, eps=1e-6)
        self.adaln_mod = nn.Sequential(nn.SiLU(), nn.Linear(cam_dim, 3 * cam_dim))
        nn.init.zeros_(self.adaln_mod[-1].weight)
        nn.init.zeros_(self.adaln_mod[-1].bias)

        # 权重共享的 5-token Self-Attn + Visual Cross-Attn
        self.self_norm = nn.LayerNorm(cam_dim, eps=1e-6)
        self.self_qkv = nn.Linear(cam_dim, 3 * cam_dim)
        self.self_out = nn.Linear(cam_dim, cam_dim)
        self.self_ls = LayerScale(cam_dim, layer_scale_init)

        self.cross_q_norm = nn.LayerNorm(cam_dim, eps=1e-6)
        self.cross_kv_norm = nn.LayerNorm(cam_dim, eps=1e-6)
        self.cross_q = nn.Linear(cam_dim, cam_dim)
        self.cross_kv = nn.Linear(cam_dim, 2 * cam_dim)
        self.cross_out = nn.Linear(cam_dim, cam_dim)
        self.cross_ls = LayerScale(cam_dim, layer_scale_init)

        self.ffn_norm = nn.LayerNorm(cam_dim, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(cam_dim, cam_dim * 4), nn.GELU(), nn.Linear(cam_dim * 4, cam_dim))
        self.ffn_ls = LayerScale(cam_dim, layer_scale_init)

        # 末层零初始化增量回归头
        self.out_norm = nn.LayerNorm(cam_dim, eps=1e-6)
        self.delta_head = nn.Sequential(
            nn.Linear(cam_dim, cam_dim // 2),
            nn.GELU(),
            nn.Linear(cam_dim // 2, num_params),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def _self_attn(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.self_qkv(self.self_norm(x)).chunk(3, dim=-1)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.self_out(rearrange(o, "b h n d -> b n (h d)"))

    def _cross_attn(self, q_in: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        q = rearrange(self.cross_q(self.cross_q_norm(q_in)), "b n (h d) -> b h n d", h=self.heads)
        k, v = self.cross_kv(self.cross_kv_norm(ctx)).chunk(2, dim=-1)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.cross_out(rearrange(o, "b h n d -> b n (h d)"))

    def forward(
        self,
        x_geo: torch.Tensor,          # [B, 5, 768]
        vis_l8: torch.Tensor,         # [B, N_vis, 768] (已过 grad_scale)
        vis_l12: torch.Tensor,        # [B, N_vis, 768] (已过 grad_scale)
        vis_xy_norm: torch.Tensor,    # [B, N_vis, 2] ∈ [-1, 1]
    ) -> list[torch.Tensor]:
        q_base = self.geo_proj(x_geo)  # [B, 5, 384]
        ctx = self.ctx_proj(torch.cat([vis_l8, vis_l12, vis_xy_norm.to(vis_l8.dtype)], dim=-1))

        preds: list[torch.Tensor] = []
        pred: torch.Tensor | None = None
        h = q_base
        for _ in range(self.iterations):
            if pred is None:
                cond = self.empty_cam_emb.expand(h.shape[0], 1, -1).to(dtype=h.dtype)
            else:
                cond = self.embed_cam(pred.detach().to(dtype=h.dtype)).unsqueeze(1)
            shift, scale, gate = self.adaln_mod(cond).chunk(3, dim=-1)
            h_mod = self.adaln_norm(h) * (1.0 + scale) + shift
            h = h + (1.0 + gate) * self.self_ls(self._self_attn(h_mod))
            h = h + self.cross_ls(self._cross_attn(h, ctx))
            h = h + self.ffn_ls(self.ffn(self.ffn_norm(h)))
            delta = self.delta_head(self.out_norm(h[:, 0])).float()  # 仅由第 0 号 cam_token 回归
            pred = delta if pred is None else (pred + delta)
            preds.append(pred)
        return preds
```

---

#### 4.2.3 第 3 层：物理有界 FoV 相机参数化与可扩展旋转解析折入

- **Stage 1（`camera_dof_mode="fov_pp"`, 3-DoF，优先用于 ImageNet 双裁剪验证）**：
  - 借鉴 `VGGT/utils/pose_enc.py:113-114` 与 `VicaSplat/vicasplat.py:138`，将焦距表示为物理有界的视场角 $\text{FoV} \in [10^\circ, 110^\circ]$：
    $$\text{FoV} = \text{FoV}_{\min} + (\text{FoV}_{\max} - \text{FoV}_{\min}) \cdot \sigma(\text{logit}_0 + \Delta\text{logit}_{\text{fov}}), \qquad f = \frac{W / 2}{\tan(\text{FoV} / 2)}$$
  - 其中 $\text{FoV}_0 = 2\arctan\frac{W/2}{f_{\text{base}}}$（$W=224, f_{\text{base}}=560 \Rightarrow \text{FoV}_0 \approx 22.62^\circ$），$\text{logit}_0 = \log\frac{\text{FoV}_0 - \text{FoV}_{\min}}{\text{FoV}_{\max} - \text{FoV}_0}$。训练第 0 步 $\Delta\text{logit}_{\text{fov}} = 0$ 时精确输出 $f = 560.0\text{ px}$，且永不产生负焦距或发散焦距。
- **Stage 2（`camera_dof_mode="fov_pp_rot2"`, 5-DoF，向真实 3D 视点扩展）**：
  - 追加 2 维俯仰角 $\theta_x = \frac{\pi}{6}\tanh(r_x)$（Pitch $\in [-30^\circ, 30^\circ]$）与滚转角 $\theta_z = \frac{\pi}{6}\tanh(r_z)$（Roll $\in [-30^\circ, 30^\circ]$），构造 $R_{\text{cam}} = R_z(\theta_z) R_x(\theta_x) \in SO(3)$；在 `rasterize()` 中解析折入高斯中心与协方差：
    - `means_rot = torch.einsum("bij,bnj->bni", R_cam, means_f)`
    - `rs = torch.einsum("bij,bnjk->bnik", R_cam, quat_to_rotmat(quats_f) * scales_f.unsqueeze(-2))`
    - 继续保持 `gsplat` 的 `viewmat = I_4`（`requires_grad=False`），彻底规避 `gsplat 1.5.3` 的 CUDA warp-divergence 反向崩溃。
- **Stage 3（`camera_dof_mode="full_se3"`, 9-DoF，多视角/视频预留）**：采用 `SPFSplat/pose_head.py:61-70` 的 6D 连续旋转（单位阵偏置 `[1,0,0,0,1,0]` + Gram-Schmidt 正交化）+ 3D 平移。

```python
import math


def decode_bounded_fov_camera(
    raw_cam: torch.Tensor,          # [B, 3] or [B, 5]
    base_focal: float = 560.0,
    image_width: int = 224,
    fov_min_deg: float = 10.0,
    fov_max_deg: float = 110.0,
    max_shift: float = 1.0,
) -> dict[str, torch.Tensor]:
    """将零初始化 raw_cam 映射为物理有界相机参数，同时输出等价的 log_f 供等变/SIGReg 使用。"""
    raw = raw_cam.float()
    fov_min = math.radians(fov_min_deg)
    fov_max = math.radians(fov_max_deg)
    fov0 = 2.0 * math.atan((image_width / 2.0) / float(base_focal))
    p0 = (fov0 - fov_min) / (fov_max - fov_min)
    logit0 = math.log(p0 / (1.0 - p0))

    fov = fov_min + (fov_max - fov_min) * torch.sigmoid(logit0 + raw[:, 0])
    focal = (image_width / 2.0) / torch.tan(0.5 * fov).clamp_min(1e-4)
    log_f_delta = torch.log(focal / float(base_focal))

    px = max_shift * torch.tanh(raw[:, 1] / max_shift) if max_shift > 0 else raw[:, 1]
    py = max_shift * torch.tanh(raw[:, 2] / max_shift) if max_shift > 0 else raw[:, 2]

    out = dict(
        focal=focal,
        fov=fov,
        cameras=torch.stack([focal, px, py], dim=-1),          # [B, 3] 供 rasterize
        effective=torch.stack([log_f_delta, px, py], dim=-1),  # [B, 3] 供 equiv & SIGReg
    )
    if raw.shape[-1] >= 5:
        pitch = (math.pi / 6.0) * torch.tanh(raw[:, 3])
        roll = (math.pi / 6.0) * torch.tanh(raw[:, 4])
        cp, sp = pitch.cos(), pitch.sin()
        cr, sr = roll.cos(), roll.sin()
        zero, one = torch.zeros_like(cp), torch.ones_like(cp)
        rx = torch.stack([
            torch.stack([one, zero, zero], -1),
            torch.stack([zero, cp, -sp], -1),
            torch.stack([zero, sp, cp], -1),
        ], -2)
        rz = torch.stack([
            torch.stack([cr, -sr, zero], -1),
            torch.stack([sr, cr, zero], -1),
            torch.stack([zero, zero, one], -1),
        ], -2)
        out["rotmat"] = torch.matmul(rz, rx)  # [B, 3, 3]
    return out
```

---

#### 4.2.4 第 4 层：`RayConditionedPatchEmbed` + `CameraModulatedDecoder`（打破盲解码，挽救 rFID）

- **前向顺序关键变化**：先跑 `IterativeCrossAttnCameraHead` 得到 `c_pred`，再将解码条件相机 `c_cond`（训练前 20 ep 经 Scheduled Sampling 与精确几何相机混合，验证/测试 100% 用 `c_pred`）同时注入两处：
  1. **入口射线嵌入（借鉴 `YoNoSplat/backbone_local_global.py:123-133` + `VicaSplat/geometry/camera_emb.py`）**：计算每个可见 patch 的 2 阶实球谐相机射线方向（9 维），经**严格零初始化**的 `Linear(9, 512)` 加到 `dec_vis` 上；
  2. **逐层 Camera AdaLN-Zero 调制（借鉴 `VicaSplat/backbone_vica.py:194-335`）**：8 层 `CameraModulatedDecoderBlock` 每层由 `cam_cond`（`[B, 1, 512]`）生成 6 路零初始化调制系数 `(s_sa, b_sa, g_sa, s_mlp, b_mlp, g_mlp)`，逐层告知 512 个高斯当前的视场与主点偏移。
- **零扰动初始化保证**：训练第 0 步射线线性层与全部 `cam_mod` 末层权重偏置均为 0，整个 Decoder 严格退化为原版 PE2 Decoder，确保冷启动平稳收敛。

```python
class RayConditionedPatchEmbed(nn.Module):
    """零初始化 2 阶球谐相机射线嵌入（9D -> 512D），注入可见 Decoder Patch。"""

    def __init__(self, decoder_dim: int = 512):
        super().__init__()
        self.proj = nn.Linear(9, decoder_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @staticmethod
    def _sh2(d: torch.Tensor) -> torch.Tensor:
        x, y, z = d.unbind(-1)
        return torch.stack([
            torch.ones_like(x),
            x, y, z,
            x * y, y * z, 3.0 * z * z - 1.0, x * z, x * x - y * y,
        ], dim=-1)  # [B, N_vis, 9]

    def forward(
        self,
        vis_xy_px: torch.Tensor,    # [B, N_vis, 2], 像素中心坐标 (u, v)
        cameras: torch.Tensor,      # [B, 3]: (focal, px_norm, py_norm)
        image_size: tuple[int, int] = (224, 224),
    ) -> torch.Tensor:
        h, w = image_size
        focal, px, py = cameras.float().unbind(-1)  # [B]
        cx = (w * 0.5) + px * (w * 0.5)
        cy = (h * 0.5) + py * (h * 0.5)
        rx = (vis_xy_px[..., 0] - cx[:, None]) / focal[:, None].clamp_min(1.0)
        ry = (vis_xy_px[..., 1] - cy[:, None]) / focal[:, None].clamp_min(1.0)
        rz = torch.ones_like(rx)
        rays = F.normalize(torch.stack([rx, ry, rz], dim=-1), dim=-1, eps=1e-6)
        return self.proj(self._sh2(rays))


class CameraModulatedDecoderBlock(nn.Module):
    """带零初始化 Camera AdaLN-Zero 调制的解码层；预留 attn_mask 供后续零冲突融合方向一。"""

    def __init__(
        self,
        dim: int = 512,
        heads: int = 16,
        dim_head: int = 32,
        mlp_dim: int = 2048,
        dropout: float = 0.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        self.heads = heads
        self.dropout_p = float(dropout)
        inner_dim = heads * dim_head

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=qkv_bias)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

        # 6 路零初始化 AdaLN-Zero: (s_sa, b_sa, g_sa, s_mlp, b_mlp, g_mlp)
        self.cam_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.cam_mod[-1].weight)
        nn.init.zeros_(self.cam_mod[-1].bias)

    def forward(
        self,
        x: torch.Tensor,                  # [B, V + K, 512]
        cam_cond: torch.Tensor,           # [B, 1, 512]
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        s_sa, b_sa, g_sa, s_mlp, b_mlp, g_mlp = self.cam_mod(cam_cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + s_sa) + b_sa
        q, k, v = self.to_qkv(h).chunk(3, dim=-1)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0
        )
        attn_out = self.to_out(rearrange(attn_out, "b h n d -> b n (h d)"))
        x = x + (1.0 + g_sa) * attn_out

        h2 = self.norm2(x) * (1.0 + s_mlp) + b_mlp
        x = x + (1.0 + g_mlp) * self.mlp(h2)
        return x
```

---

#### 4.2.5 第 5 层：双裁剪训练动力学与损失函数升级

$$\mathcal{L}_{\text{CamDecouple}} = \mathcal{L}_{\text{recon}} + 0.10\,\mathcal{L}_{\text{xview}}(\text{detach\_gauss},\, \text{sched\_cam}) + 0.05\sum_{t=1}^{3} \tilde{w}_t\,\mathcal{L}_{\text{equiv}}^{\text{dyntanh}}(c^{(t)}) + 0.02\,\text{SIGReg}\!\left(\frac{c_{\text{all}}^{(3)}}{\sigma_{\text{cam}}}\right) + \mathcal{L}_{\text{soft\_canon}}$$

1. **相机 Scheduled Sampling（借鉴 `YoNoSplat/encoder_yonosplat.py:254-262`）**：
   - 前 20 个 epoch 令概率 $\epsilon(e) = \max\big(0.0,\; 0.8 \cdot (1 - e / 20)\big)$；
   - 训练中对视角 B 构造精确相对目标相机 $c_B^{\text{oracle}} = \big(f_A^{\text{sg}} \cdot \alpha_{A\to B},\; \alpha_{A\to B}\,p_{x,A}^{\text{sg}} + \beta_{x,A\to B},\; \alpha_{A\to B}\,p_{y,A}^{\text{sg}} + \beta_{y,A\to B}\big)$；
   - 以概率 $\epsilon(e)$ 用 $c_B^{\text{oracle}}$ 喂入视角 B 的解码条件与参考渲染，避免前 20 轮随机预测相机毒化解码器和 3D 高斯；ep 20 后 $\epsilon=0$，100% 切回纯自预测相机。
2. **多迭代 `dyntanh` 鲁棒等变损失（借鉴 `VGGT` + `SPFSplat/loss_reproj.py:26-41`）**：
   - 3 轮迭代权重 $\tilde{w} = [0.25, 0.50, 1.00] / 1.75$；
   - 对每个迭代的焦距与主点残差 $r$ 施加软截断 $\tau\tanh(|r|/\tau)$（$\tau = 0.5$），消除极端重叠边缘裁剪对引起的梯度尖刺。
3. **保留位点 1 `SIGReg(c / σ)`**：$\lambda = 0.02$，$\sigma_{\text{cam}} = [0.20, 0.15, 0.15]$，64 切片，继续锁死焦距均值与方差零漂移。
4. **轻量 `SoftCanon` 替代 S3Hard**：默认开启 `canonical_mode="soft"`（`center_w=0.02, spread_w=0.02, scale_w=0.01, svar_w=0.002`），保住 VOC 前景聚焦能力的同时不破坏 50K rFID。

---

## 五、两阶段独立验证、公平消融矩阵与无缝融合方案

### 5.1 阶段 1：双轨道独立验证实验表（每组 100ep，1×8 A100 约 14–16h）

#### 轨道 A：方向一独立验证（固定 PE2 Pinhole 相机，单图，对标 `pe2_fixed_100ep` 45.69% LP）

| 实验 ID | 改动配置 | 核心验证问题 | 硬性 Pass Gate |
| :--- | :--- | :--- | :--- |
| **A1（结构归因）** | `BlockCausalDecoder` + `AnchorResidualGaussianHead`（固定全开 512 球，无门控/无预算损失） | 验证块因果 + 锚点残差本身是否零损语义、零前缀漂移 | 100ep LP $\ge$ **45.5%**；`xyz_l2_drift == 0.0000`；50K rFID $\le$ **52** |
| **A2（主力方案）** | A1 + `AdaptiveGate` + `BatchBudget(0.60)` + `MatryoshkaLOD(64/128/256)` + `L_bin` | 验证全可微自适应数量在均值 ~307 球下追平固定 512 球并实现复杂度自适应分配 | 100ep LP $\ge$ **45.5%**；50K rFID $\le$ **52**；简单/复杂图 $K$ 跨度 $\ge$ **2.5×**；硬裁剪 MSE 增量 `< 3e-4` |
| **A3（几何备选）** | A1 + `DifferentiableVoxelFusion(v=0.04)`（零 count loss） | 验证纯 3D 体素合并能否零超参实现高质量动态高斯数量 | 对比 A2 的 rFID、LP 与推理吞吐 |

#### 轨道 B：方向二独立验证（固定 512 球，PE2 + `s1_fix` 双裁剪，对标 `s1fix_fixed_100ep` 49.28% LP / 35.01% VOC21）

| 实验 ID | 改动配置 | 核心验证问题 | 硬性 Pass Gate |
| :--- | :--- | :--- | :--- |
| **B1（防火墙归因）** | `AsymmetricEncoderBlock(split=8, γ=0.0)` + `IterativeCrossAttnCameraHead(3 iter)` + `FoV` + `SIGReg(c)`（暂不加 Decoder 调制） | 验证“语义防火墙 + 修复 N=1 退化”能否直接把 LP 从 44.15% 拉回 48.5%+、VOC21 拉回 34%+ | **100ep LP $\ge$ 48.5%**；**VOC21 $\ge$ 34.0%**；**CLS 有效秩 $\ge$ 28**；`cf_delta > +0.03`；`focal_mae < 0.055` |
| **B2（主力方案）** | B1（`γ=0.05`）+ `CameraModulatedDecoderBlock` + `RayConditionedPatchEmbed` + `ScheduledSampling(20ep)` + `SoftCanon` | 验证 Camera-Aware Decoder 是否在保住高语义的同时把 rFID 压回 50 左右并进一步提升几何精度 | **100ep LP $\ge$ 48.8%**；**VOC21 $\ge$ 34.5%**；**50K rFID $\le$ 55**；`focal_mae < 0.048`；`shift_mae < 10 px` |
| **B3（扩展 5-DoF）** | B2 + `camera_dof_mode="fov_pp_rot2"`（FoV + pp + Pitch/Roll） | 验证向真实 3D 视点旋转扩展后的几何一致性与表征稳定性 | 合成旋转/俯仰误差显著优于零旋转基线，且 LP/rFID 无退化 |

---

### 5.2 阶段 2：双方向零冲突融合（`VarCam-GMAE`）

待轨道 A（如 A2）与轨道 B（如 B2）各自通过 100ep Pass Gate 后，两套模块在架构上完全正交，按如下 4 行接线直接合并：

1. **Encoder**：直接使用轨道 B 的 `AsymmetricEncoderBlock`（L0–7 共享 PE2 ViT-B，L8–11 语义流与 `[CAM, REG]` 防火墙隔离）。
2. **Camera**：直接使用轨道 B 的 `IterativeCrossAttnCameraHead` + `decode_bounded_fov_camera` + `SIGReg(c)`。
3. **Decoder**：使用轨道 B 的 `CameraModulatedDecoderBlock`，在其 `forward(x, cam_cond, attn_mask=block_causal_mask)` 中直接传入轨道 A 的静态块因果掩码；出口接轨道 A 的 `AnchorResidualGaussianHead`。
4. **渲染与损失**：主视角（View A/B 自重建）叠加轨道 A 的 `BatchBudget + MatryoshkaLOD`（仅在 View A 跑随机前缀渲染，省一半算力）；跨视角 `xview` 沿用全量有效门控高斯 + `xview_detach_gaussians=True` + `ScheduledSampling`。

---

### 5.3 上线前必跑的 5 项最小单元测试（CPU / 单卡 1 分钟完成）

在向 Zenith 提交任何 1×8 训练任务前，必须先用 `pytest` 全部跑通以下 5 项契约单测：

```python
# tests/test_upgrade_contracts.py 核心断言清单

# 1. 块因果零前缀漂移测试（方向一硬契约）
# 分别运行前 K ∈ {64, 128, 256} 个高斯与全量 512 个高斯，断言：
#   (out_full["means"][:, :K] - out_trunc["means"]).abs().max() < 1e-5

# 2. 语义防火墙零梯度泄漏测试（方向二硬契约）
# 设 geo_to_sem_grad_scale = 0.0，仅对 (equiv_loss + cam_sigreg) 执行 backward()，断言：
#   model.cls_token.grad is None or model.cls_token.grad.abs().max() == 0.0
#   all(p.grad is None or p.grad.abs().max() == 0.0 for p in model.encoder_layers[:8].parameters())

# 3. 相机头非退化 Cross-Attention 测试（验证已修复 N=1 Bug）
# 扰动 vis_l8 / vis_l12 任意 patch token，断言：
#   (pred_perturbed[-1] - pred_orig[-1]).abs().max() > 1e-4
#   cam_head.cross_q.weight.grad.abs().max() > 0.0

# 4. 零初始化 PE2 严格等价测试
# 第 0 步初始化完成后，断言：
#   (cam["focal"] - 560.0).abs().max() < 1e-3
#   cam["effective"].abs().max() < 1e-5
#   ray_embed(vis_xy, cam["cameras"]).abs().max() == 0.0

# 5. DDP 全参数激活与 SIGReg 梯度契约测试
# 在 DDP(find_unused_parameters=False) 下执行 2 步 forward + backward，断言无 unused param 报错，
# 且 _DDPAllReduceMean 的梯度大小与单卡等效大 batch 一致（无 1/W 双除）。
```

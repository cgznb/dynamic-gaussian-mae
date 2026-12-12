# GMAE 两方向升级计划（代码级）

**编写日期**：2026-12-12
**代码基准**：`src/gmae.py`、`src/intensity_gmae.py`、`src/spatial_gmae.py`、`src/spatial_reader.py`、`src/gmae_camera.py`；主线实验包 `versions/imagenet_paper_exact_v2_cam_symbreak_20261203/`（下称 **v2-symbreak**）与 `versions/imagenet_count_only_camera_ddp_20261202/`（下称 **count-v2**）
**证据来源**：`paper/training_reports/20261205_all_imagenet_audit/REPORT_ZH.md`、`20261205_count_instability/REPORT_ZH.md`、`20261205_symbreak_instability/REPORT_ZH.md`、`20261202_imagenet1k_camera_full_analysis/REPORT_ZH.md`、`20261203_imagenet1k_camera_result_analysis/REPORT_ZH.md`
**参考实现**：`refcode/{AnySplat,YoNoSplat,NoPoSplat,SPFSplat,SelfSplat,PF3plat,VicaSplat,VGGT}`

> 本文所有"预期""假设"都显式标注。已由实验证实的事实单独列出，不与推测混写。

---

## 0. 结论摘要与执行顺序

### 0.1 一句话结论

- **方向一（可变数量）**：当前方案的失败不是调参问题。REINFORCE + 离散 Poisson 在这类任务上信噪比过低，且 7 个参考实现**没有一个**学 per-image 数量。应当改为**连续密度场 + 退火二值化 + 阈值控制器**：数量在推理时由阈值决定，训练全程可微。**【E0.1 实验已验证】count-only 比固定 512 naive 截断到同等数量好 9 倍，方向一有实质价值；但截断曲线极陡（K=448 劣化 17%，K=384 劣化 77%），需重构高斯空间分布策略，而不只是减少数量。**
- **方向二（相机）**：单视图 + 纯渲染 MSE 下，焦距存在**精确的一维零空间**（尺度-焦距规范对称）。**【E0.3 实验已验证】S1（无规范化）零空间漂移比值=0.19，确认；S13（soft canon）比值=1.09，soft canon 已打破零空间，focal 在获取真实信号。** 因此 hard canon 不是优先项；S13 的问题是两视图使用独立光度增强（`randaug_mode=photometric`），导致交叉重建损失有颜色不一致噪声。最高优先修复：将 `--dual-crop-randaug` 改为 `photometric_shared`，重新提交 S13 实验。

### 0.2 优先级

| 顺序 | 任务 | 成本 | 状态 | 结论 |
|---|---|---|---|---|
| ~~P0~~ | ~~E0.1 固定 512 K-截断 Pareto 曲线~~ | 零训练 | ✅ 完成 | count-only 比截断好 9×，方向一有价值 |
| ~~P0~~ | ~~E0.3 零空间漂移验证~~ | 离线统计 | ✅ 完成 | soft canon 已打破 Φ_γ；S13 问题是光度噪声 |
| **P0** | **S13-fix**：`--dual-crop-randaug photometric_shared` 重提交 | 改 1 参数 | 待做 | 单变量确认 S13 波动是否消失 |
| **P0** | E0.2 相机：`iterations=1` 短程探针 | 1 天 | 待做 | 4 次迭代是否 3/4 白费？ |
| P1 | 方向一 D1-B（密度场重构） | 2 周 | 待做 | 无 REINFORCE 能否稳定收敛 |
| P1 | 方向二 D2-A（焦距比率硬因子化）| 2 周 | 待做 | 焦距能否被唯一定标（在 S13-fix 通过后） |
| P2 | 方向二 D2-D（GeoCalib 弱监督） | 1 周 | 待做 | 绝对焦距是否可达 |
| P3 | 合并 | — | 待做 | 互不干扰性 |

**当前最高优先**：S13-fix 只改一个启动参数，成本接近零，能直接回答"S13 的波动是独立光度增强造成的吗"。E0.2 可与它并行。E0.1b（空间分层截断对照）**跳过**，E0.1 已经够用。

---

## 1. 现有实验的定量诊断

### 1.1 方向一：可变数量

#### 事实（已记录）

| run | 最后轮 | 验证平均 K | masked MSE | 同轮固定 512 |
|---|---:|---:|---:|---:|
| Count-only Fixed max1024 | 389 | 134.77 | 0.01944003 | ≈0.018716 |
| Count-only Head max1024 | 245 | 137.49 | 0.02035907 | — |
| Count-only Head max512 | 312 | 190.83 | 0.02244263（best 0.02200425 @125） | — |
| Count-only Token max1024 | 234 | 111.26 | 0.02066087 | — |

三条独立结论：

1. **数量压缩本身是有效的**：135 个高斯达到 0.0194，比 512 个的 0.0187 只差 3.9%。
2. **但机制不稳定**：Head max512 在 ep125→155 验证 MSE 上升 23.06%，同期 K 从 135.65 升到 190.61，学习率平滑、无 resume、无阶段切换。报告已排除"过拟合"和"验证随机性"。
3. **所有 count-only 谱系都没赢过固定 512**。也就是说，这套机制至今没有任何一个配置在等预算下证明优于基线。

#### 机制性缺陷（按严重程度）

**缺陷 1：REINFORCE 的信噪比不足，且没有参考先例。**

`training/train_dynamic.py:count_objective()` 中：

```python
policy_loss = ((reward - baseline.detach()) * log_probability).mean()
```

`reward` 是逐图 MSE。改变一个 batch 的总 K 从 135 到 191，MSE 变化量级约 1e-3，而 batch 内 MSE 的样本标准差约 1e-2。score-function 估计的方差 ≈ `Var(reward) · ||∇log p||²`，与 MSE 的方差成正比、与数量信号平方成反比——信噪比比路径梯度低 2 个数量级以上。这就是 ep125 之后 K 漫无目的地漂移的直接来源。

参考实现的调研结论（`refcode/` 全 7 仓 grep）：**没有任何一个 SOTA feed-forward 3DGS 用 REINFORCE 或任何离散数量采样**。它们全部是"架构固定数量 + 连续 opacity 表达重要性"。

**缺陷 2：batch 内 padding 让数量优势几乎无法兑现。**

`src/spatial_gmae.py:decode_and_render()` 与 `src/intensity_gmae.py:forward()` 都把 decoder 序列补到 `K_max = max_i K_i` 再统一做 self-attention。batch=32 时 `E[max K]` 显著高于 `E[K]`（极值统计），且 attention 是 dense 的。`docs/METHOD.md` 自己也写了"平均高斯数不能代替实际时间或显存测量"。**所以"省了 73% 高斯"在训练时几乎不成立，只有在 batch=1 推理时才成立。** 而评测时用的是 `round(E[K])`，并没有真正截断。

**缺陷 3：增加 K 会改变已有高斯的输出（非可加性）。**

`decode_and_render()` 里 `tokens = cat(observed, queries)`，一次 dense self-attention。K 从 136 变 191 时，前 136 个 query 的注意力矩阵全部改变。所以"多放几个高斯"不是加法，是**全局重参数化**。这是 K 与重建质量之间出现非单调回馈（多了反而变差）的结构性原因。

**缺陷 4：`rates → positions` 完全不可微，强度场只拿到 REINFORCE 梯度。**

`_positions_from_counts()` 用 `torch.multinomial` / `torch.repeat_interleave` 生成位置，位置本身对 `rates` 无梯度。所以强度场"决定哪里多放"这件事，**唯一的梯度来源是 score function**。而参考实现里任何"哪里放多少"的决定都走连续路径。

**缺陷 5：K=0 的白图路径。**

`intensity_gmae.py`：`prediction = torch.ones_like(image) + parameters[b].sum() * 0`。这条支路没有任何有效梯度。当 `count_cost` 把 K 压向 0 时，模型进入吸收态。

**缺陷 6：`E[K | K ≤ M]` 与 `Λ` 在 Λ 接近 M 时系统性偏离。**

`bounded_poisson_statistics()` 是对的，但训练用采样 K、验证用 `round(E[K|K≤M])`，两者在截断明显时不是同一个量。日志里 `raw_expected_count`（=Λ）与 `expected_count` 的差就是这个偏差。

### 1.2 方向二：相机参数

#### 事实（已记录）

| 方案 | 焦距 CV | 换均值相机后 MSE | 裁剪-焦距相关 r |
|---|---:|---:|---:|
| v1 Camera Head（正交，单视图） | 0.049% | +0.0179% | -0.19 |
| S3 硬规范 Head（单视图） | **0.1234%** | +0.0317% | — |
| S1 双裁剪 Head | **20.77%** | **+97.47%** | **0.9007** |
| S13 双裁剪+软规范 Head | **17.94%** | **+125.34%** | **0.9544** |

#### 精确推导：零空间在哪

v2 的 `rasterize()` 在 `pinhole` 分支（`paper_exact_gmae.py:838-881`）实际计算的是：

```
zoom   = focal / base_focal
z_cam  = means_z + camera_z            # camera_z = 5.0，常数
p_cam  = (means_x + shift_x, means_y + shift_y, z_cam / zoom)
Ks     = 常数（base_focal = 560）
```

投影后：

```
u = base_focal · p_cam_x / p_cam_z + cx
  = focal · (x + tx) / (z + c) + cx          c = camera_z
```

**定义变换** Φ_γ：

```
x → γx,  z + c → γ(z + c) 即 z → γz + (γ-1)c,  scale → γ·scale,  focal 不变
```

代入：

```
u' = f · γx / (γ(z+c)) + cx = f·x/(z+c) + cx = u
```

协方差同理（Jacobian 与 scale 同乘 γ，投影分母同除 γ）。**所以 Φ_γ 是精确不变变换，γ ∈ (0,∞) 是一整条零空间。** 等价地，把 `focal → focal/γ` 并保持场景不动，也是同一条零空间。

这解释了全部四个实验：

| 现象 | 解释 |
|---|---|
| v1 / S3 单视图，CV ≈ 0 | 零空间存在（或规范化后压成一点），**MSE 对 focal 梯度为零**，focal 停在初始化 |
| S3 硬规范 CV 0.12% | 规范化固定 `r_xy = r0`，γ 被消去 ⇒ 山谷变点 ⇒ **仍然无梯度**。规范化只消除了冗余，不产生信号 |
| S1 双裁剪 CV 20.77%，r=0.90 | 裁剪 A/B 要求 `f_B/f_A = s_B/s_A`。Φ_γ 对两视图同乘 γ，比率恒为 1，**违反该关系** ⇒ 零空间被打破，focal 获得真实梯度 |
| S1 ep24→26：focal 499→767，半径 1.77→1.20 | 乘积近似不变 ⇒ **残余的 γ 自由度在漂移**。双裁剪只锁住了比率，没锁住整体尺度 |

**结论（这是本文最重要的判断）**：

> 破缺对称性 = 消除零空间；这**不等于**提供信号。
> - 规范化单独使用 ⇒ 无信号，focal 不动（S3 已证）。
> - 双裁剪单独使用 ⇒ 有信号，但整体尺度仍自由，会漂移（S1 已证）。
> - **必须两者同时用**：规范化消去 γ，双裁剪提供 focal 方向上的梯度，此时 focal 被**唯一定标**。

现有 preset 里 `s13_dual_canon_soft` 就是"soft 规范化 + 双裁剪"的组合。

**这一段原稿的判断已被 E0.3 推翻（详见 §9.1）**。原稿认为 soft 规范"γ 仍可以有限代价地移动"，因此 S13 仍在零空间里漂移，所以"缺的是 hard 规范化"。实测不是这样：

- S13 的 `Var(log r_xy) = 2.2e-4`，几乎完全不动；`Var(log f) = 5.6e-2`，focal 从 413 长到 835。
- 若仍在零空间上，`log f + log r_xy` 应近似常数。实测比值 `Var(log f + log r_xy) / Var(log f) = 1.09`，**不是常数**。
- 所以 soft 规范在该配置下**已经把 γ 压得足够紧**，focal 的增长是真实几何信号。

S13 的 MSE 差 24% 另有原因：两视图各做一次独立的光度 RandAug（`randaug_mode=photometric`），交叉重建的 target 与 source 颜色统计不一致，这部分误差与焦距无关，却压在主损失里。**先修这个（S13-fix），再谈 hard。**

#### 补充缺陷：4 次迭代中的 3 次是无效参数

`src/gmae_camera.py:CameraPoseRefinementHead.forward()`：

```python
if predicted is None:
    state = self.embed_camera(self.empty_camera_tokens.expand(...))
else:
    state = self.embed_camera(predicted.detach())       # ← detach
...
predicted = delta if predicted is None else predicted + delta
```

`predicted.detach()` 切断了历史。最终输出 `predicted = p_{n-1}.detach() + δ_n`，**重建损失只能训练最后一次迭代的 `trunk` 与 `camera_branch`**。前 n−1 次的 `trunk` 参数只被 `cam_sup_loss`（pose 标签）训练——而无标签设定下该损失恒为 0。所以 `camera_trunk_depth=4 × camera_iterations=4` 里，**3/4 的迭代是死参数**。

这项在 VGGT 里成立是因为它有 GT pose 标签、对每次迭代的输出都算 loss（`gamma=0.6` 衰减）。移植到无标签场景时这个前提丢失了。

### 1.3 参考实现的共同结论

| 结论 | 证据 |
|---|---|
| 没有仓库学 per-image 数量 | 7 仓 `gaussians_per_pixel: 1`、`num_surfaces: 1`，grep `reinforce\|gumbel\|poisson\|budget` 零命中 |
| 数量由架构或几何决定 | AnySplat 用体素去重（`anysplat.py:289-326`），其余全是 pixel/patch-aligned |
| 重要性用连续 opacity 表达 | 全部用 `densities = feat[...,0].sigmoid()` → `map_pdf_to_opacity` |
| 退火把软密度推向硬 0/1 | `anysplat.py:216-229`，`exponent = 2**x`，x 随训练线性增长 |
| 稀疏用 opacity mean / 双峰斥力 | YoNoSplat `loss_opacity.py:32`（weight 0.01）；AnySplat `exp+mean`（weight 0.1，主实验关闭） |
| 纯渲染 MSE 不足以定标 focal | NoPoSplat 完全不预测 pose；SPFSplat 强制 baseline=1；YoNoSplat 用 GT focal loss 0.5 |
| 相机条件化用 Plücker 光线注入 | YoNoSplat `backbone_local_global.py:197-215`；NoPoSplat `camera_emb.py` |
| 多视图重投影必须 auto-mask | SelfSplat `loss_repro.py:74-76` |
| padding 是可变数量的硬成本 | AnySplat `pad_tensor_list`（`anysplat.py:277-287`），`gs_prune` 注释写明 "only works when bs = 1" |

---

## 2. 方向一详细设计：密度场 + 退火二值化 + 阈值控制器

### 2.0 阶段 0：先验证"数量是不是真问题"

**E0.1（零训练，必做）**

取 v2 的 fixed-512 检查点，在固定验证集（4096 图，mask75，固定 mask）上做推理期截断：

1. 按 `opacity` 降序保留前 K 个，K ∈ {64, 96, 128, 192, 256, 384, 512}；
2. 按随机顺序保留前 K 个（对照，用于判断"排序信息"的贡献）；
3. 每档记录 masked MSE、wall-clock、peak memory。

实现：给 `render_view_batch()` 加一个 `keep_indices` 参数，或在评测脚本里对 `state["opacities"]` 做 `argsort` 后 gather。**不改模型、不训练。**

产出：一张 `MSE vs K` 曲线。判定：

- 若 K=256 的 MSE 已 ≤ 512 + 1%，则**任何可变数量模型必须在 K≈256 时优于该曲线**。当前 count 模型在 K=135 时差 3.9% —— 按这条曲线插值，固定 512 模型在 K=135 时很可能已经更好。**若如此，方向一应转向"减少训练/推理成本"而不是"学习数量"。**
- 若曲线在 K<256 时明显劣化，说明容量确实需要，那"自适应分配"才有价值 —— 此时重点应从"总数量"转向"**空间分配**"（哪里有纹理放哪里）。

这个实验会直接决定后续该做 2.2 还是 2.1。

> **已完成（2026-12-12），见 §9.2。结果推翻了上面两条判定，方向一保留：**
>
> - 曲线**极陡**：K=448 劣化 17%，K=384 劣化 77%，K=256 劣化 380%，K=128 劣化 1037%。
> - 插值到 K=135，固定 512 截断 MSE ≈ **0.177**；而 count-only 模型实际用 K≈135 达到 **0.019**。**count-only 好 9 倍。**
> - 判定修正：naive 截断很差，恰恰说明**固定 512 训练出的高斯高度冗余且不可裁剪**，而可变数量训练学到了真正紧凑的表示。方向一有实质价值，**不是**降级为"省成本"。
> - 但陡峭的曲线也说明：**不能只减数量，必须让 ρ 同时决定空间位置**——这正是 §2.2 的 cell-anchored 设计要解决的问题。E0.1b（空间分层截断对照）可以跳过，收益不足以支撑成本。
> - 真正的瓶颈是 REINFORCE 的 SNR，不是任务定义。见 §9.3。

**E0.4（顺带做）**：对同一 checkpoint 统计 opacity 直方图与 `(opacity > 0.1)` 的计数分布，判断现有模型是否**本来就**稀疏。若平均已有 300+ 个 opacity>0.1，说明 512 里有一部分本来就没用，那"可变数量"在推理侧几乎是免费的。

> **已完成（2026-12-12），见 §9.4。结果推翻了上面这条推断**：中位有效高斯数（opacity>0.1）= **512**，p5 也有 499。模型把 512 个名额**全部用满**，不存在可白捡的冗余。opacity 分布是单峰宽谱（峰值在 0.55-0.65，10.3% 落在 0.95-1.0），没有双峰结构。
>
> **对 D1-B 的直接后果**：`target_count` 的默认值从 256 改为 **384**。原因是固定 512 模型没有任何"本来就没用"的高斯——如果一上来就压到 256，密度场必须**同时**学会"哪些位置该删"和"删了以后怎么补"，难度叠加。从 384 起步，先验证退火映射与阈值控制器本身是否稳定，再逐步下探。

### 2.1 设计原则

1. **数量不是被"学"出来的随机变量，而是被"阈值"筛选出来的确定性结果。** 唯一需要学习的是连续密度 ρ。
2. **训练全程可微**，不用 score function。
3. **空间分配与数量由同一个 ρ 决定**，不再有"强度场 + multinomial"两层。
4. **容量不许凭空消失**：ρ 在初始化时接近 1，靠稀疏正则和阈值逐步收紧，避免早期塌缩。
5. **训练期也真的省算力**：用 STE 硬门控 + batch 内按 `max K` 裁剪。

### 2.2 D1-B（主方案）：cell-anchored 候选槽 + 退火密度

#### 2.2.1 整体数据流

```
img [B,3,224,224]
  → patch_embed(Conv2d 16×16)        [B,196,768]
  → 随机 mask75，可见 49 token
  → encoder(ViT-B 12层)              [B,50,768]（含 CLS）
  → enc_to_dec                        [B,50,512]
  → 可见特征回填到 13×13 网格         [B,169,512]（不可见位置用 global 填充）
  → 构造 8×8×8=512 个候选 anchor 位置 p_i  [B,512,2]
  → SpatialCrossAttentionReader(p_i)  → 局部特征 [B,512,512]
  → QueryMLP([局部, γ(p), cell+slot emb, global]) → q_i [B,512,512]
  → 拼 visible token + q_i，decoder(8层) → h [B,512,512]
  → ① to_gaussians(h) → 14 维属性（含 opacity）
     ② density_head(h) → ρ_i
     ③ slot_offset_head(h) → δ_i（cell 内残差）
  → α_i = annealed_pdf_to_opacity(ρ_i)
  → 渲染时 opacity = α_i · sigmoid(raw_opacity_i)
  → L = MSE + λ_d·mean(ρ) + λ_b·mean(exp(-(ρ-0.5)²/0.05))
```

**关键差异（相对现状）**：
- 删除 `intensity_head`、`bounded_poisson_statistics`、`sample_counts`、`make_base_placement`、`multinomial`、`count_objective` 的 REINFORCE 项。
- 高斯不再是"按 cell 计数分配"，而是"固定候选 + 密度筛选"。**总和数量仍在训练期是常数 512，但每个位置的实际贡献由 ρ 调制。**
- 位置由 anchor 决定，不再是 `torch.rand` 在 cell 内均匀采样 —— 这消除了一处不可微随机源。

#### 2.2.2 逐层规格

| # | 模块 | 形状 / 维度 | 初始化 | 说明 |
|---|---|---|---|---|
| 1 | `cell_embed` | `Embedding(64, 512)` | `normal(0, 0.02)` | 8×8=64 个 cell 的偏置 |
| 2 | `slot_embed` | `Embedding(8, 512)` | `normal(0, 0.02)` | cell 内第 s 个 slot 的偏置 |
| 3 | `slot_base_offset` | `Parameter[8,2]` | 固定 8 点抖动格（见下） | cell 内基准位置，归一化坐标 |
| 4 | `query_proj` | `Linear(512*2 + 18 → 512)` | Xavier | 输入 = `[局部特征, cell_emb+slot_emb]` + `γ(p)`(18 维, bands=4) + global |
| 5 | `query_mlp` | `Linear(512→512), GELU, Linear(512→512), LayerNorm` | Xavier | 与现有 `dynamic_query` 同构，直接复用 |
| 6 | `density_head` | `LayerNorm(512) → Linear(512→256) → GELU → Linear(256→1)` | 最后层权重 zeros，bias = `log(e−1) = 0.5413` | 使 `softplus(bias)=1`，初始 ρ≈1 |
| 7 | `slot_offset_head` | `LayerNorm(512) → Linear(512→64) → GELU → Linear(64→2)` | 最后层 zeros | `δ = 0.5/G · tanh(out)`，边界 `±0.5/8 = ±0.0625` |
| 8 | `to_gaussians` | 复用现有 `Linear(512,14)` | 不变 | split `[3,4,3,1,3]` |

`slot_base_offset` 的 8 个基准位置（cell 内归一化，`G=8`）：

```python
# 8 点抖动格：4×2 子格，避免所有 slot 初始重合导致 opacity 叠加
_SLOT_OFFSETS = torch.tensor([
    [0.25, 0.25], [0.75, 0.25], [0.25, 0.50], [0.75, 0.50],
    [0.25, 0.75], [0.75, 0.75], [0.50, 0.375], [0.50, 0.625],
])  # 均在 (0,1) 内，乘 1/G 后加到 cell 中心
```

> 为什么是 cell-anchored 而不是保留可学习 query bank：锚点让"哪个高斯负责哪块区域"从一开始就固定，ρ 才有明确的"该不该在这里放东西"的语义。可学习 query bank 会让 slot 和位置脱钩，ρ 就退化成无意义的标量。这是 Scaffold-GS 的 anchor 思路，在单视图 MAE 下仍然成立。

#### 2.2.3 退火密度→不透明度映射

直接采用 AnySplat 的设计（`anysplat.py:216-229`，原始出处带 Desmos 推导）：

```python
def annealed_pdf_to_opacity(pdf, progress: float):
    """pdf ∈ (0,1)，progress ∈ [0,1] 为训练进度。
    progress=0 时 e=1，映射为恒等（完全软）；
    progress=1 时 e=4，接近阶跃（接近硬 0/1）。
    """
    e = 2.0 ** (4.0 * progress)          # e: 1 → 16? 取 2**(2*progress) 更稳
    return 0.5 * (1.0 - (1.0 - pdf) ** e + pdf ** (1.0 / e))
```

**超参选择**：原实现是 `x = initial + min(step/warm_up,1)·(final-initial)`，`exponent = 2**x`。7 个仓库的配置里 `initial=final=0.0`（退火被关掉）。我们**要打开**：`x` 从 `0.0` 线性到 `2.0`，即 `e: 1 → 4`。太大会在中期造成梯度消失。

这个映射的作用：`e=1` 时 `α = 0.5(1-(1-ρ)+ρ) = ρ`，梯度 1；`e=4` 时 ρ=0.5 处 `α≈0.5` 但斜率约 2.4，两端被压平。**它让"要不要这个高斯"这个决定在训练后期变硬，而梯度不会消失**——这正是 REINFORCE 做不到的。

#### 2.2.4 稀疏损失

```python
def density_sparsity_loss(rho, valid_mask, lambda_d, lambda_b):
    r = rho[valid_mask]                                  # [N_valid]
    mean_term = r.mean()
    bimodal = torch.exp(-(r - 0.5).square() / 0.05).mean()
    return lambda_d * mean_term + lambda_b * bimodal
```

**权重**：`lambda_d = 0.01`（YoNoSplat 的 opacity mean 是 0.01，AnySplat 是 0.1；从 0.01 起步），`lambda_b = 0.02`（双峰项，从 0 逐步加到 0.02）。双峰项的来源是 AnySplat 注释里被关掉的 `exp(-(α-0.5)²/0.05)`，我的判断是：**它比纯 mean 更适合我们的场景**——纯 mean 会把全体压成半透明糊状（所有 ρ≈0.3，既不删也不清晰），双峰项逼每个候选明确表态。

#### 2.2.5 阈值控制器（这是取代 REINFORCE 的核心）

不要用固定阈值，也不要用分位数（分位数会强制每张图保留固定比例，失去"可变"的意义）。用**对偶上升**控制平均数量：

```python
class CountThresholdController:
    """把平均保留数量当成约束，用对偶变量调阈值。"""
    def __init__(self, target_count: float, lr: float = 0.05,
                 tau_init: float = 0.02, tau_min=1e-3, tau_max=0.9):
        self.target = target_count
        self.lr = lr
        self.tau = tau_init
        self.tau_min, self.tau_max = tau_min, tau_max

    @torch.no_grad()
    def update(self, rho, valid_mask, gate_ema: float = 0.98):
        count = ((rho > self.tau) & valid_mask).sum(-1).float().mean()
        # 多了就抬高阈值（更严），少了就降低
        self.tau = float((self.tau + self.lr * (count - self.target)).clamp(
            self.tau_min, self.tau_max))
        return count
```

**关键性质**：
- 阈值是**一个标量**，不是随机变量，方差为 0。
- 每张图的 K 由自己的 ρ 分布决定 ⇒ 天然"可变"：平坦低纹理图 K 小，复杂图 K 大。
- 平均 K 有保证（对偶上升收敛到约束边界），不需要手工扫 `count_cost`。
- `tau_init=0.02` 意味着初始几乎全保留（ρ≈1 时 `ρ>0.02` 恒真），训练初期不塌缩。

#### 2.2.6 STE 硬门控与训练期省算力

```python
def ste_gate(rho, tau):
    hard = (rho > tau).to(rho.dtype)
    soft = annealed_pdf_to_opacity(rho, progress)      # 可微代理
    return hard + (soft - soft.detach())                # 前向 hard，反向过 soft
```

- 前向：`g ∈ {0,1}`，被裁掉的高斯 opacity 直接为 0，**渲染 kernel 会跳过它们**（gsplat 对 opacity=0 的高斯不产生像素贡献）。
- 反向：梯度经 `soft` 回到 `density_head`。
- 有偏，但方差远低于 REINFORCE。

**batch 内变长处理**：沿用现有 padding（`F.pad` + `key_mask`），但把 `K_max` 从 `max_i K_i` 改为**按 batch 分位裁剪**——例如取 `K_max = quantile(K_i, 0.95)`，超出部分的图强制保留 top-K_max。这能真正压低 `E[max K]`，是缺陷 2 的直接缓解。代价是极少数图被强制截断，需要在日志里记录被截断的比例。

**更彻底的做法（P2，可选）**：按 `K` 排序后把相近的图分到同一 micro-batch（bucket by count），避免极值拉高整批。实现成本中等，收益是真实的吞吐提升。

#### 2.2.7 推理

```python
@torch.no_grad()
def infer_select(self, rho, valid_mask, tau):
    keep = (rho > tau) & valid_mask
    return keep     # [B, K]
```

- 阈值 `tau` 从训练末尾的控制器冻结，写入 checkpoint。
- 输出保留 index，只渲染保留的高斯。**这是唯一真正省算力的路径**（batch=1 或按 count 分桶时）。
- 报告：`K` 的均值、标准差、分位数（p5/p50/p95）、以及 `K` 与图像复杂度代理（边缘能量）的相关性。相关性显著非零才说明"数量随内容变化"，否则只是一个更差的固定数量模型。

### 2.3 代码落点（逐文件）

目标包：**新建** `versions/count_density_v3_202612XX/`（复制 v2-symbreak），不改封存包。

#### `src/density_gmae.py`（新建）

```python
"""连续密度 + 退火二值化的可变数量高斯 MAE。

删除 bounded Poisson / REINFORCE / multinomial。
数量由训练后的阈值 tau 在推理期确定。
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

from .paper_exact_gmae import PaperExactGMAEBase
from .spatial_reader import SpatialCrossAttentionReader, fourier_encode, patch_positions


def annealed_pdf_to_opacity(pdf: torch.Tensor, progress: float) -> torch.Tensor:
    e = 2.0 ** (2.0 * float(progress))          # 1 → 4
    return 0.5 * (1.0 - (1.0 - pdf) ** e + pdf ** (1.0 / e))


class DensityGMAE(PaperExactGMAEBase):
    def __init__(self, *args, grid=(8, 8), slots_per_cell=8,
                 density_prior=1.0, reader_heads=8, reader_depth=1, **kwargs):
        kwargs["num_gaussians"] = 1          # 让基类不建 query bank
        super().__init__(*args, **kwargs)
        del self.gaussian_tokens
        if self.gaussian_pos_emb is not None:
            del self.gaussian_pos_emb
        self.grid = tuple(int(x) for x in grid)
        self.slots = int(slots_per_cell)
        self.num_candidates = self.grid[0] * self.grid[1] * self.slots
        D = self.decoder_dim
        pos_dim = 2 + 4 * 4                                     # fourier_bands=4

        self.cell_embed = nn.Embedding(self.grid[0] * self.grid[1], D)
        self.slot_embed = nn.Embedding(self.slots, D)
        nn.init.normal_(self.cell_embed.weight, std=0.02)
        nn.init.normal_(self.slot_embed.weight, std=0.02)

        self.register_buffer("slot_base_offset", self._build_offsets(), persistent=True)
        self.reader = SpatialCrossAttentionReader(
            dim=D, heads=reader_heads, depth=reader_depth)
        self.query_proj = nn.Linear(2 * D + pos_dim + D, D)     # 局部 + emb + pos + global
        self.dynamic_query = nn.Sequential(
            nn.Linear(D, D), nn.GELU(), nn.Linear(D, D), nn.LayerNorm(D))

        self.density_head = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, 1))
        nn.init.zeros_(self.density_head[-1].weight)
        nn.init.constant_(self.density_head[-1].bias,
                          math.log(math.e ** density_prior - 1.0))   # softplus→1

        self.slot_offset_head = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 2))
        nn.init.zeros_(self.slot_offset_head[-1].weight)
        nn.init.zeros_(self.slot_offset_head[-1].bias)

    def _build_offsets(self):
        pts = torch.tensor([[0.25,0.25],[0.75,0.25],[0.25,0.50],[0.75,0.50],
                            [0.25,0.75],[0.75,0.75],[0.50,0.375],[0.50,0.625]])
        assert len(pts) == self.slots
        return pts

    def candidate_positions(self, batch, device, dtype):
        gh, gw = self.grid
        cy, cx = torch.meshgrid(
            (torch.arange(gh, device=device) + .5) / gh,
            (torch.arange(gw, device=device) + .5) / gw, indexing="ij")
        centers = torch.stack((cx, cy), -1).reshape(-1, 2)           # [G, 2]
        off = self.slot_base_offset.to(device, dtype) / torch.tensor(
            (gw, gh), device=device, dtype=dtype)                     # [S, 2]
        pos = (centers[:, None, :] + off[None, :, :]).reshape(-1, 2)  # [G*S, 2]
        return pos[None].expand(batch, -1, -1)                        # [B, K, 2]
```

#### `src/density_gmae.py` — `predict_view_state` 覆写

在 `PaperExactGMAEBase.predict_view_state()` 的基础上，把 `gaussian_tokens` 的构造换成候选 anchor 的 query：

```python
    def build_queries(self, encoded_tokens, visible_mask, unmasked_indices):
        B = encoded_tokens.shape[0]
        D = self.decoder_dim
        global_feat = encoded_tokens[:, 0]
        vis = encoded_tokens[:, 1:]
        vis_pos = patch_positions(unmasked_indices, self.grid_size)
        pos = self.candidate_positions(B, vis.device, vis.dtype)
        local = self.reader(pos, vis, vis_pos, global_feat)          # [B,K,D]
        gh, gw = self.grid
        cell_ids = torch.arange(gh * gw, device=pos.device).repeat_interleave(self.slots)
        slot_ids = torch.arange(self.slots, device=pos.device).repeat(gh * gw)
        emb = self.cell_embed(cell_ids)[None] + self.slot_embed(slot_ids)[None]
        emb = emb.expand(B, -1, -1).to(local.dtype)
        inp = torch.cat((local, emb,
                         fourier_encode(pos, 4).to(local),
                         global_feat[:, None].expand(-1, pos.shape[1], -1)), dim=-1)
        return self.dynamic_query(self.query_proj(inp))              # [B,K,D]
```

**注意**：`self.grid_size` 是 13×13（patch 网格），而 `self.grid` 是 8×8（anchor 网格）。两者不要混用。

解码后：

```python
        h = decoded_tokens[:, visible_count_with_cls:]                # [B,K,D]
        density = F.softplus(self.density_head(h).squeeze(-1).float())   # [B,K] ≥0
        delta = 0.5 / torch.tensor((self.grid[1], self.grid[0]),
                                   device=h.device, dtype=h.dtype)
        offset = torch.tanh(self.slot_offset_head(h).float()) * delta    # [B,K,2]
        positions = (self.candidate_positions(B, h.device, h.dtype) + offset).clamp(0, 1)
```

**位置如何进入渲染**：v2 的 `means` 来自 `tanh(raw_means)`，是自由的 3D 点。在 D1-B 中应改为：

```python
# xy 由 anchor 位置 + 残差决定；z 仍由网络预测
xy = (positions * 2 - 1) * self.xy_bound            # 归一化 → [-1,1]，与 tanh 值域一致
means = torch.cat((xy, means_z_from_net), -1)
```

这样锚点才有意义。**这是一处重要改动**：它把"高斯放在哪"从"全自由回归"变成"锚点 + 有界残差"，与 S1/S2 的 `residual = tanh(raw[:, :2]) * (0.5/G)` 设计一致（`spatial_gmae.py:decode_and_render`）。

#### `training/train_density_ddp.py`（新建，从 v2 trainer 复制）

改动点：

1. 删除 `count_objective` 的 REINFORCE 分支，换成：

```python
def density_objective(aux, args, step, total_steps, controller):
    recon = aux["reconstruction_loss"].float()
    rho = aux["density"]
    valid = aux["valid_mask"]
    progress = step / max(total_steps, 1)
    lam_b = args.lambda_b * min(1.0, progress / args.bimodal_warmup_frac)
    sparsity = (args.lambda_d * rho[valid].mean()
                + lam_b * torch.exp(-(rho[valid] - 0.5).square() / 0.05).mean())
    count = controller.update(rho.detach(), valid)
    return recon + sparsity, dict(sparsity=sparsity.detach(),
                                  mean_density=rho[valid].mean().detach(),
                                  kept_count=count, tau=controller.tau)
```

2. 新增 CLI：

```python
--grid 8 8 --slots-per-cell 8
--lambda-d 0.01 --lambda-b 0.02 --bimodal-warmup-frac 0.3
--target-count 256            # 对偶控制的目标平均数量（先用 256）
--count-tau-lr 0.05
--density-prior 1.0
--count-bucket-quantile 0.95  # K_max 取 batch 内 95% 分位，超出强制截断
```

3. 指标：`val_kept_count_mean/std/p5/p50/p95`、`val_tau`、`val_mean_density`、`val_clip_fraction`、`val_peak_memory_mib`、`val_ms_per_image`。

#### `tests/test_density_count.py`（新建）

必须覆盖：

- `annealed_pdf_to_opacity` 在 `progress=0` 时等于恒等（`max|α-ρ| < 1e-6`）；在 `progress=1` 时单调、值域 `(0,1)`。
- `progress=0` 时 `dα/dρ = 1`（`torch.autograd.gradcheck` float64）。
- 阈值控制器：给定常数 ρ 序列，`tau` 单调收敛到 `count == target`。
- STE 门控：前向值为 0/1；反向梯度非零且等于 `soft` 的梯度。
- 候选位置：`K = grid[0]*grid[1]*slots`，全部落在 `[0,1]`，且 cell 内 8 个点互不重合（最小距离 > 1e-3）。
- 端到端：batch=2、K=512、CPU 假渲染器，确认 `density_head` 有梯度、`slot_offset_head` 有梯度、且 gate=0 的高斯对渲染无贡献。

### 2.4 D1-A（备选，最小改动）：只加子像素偏移 + 双峰 opacity 损失

如果 D1-B 的密度场训练不稳定、需要先要一个低风险改动（E0.1 已排除"数量不是瓶颈"这一可能，见 §9.2）：

1. 在 `PaperExactGMAEBase.decode_gaussian_params()` 里，给 xy 加 cell 内残差（SelfSplat 的 `xy_ray + (offset-0.5)*pixel_size` 思路）：
   ```python
   means_xy = means_xy + self.subpixel_scale * (torch.tanh(raw_means[..., :2]) - 0.0)
   ```
   现有 v2 已经是 `tanh(raw_means)` 全自由，所以这条其实已经具备 —— **v2 不需要这个改动**。这条只适用于 v1 的 `intensity_gmae.py`（它把 xy 钉死在 cell 内 `residual = tanh * 0.5/G`，残差被限制在半个 cell）。**结论：v1 的残差上界 `0.5/G` 可以直接放宽到 `1.5/G` 做消融，成本为零。**
2. 在固定 512 模型上加 `lambda_b` 双峰项 + `lambda_d` mean 项，观察 opacity 分布是否双峰化。这是 D1-B 的最小预演。

### 2.5 评测协议（方向一）

必须同时报告：

| 指标 | 定义 |
|---|---|
| `masked_mse` @ K | 固定 mask75 的遮挡区 MSE |
| `K` 分布 | 每图保留数；报告 p5/p50/p95 |
| `K`–复杂度相关 | `K` 与 RGB 边缘能量的 Spearman ρ；>0.2 才算"随内容变化" |
| Pareto 图 | 与 E0.1 的固定 K 截断曲线画在一起。**可变数量模型必须整体位于该曲线之上才有效** |
| 实测吞吐 | batch=1 与 batch=32 两种，同硬件，测 ms/image 与 peak memory |
| 训练稳定性 | 验证 MSE 的滑动窗口方差；与 count-only 的 23% 反弹对比 |

---

## 3. 方向二详细设计：硬规范化 + 焦距比率硬因子化

### 3.0 阶段 0：先确认"零空间"判断

**E0.2（短程，1 天）**

在 v2-symbreak 上跑三组 2000 步的小规模对照（单卡，224×224，batch 64）：

| 组 | 设置 | 预期（若本文推导正确） |
|---|---|---|
| A | `camera_iterations=1`，其余同 v2 | 焦距轨迹与 4 次迭代**几乎相同**，但参数量少 3/4 |
| B | `iterations=4` + `detach_camera_backbone_for_sup` 关闭 | 同 A |
| C | `iterations=4`，不 detach（改代码） | 焦距变化更快 |

若 A ≈ B，则确认第 1.2 节的"3/4 死参数"判断，后续一律 `iterations=1` 或 `2`。

**E0.3（诊断，半天）**

对已有 S1/S13 checkpoint，逐图记录 `(focal_i, r_xy_i)`，计算 `log focal_i + log r_xy_i` 的方差。若该量的方差远小于 `log focal` 的方差，则证明漂移确实沿 Φ_γ 方向（尺度-焦距耦合），即本文推导成立。**这是一个纯粹的离线统计，不需要 GPU 训练。**

> **已完成（2026-12-12），见 §9.1。结果部分推翻了基于 E0.3 的原判断：**
>
> - S1（无规范化）：比值 **0.19** → 零空间漂移**确认**，Φ_γ 推导正确。
> - S13（soft canon）：比值 **1.09** → **soft canon 已经打破零空间**。`r_xy` 被锁到几乎不动（Var(log r_xy)=2.2e-4），focal 从 413 涨到 835 是真实几何信号，不是沿零空间的假运动。
>
> **对下面 D2-A 的修正**：hard canon 不再是"打破对称性"的必需品——soft canon 已经做到了。D2-A 的价值降级为（a）消掉 `canon_center/spread/scale/svar` 四个软权重超参，（b）让 `r_xy` 完全固定以简化焦距比率因式分解的推导。**在此之前必须先做 §9.3 的单变量修改**（`photometric_shared`），否则无法区分"损失噪声"与"规范不足"两种失败原因。

### 3.1 设计 D2-A：硬规范化 + 焦距比率硬因子化

#### 3.1.1 硬规范化（消去 γ）

> **优先级修正（E0.3 之后）**：这一小节从"D2-A 的必需前提"降级为"可选的收敛加速器"。soft canon 已把 `Var(log r_xy)` 压到 2.2e-4，γ 事实上被钉住（§9.1）。hard canon 剩下两个真实好处：（a）删掉 `canon_center/spread/scale/svar` 四个软权重超参；（b）让 `r_xy` 恒等于 `r0`，使 §3.1.2 的焦距比率推导不必携带半径项。**不建议在没有 S13-fix 结果之前上 hard**——否则无法判断 MSE 变化来自规范化还是来自光度噪声修复。

沿用 v2 已有的 `canonical_mode="hard"`，但**必须配 `canonical_hard_scale_mode="independent_s0"`**（`paper_exact_gmae.py:763-767`）：

```python
relative = dmax * torch.tanh(raw_scales / max(dmax, 1e-3))
mean_log = (w.unsqueeze(-1) * relative).sum(-2, keepdim=True).mean(-1, keepdim=True)
scales = self.canonical_s0 * torch.exp(relative - mean_log)
```

它把**几何平均尺度**钉在 `s0=0.08`，同时保留每个高斯的相对形状。配合 XY 质心归零与半径归一，γ 被完全消去。

**为什么这不是"损失容量"**：质心 + 半径 + 平均尺度三个量，恰好是把"高斯云整体位置/大小"这个自由度转移到 `(tx, ty, focal)` 上。信息没有丢，只是换了载体。S3 已证明这条通路可行（MSE 0.01544 时 CV 0.12%），只是缺信号。

**参数**：`canonical_mode="hard"`，`canonical_r0=0.70`，`canonical_s0=0.08`，`canonical_s_delta_max=0.8`，`camera_z=5.0`（硬规范要求 `camera_z > 2.5`，已满足）。

#### 3.1.2 焦距比率硬因子化（提供信号且防漂移）

**当前做法**：A、B 各自预测一个 3 维相机，再用 `equiv_loss` 软约束两者关系（`forward_dual_crop` 里的 `equiv_terms`）。问题是软约束可以违反。

**改为构造性约束**：只预测**一个**逐图相机 `(log f, tx, ty)`，B 的相机由已知裁剪几何**解析导出**。

设裁剪 A 在输出 224×224 上对应原图区域宽 `w_A` 像素（`crop_meta` 给出），则输出像素/输入像素 = `s_A = 224 / w_A`。有效焦距（输出像素单位）：

```
f_A = f_input · s_A,   f_B = f_input · s_B
⇒ log f_B = log f_A + log(s_B / s_A)          (构造性，恒等成立)
```

主点：A 的原图主点 `(W/2, H/2)` 映射到 A 的输出坐标 `((W/2 - x_A0)·s_A, (H/2 - y_A0)·s_A)`，相对输出中心的偏移 `d_A = 该值 - 112`。B 同理。于是 `shift` 的关系为

```
d_B = d_A·(s_B/s_A) + (c_B' - c_A'·s_B/s_A)
```

其中 `c'` 是裁剪原点项。**具体符号与常数必须以 `crop_meta` 的字段定义为准**，实现时用单元测试锁定（见 §3.3）。

**收益**：
1. 等变关系从"软损失"变成"构造"，`equiv_loss` 可以删掉（权重 → 0），少一个超参。
2. 两个视图不可能漂移分离，消除了 S1 的 ep26 型尖峰的一半来源。
3. 梯度只经过一条路径，方差减半。

#### 3.1.3 相机从两视图联合读取

`forward_dual_crop` 时，`_predict_camera_parameters` 目前对 A、B 各跑一次。改为：

```python
def _predict_camera_joint(self, enc_a, enc_b, dec_a, dec_b, vis_a, vis_b):
    # 视图 A 的 CLS 与视图 B 的 CLS 取平均后送入同一个 camera head
    g = 0.5 * (enc_a[:, 0] + enc_b[:, 0])
    return self.camera_pose_head(self.camera_input_projection(g).unsqueeze(1))
```

这会把相机预测的观测噪声降低 √2，且不增加参数。

#### 3.1.4 修复死参数

- `CameraPoseRefinementHead`：`iterations` 默认从 4 改 2，且**第二次迭代不 detach**（`state = self.embed_camera(predicted)`）。
- 或者保留 detach 语义但显式写明"只有最后一次迭代受重建梯度"，并把 `camera_trunk_depth` 从 4 提到 6（把算力投到真正有梯度的地方）。
- 二选一，用 E0.2 决定。

#### 3.1.5 训练日程（这是稳定性的关键）

S1 的失败一半来自"相机和高斯同时从零开始学"。建议：

| 阶段 | 步数占比 | 双裁剪交叉损失 | 焦距比率约束 | 规范化 | 相机 LR |
|---|---:|---|---|---|---|
| W1 | 0–10% | 0 | — | hard | 0（冻结，保持 identity） |
| W2 | 10–25% | 0.1 线性升 | 构造性生效 | hard | 0.1× |
| W3 | 25–100% | 0.3 | 构造性生效 | hard | 0.1× |

W1 先让高斯和重建收敛到"某个"相机下的稳定解，再解锁相机。这直接针对 S1 在 ep24-26 的崩塌（那时相机和高斯都还在早期）。

### 3.2 设计 D2-B：Plücker 光线条件化（P2，可选）

若 D2-A 的焦距仍然只学到"全局常数 + 微弱逐图变化"，再引入。思路来自 YoNoSplat（`backbone_local_global.py:197-215`）与 NoPoSplat（`camera_emb.py`）：

```python
def plucker_from_camera(cameras, grid_size, image_size):
    """cameras: [B,3] = (focal, tx, ty)"""
    f, tx, ty = cameras.unbind(-1)
    H, W = image_size
    ys = (torch.arange(H, device=f.device) + .5)
    xs = (torch.arange(W, device=f.device) + .5)
    u = (xs[None, :] - W / 2) / f[:, None, None]
    v = (ys[None, :, None] - H / 2) / f[:, None, None]
    d = torch.stack((u.expand(-1, H, -1), v.expand(-1, -1, W),
                     torch.ones_like(u).expand(-1, H, -1)), -1)
    d = d / d.norm(dim=-1, keepdim=True)
    o = torch.stack((tx, ty, torch.zeros_like(tx)), -1)          # 光心
    moment = torch.cross(o[:, None, None].expand_as(d), d, dim=-1)
    return torch.cat((d, moment), -1)                            # [B,H,W,6]
```

然后按 patch 池化到 `[B, N, 6]`，经两层 MLP 投到 `decoder_dim`，**加到 decoder 的可见 token 上**（不是替换 pos_embed，避免破坏已收敛的位置编码）。

**诚实的判断**：这个模块很可能被模型"学成可忽略的分支"——因为 ray 与 sin-cos pos_embed 对固定 focal 是单调相关的，网络可以自适应。它的真正价值在于**与 D2-A 联用时提供额外的梯度通路**，单独使用不解决问题。所以列为 P2。

### 3.3 代码落点

目标包：**新建** `versions/camera_gauge_v3_202612XX/`（复制 v2-symbreak）。

#### 修改 1：`src/paper_exact_gmae.py`

**1a. `predict_view_state` 增加 `camera_override`**

```python
def predict_view_state(self, img, *, focal_length=560.0, scale_factor=1.0,
                       masking_ratio=None, rand_perm=None,
                       detach_camera_backbone_for_sup=False,
                       camera_override=None):        # ← 新增
    ...
    if camera_override is not None:
        camera_parameters = camera_override.float()
    else:
        camera_parameters = self._predict_camera_parameters(
            encoded_tokens, decoded_tokens, visible_count_with_cls)
        if camera_parameters is None:
            camera_parameters = img.new_zeros((batch, 3), dtype=torch.float32)
    ...
```

**1b. 新增 `derive_dual_camera`**

```python
def derive_dual_camera(self, camera_a, crop_meta_a, crop_meta_b):
    """由视图 A 的相机和已知裁剪几何，构造性地导出视图 B 的相机。

    crop_meta 需提供：width_a, height_a, x0_a, y0_a, width_b, ...,
                      out_size, src_width, src_height
    关系：f_B / f_A = s_B / s_A,  s = out_size / crop_width
    """
    log_f, tx, ty = self._effective_camera_parameters(camera_a).unbind(-1)
    s_a = crop_meta_a["out_size"] / crop_meta_a["width"]
    s_b = crop_meta_b["out_size"] / crop_meta_b["width"]
    log_f_b = log_f + torch.log(s_b / s_a)
    # 主点偏移：原图中心 → 各裁剪输出坐标，再换算到 shift 定义
    # 具体常数必须由 tests/test_dual_camera.py 锁定
    shift_b = self._map_shift(tx, ty, crop_meta_a, crop_meta_b, s_a, s_b)
    return torch.stack((log_f_b, shift_b[..., 0], shift_b[..., 1]), -1)
```

**1c. `forward_dual_crop`**

把两处独立预测改为一次预测 + 一次导出，`equiv_loss` 权重置 0（保留代码路径以便消融）。

#### 修改 2：`src/paper_exact_gmae.py` — `CameraPoseRefinementHead`

```python
# 原：state = self.embed_camera(predicted.detach())
# 新：
state = self.embed_camera(predicted if self.last_iteration_grad else predicted.detach())
```

或直接把 `iterations` 默认改 2 并去掉 detach。

#### 修改 3：`training/train_cam_symbreak_ddp.py`

新增 CLI：

```python
--camera-iterations 2                 # 原默认 4
--camera-iteration-detach false       # 新开关
--dual-camera-joint true              # 两视图 CLS 平均
--dual-camera-ratio-hard true         # 构造性比率；false 时退回 soft equiv
--equiv-weight 0.0                    # 硬因子化后置 0
--canonical-mode hard                 # 从 soft 改为 hard
--camera-unlock-frac 0.10             # W1 阶段相机冻结
--camera-xview-warmup-frac 0.25       # 交叉损失线性引入
```

日志新增：`val_log_focal_std`、`val_log_focal_cv`、`val_cf_delta_mse`、`val_cf_shuffle_delta_mse`、**`val_gauge_invariant_var`**（= `Var(log f + log r_xy)`，本文推导的直接检验量：若它远小于 `Var(log f)`，说明相机仍在沿零空间漂移）、`val_canon_r_xy`、`val_canon_gscale`。

#### 修改 4：`tests/test_dual_camera.py`（新建）

必须覆盖：

1. **比率恒等**：对随机 `camera_a` 与随机 `crop_meta`，`derive_dual_camera` 输出的 `f_B/f_A` 严格等于 `s_B/s_A`（`atol=1e-6`）。
2. **合成一致性**：构造一个已知 3D 点云 + 已知强度 focal + 两个已知裁剪，分别用 `f_A` 和导出的 `f_B` 渲染两个视图，**两张渲染图在重叠区域应逐像素一致**（`atol=1e-4`）。这条测试直接验证符号与常数是否正确，是防止 §3.1.2 公式写反的关键。
3. **零空间检测**：对 fixed-512 模型，取任意高斯云，验证 `Φ_γ`（`x→γx, z→γz+(γ-1)c, s→γs, f 不变`）下渲染结果不变（`atol=1e-4`）。**这条测试把本文的核心推导固化成回归测试**，将来任何人改动相机代码都会触发它。
4. **规范化后 γ 失效**：同样的变换作用在 hard-canon 输出的高斯上，渲染结果**必须改变**（否则规范化没生效）。

第 3、4 条是我最建议写的两个测试：它们把"为什么相机学不动"这件事从分析变成了可执行的断言。

### 3.4 设计 D2-C：教师弱监督（P2，兜底方案）

已有工具链（`versions/imagenet_pe2_lewm_3d_20261209/README_ZH.md`）：

```bash
.venv/bin/python versions/imagenet_paper_exact_v2_cam_symbreak_20261203/tools/extract_imagenet_exif_camera.py \
  --data-root /path/imagenet --index-cache /path/imagenet1k_index_v1.json.gz \
  --output /path/imagenet1k_camera_labels_exif_v1.npz --workers 16
```

**建议用 GeoCalib 而不是 EXIF**：EXIF 给的是物理焦距（mm），需要传感器尺寸才能转像素焦距，引入第二层歧义；GeoCalib 直接给像素焦距。

```bash
/path/teacher-venv/bin/python .../tools/extract_imagenet_teacher_camera.py \
  --teacher geocalib --index-cache ... --data-root ... --output /path/geocalib.npz
```

训练侧已有 `compute_camera_supervision_loss`（`paper_exact_gmae.py:50`）与 `TrackedRandomResizedCrop` 的焦距换算。建议：

- `--cam-sup-weight 0.05`（v2 默认就是这个量级），`--cam-sup-focal-weight 1.0`，`--cam-sup-shift-weight 0.5`
- `--cam-sup-detach-encoder` **打开**：避免相机监督污染编码器表征（这是 v2 已实现但默认关闭的开关）
- 只监督**焦距**，不监督 shift（shift 在单视图下本来就不可识别）

**为什么这是兜底而不是主方案**：它引入外部信息，会掩盖"模型自身的几何推理能力"这个核心问题。但在"我们只是想让相机量有意义"这个工程目标下，它是最短路径。

### 3.5 评测协议（方向二）

| 指标 | 目标 | 说明 |
|---|---|---|
| `val_log_focal_cv` | > 5% | `std(log f)/|mean(log f)|` |
| `val_cf_delta_mse` | > 5% | 换成本模型全局均值相机后的 MSE 增量 |
| `val_cf_shuffle_delta_mse` | > 10% | 换成**其他图**的相机。这个比均值相机更严格 |
| `val_gauge_invariant_var` | ≈ 0 | `Var(log f + log r_xy)`。若显著非零，说明还在漂 |
| `val_crop_focal_corr` | > 0.9 | 双裁剪下 `log f` 差与已知 `log s` 差的相关 |
| `masked_mse` | 不劣于 v2 Fixed + 2% | **这是硬门槛**：相机学好了但重建变差没有意义 |
| 下游 probe | 不劣于 v2 | 用已有 `imagenet_local_downstream` 套件 |

**必须同轮次对比**：S1 的报告已经指出"ep150 的 S13 vs ep170 的 v2"这种比较不成立。所有对比表格必须标注 epoch 与算力预算。

---

## 4. 两方向结合

### 4.1 相互作用

| 交互点 | 风险 | 处理 |
|---|---|---|
| 密度门控 vs 规范化统计 | 被裁掉的高斯仍计入质心/半径 ⇒ 统计量被污染 | **先 gate 后 canon**：只对 `keep` 的高斯计算 `w`、`centroid`、`r_xy` |
| 密度门控 vs 交叉重建 | A、B 的保留集不同 ⇒ 交叉渲染时点数不一致 | 交叉渲染用 **A 的保留集**，B 的相机由 A 导出；B 的高斯只在自重建用 |
| 两个分支都改编码器 | 梯度冲突，S3 的报告已观察到 | 相机 LR 0.1×（已有）；密度头单独 param group，LR 0.5× |
| 数量减少 vs 相机定标 | K 变小后 `r_xy` 估计噪声变大 | 规范化用 `opacity` 加权（已有），并对 `r_xy` 加下界 `clamp_min(1e-3)` |

### 4.2 合并顺序

**不要并行改两个方向。** 建议：

1. **方向二先落地**，但顺序是 **S13-fix → E0.2 → D2-A**（不是直接上 D2-A）。S13-fix 只改一个启动参数，成本接近零；E0.2 决定相机头迭代数；之后再做比率因式分解。理由是方向二改动局部（camera head + dual crop），且 S1/S13 已给出方向性信号。
2. 方向一后落地（D1-B）。因为它要重写 decoder 的 token 构造与训练目标，与相机改动正交但对齐调试期会互相掩盖。
3. 合并时先冻结相机（`camera_lr=0`）跑 20% 步数，确认密度机制稳定，再解锁。

---

## 5. 实验矩阵

| ID | 方向 | 内容 | 预算 | 判定 |
|---|---|---|---|---|
| E0.1 | 1 | fixed-512 的 K 截断 Pareto + 吞吐 | ✅ 已完成，见 §9.2 | 决定是否继续（结论：继续） |
| E0.2 | 2 | `iterations` 1 vs 4，2000 步 | 3×A100×0.5h | 死参数假设 |
| E0.3 | 2 | S1/S13 checkpoint 的 `Var(log f + log r)` 离线统计 | ✅ 已完成，见 §9.1 | 零空间假设（结论：soft canon 已破缺） |
| E1.1 | 1 | D1-A：固定 512 + 双峰 opacity 损失（λ_b=0.02） | 50 epoch | opacity 是否双峰化 |
| E1.2 | 1 | D1-B：密度场，`target_count=384`，λ_d=0.01 | 100 epoch | 稳定性 + K 分布 |
| E1.3 | 1 | D1-B 消融：λ_d=0 / 0.05；target_count 256/384/448 | 3×100ep | 敏感性（E0.4：从384起，先不要下探到128） |
| E1.4 | 1 | 截断实验：对 D1-B 检查点强制 K=64..512 | 0 训练 | 与 E0.1 曲线比较 |
| E2.0 | 2 | **S13-fix**：soft canon + `--dual-crop-randaug photometric_shared` | 已跑过则续跑，否则 100ep | 单变量：S13 波动是否来自独立光度增强 |
| E2.1 | 2 | D2-A：比率硬因子化 + joint camera（hard canon 可选） | 100 epoch | CV > 5%，MSE ≤ +2% |
| E2.2 | 2 | 消融：规范化 hard vs soft（在 E2.0 已修好光度噪声的前提下） | 100 epoch | hard 是否还带来额外收益 |
| E2.3 | 2 | D2-A 消融：`equiv_weight=0.1` 软约束作对照 | 100 epoch | 证明构造性约束更优 |
| E2.4 | 2 | D2-A + 阶段日程（W1 冻结相机）vs 无日程 | 2×50ep | 稳定性 |
| E3.1 | 合并 | D2-A + D1-B | 100 epoch | 互不干扰 |
| E2.5 | 2 | D2-C：GeoCalib 焦距监督 | 100 epoch | 绝对焦距可达性 |

**主指标统一**：`val_masked_mse`（4096 图，mask75，固定 mask）。所有表格标注 epoch 与 GPU-hours。

---

## 6. 指标体系（统一）

新增到 `metrics.csv` 的字段：

```
# 方向一
val_kept_count_mean, val_kept_count_std, val_kept_count_p5, val_kept_count_p50,
val_kept_count_p95, val_tau, val_mean_density, val_clip_fraction,
val_count_complexity_spearman, val_ms_per_image_bs1, val_ms_per_image_bs32,
val_peak_mem_mib_bs32

# 方向二
val_log_focal_mean, val_log_focal_std, val_log_focal_cv,
val_cf_delta_mse, val_cf_shuffle_delta_mse, val_gauge_invariant_var,
val_crop_focal_corr, val_canon_r_xy, val_canon_gscale,
val_canon_centroid_xy_norm

# 通用
val_masked_mse, val_visible_mse, val_full_mse,
train_objective, train_recon, train_sparsity, train_aux_weight,
grad_norm_encoder, grad_norm_camera, grad_norm_density
```

`grad_norm_*` 是 `20261205_symbreak_instability` 报告明确指出的缺失项（"未记录各模块梯度范数/夹角/裁剪频率，无法断言梯度爆炸或证明梯度冲突"）。**这次必须补上**——它是诊断"谁先崩"的唯一直接证据。

---

## 7. 风险与已知反例

| 风险 | 方向 | 表现 | 缓解 |
|---|---|---|---|
| 密度场整体塌到 0 | 1 | 渲染全白，无梯度 | `tau_init=0.02` 且 `lambda_d` 从 0 线性升到 0.01；监控 `mean_density`，低于 0.05 报警 |
| 全体 ρ≈0.3 的半透明糊 | 1 | MSE 不降，K 统计无意义 | 双峰项 `lambda_b`；监控 ρ 直方图的双峰性 |
| STE 有偏导致后期不收敛 | 1 | 后期 MSE 反弹 | 退火终点 `e=4` 而非更大；后期把 STE 换成真 hard（`progress>0.9` 时梯度截断） |
| 截断损失容量 | 1 | K 小时高频细节丢失 | E0.1 固定-512 曲线是**下界的反面**（截断就崩），只能作为"必须重训"的证据；真正的上界要用 D1-B 自己的 E1.4 截断曲线 |
| 硬规范化伤重建 | 2 | MSE 上升 | S3 实测 0.01544 vs v2 Fixed 0.01562（ep57 同轮）**并不更差**，风险可控 |
| 双裁剪算力翻倍 | 2 | 同预算下步数减半 | 降 batch 或加累积步；对比表必须标注"源图 batch"而非"视图 batch" |
| 硬因子化符号写错 | 2 | 焦距反向，比不学更差 | `tests/test_dual_camera.py` 第 2 条（合成一致性）会直接失败 |
| 教师标签泄漏 | 2 | 下游 probe 虚高 | `--cam-sup-detach-encoder` 打开；报告里明确标注"用了外部监督" |

### 明确不要做的事

1. **不要再加相机自由度**（不要在 focal 之外加 roll、pitch、主点）。理由需按 §9.1 修正：soft canon 下 Φ_γ 已被打破，但**逐图 tx/ty 与 focal 之间仍有残余耦合**（平移改变高斯重心，与焦距缩放等价），三维以上仍会放大这层不确定性。等 D2-A 的比率因式分解稳定后再谈。
2. **不要再用 REINFORCE**。7 个参考实现无一使用，且 EP125 的反弹已经证明它在这里不可控。§9.2 进一步表明：任务本身有价值（count-only 比截断好 9×），是估计器拖了后腿。
3. **不要用"平均 K"宣称省算力**。必须给 batch=1 与 batch=32 的实测。
4. **不要跨 `loss_target` 比较 MSE**（mask0 与 mask75 不是同一任务，v2 报告已指出）。
5. **不要用 4 次迭代的相机头**，除非先验证 E0.2。
6. **不要在 S13-fix（`photometric_shared`）之前就上 hard canon 或 D2-A**。现在无法区分"S13 波动来自光度噪声"与"来自规范不足"，两种解释会导致完全相反的设计。

---

## 8. 附录

### 8.1 关键文件索引

| 内容 | 位置 |
|---|---|
| v2 模型基类 | `versions/imagenet_paper_exact_v2_cam_symbreak_20261203/src/paper_exact_gmae.py:427` |
| v2 透视光栅化（零空间所在） | 同上 `:838-881` |
| v2 相机参数化 | 同上 `:788-803` |
| v2 硬规范化 | 同上 `:745-769` |
| v2 双裁剪 | 同上 `:1059-1130` |
| 相机迭代头（死参数所在） | `src/gmae_camera.py:CameraPoseRefinementHead.forward` |
| 现有强度场 | `src/intensity_gmae.py:IntensityGMAE` |
| 现有 REINFORCE | `training/train_dynamic.py:count_objective` |
| 现有 padding 解码 | `src/spatial_gmae.py:_decode_with_padding_mask` |
| 参考：密度→opacity 退火 | `refcode/AnySplat/src/model/encoder/anysplat.py:216-229` |
| 参考：体素去重（几何定数量） | `refcode/AnySplat/src/model/encoder/anysplat.py:289-326` |
| 参考：prune 随机保留 | `refcode/YoNoSplat/src/model/decoder/prune.py:42-66` |
| 参考：opacity 双峰损失 | `refcode/AnySplat/src/loss/loss_opacity.py:34-43` |
| 参考：focal 预测 + Plücker 注入 | `refcode/YoNoSplat/src/model/encoder/backbone/backbone_local_global.py:197-215` |
| 参考：baseline 归一化 | `refcode/SPFSplat/src/model/encoder/encoder_spfsplat.py:342-360` |
| 参考：重投影 auto-mask | `refcode/SelfSplat/src/loss/loss_repro.py:58-87` |
| 参考：VGGT 相机头（有标签才成立） | `refcode/VGGT/vggt/heads/camera_head.py:83-141` |

### 8.2 新增参数默认值

**方向一**

```python
grid = (8, 8)
slots_per_cell = 8              # 候选总数 = 512
density_prior = 1.0             # ρ 初始化
lambda_d = 0.01                 # mean(ρ) 权重
lambda_b = 0.02                 # 双峰项权重
bimodal_warmup_frac = 0.3
target_count = 384              # 对偶控制目标（E0.4：中位有效高斯=512，模型用满，从384起步）
count_tau_lr = 0.05
count_tau_init = 0.02
anneal_x_final = 2.0            # e 从 1 到 4
count_bucket_quantile = 0.95
```

**方向二**

```python
canonical_mode = "hard"
canonical_r0 = 0.70
canonical_s0 = 0.08
canonical_s_delta_max = 0.8
camera_z = 5.0
camera_iterations = 2
camera_iteration_detach = False
dual_camera_joint = True
dual_camera_ratio_hard = True
equiv_weight = 0.0
camera_unlock_frac = 0.10
camera_xview_warmup_frac = 0.25
camera_lr_scale = 0.1
```

### 8.3 两个必须固化的回归测试

这两条把本文的核心数学变成可执行断言，建议先于任何模型改动写好：

```python
def test_scale_focal_null_direction():
    """Φ_γ: x→γx, z→γz+(γ-1)c, s→γs, f 不变 ⇒ 渲染逐像素不变。"""
    model = build_fixed_v2()                       # camera_z=5.0, focal=560
    g = make_random_gaussians(n=64)                # means∈(-1,1), scales>0
    img0 = model.render_view_batch(*g, focal_length=560.0)
    for gamma in (0.5, 2.0, 4.0):
        g2 = phi_gamma(g, gamma, c=5.0)
        img1 = model.render_view_batch(*g2, focal_length=560.0)
        assert torch.allclose(img0, img1, atol=1e-4)


def test_hard_canonicalization_kills_null_direction():
    """hard canon 之后，同一条 Φ_γ 必须改变渲染结果，否则规范化无效。"""
    model = build_fixed_v2(canonical_mode="hard")
    ...
    assert not torch.allclose(img0, img1, atol=1e-3)
```

第一条如果失败，说明本文对零空间的推导有误，方向二需要重做分析；第二条如果失败，说明 v2 的 hard 规范化实现与文档不符。**先跑这两条，再动任何训练。**

---

## 9. 本地诊断实验结果（2026-12-12）

### 9.1 E0.3：零空间假设验证（离线统计）

**数据来源**：`paper/training_reports/20261205_symbreak_instability/epoch_summary.csv`，共 199 行。
**方法**：对每个 epoch 计算 `log(val_focal_mean)` 和 `log(val_gauss_rxy_mean)`，
统计 `Var(log_f)`、`Var(log_rxy)`、`Var(log_f + log_rxy)` 以及比值。
若漂移沿 Φ_γ 零空间方向，则 `log_f + log_rxy ≈ const`，比值应远小于 1。

**结果**：

| Run | Var(log_f) | Var(log_rxy) | Var(log_f + log_rxy) | 比值 | 结论 |
|---|---|---|---|---|---|
| **S1 双裁剪（无规范）** | 0.1227 | 0.0536 | 0.0238 | **0.19** | ✅ 零空间漂移确认 |
| **S13 双裁剪 + soft canon** | 0.0564 | 0.000223 | 0.0617 | **1.09** | ❌ 非零空间运动 |

S1 的 epoch 轨迹（focal 498→767，rxy 1.77→1.20，乘积 882→920，仅变化 4.3%）与零空间方向完全吻合：模型沿 Φ_γ 滑动，`f·r_xy ≈ const`。

**S13 的结论推翻了计划原稿对它的诊断**：soft canon 把 `r_xy` 锁得极紧（Var(log_rxy)=0.000223，几乎为零），focal 从 ep4 的 413 长到 ep156 的 835，这个增长不沿零空间，说明 **soft canon 已经消除了 Φ_γ 对称，focal 在获取真实信号**。S13 的问题不是"focal 还在漂移"，而是多目标损失（交叉重建 + 等变约束）让主重建 MSE 额外受损。

**修正结论**：
- 单独使用 soft canon（S13 的做法）**已经打破了零空间**，不需要换成 hard canon 来解决对称问题。
- 双裁剪没有规范化（S1）时，零空间仍然存在，focal 和 rxy 耦合漂移。
- **下一步的关键是解决 S13 的多目标不稳定**，而不是把 canon 从 soft 换成 hard。
  具体修复：两视图使用**共享光度增强**（`dual_crop_randaug photometric_shared`），消除颜色不一致带来的交叉重建噪声。

---

### 9.2 E0.1：opacity-ranked top-K Pareto 曲线

**使用 checkpoint**：`s1_fix_shared_detach_w01/fixed_seed44/best.pt`（ep97，canonical_mode=none，best_mse=0.016239）
**方法**：加载固定 512 高斯模型，推理时按 opacity 降序保留前 K 个高斯渲染，
统一用训练验证协议（4096 张 ImageNet val，mask 0.75，固定 perm，focal=560）。

**结果**：

| K | masked MSE | vs K=512 |
|---:|---:|---:|
| 64 | 0.26673 | +1542% |
| 96 | 0.22274 | +1272% |
| 128 | 0.18468 | +1037% |
| 160 | 0.15129 | +832% |
| 192 | 0.12254 | +655% |
| 256 | 0.07788 | +380% |
| 320 | 0.04752 | +193% |
| 384 | 0.02874 | +77% |
| 448 | 0.01894 | +17% |
| **512** | **0.01624** | **0%** |

**关键比较（插值估计 K=135）**：

```
固定 512 截断到 K=135 的 MSE ≈ 0.177（+988%）
count-only Fixed @K≈135 实际 MSE ≈ 0.019（+20%）
比值：count-only 比 naive 截断好约 9 倍
```

**修正结论（推翻原稿中"可变数量无价值"的判断）**：

1. **可变数量方向是有实质价值的**。count-only 模型用 135 个高斯达到 0.019 MSE，比固定 512 截断到 135 个（MSE ≈ 0.177）好 9 倍。这说明模型确实在**学习用更少的高斯紧凑表示图像**，而不只是稀疏化一个冗余集合。
2. **截断曲线极其陡峭**（K=448 就劣化 17%，K=384 劣化 77%），说明固定 512 训练的模型把高斯高度集中在关键区域，不能直接截断。**可变数量训练必须改变高斯的空间分布策略**，而不仅仅是减少数量。
3. **REINFORCE 是限制可变数量性能的机制问题**，而不是任务本身无意义。两个 count-only run 的最佳 MSE 分别是：Head max512 ep125 = **0.02200**（平均 K≈?，REINFORCE 反弹后未恢复），Fixed max1024 ep389 = **0.01944**（平均 K=134.8）。0.01944 比 naive 截断到 K=135（MSE ≈ 0.177）好 9 倍——这个对比才是方向一有价值的证据，0.02200 是同系列中更早/更不稳定的 run。两者不矛盾：都是用 ~135 个高斯，0.01944 的 Fixed run 训了更久且用了更大的 K 上限（max1024），说明**给模型更大的候选池加上更长的训练可以学得更紧凑**，REINFORCE 的 SNR 问题仍然存在，但并非完全无法收敛。
4. **P0 优先级的调整**：方向一不必先做 E0.1b（空间分层截断对照），直接进入 D1-B（密度场重构），因为 E0.1 已经足够证明可变数量有价值且机制需要换。

---

### 9.3 两个诊断对计划的统一修正

| 原计划判断 | 实验结论 | 修正方向 |
|---|---|---|
| soft canon 仍有 Φ_γ 漂移 | ❌ S13 Var(sum)/Var(f)=1.09，soft canon 已经打破零空间 | 相机方向聚焦修复 S13 的**多目标噪声**（共享光度增强），不必换 hard canon |
| naive 截断比 count-only 更好，可变数量无价值 | ❌ count-only 比截断好 9 倍 | 可变数量**有价值**，问题出在 REINFORCE 机制，应换密度场路径 |
| E0.1 若曲线平坦则方向一应放弃 | 曲线极陡，说明高斯**有高度非均匀分布**，对可变数量训练更有利 | 密度场 D1-B 的 anchor 分布应该学习图像内容驱动的稀疏性 |

**最高优先级修正**（相机方向）：在现有 S13 实验包（`versions/imagenet_pe2_lewm_3d_20261209/`）里把 `--dual-crop-randaug` 从 `full`（独立光度增强）改为 `photometric_shared`（共享光度增强），该开关已经存在于代码中，只需修改启动参数重新提交。这是已知成本最低、最有可能直接改善 S13 波动的单变量修改。

---

### 9.4 E0.4：opacity 分布 —— 现有模型用掉了多少容量

**数据来源**：同 §9.2 的 checkpoint（`s1_fix_shared_detach_w01/fixed_seed44/best.pt`，ep97），
4096 张 ImageNet val，mask 0.75，固定 perm，focal=560。
**脚本**：`work/diag_e04_opacity_hist.py`
**方法**：统计每图 512 个高斯经过 sigmoid 后的 opacity，计算各阈值下的计数分布与全分布直方图。

**每图有效高斯数**：

| threshold | mean | p5 | p50 | p95 |
|---:|---:|---:|---:|---:|
| 0.01 | 512.0 | 512 | 512 | 512 |
| 0.05 | 510.2 | 510 | 512 | 512 |
| **0.10** | **507.3** | **499** | **512** | **512** |
| 0.20 | 494.8 | 449 | 505 | 512 |
| 0.50 | 352.1 | 223 | 360 | 453 |

**全分布直方图（4096×512 = 2,097,152 个高斯）**：

```
[0.00,0.05)   0.3%   [0.25,0.30)   3.3%   [0.50,0.55)   7.1%   [0.75,0.80)   6.1%
[0.05,0.10)   0.6%   [0.30,0.35)   4.2%   [0.55,0.60)   7.2%   [0.80,0.85)   5.7%
[0.10,0.15)   0.9%   [0.35,0.40)   5.3%   [0.60,0.65)   7.2%   [0.85,0.90)   5.4%
[0.15,0.20)   1.5%   [0.40,0.45)   6.1%   [0.65,0.70)   6.9%   [0.90,0.95)   6.4%
[0.20,0.25)   2.3%   [0.45,0.50)   6.7%   [0.70,0.75)   6.5%   [0.95,1.00)  10.3%
```

**结论**：

1. **模型把 512 个名额用满了**。中位有效高斯（>0.1）是 **512**，p5 仍有 499。**不存在"本来就没用"、可以白捡的冗余。** 这与计划原稿 §2.0 中"若平均已有 300+，可变数量在推理侧几乎免费"的推断**正好相反**——数量减少在这里是有代价的，不是免费的。
2. **分布是单峰宽谱，不是双峰**。峰值在 0.50-0.65（合计 28.6%），另有 10.3% 落在 0.95-1.0。没有 AnySplat 那个双峰损失所假设的"明显该删 / 明显该留"的结构。这意味着 D1-B 的 `lambda_b`（双峰项）在**这个初始化下不会立刻起作用**——它需要一个足够的 warmup（`bimodal_warmup_frac=0.3`）让 ρ 先分化，否则只是把单峰往两端推。
3. **与 E0.1 完全自洽**。E0.1 显示 K=448 就劣化 17%、K=384 劣化 77%；E0.4 显示 opacity>0.2 的高斯平均有 494.8 个。**没有惰性高斯可以删**，所以任何截断都直接损失重建。两个独立诊断指向同一结论。
4. **对 `target_count` 的修正**：默认值 **256 → 384**。理由不是"384 更好"，而是**先分离变量**：固定 512 模型没有冗余，一上来压到 256 要求密度场同时学会"删哪里"和"删了怎么补"，两种失败模式混在一起无法诊断。384 先验证退火映射 + 阈值控制器本身是否稳定（E1.2），再下探（E1.3）。
5. **"可变数量"的收益必须来自重新分配，而不是删除**。既然原模型没有冗余，count-only 用 135 个高斯达到 0.019 MSE（vs 截断 0.177）这件事只能解释为：**它学出了一套完全不同的、更适合少量高斯的表示**。这正是 §2.2 中 `slot_offset_head`（cell 内子像素残差）不能被省掉的原因——位置自由度必须和数量自由度一起放开。

---

### 9.5 诊断汇总：三个实验对计划的影响

| 诊断 | 核心数字 | 对计划的改动 |
|---|---|---|
| E0.1 | count-only 比 naive 截断好 9×（0.019 vs 0.177） | 方向一保留，机制换为密度场；跳过 E0.1b |
| E0.3 | S1 比值 0.19（零空间确认）；S13 比值 1.09（已破缺） | hard canon 降级为可选项；新增 P0 任务 S13-fix |
| E0.4 | 中位有效高斯 = 512，p5 = 499 | `target_count` 256→384；必须放开 `slot_offset_head` |

**当前行动清单（按成本排序）**：

1. **S13-fix**（改 1 个启动参数，零代码）：`--dual-crop-randaug photometric_shared`，重跑 S13。
2. **E0.2**（1 天）：相机 `iterations` 1 vs 4，验证 3/4 死参数假设。
3. **D1-B / E1.2**（2 周）：密度场 + 退火二值化 + 阈值控制器，`target_count=384`。

**新增回归测试（必须固化）**：

```python
def test_density_anneal_monotone():
    """退火映射 e 从 1 增到 4 时，同一 ρ 的 gate 必须单调不增，
    且 ρ=0.5 处始终 gate=0.5（不动点）。"""
    for rho in torch.linspace(-6, 6, 64):
        gates = [anneal_gate(rho, e).item() for e in (1.0, 1.5, 2.0, 3.0, 4.0)]
        assert gates == sorted(gates, reverse=True)

def test_slot_offset_bounded():
    """slot_offset_head 的输出必须被限制在半个 cell 内，
    否则高斯会跨 cell 漂移，破坏 anchor 与高斯的对应关系。"""
    delta = model.slot_offset_head(torch.randn(4, 512, 512))
    cell = 1.0 / 8
    assert delta.abs().max() <= cell / 2 + 1e-6
```

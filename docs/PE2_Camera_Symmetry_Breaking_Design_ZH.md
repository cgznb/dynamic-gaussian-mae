---
title: "Paper-Exact v2 GMAE 打破相机–高斯等价对称性：三类方案完整代码修改设计规范"
subtitle: "面向 Codex 的逐文件架构设计、严格几何推导、CUDA 安全实现与自动化验收方案"
date: "2026 年 12 月 3 日"
lang: zh-CN
baseline_commit: "cb8d2ac7b11e9abcf462773dbe70030bc818ae8f"
baseline_package: "versions/imagenet_paper_exact_v2_20261202"
target_package: "versions/imagenet_paper_exact_v2_cam_symbreak_20261203"
---

# 0. 阅读说明与核心结论（Codex 执行前必读）

本规范针对仓库 `cgznb/dynamic-gaussian-mae` 中已完成 9 项论文对齐的 **Paper-Exact v2 透视相机套件**（[versions/imagenet_paper_exact_v2_20261202](file:///personal_fast_storage/GMAE/versions/imagenet_paper_exact_v2_20261202)），给出打破 **「相机–高斯等价对称性（Camera–Gaussian Equivalence Symmetry）」**、使模型在单张自然图像上预测出**逐图显著差异且具备真实几何意义的相机参数**的完整代码修改设计。

本文覆盖并统一设计三类方法（既可独立消融，也可通过正交 CLI 参数任意组合）：

1. **方案 ①（同图双裁剪重投影一致性 + 相对相机等变性）**：同一张 ImageNet 图像采样两个重叠裁剪框（View A / View B），用 View A 解码的 3D 高斯配合 View B 预测的相机渲染 View B，并联合精确的相对裁剪相机等变约束与批均值零漂移锚定。**纯自监督、零外部标签**。
2. **方案 ②（弱相机监督：EXIF 焦距 + 预训练单目相机估计器离线伪标签）**：构建与 `imagenet1k_index_v1.json.gz` 严格索引对齐的离线 `.npz` 相机标签缓存（含 EXIF 提取器与 GeoCalib/MoGe 离线教师提取器双路径），在训练数据管线中实现**裁剪感知内参变换（`TrackedRandomResizedCrop`）**与物理焦距–规范深度无死区对齐，**训练期零在线教师算力开销、零新增训练环境依赖**。
3. **方案 ③（高斯规范 3D 空间先验与尺度约束）**：通过不透明度加权 3D 质心清零（含 $z$ 轴防深度作弊）、XY 空间扩散半径规范化与 3D 物理尺度先验/硬商空间归一化，从根源上切断解码器替相机吸收全局缩放与平移的通路。提供 `soft`（软正则）与 `hard`（结构硬商空间）双模式，**训练计算开销约 `1.0×`（几乎零额外耗时）**。

> **核心工程决策（统一包、严格隔离、正交组合）**：
> 全部三类方案**统一落盘在一个新建隔离实验包** `versions/imagenet_paper_exact_v2_cam_symbreak_20261203/` 中，共享一套升级后的**解析 `M`-matrix 透视光栅化器**（同时兼容 `world_xy` 与 `principal_point`）、统一相机诊断指标（含验证期自动反事实均值相机消融）与正交 CLI 开关。**全部新增开关关闭时，行为与 `Paper-Exact v2` 保持 Step-0 逐 bit 等价。**

---

# 1. 现状诊断、数学根因与 5 条不可违背的工程红线

## 1.1 实证现状：Paper-Exact v2（透视 Pinhole）仍存在相机逐图坍塌

核查截至 `2026-12-03 08:08 UTC` 集群正在运行的 `Paper-Exact v2`（`pinhole, z=5.0, fx=560.0, peak_lr=1.6e-3, RandAug(9,0.5)`）实测 `metrics.csv`：

| 变体 | 当前轮次 | `val_masked_mse` | `val_focal_mean ± std` | 焦距变异系数 `CV` | `val_tx_std` | `val_ty_std` | 现象定性 |
|---|---:|---:|---:|---:|---:|---:|---|
| `fixed` | Ep 35 | `0.017825` | `560.00 ± 0.000` | `0.000%` | `0.0` | `0.0` | 固定基线 |
| `camera_head` | Ep 63 | `0.016941` | `456.62 ± 0.055` | **`0.012%`** | `3.56e-5` | `5.35e-5` | 收敛为数据集全局常数 |
| `camera_token` | Ep 40 | `0.017426` | `452.18 ± 0.000` | **`0.000%`** | `3.63e-5` | `1.21e-5` | 完全退化为全局常数 |

这与此前 v1（正交相机 400ep）反事实消融的结论完全一致：单图重建下相机分支自发完成了一次**数据集级全局焦距重标定**（在 `z=5.0, x∈[-1,1]` 下，前表面 `z=-1` 的深度为 `4.0`，恰好在 `f = 112 × 4 = 448` 处对齐 `224×224` 画幅边缘不裁切），随后由于**相机–高斯连续规范对称性**，逐图变化被解码器的 512 个高斯完全吸收。

## 1.2 精确数学根因（对照 `paper_exact_gmae.py:624-779`）

在当前 [paper_exact_gmae.py](file:///personal_fast_storage/GMAE/versions/imagenet_paper_exact_v2_20261202/src/paper_exact_gmae.py#L624-L750) 中：
- 解码器输出 512 个无约束 3D 高斯：$\mu_i = (x_i, y_i, z_i) = \tanh(\hat{\mu}_i) \in (-1, 1)^3$，$s_i = \text{sf}\cdot\sigma(\hat{s}_i) \in (0, 1)^3$，$q_i = \operatorname{norm}(\sigma(\hat{q}_i))$，$o_i = \sigma(\hat{o}_i)$，$c_i = \sigma(\hat{c}_i)$。
- 相机头输出 3 维参数 $(\Delta\log f, t_x, t_y)$，令 $\text{zoom} = e^{\Delta\log f}$，$f = f_0 \cdot \text{zoom}$（$f_0 = 560, c_0 = 112, z_c = 5$）。
- 透视投影坐标与 2D 协方差（EWA splatting）满足：
  $$u_i = f_0 \cdot \text{zoom} \cdot \frac{x_i + t_x}{z_i + z_c} + c_0, \qquad v_i = f_0 \cdot \text{zoom} \cdot \frac{y_i + t_y}{z_i + z_c} + c_0, \qquad \Sigma_{2\text{D},i} \propto \left(\frac{f_0 \cdot \text{zoom}}{z_i + z_c}\right)^2 s_i^2$$

在**单张图像重建损失**下存在三条连续等价对称轨道（Gauge Symmetries）：
1. **平移对称（严格等价）**：$(t_x, t_y) \mapsto (t_x + \delta_x, t_y + \delta_y)$ 同时 $(x_i, y_i) \mapsto (x_i - \delta_x, y_i - \delta_y)$，渲染像素与梯度严格不变。
2. **缩放–坐标/尺度对称（近似严格等价）**：$\text{zoom} \mapsto \alpha \cdot \text{zoom}$ 同时 $(x_i, y_i) \mapsto (x_i/\alpha, y_i/\alpha)$ 且 $(s_{x,i}, s_{y,i}) \mapsto (s_{x,i}/\alpha, s_{y,i}/\alpha)$，2D 投影高度等价。
3. **缩放–深度平移对称（隐蔽漏洞）**：$\text{zoom} \mapsto \alpha \cdot \text{zoom}$ 同时整体深度偏移 $z_i + z_c \mapsto \alpha(z_i + z_c)$，可在不改变 $(x_i, y_i, s_i)$ 的情况下吸收相机缩放。

因为 Decoder 已通过 `decoder_pos_embed` 精准知晓所有可见 patch 的 2D 像素坐标，直接在高斯侧吸收每张图的构图平移与尺度比通过瓶颈相机头更直接，因此三类方案必须分别从**跨视角约束（①）**、**外部几何锚定（②）**、**商掉高斯侧规范自由度（③）**打破上述三条对称轨道。

## 1.3 Codex 实施时必须严格遵守的 5 条工程红线

| 编号 | 工程红线 | 具体要求与原因 |
|---|---|---|
| **R1** | **严禁原地修改已封存运行包** | `versions/imagenet_paper_exact_v2_20261202/` 正在 Zenith 集群由 watchdog 守护运行并受 `source_seal.json` 校验。必须完整复制到新目录 `versions/imagenet_paper_exact_v2_cam_symbreak_20261203/` 并在新目录内开发，配合新顶层入口 `scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh` 和独立 `RUN_ROOT`。 |
| **R2** | **`gsplat 1.5.3` CUDA 安全铁律（防崩溃 + 防 TF32 精度漂移）** | 本机 `.venv` 已实测：`gsplat 1.5.3` 的 `Ks.grad` 恒为 `None`，且 `viewmats` 带梯度会在驱动 `12090` 上触发 `ProjectionEWA3DGSFused.cu` Warp 分支硬件崩溃（`unspecified launch failure`）。因此**所有相机参数（焦距、主点偏移、世界平移、可选旋转）必须用纯 PyTorch 逐元素 IEEE FP32 公式解析折叠进 `(p_cam, covars)`**（**禁止对 3×3 小矩阵使用易被 A100 TF32 截断的 `@` 矩阵乘**，用逐元素外积求和 `(mrs.unsqueeze(2) * mrs.unsqueeze(1)).sum(dim=-1)`），传入 `gsplat.rasterization` 的 `viewmat_id` 与 `Ks_const` **永远保持 `requires_grad=False`**。 |
| **R3** | **保留全部 9 项 Paper-Exact v2 论文对齐** | 严禁回退 `mae256` 线性缩放（`peak_lr=1.6e-3`）、`Conv2d PatchEmbed + ImageNet norm`、固定 2D Sin-Cos 位置编码、Decoder 保留 `CLS`、四元数 `sigmoid`、`xavier_uniform_` + `LayerNorm(eps=1e-6)`、`bf16` + 渲染内部 `fp32`、`--camera-lr-scale 0.1` + `--clip-grad-norm 1.0`。 |
| **R4** | **三变体兼容与 DDP 无悬空参数** | 所有改动兼容 `fixed`、`camera_head`、`camera_token` 三变体；DDP 保持 `find_unused_parameters=False`，任何稀疏标签全为 0 的 micro-batch（如 EXIF）或开关路径都不得让已注册参数脱离计算图。 |
| **R5** | **训练零新增 pip 依赖与断点恢复完整性** | 训练主环境 `.venv`（`torch 2.1.0+cu121`, `torchvision 0.16.0`, `gsplat 1.5.3`, `einops`, `numpy`, `PIL`）**不强制新增第三方包**；所有离线教师推理与训练解耦；所有新增超参必须写入 `RESUME_INVARIANT_KEYS` 与 `config.json`，支持 `--auto-resume` 精准跨步/跨轮恢复。 |

---

# 2. 公共底层升级（三类方案共享基础设施）

在实现 ①、②、③ 之前，先在 `src/paper_exact_gmae.py` 和 `training/train_imagenet_paper_exact_v2_ddp.py`（重命名为 `train_cam_symbreak_ddp.py`）中构建以下 **4 个公共底层组件**，确保三方案在统一坐标系与统一诊断口径下无缝协同。

## 2.1 统一解析 `M`-Matrix 透视光栅化器（支持 `principal_point` 与 `world_xy`）

### 为什么需要新增 `camera_shift_mode="principal_point"`？
- 在原版 `world_xy` 模式下，$u_i = f \frac{x_i + t_x}{z_i + z_c} + c_0$，改变 $t_x$ 会按 $\frac{1}{z_i + z_c}$ 产生 **3D 视差（近大远小位移）**。
- 但**方案 ①（同图双裁剪）**与**方案 ②（单图 `RandomResizedCrop` 派生主点偏移）**中，同一张照片的两个裁剪框共享同一光心，几何上是纯粹的**内参变化 $(f, c_x, c_y)$，不存在 3D 视差**！若硬用 `world_xy` 拟合 2D 裁剪平移，会迫使所有高斯压扁到同一深度平面 $z_i \equiv \text{const}$，破坏下游 VOC/BSDS 深度分层结构。
- 在 `principal_point` 模式下，相机预测 3 参数 $(\Delta\log f, p_x, p_y)$，定义：
  $$f = f_0 \cdot \text{zoom} = f_0 e^{\Delta\log f}, \qquad c_x = c_0 (1 + p_x), \qquad c_y = c_0 (1 + p_y)$$
  令 $z' = z + z_c$，构造精确线性变换矩阵：
  $$M = \begin{pmatrix} 1 & 0 & s_x \\ 0 & 1 & s_y \\ 0 & 0 & \text{zoom}^{-1} \end{pmatrix}, \qquad s_x = \frac{c_0 p_x}{f}, \qquad s_y = \frac{c_0 p_y}{f}$$
  将高斯均值与 3D 协方差变换为 $p' = M \begin{pmatrix} x \\ y \\ z' \end{pmatrix}$、$\Sigma' = M R \operatorname{diag}(s^2) R^\top M^\top$，再用**常量** $K_0(f_0, c_0, c_0)$ 和**常量** $V = I_4$ 送入 `gsplat.rasterization`。
- **精确性证明与 A100 实测**：
  - 投影中心：$f_0 \frac{p'_x}{p'_z} + c_0 = f_0 \frac{x + s_x z'}{z'/\text{zoom}} + c_0 = f \frac{x}{z'} + c_0(1 + p_x)$（严格恒等）；
  - EWA 2D 协方差：因 $\pi_0(M p) \equiv \pi_{f, c_x, c_y}(p)$，由链式法则 $J_{\pi_0}(Mp) M = J_{\pi_{f,c_x,c_y}}(p)$，故 $J_{\pi_0}(p') \Sigma' J_{\pi_0}(p')^\top \equiv J_{\pi_{f,c_x,c_y}}(p) \Sigma J_{\pi_{f,c_x,c_y}}(p)^\top$（严格恒等）；
  - 深度排序：$p'_z = z' / \text{zoom}$ 为正标量缩放，前后遮挡顺序 100% 不变；
  - **已在当前 A100 实测验证**：采用逐元素 IEEE FP32 计算后，与原生 `gsplat(Ks(f, cx, cy), viewmat(z=5))` 相比，`rgb` 最大绝对误差 **`4.29e-6`**，`conics` 最大误差 **`7.51e-6`**，且 `log_f / px / py` 均获精确解析梯度，同时完全规避 `gsplat` 的 `Ks.grad=None` 和 `v_viewmats` Warp 崩溃。

### 精确参考代码（替换 `PaperExactGMAEBase.rasterize` 的 `pinhole` 分支）

```python
# 新增常量
CAMERA_SHIFT_MODES = ("world_xy", "principal_point")
CAMERA_Z_MODES = ("fixed", "dolly_zoom")

# 在 PaperExactGMAEBase.__init__ 中新增配置项：
#   camera_shift_mode: str = "world_xy"       # 方案①/②推荐 "principal_point"；方案③两者皆可（推荐 "principal_point" 或 "world_xy"）
#   camera_z_mode: str = "fixed"              # 方案②可选 "dolly_zoom"（见 4.4 节）
#   camera_max_log_focal_delta: float = 0.0   # 0.0 表示无界（向后兼容 v2）；破缺模式推荐 1.2 (zoom ∈ [0.30, 3.32])
#   camera_max_shift: float = 0.0             # 0.0 表示无界（向后兼容 v2）；破缺模式推荐 1.5
#   xy_bound: float = 1.0                     # 1.0 等价原版 tanh；破缺模式推荐 2.5，防白边死区

def _camera_from_parameters(
    self, camera_parameters: torch.Tensor, base_focal_length: float
) -> torch.Tensor:
    if camera_parameters.ndim != 2 or camera_parameters.shape[-1] != 3:
        raise ValueError(f"Expected (B, 3), got {tuple(camera_parameters.shape)}")
    base_focal = camera_parameters.new_tensor(float(base_focal_length))
    log_f, s1, s2 = camera_parameters.unbind(dim=-1)
    if self.camera_max_log_focal_delta > 0.0:
        b = float(self.camera_max_log_focal_delta)
        log_f = b * torch.tanh(log_f / b)
    if self.camera_max_shift > 0.0:
        ms = float(self.camera_max_shift)
        s1 = ms * torch.tanh(s1 / ms)
        s2 = ms * torch.tanh(s2 / ms)
    focal = base_focal * torch.exp(log_f)
    return torch.stack((focal, s1, s2), dim=-1)  # 语义: (focal, tx/px, ty/py)
```

在 `rasterize(...)` 的 `pinhole` 分支中（**严格保持 `torch.autocast(..., enabled=False)` 与逐元素 FP32，不使用 `@` 防 TF32 截断**）：

```python
if self.camera_model == "pinhole":
    inv_zoom = one / zoom
    if self.camera_z_mode == "dolly_zoom":
        # 方案②进阶透视耦合模式：f=560 时 cam_z_eff = 560/112 = 5.0（与 v2 Step-0 完全一致）
        cam_z_eff = torch.clamp(focal / cx, min=1.5)
    else:
        cam_z_eff = cam_z

    if self.camera_shift_mode == "principal_point":
        tx_w = zero
        ty_w = zero
        sx = (cx * shift_x) / focal
        sy = (cy * shift_y) / focal
    else:  # "world_xy" (严格兼容 Paper-Exact v2)
        tx_w = shift_x
        ty_w = shift_y
        sx = zero
        sy = zero

    z_cam = means_f[:, 2] + cam_z_eff
    p_cam = torch.stack(
        (
            means_f[:, 0] + tx_w + sx * z_cam,
            means_f[:, 1] + ty_w + sy * z_cam,
            z_cam * inv_zoom,
        ),
        dim=-1,
    )
    rot = quat_to_rotmat(quats_f)
    rs = rot * scales_f.unsqueeze(-2)  # [N, 3, 3]
    mrs = torch.stack(
        (
            rs[:, 0, :] + sx * rs[:, 2, :],
            rs[:, 1, :] + sy * rs[:, 2, :],
            rs[:, 2, :] * inv_zoom,
        ),
        dim=1,
    )
    # 纯 IEEE FP32 外积求和（免疫 A100 TF32 矩阵乘精度截断）
    covars = (mrs.unsqueeze(2) * mrs.unsqueeze(1)).sum(dim=-1)
    viewmat_id = torch.eye(4, device=device, dtype=dtype).unsqueeze(0)
    rgb_image, alpha, metadata = rasterizer(
        p_cam, None, None, opacities_f, colors_f, viewmat_id, Ks,
        image_width, image_height,
        covars=covars,
        camera_model="pinhole",
        rasterize_mode="classic",
        packed=False,
        backgrounds=backgrounds,
    )
```

> **性能可选优化（批处理光栅化 `--batched-rasterize`）**：本机 A100 已验证 `gsplat 1.5.3` 原生支持 `[B, N, 3]` + `covars=[B, N, 3, 3]` + `viewmat=[B, 1, 4, 4]` + `Ks=[B, 1, 3, 3]` + `backgrounds=[B, 1, 3]` 批处理光栅化（返回 `[B, 1, H, W, 3]`）。建议在 `render_gaussians_batch(...)` 中实现向量化批处理渲染，并保留 `--no-batched-rasterize` 逐图回退开关（单元测试中校验两者最大误差 `< 1e-5`）。这对方案 ①（每步渲染 3–4 次视图）可带来显著吞吐提升。

## 2.2 宽视场坐标界 `xy_bound`（解决广角与相机平移的四角白边死区）

在原版 `decode_gaussian_params` 中，`means = torch.tanh(raw_means) ∈ (-1, 1)^3`。
- 当相机预测广角（如 `focal = 280`，`zoom = 0.5`）或显著平移（如 `px = 0.5`）时，画幅角落对应的世界坐标可达 `|x|, |y| ≈ 2.0`。
- 若 `xy` 硬锁死在 `(-1, 1)`，画幅外圈无法被任何高斯覆盖（永久纯白底），巨大的重建 MSE 会**把相机强行逼回 `(focal≈455, shift=0)`**！
- **解法**：对 `xy` 采用原点导数为 `1.0` 的平滑展宽映射，对 `z` 保持 `(-1, 1)` 安全深度范围：
  ```python
  if self.xy_bound == 1.0:
      means_xy = torch.tanh(raw_means[..., :2])
  else:
      b = float(self.xy_bound)
      means_xy = b * torch.tanh(raw_means[..., :2] / b)
  means_z = torch.tanh(raw_means[..., 2:3])
  ```
  - 当 `xy_bound = 1.0` 时严格退化为原版 `Paper-Exact v2`；
  - 启用方案 ① / ② / ③ 任意一种时，默认设 `--xy-bound 2.5`（原点附近梯度与 `tanh` 相同，同时支持 `zoom` 低至 `0.4`、`shift` 达 `±1.5` 而无白边截断）。

## 2.3 模型前向解耦：`forward_single_view` 与 `render_from_decoded`

为同时服务单视图（方案 ② / ③）与双视图交叉渲染（方案 ①），在 `PaperExactGMAEBase` 中拆出三个清晰方法：

1. `predict_view_state(img, *, focal_length, scale_factor, masking_ratio=None, rand_perm=None) -> dict`：
   - 执行 `encode_visible` → `enc_to_dec` → `decoder`（保留 `CLS` + 固定 2D Sin-Cos）→ `_predict_camera_parameters` → `to_gaussians` → `decode_gaussian_params`（含方案 ③ 的硬/软规范化统计）。
   - 返回字典包含：`gt_patches, masked_indices, unmasked_indices, means, quats, scales, opacities, colors, gaussian_stats, camera_parameters, cameras, effective_camera_parameters`。
   - **注意**：`effective_camera_parameters` 为经过可选平滑截断（`camera_max_log_focal_delta` / `camera_max_shift`）后实际生效的 `(log_f, s1, s2)`，用于方案 ① 的等变损失与方案 ② 的弱监督损失，确保损失监督的正是送入光栅化器的量！
2. `render_view_batch(means, quats, scales, opacities, colors, *, focal_length, cameras=None) -> torch.Tensor`：
   - 输入 `[B, K, ...]` 高斯参数与任意 `[B, 3]` 相机张量（既可以是本视图相机 `cameras_a`，也可以是另一视图相机 `cameras_b` 或验证期反事实均值相机 `mean_cam`），返回 `[B, 3, H, W]` `float32` 渲染图。
3. `compute_patch_mse_metrics(pred_imgs_f32, gt_patches_f32, masked_indices, unmasked_indices, loss_target, loss_reduction)`：
   - 统一计算 `loss, masked_mse_per_img, full_mse_per_img, visible_mse_per_img`。

## 2.4 统一相机破缺诊断指标（写入 `evaluate_validation`、`metrics.csv`、`events.jsonl`）

只看 `val_focal_std` 不足以证明相机真的起作用（因为可能学出无意义的噪声）。因此在 `evaluate_validation` 中统一新增以下**必测破缺判据**（零额外训练开销，在固定 512 张验证子集上仅多做 2 次前向光栅化，耗时 < 2 秒）：

| 新增验证指标 | 定义 | 当前坍塌版实测值 | 真正打破对称后的健康目标 |
|---|---|---:|---|
| `val_focal_cv` | `val_focal_std / max(val_focal_mean, 1e-6)` | `0.0000`–`0.00012` | **`> 0.05`（5%–30%）** |
| `val_shift_rms` | `sqrt(val_tx_std^2 + val_ty_std^2)` | `~5e-5` | **`> 0.05`**（若启用平移破缺） |
| `val_cf_pred_cam_mse` | 512 张验证图用各自预测相机 `C_i` 渲染的 `full_mse` | `~0.015` | 参考基准 |
| `val_cf_mean_cam_mse` | 将 512 张图全部强制替换为验证集均值相机 $\bar{C}$ 渲染的 `full_mse` | 几乎等于 `pred` | 应显著恶化 |
| **`val_cf_delta_mse`** | **`val_cf_mean_cam_mse - val_cf_pred_cam_mse`** | **`+2e-6`（坍塌铁证）** | **`> 5e-4` ~ `1e-2`（证明逐图相机真的在参与单图重建！）** |
| **`val_cf_shuffle_delta_mse`** | 将 batch 内相机循环错配 `C_{(i+1)%B}` 渲染的 MSE 增量 | `~0` | **`> 1e-3`（证明相机与图像内容强绑定）** |
| `val_gauss_centroid_xy_rms` | 不透明度加权高斯 XY 质心模长均值 | 自由漂移 | 方案 ③ 下趋近 `0` |
| `val_gauss_centroid_z_abs` | 不透明度加权高斯 Z 质心绝对值均值 | 自由漂移 | 方案 ③ 下趋近 `0` |
| `val_gauss_rxy_mean` / `std` | 不透明度加权 XY 半径均值与跨图标准差 | 跨图变化大 | 方案 ③ 下锁定到 `r0` |
| `val_gauss_gscale_mean` / `std` | 不透明度加权 3D 尺度几何均值与跨图标准差 | 跨图变化大 | 方案 ③ 下锁定到 `s0` |

---

# 3. 方案 ① 详细代码修改设计：同图双裁剪重投影一致性 + 相对相机等变性

## 3.1 几何原理与公式推导（严格无视差冲突）

设同一张原始图像（先做一次**共享** `RandomHorizontalFlip`，彻底消除左右翻转符号歧义）分辨率为 $(W_0, H_0)$，在其上采样两个有重叠的**正方形裁剪框**（正方形 `ratio=(1,1)` 保证各向同性焦距，无纵横比拉伸畸变）：
- **View A**：裁剪框 `(top_a, left_a, L_a, L_a)`，中心 $(cx_A, cy_A) = (\text{left}_A + L_A/2,\; \text{top}_A + L_A/2)$，缩放到 $S \times S$（$S=224, c_0=112$）。
- **View B**：裁剪框 `(top_b, left_b, L_b, L_b)`，中心 $(cx_B, cy_B) = (\text{left}_B + L_B/2,\; \text{top}_B + L_B/2)$，缩放到 $S \times S$。

同一原图物理像素在 View A（坐标 $u_A$）与 View B（坐标 $u_B$）之间满足**精确仿射关系**：
$$u_B - c_0 = \alpha_{A\to B}(u_A - c_0) + c_0 \tilde{\beta}_{x,A\to B}, \qquad v_B - c_0 = \alpha_{A\to B}(v_A - c_0) + c_0 \tilde{\beta}_{y,A\to B}$$
其中：
$$\alpha_{A\to B} = \frac{L_A}{L_B}, \qquad \tilde{\beta}_{x,A\to B} = \frac{2(cx_A - cx_B)}{L_B}, \qquad \tilde{\beta}_{y,A\to B} = \frac{2(cy_A - cy_B)}{L_B}$$
反向变换严格对称：$\alpha_{B\to A} = L_B / L_A = \alpha_{A\to B}^{-1}$，$\tilde{\beta}_{B\to A} = -\tilde{\beta}_{A\to B} / \alpha_{A\to B}$。

在 `camera_shift_mode="principal_point"` 下，若 View A 预测出的 3D 高斯 $G_A$ 用 View A 预测的相机 $C_A = (f_A, p_{x,A}, p_{y,A})$ 渲染为 $I_A$，而**同一套 3D 高斯 $G_A$** 用 View B 独立预测的相机 $C_B = (f_B, p_{x,B}, p_{y,B})$ 渲染必须对齐 $I_B$，则两相机必然满足**精确的相对等变恒等式**：
$$\Delta\log f_B - \Delta\log f_A = \log \alpha_{A\to B}$$
$$p_{x,B} - \alpha_{A\to B} p_{x,A} = \tilde{\beta}_{x,A\to B}, \qquad p_{y,B} - \alpha_{A\to B} p_{y,A} = \tilde{\beta}_{y,A\to B}$$

**为何此设计能彻底打破等价对称性？**
1. **单图输入、跨图渲染**：Encoder/Decoder 每次只看**单张** 75% 遮挡图像（View A 不知道 View B 的存在，View B 也不知道 View A 的存在）。如果相机头试图坍塌为常数 $C_A = C_B = C_{\text{const}}$，则 $\mathcal{R}(G_A, C_B) \equiv \mathcal{R}(G_A, C_A) \approx I_A \neq I_B$，交叉重投影 MSE 必然飙升，且等变损失 $\mathcal{L}_{\text{equiv}}$ 直接对 $\log \alpha \neq 0$ 与 $\tilde{\beta} \neq 0$ 产生强梯度！
2. **迫使高斯进入规范场景系**：为了使 $G_A$ 既能经 $C_A$ 还原 $I_A$、又能经 $C_B$ 还原 $I_B$，解码器必须把物体/场景放在**裁剪不变的规范 3D 坐标系**中，而把裁剪带来的远近缩放与构图偏移全部交由单图相机分支 $(f, p_x, p_y)$ 预测！

## 3.2 数据管线改动（`training/imagenet_data.py`）

### 3.2.1 新增 `PhotometricRandAugment`
原版 `TimmStyleRandAugment` 包含几何算子 `Rotate / ShearX / ShearY / TranslateX / TranslateY`，若对 View A / View B 各自随机施加不同几何扭曲，会破坏精确的 $(\alpha, \tilde{\beta})$ 对应关系。
- 新增 `PhotometricRandAugment(TimmStyleRandAugment)`：重写 `_augmentation_space`，**仅保留 9 个纯光度算子**：`Identity, AutoContrast, Equalize, Solarize, Color, Posterize, Contrast, Brightness, Sharpness`（保留相同的 `m=9.0, mstd=0.5, num_ops=2` 强度分布）。
- 提供开关 `--dual-crop-randaug {photometric, none}`（默认 `photometric`）。

### 3.2.2 新增 `PairedDualCropTransform` 与 `DualCropImageNetDataset`
支持两种裁剪采样策略（`--dual-crop-sampling {nested, overlap}`，**默认推荐 `nested`**）：

1. **`nested`（推荐默认）**：
   - 先采样大框 View A：边长 $L_A = \text{round}(\min(W_0, H_0) \cdot s_A)$，其中面积比 $s_A^2 \sim U(0.45, 1.0)$（即 $s_A \in [0.67, 1.0]$），随机合法位置 `(top_a, left_a)`。
   - 再在 View A 内部采样嵌套子框 View B：缩放比 $r = L_B / L_A \sim U(0.50, 0.85)$（保证 $\alpha_{A\to B} = L_A / L_B \in [1.18, 2.0]$，永不退化为 1.0），在 `[top_a, top_a + L_a - L_b]`、`[left_a, left_a + L_a - L_b]` 内均匀采样 `(top_b, left_b)`。
   - **随机角色对调（50% 概率互换 A/B）** 或保持 A 为大框、B 为小框但双向对称损失（推荐**保持对称双向损失 + 50% 互换**，确保单图视角覆盖完整缩放范围 `[0.33, 1.0]` 边长 / `[0.11, 1.0]` 面积，近似原论文 `scale=(0.2, 1.0)`）。
   - **优势**：大框 $\to$ 小框的像素重叠率恒为 **100%**（零裁边死区），小框 $\to$ 大框也有 **25%–72%** 的清晰重叠区！
2. **`overlap`（通用重叠双裁剪）**：
   - 独立采样两个正方形裁剪框 $s_A^2, s_B^2 \sim U(0.25, 1.0)$，拒绝采样最多 20 次直到交集面积占各自面积均 $\ge \text{min\_overlap}$（默认 `0.30`），失败时回退到 `nested`。

**精确重叠像素掩码计算（严格防 bicubic 边缘振铃）**：
对任意一对正方形框 `(top_a, left_a, L_a)` 与 `(top_b, left_b, L_b)`：
```python
ox0 = max(left_a, left_b)
oy0 = max(top_a, top_b)
ox1 = min(left_a + L_a, left_b + L_b)
oy1 = min(top_a + L_a, top_b + L_b)

def box_in_view(ox0, oy0, ox1, oy1, left_v, top_v, L_v, S, margin_px=2):
    x0 = (ox0 - left_v) / float(L_v) * S
    x1 = (ox1 - left_v) / float(L_v) * S
    y0 = (oy0 - top_v) / float(L_v) * S
    y1 = (oy1 - top_v) / float(L_v) * S
    # 收缩 margin_px=2 像素避开 bicubic 边界混合伪影
    ix0 = max(0, min(S, int(math.ceil(x0 + margin_px))))
    ix1 = max(ix0, min(S, int(math.floor(x1 - margin_px))))
    iy0 = max(0, min(S, int(math.ceil(y0 + margin_px))))
    iy1 = max(iy0, min(S, int(math.floor(y1 - margin_px))))
    return (iy0, ix0, iy1, ix1)
```
`DualCropImageNetDataset.__getitem__` 返回：
```python
(img_a, img_b, crop_meta, label, index)
# 其中 crop_meta 为定长 float32 张量或字典（默认张量方便 DataLoader 高效 collate）：
#   alpha_a2b, beta_x_a2b, beta_y_a2b,          # A -> B 归一化参数
#   alpha_b2a, beta_x_b2a, beta_y_b2a,          # B -> A 归一化参数
#   box_in_b: (by0, bx0, by1, bx1) (long[4]),   # A 在 B 图像中的有效像素重叠框
#   box_in_a: (ay0, ax0, ay1, ax1) (long[4]),   # B 在 A 图像中的有效像素重叠框
```

## 3.3 模型前向与四项损失设计（`src/paper_exact_gmae.py`）

新增 `PaperExactGMAEBase.forward_dual_crop(...)`：
1. **独立单视图编解码**：分别对 `img_a` 与 `img_b` 调用 `predict_view_state(...)`（各自独立的 75% 随机 patch mask），得到 `state_a`（含 $G_A, C_A$）与 `state_b`（含 $G_B, C_B$）。
2. **四次渲染（或三次非对称渲染）**：
   - 自重建渲染：$\hat{I}_A = \mathcal{R}(G_A, C_A)$，$\hat{I}_B = \mathcal{R}(G_B, C_B)$；
   - 交叉重投影渲染：
     - **A → B**：用 $G_A$ 和 $C_B$ 渲染 $\hat{I}_{A\to B} = \mathcal{R}(G_A^{\text{(opt detach)}}, C_B)$；
     - **B → A**（当 `--dual-crop-symmetric` 开启，默认 `True`）：用 $G_B$ 和 $C_A$ 渲染 $\hat{I}_{B\to A} = \mathcal{R}(G_B^{\text{(opt detach)}}, C_A)$。
   - **关于 `fixed` 变体的边界处理**：当 `variant == "fixed"` 时，不存在可学习相机 $C_A, C_B$。若用户以 `--variant fixed` 跑方案 ① 对照，将用于交叉渲染的相机设为**几何搬运后的固定相机** $\mathcal{T}_{A\to B}(C_{\text{fixed}}) = (\alpha_{A\to B} f_0,\; \tilde{\beta}_{x,A\to B},\; \tilde{\beta}_{y,A\to B})$，同时 `equiv_loss = 0`、`anchor_loss = 0`，使 `fixed` 依然能作为公平的「双裁剪自监督表征对照基线」运行不报错。
3. **四项总损失**：
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{self}} + w_{\text{xview}}(t) \cdot \mathcal{L}_{\text{xview}} + w_{\text{equiv}}(t) \cdot \mathcal{L}_{\text{equiv}} + \lambda_{\text{anchor}} \cdot \mathcal{L}_{\text{anchor}}$$
   - **① 自重建掩码损失**（对齐 Paper-Exact v2）：
     $$\mathcal{L}_{\text{self}} = \frac{1}{2}\left(\mathcal{L}_{\text{masked}}(\hat{I}_A, I_A) + \mathcal{L}_{\text{masked}}(\hat{I}_B, I_B)\right)$$
   - **② 交叉视图重投影像素 MSE**（在精确重叠像素掩码 $M_{A\to B}, M_{B\to A}$ 上计算，默认对重叠区内**全部像素**算 MSE，因 View A 未见过 View B 裁剪帧，全像素提供致密相机梯度）：
     $$\mathcal{L}_{\text{xview}, A\to B} = \frac{1}{B}\sum_{b=1}^B \frac{\sum_{h,w} M_{A\to B}^{(b)}(h,w)\,\|\hat{I}_{A\to B}^{(b)}(h,w) - I_B^{(b)}(h,w)\|_2^2}{3 \cdot \max(\sum_{h,w} M_{A\to B}^{(b)}(h,w), 1)}$$
     对称时 $\mathcal{L}_{\text{xview}} = \frac{1}{2}(\mathcal{L}_{\text{xview},A\to B} + \mathcal{L}_{\text{xview},B\to A})$。
     - **关键稳定技巧（Warmup 爬坡）**：前 `xview_warmup_epochs`（默认 `10` 个 epoch）将 $w_{\text{xview}}(t)$ 从 `0` 线性爬坡到 `--xview-loss-weight`（默认 `0.5`），避免第 1–5 轮高斯尚处于模糊色块时交叉像素梯度把相机拉偏！
     - 提供 `--xview-detach-gaussians` 开关（默认 `False`，完整联合反传到 $G_A$ 和 $C_B$，逼 $G_A$ 具备跨视裁剪一致性；设为 `True` 则仅用交叉渲染训练相机）。
   - **③ 相对相机等变性损失（`L_equiv`，100% 自监督，打破早期局部极小坍塌的关键）**：
     令有效相机输出为 $c_A = (\Delta\log f_A, p_{x,A}, p_{y,A})$、$c_B = (\Delta\log f_B, p_{x,B}, p_{y,B})$：
     $$r_f = (\Delta\log f_B - \Delta\log f_A) - \log \alpha_{A\to B}$$
     $$r_x = (p_{x,B} - \alpha_{A\to B} p_{x,A}) - \tilde{\beta}_{x,A\to B}, \qquad r_y = (p_{y,B} - \alpha_{A\to B} p_{y,A}) - \tilde{\beta}_{y,A\to B}$$
     $$\mathcal{L}_{\text{equiv}} = \operatorname{SmoothL1}_{\beta=0.1}(r_f) + \frac{1}{2}\Big(\operatorname{SmoothL1}_{\beta=0.1}(r_x) + \operatorname{SmoothL1}_{\beta=0.1}(r_y)\Big)$$
     - 同样支持对称项（互换 $A, B$ 计算一次取平均，数值完全对称）；
     - 推荐默认权重 `--equiv-loss-weight 0.1`（也可设为 `0.0` 做「纯像素重投影、不用任何已知裁剪参数」的严格消融！）。
   - **④ 批均值零漂移规范锚定（`L_anchor`，仅锁全局均值、零压制单图方差！）**：
     $$\bar{c} = \frac{1}{2B}\sum_{b=1}^B (c_{A,b} + c_{B,b}), \qquad \mathcal{L}_{\text{anchor}} = \|\bar{c}\|_2^2$$
     - 推荐权重 `--cam-anchor-weight 1e-3`（防止所有图像的 $\log f$ 整体飘到 $+2$ 或 $-2$，但因为只惩罚 batch mean，**对每张图之间的差异 `std(c)` 施加零阻力**！）。

## 3.4 算力预算、Batch 对齐与专属验证诊断

- **显存与吞吐**：每张源图产生 2 个视图，编码器/解码器显存翻倍（单卡 `bs=128` 约需 `~32–36 GiB`，仍远低于 A100-80GB 上限；保守可设为 `--per-gpu-batch-size 64 --grad-accum-steps 8`，仍保持 `eff_batch = 8 × 64 × 8 = 4096` 张源图、`312 steps/epoch` 与 Paper-Exact v2 调度完全对齐）。开启 `--batched-rasterize` 后，总吞吐预计为原版的 `~0.55×–0.65×`（`1×8` 约 `~20 min/epoch`）。
- **验证期专属诊断（不改变主单图 Val 口径！）**：
  - 主验证集 `evaluate_validation` 仍严格跑**单图 `CenterCrop(224)`**，确保 `val_masked_mse` 可与 Paper-Exact v2 直接横向对比；
  - 额外在固定 512 张验证子集上用确定性种子生成一组标准双裁剪对，计算并记录：
    - `val_dual_xview_mse`（交叉重投影 MSE）
    - `val_dual_logf_mae`（$|\Delta\log f_B - \Delta\log f_A - \log \alpha|$）
    - `val_dual_shift_mae`（$|p_B - \alpha p_A - \tilde{\beta}|$）
    - `val_dual_focal_corr`（$\operatorname{Corr}(\Delta\log f_B - \Delta\log f_A,\; \log \alpha)$，理想应逼近 `> 0.85`！）

> **真多视角 3D 数据集预留扩展**：若后续接入 CO3D / ScanNet / RealEstate10K 等具备真实 6-DoF 相对位姿 $(R_{A\to B}, t_{A\to B})$ 的多视角数据，仅需在 `rasterize` 的 `M`-matrix 之前添加一步纯 PyTorch 刚体变换 $p_{\text{rot}} = R_{\text{cam}} \mu + t_{\text{cam}}$、$R' = R_{\text{cam}} R_{\text{gauss}}$，仍保持 `viewmat_id=I_4` 常量输入 `gsplat`，完全兼容本框架。

---

# 4. 方案 ② 详细代码修改设计：弱相机监督（EXIF 焦距 + 单目相机估计器伪标签）

## 4.1 关键前置实证：ImageNet-1K 本地 EXIF 覆盖率扫描结果

已在当前机器对 `/projects/xts0030/public/datasets/imagenet/train` 随机抽取 100 类共 **2,000 张**原图执行 EXIF 元数据实测：

| 元数据项 | 检出数量 / 2,000 | 覆盖率 | 直接可用性评估 |
|---|---:|---:|---|
| 任意 EXIF 头 | `157` | `7.85%` | 超过 92% 的 ImageNet 图像在原始打包/缩放时已丢失 EXIF |
| `FocalLength` (`tag 37386`, mm) | `104` | `5.20%` | 需结合传感器宽度才能换算为像素焦距 |
| `FocalLengthIn35mmFilm` (`tag 41989`) | `30` | `1.50%` | 可直接换算像素焦距 $f_0 = \frac{f_{35}}{36}\max(W_0, H_0)$ |
| `FocalPlaneXResolution` (`tag 41486`) | `35` | `1.75%` | 结合 `ResolutionUnit` 可直接推算传感器宽度 |
| `Make + Model` (`tag 271/272`) | `107` | `5.35%` | 查表可补齐部分传感器宽度 |

**工程设计结论**：
- **纯 EXIF** 在 ImageNet-1K 上覆盖率仅 **~3%–5%**，只能作为**稀疏半监督锚点**（每个 4096 批量中仅约 120–200 张有标签，且仅有焦距无主点）；
- **预训练单目相机估计器离线伪标签（首选 `GeoCalib` ECCV 2024，次选 `MoGe` / `PerspectiveFields`）** 可实现 **100% 全量 ImageNet-1K 覆盖**，单次在 `1×8 A100` 上离线提取 128 万图仅需约 12–25 分钟，产物是一个仅 **~30 MB** 的 `.npz` 静态缓存文件；
- 因此方案 ② 采用 **「统一离线缓存 Schema + 双路径离线提取脚本（EXIF / 预训练教师）+ 训练期纯零依赖读取与裁剪感知内参变换」** 的架构！

## 4.2 统一离线相机标签缓存 Schema（零在线教师开销）

缓存落盘路径约定：
`/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_camera_labels_<provider>_v1.npz`
（其中 `<provider>` 为 `exif`、`geocalib`、`moge` 或 `hybrid_exif_geocalib`）。

缓存数组严格与 `imagenet1k_index_v1.json.gz` 中的 `train`（`1,281,167`）和 `val`（`50,000`）行顺序 **1:1 逐行对齐**，并在加载时**强制校验 `train_paths_sha256` 与 `val_paths_sha256`**，杜绝索引错位！

| 字段名 | Dtype & Shape | 含义 |
|---|---|---|
| `metadata_json` | `str` (0-d unicode) | JSON 字符串：含 `format_version=1`, `provider`, `train_paths_sha256`, `val_paths_sha256`, `train_valid_count`, `val_valid_count`, `train_median_norm_focal`（原图归一化焦距 $f_0 / \sqrt{W_0 H_0}$ 中位数）, `created_at` |
| `train_focal_px` / `val_focal_px` | `float32[N]` | 原图等效像素焦距 $f_0$（缺失或无效时填 `np.nan`） |
| `train_orig_wh` / `val_orig_wh` | `uint16[N, 2]` | 原图宽高 `(W_0, H_0)`（用于加载时与真实 PIL 尺寸快速一致性核对） |
| `train_conf` / `val_conf` | `float32[N]` | 逐图置信度 $\in [0, 1]$（如 `Focal35mm=1.0`, `FocalPlaneRes=0.8`, `SensorDB=0.5`, `GeoCalib` 输出置信度） |
| `train_valid` / `val_valid` | `uint8[N]` | 有效标记 `0/1`（已过滤异常 FoV `< 10°` 或 `> 130°`） |
| `train_gravity_pr` / `val_gravity_pr` *(可选)* | `float32[N, 2]` | 预留扩展字段：`(pitch_rad, roll_rad)`，供后续升级 5-DoF 相机时零迁移成本复用 |

> **内存与 I/O 开销**：全量 1.33M 样本仅占 **`~21 MB`**（无 `gravity`）至 **`~32 MB`**，每张卡启动时一次性读入内存，**零 VePFS 随机小文件读开销、零在线 GPU 教师显存占用**。

### 双路径离线提取工具（新增 `tools/` 目录）

1. **`tools/extract_imagenet_exif_camera.py`**（纯 `.venv` stdlib + PIL + `ProcessPoolExecutor`，无需额外安装，2 分钟扫完全量 1.33M 图）：
   - 三级焦距解析优先级：
     1. `FocalLengthIn35mmFilm` (`41989`) $\Rightarrow f_0 = \frac{f_{35}}{36.0} \cdot \max(W_0, H_0)$，`conf = 1.0`；
     2. `FocalLength` (`37386`) + `FocalPlaneXResolution` (`41486`) + `FocalPlaneResolutionUnit` (`41488`: `2→25.4mm, 3→10mm, 4→1mm, 5→0.001mm`) $\Rightarrow \text{sensor\_w\_mm} = \frac{W_{\text{exif}} \cdot \text{unit\_mm}}{\text{fpx\_res}}$，$f_0 = W_0 \cdot \frac{f_{\text{mm}}}{\text{sensor\_w\_mm}}$，`conf = 0.8`；
     3. `FocalLength` (`37386`) + `Make`/`Model` 匹配内置常见相机传感器宽度表（可传外部 JSON 表 `--sensor-db`），`conf = 0.5`。
   - 合理性滤波：仅保留 $f_0 / \max(W_0, H_0) \in [0.23, 5.70]$（对应视场角 $10^\circ \le \text{FoV} \le 130^\circ$）的样本。
2. **`tools/extract_imagenet_teacher_camera.py`**（在独立侧车环境或临时 venv 中运行，不污染训练 `.venv`）：
   - 抽象基类 `BaseCameraTeacherAdapter.predict_batch(pil_images) -> (focal_px, conf, valid, optional_gravity)`；
   - 内置实现：
     - `GeoCalibAdapter`（封装 `geocalib.GeoCalib`，输入原图批处理预测 `camera.f` 与 `gravity` 置信度）；
     - `MoGeAdapter`（封装 `moge.model.MoGeModel`，从预测点云/内参直接提取 $f_0$）；
     - `HybridMergeTool`（合并 EXIF 高精度实测值与 GeoCalib 补全值：有 `Focal35mm` 时优先 EXIF，其余用 GeoCalib，实现 100% 覆盖 + 真实物理锚定！）；
     - `SyntheticMockAdapter`（按图像高频梯度/尺寸生成确定性模拟伪标签，专供无外网 CPU/GPU 单元测试使用）。
   - 支持 `--shard-rank / --num-shards` 多卡并行分片提取 + `--merge-shards` 原子合并，产出统一 `.npz` 缓存。

## 4.3 裁剪感知内参变换（`TrackedRandomResizedCrop` — 绝对不可省略！）

**严禁直接把原图焦距 $f_0$ 当作 `RandomResizedCrop(224)` 之后图像的标签！** 裁剪出原图 20% 区域再放大到 `224×224` 会将等效焦距放大 $\sqrt{5} \approx 2.24\times$，并显著偏移主点。

在 `training/imagenet_data.py` 中新增 `TrackedPretrainTransform` 与 `CameraSupervisedImageNetDataset`：

```python
class TrackedPretrainTransform:
    """精确追踪 RandomResizedCrop 与 HFlip 对 (focal_px, px, py) 的解析变换。"""
    def __init__(
        self,
        image_size: int = 224,
        crop_scale: tuple[float, float] = (0.2, 1.0),
        crop_ratio: tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
        randaug_mode: str = "photometric",  # {"photometric", "full", "none"}
        randaugment_num_ops: int = 2,
        randaugment_magnitude: float = 9.0,
        randaugment_mstd: float = 0.5,
    ):
        ...

    def __call__(self, img: Image.Image, focal_px_orig: float, valid: bool, conf: float):
        orig_w, orig_h = img.size
        top, left, crop_h, crop_w = transforms.RandomResizedCrop.get_params(
            img, scale=self.crop_scale, ratio=self.crop_ratio
        )
        cropped = TF.resized_crop(
            img, top, left, crop_h, crop_w,
            size=[self.image_size, self.image_size],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        hflipped = random.random() < 0.5
        if hflipped:
            cropped = TF.hflip(cropped)
        if self.randaug is not None:
            cropped = self.randaug(cropped)
        tensor = TF.to_tensor(cropped)

        # 精确计算 224x224 裁剪图的等效像素焦距与归一化主点偏移 (px, py)
        # 1. 主点偏移：永远精确已知（即使该图无 EXIF 焦距，也可按开关决定是否监督 px/py）
        px = (float(orig_w) - 2.0 * float(left) - float(crop_w)) / max(float(crop_w), 1.0)
        py = (float(orig_h) - 2.0 * float(top) - float(crop_h)) / max(float(crop_h), 1.0)
        if hflipped:
            px = -px

        # 2. 等效像素焦距（以面积几何均值处理非 1:1 裁剪纵横比）
        if valid and math.isfinite(focal_px_orig) and focal_px_orig > 0.0:
            f_eff = float(focal_px_orig) * float(self.image_size) / math.sqrt(float(crop_w * crop_h))
            f_valid = 1.0
        else:
            f_eff = 0.0
            f_valid = 0.0

        # 验证/评估阶段使用 CenterCrop(224) 的解析变换：
        # resize_edge = round(224 * 256 / 224) = 256, scale_s = 256 / min(orig_w, orig_h)
        # f_eval = focal_px_orig * scale_s, px_eval = 0.0, py_eval = 0.0
        return tensor, (f_eff, px, py, f_valid, float(conf))
```

> **关于 `RandAugment` 的权衡**：当只监督 `log_focal` 时，使用原版完整 `RandAug(9, 0.5)`（`--cam-sup-randaug full`）仍近似成立且最贴近论文 61.9% 分类精度；当同时监督主点 `(px, py)` 时，推荐默认 `--cam-sup-randaug photometric` 以避免 `TranslateX/Y` 和 `Rotate` 污染主点真值。

## 4.4 关键几何陷阱破解：物理焦距（~280px）与 GMAE 规范深度（`z=5, f=560`）对齐

**核心问题**：在真实 ImageNet `224×224` 图像中，物理焦距中位数约 $f_{\text{phys,med}} \approx 260\text{–}320\text{ px}$（广角低至 `140 px`，长焦达 `850 px`）；而在 `Paper-Exact v2` 中，高斯位于 `camera_z = 5.0` 的规范立方体中，默认基准焦距为 `f_0 = 560.0 px`。如果直接把模型焦距强行监督到 `200 px` 而不调整几何映射，则 `[-1, 1]` 立方体在 `z=5` 处只占画幅 `200/5 = 40px` 半径（不到 13% 面积），外围全成白边死区！

本设计提供 **两种严格无死区的对齐模式**（由 `--cam-sup-geom-mode` 控制，默认推荐 `ratio_wide_xy`）：

1. **`ratio_wide_xy`（推荐默认，与方案 ①/③ 100% 兼容）**：
   - 令参考物理焦距 $f_{\text{ref}}$ 为缓存中裁剪后等效焦距的中位数（或由 `--cam-sup-focal-ref` 显式指定，例如 `320.0`，也可自动设为 `train_median_norm_focal * 224 / sqrt(0.55)`）；
   - 将物理焦距映射到模型的相对对数焦距空间：
     $$\Delta\log f_{\text{tgt}} = \operatorname{clamp}\!\left(\log\frac{f_{\text{eff}}'}{f_{\text{ref}}},\; -b_f,\; +b_f\right)$$
     （默认 $b_f = 1.2$，即模型渲染焦距 $f = 560 \cdot e^{\Delta\log f} \in [168, 1860]$，中位数样本恰好落在 `560.0` 与 Paper-Exact v2 基准一致！）；
   - 同时开启 **`--xy-bound 2.5`**（见 2.2 节），保证即便在最宽广角 $\Delta\log f = -1.2$（`zoom = 0.30`）下，世界坐标 $x \in [-2.5, 2.5]$ 依然可完整覆盖 `224×224` 全画幅（边界至少达到 $112 \pm 168 \times 2.5 / 5 = [28, 196]$，配合高斯半径完全消除白边死区；需要覆盖更极端的广角可设 `xy_bound = 3.5`）。
   - **推理换算回物理焦距**：$f_{\text{phys,pred}} = f_{\text{ref}} \cdot e^{\Delta\log f_{\text{pred}}}$，1:1 精确可逆！
2. **`dolly_zoom`（进阶物理透视耦合模式）**：
   - 设置 `--camera-z-mode dolly_zoom`（见 2.1 节：`cam_z_eff = clamp(focal / c_0, min=1.5)`）并将 `--focal-length` 与 `f_ref` 对齐（或直接监督绝对物理焦距 `f_eff'`）：
   - 此时广角图（`f` 小）自动获得近相机距离 $z_c$ $\Rightarrow$ **强透视近大远小畸变**；长焦图（`f` 大）自动获得远相机距离 $z_c$ $\Rightarrow$ **弱透视平面压缩**；同时 `[-1, 1]` 在 $z=0$ 处永远严丝合缝贴合 `[0, 224]` 零白边！

## 4.5 弱监督损失函数与 DDP 稀疏标签安全实现

给定模型生效相机预测 $\hat{c} = (\Delta\log \hat{f}, \hat{p}_x, \hat{p}_y)$ 与裁剪感知目标 $c^{\text{tgt}} = (\Delta\log f_{\text{tgt}}, p_x^{\text{tgt}}, p_y^{\text{tgt}})$、逐通道有效掩码 $m \in \{0, 1\}^3$ 与置信度 $q \in [0, 1]$：

```python
# 通道权重配置：
#   --cam-sup-focal-weight 1.0  (通道 0：焦距监督，EXIF / 教师均支持)
#   --cam-sup-shift-weight 0.5  (通道 1,2：裁剪派生主点偏移监督；若仅测纯焦距可设为 0.0)
def compute_camera_supervision_loss(
    effective_cam_params: torch.Tensor,   # [B, 3]
    cam_targets: torch.Tensor,            # [B, 3]
    cam_valid_mask: torch.Tensor,         # [B, 3] in {0.0, 1.0}
    cam_conf: torch.Tensor,               # [B] in [0.0, 1.0]
    channel_weights: tuple[float, float, float],
    huber_beta: float = 0.1,
    sparse_scale_by_valid_frac: bool = True,
) -> tuple[torch.Tensor, dict]:
    cw = effective_cam_params.new_tensor(channel_weights).view(1, 3)
    w = cam_valid_mask * cam_conf.unsqueeze(-1) * cw  # [B, 3]
    per_elem = F.smooth_l1_loss(
        effective_cam_params, cam_targets, reduction="none", beta=huber_beta
    )
    denom = w.sum()
    if denom.item() > 1e-8:
        loss = (w * per_elem).sum() / denom
        if sparse_scale_by_valid_frac:
            # 稀疏 EXIF（仅 3% 有效）时按有效占比平滑缩放，避免单张异常图放大整 batch 梯度
            valid_frac = (cam_valid_mask.sum(dim=-1) > 0).float().mean().clamp(min=0.05)
            loss = loss * valid_frac
    else:
        # 铁律 R4：即使整 micro-batch 0 有效 EXIF 标签，仍挂接 0*sum 保持 DDP 图一致
        loss = effective_cam_params.sum() * 0.0
    return loss, {...}
```

- **总损失**：$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{recon}} + \lambda_{\text{sup}} \cdot \mathcal{L}_{\text{cam\_sup}}$，推荐默认 `--cam-sup-weight 0.05`（配合 `--cam-sup-detach-encoder` 可选消融开关：默认 `False` 允许弱几何监督温和回传 Encoder，开启 `True` 则严格只训相机头、检验纯几何解耦效果）。
- **验证集新增指标**（若缓存包含 `val_*`）：`val_cam_sup_logf_mae`、`val_cam_sup_focal_corr`（预测焦距与真值/教师焦距的 Pearson 相关系数）、`val_cam_sup_shift_mae`。

---

# 5. 方案 ③ 详细代码修改设计：高斯规范 3D 空间先验与尺度约束

## 5.1 核心机理与三大防作弊漏洞封堵

方案 ③ 不依赖多视图也不依赖任何外部伪标签，而是直接在单图前向中对 512 个 3D 高斯施加**规范 3D 空间与尺度约束（Canonical 3D Prior / Gauge Fixing）**，使解码器**无法替相机吸收全局平移、全局缩放和全局深度偏移**。

实现方案 ③ 时，必须同时封堵三个极易被神经网络利用的「作弊漏洞」：

1. **漏洞 1（隐形高斯配重作弊）**：若用均匀权重 $1/K$ 约束质心 $\frac{1}{K}\sum \mu_i = 0$，解码器只需让 450 个可见高斯（$o_i \approx 0.9$）继续自由偏移到 `(-0.3, -0.3)`，同时在 `(+2.0, +2.0)` 放 62 个**不透明度 $o_i \approx 0.001$ 的隐形配重高斯**，即可 0 代价绕过约束！
   - **封堵方案**：所有规范统计量**默认采用不透明度加权**（`--canonical-weight-mode opacity`）：
     $$w_i = \frac{o_i + \epsilon}{\sum_{j=1}^K (o_j + \epsilon)}, \qquad \epsilon = 10^{-4}$$
     使隐形高斯在质心、半径、尺度均值中的权重趋近于 0，彻底堵死配重作弊！
2. **漏洞 2（深度整体平移作弊）**：即便锁定了 XY 质心与 XY 半径，解码器仍可通过将 512 个高斯整体沿 $z$ 轴前推到 $z \approx -0.8$ 或后拉到 $z \approx +0.8$，改变分母 $z_i + z_c$ 来替代相机 `focal` 缩放！
   - **封堵方案**：**必须同步约束深度质心 $\bar{\mu}_z = \sum_i w_i \mu_{i,z} = 0$**！
3. **漏洞 3（3D 物理尺度 15× 动态范围作弊 + 白边截断反压）**：
   - 原版 `scales = sigmoid(raw_scales) ∈ (0, 1)` 具有无限对数动态范围，特写图输出大尺度 $s=0.30$、远景图输出小尺度 $s=0.02$，完全替相机吸收了远近缩放；必须锁定或强先验约束 3D 高斯几何均值尺度 $\bar{g}_s \approx s_0$！
   - 同时必须设 **`--xy-bound 2.5`**（见 2.2 节），防止相机一旦平移/广角以对齐规范高斯云时画幅四角因 `tanh ∈ [-1,1]` 溢出而迫使相机退回原点！

## 5.2 规范统计量定义（对单张图的 $K=512$ 个高斯在 `fp32` 下计算）

对每个样本的 `means [K, 3]`、`scales [K, 3]`、`opacities [K]`：
$$w_i = \frac{o_i + \epsilon}{\sum_{j=1}^K (o_j + \epsilon)}$$
$$\bar{\mu}_{xy} = \sum_{i=1}^K w_i \mu_{i,xy} \in \mathbb{R}^2, \qquad \bar{\mu}_z = \sum_{i=1}^K w_i \mu_{i,z} \in \mathbb{R}$$
$$r_{xy} = \sqrt{\sum_{i=1}^K w_i \|\mu_{i,xy} - \bar{\mu}_{xy}\|_2^2 + 10^{-6}} \in \mathbb{R}_{>0}$$
$$\bar{\ell}_s = \sum_{i=1}^K w_i \cdot \frac{1}{3}\sum_{d=1}^3 \log(s_{i,d} + 10^{-6}), \qquad \bar{g}_s = e^{\bar{\ell}_s}$$
$$\operatorname{Var}_w(\log s) = \sum_{i=1}^K w_i \cdot \frac{1}{3}\sum_{d=1}^3 \big(\log(s_{i,d} + 10^{-6}) - \bar{\ell}_s\big)^2$$

默认目标规范常数（基于对 Paper-Exact v2 已训练模型的真实几何分布标定）：
- 规范 XY 扩散半径 **`--canonical-r0 0.70`**（`[-1, 1]^2` 均匀分布理论 RMS 为 $\sqrt{2/3} \approx 0.816$，自然前景略集中取 `0.70`）；
- 规范 3D 尺度几何均值 **`--canonical-s0 0.08`**（匹配 ImageNet ViT-B 512 高斯典型物理半径）；
- 规范尺度相对弹性上界（用于 `hard` 模式）：**`--canonical-s-delta-max 0.8`**（允许单图内部各高斯在 $[e^{-0.8}, e^{+0.8}] \approx [0.45 s_0, 2.23 s_0]$ 约 **5×** 局部多尺度范围内自适应细边与平滑块，但全局跨图尺度均值恒等于 $s_0$）。

## 5.3 双模式实现：`soft`（软先验正则）与 `hard`（结构硬商空间）

通过 `--canonical-mode {none, soft, hard}` 切换：

### 模式 A：`--canonical-mode soft`（平滑软先验，与 Paper-Exact v2 零架构改动）
- 保持 `decode_gaussian_params` 解码公式不变（仅支持 `--xy-bound 2.5`），在总损失上叠加 4 项可微规范先验：
  $$\mathcal{L}_{\text{canon}} = \lambda_{\text{center}} \big(\|\bar{\mu}_{xy}\|_2^2 + \bar{\mu}_z^2\big) + \lambda_{\text{spread}} \big(\log(r_{xy}/r_0)\big)^2 + \lambda_{\text{scale}} \big(\bar{\ell}_s - \log s_0\big)^2 + \lambda_{\text{svar}} \operatorname{Var}_w(\log s)$$
- 推荐默认权重：`--canon-center-weight 0.05`、`--canon-spread-weight 0.05`、`--canon-scale-weight 0.05`、`--canon-svar-weight 0.005`。
- 支持可选前 `canon_warmup_epochs`（默认 `0` 或 `5`）爬坡。

### 模式 B：`--canonical-mode hard`（结构硬规范商空间 — 数学上 100% 消除对称性）
直接在 `decode_gaussian_params` 内部执行可微商空间投影（**无须调大惩罚权重与 MSE 拔河，任意时刻规范不变量严格成立到 `1e-5` 精度！**）：

```python
def decode_gaussian_params(
    self, gaussian_params: torch.Tensor, scale_factor: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    raw_means, raw_quats, raw_scales, raw_opacities, raw_colors = torch.split(
        gaussian_params, [3, 4, 3, 1, 3], dim=-1
    )
    if self.xy_bound == 1.0:
        xy = torch.tanh(raw_means[..., :2])
    else:
        b = float(self.xy_bound)
        xy = b * torch.tanh(raw_means[..., :2] / b)
    z = torch.tanh(raw_means[..., 2])  # (-1, 1)

    quats = torch.sigmoid(raw_quats) if self.quat_activation == "sigmoid" else raw_quats
    quats = quats / (torch.norm(quats, dim=-1, keepdim=True) + 1e-8)
    opacities = torch.sigmoid(raw_opacities).squeeze(-1)  # [..., K]
    colors = torch.sigmoid(raw_colors)

    # 计算权重 w (支持 [K] 或 [B, K])
    if self.canonical_weight_mode == "opacity":
        w_unnorm = opacities + 1e-4
        w = w_unnorm / w_unnorm.sum(dim=-1, keepdim=True)
    else:
        w = torch.full_like(opacities, 1.0 / float(opacities.shape[-1]))

    if self.canonical_mode == "hard":
        # 1. 严格清零不透明度加权 3D 质心 (xy, z)
        mu_xy = (w.unsqueeze(-1) * xy).sum(dim=-2, keepdim=True)
        xy_c = xy - mu_xy
        mu_z = (w * z).sum(dim=-1, keepdim=True)
        # z ∈ (-1, 1) => z_c = z - mu_z ∈ (-2, 2); 只要 camera_z > 2.0 (默认 5.0),
        # z_c + camera_z ∈ (3.0, 7.0) 恒严格为正，零压缩深度动态范围且精确满足 sum(w*z_c)==0！
        z_c = z - mu_z

        # 2. 严格归一化 XY RMS 半径至 r0
        r_xy = torch.sqrt((w * xy_c.square().sum(dim=-1)).sum(dim=-1, keepdim=True) + 1e-6)
        radius_scale = float(self.canonical_r0) / r_xy.clamp(min=0.1)
        xy_hat = xy_c * radius_scale.unsqueeze(-1)
        means = torch.cat((xy_hat, z_c.unsqueeze(-1)), dim=-1)

        # 3. 严格锁定 3D 高斯几何均值尺度至 s0，同时保留单图内约 5x 局部相对大小弹性
        if self.canonical_hard_scale_mode == "independent_s0":
            dmax = float(self.canonical_s_delta_max)
            log_s_rel = dmax * torch.tanh(raw_scales / max(dmax, 1e-3))
            log_s_mean = (w.unsqueeze(-1) * log_s_rel).sum(dim=-2, keepdim=True).mean(dim=-1, keepdim=True)
            scales = float(self.canonical_s0) * torch.exp(log_s_rel - log_s_mean)
        else:  # "coupled_with_rxy"：纯 3D 相似群商空间，位置与尺度同乘 r0/r_xy
            scales_base = float(scale_factor) * torch.sigmoid(raw_scales)
            scales = scales_base * radius_scale.unsqueeze(-1)
    else:
        means = torch.cat((xy, z.unsqueeze(-1)), dim=-1)
        scales = float(scale_factor) * torch.sigmoid(raw_scales)

    stats = self._compute_canonical_stats(means, scales, w)
    return means, quats, scales, opacities, colors, stats
```

> **安全性校验要求（写入 `_validate_args`）**：
> - 当 `canonical_mode == "hard"` 时，必须校验 `camera_z > 2.5`（默认 `5.0` 满足），保证 `z_c + camera_z > 0.5` 永不落到相机背后；
> - 建议默认配套 `--camera-max-log-focal-delta 1.2 --camera-max-shift 1.5 --xy-bound 2.5`，防止训练初期大梯度将 `exp(log_f)` 推爆；
> - **极佳科学对照价值**：在 `canonical_mode="hard"` 下同步跑 `fixed` / `camera_head` / `camera_token`——`fixed` 无法调整相机，必须硬扛规范高斯约束，而 `camera_head` / `camera_token` 只要学出有意义的逐图相机即可显著拉大 `masked_mse` 和下游表征优势！

---

# 6. 三类方案横向对比、组合策略与推荐实验路线

## 6.1 三类方案对比总览

| 维度 | 方案 ①：同图双裁剪重投影 + 相对等变 | 方案 ②：弱相机监督（EXIF / 离线教师） | 方案 ③：高斯规范 3D 先验 / 硬商空间 |
|---|---|---|---|
| **是否需要外部模型 / 标签** | **否（100% 自监督）** | EXIF 仅覆盖 3–5%；GeoCalib 离线伪标签覆盖 100% | **否（100% 自监督）** |
| **打破的对称性** | 焦距 `focal` + 主点 `(px, py)` + 跨裁剪 3D 规范性 | 物理 `focal`（+ 裁剪主点 `px, py`） | 焦距 `focal` + 3D 质心 `(tx, ty, tz)` + 高斯尺度 |
| **相机参数的物理语义** | 相对场景构图缩放与视野中心（裁剪等变） | **绝对真实物理焦距 / FoV**（可直接换算 mm/°） | 图像有效细节尺度与视觉重心（无需外部标签） |
| **相对 Paper-Exact v2 训练耗时** | `~1.6×–1.8×`（双视图 + 批处理光栅化） | **`1.00×`**（离线缓存仅 ~30MB，零在线开销） | **`1.01×`**（仅 512 维轻量张量统计/归一化） |
| **对 MAE 61.9% 表征目标的风险** | 低–中（仅需用纯光度 RandAug，且双视图提供隐式对比/几何一致性增益） | 低（保留全套原版增强，`cam_sup_weight` 温和可控） | 低–中（`soft` 极稳；`hard` 需控制 `s_delta_max=0.8` 避免压伤多尺度重建） |
| **与另外两方案的兼容性** | 与 ②、③ 完全正交可叠加 | 与 ①、③ 完全正交可叠加 | 与 ①、② 完全正交可叠加 |

## 6.2 推荐分阶段落地与实验组合

1. **阶段 1（极低成本立刻验证机制）**：先在 `camera_head`（+ `fixed` 对照）上跑 **方案 ③ `hard` 模式**（`1.01×` 耗时、无需任何离线预处理），5–20 epoch 内即可从 `val_focal_cv` 与 `val_cf_delta_mse` 直接验证对称性被彻底打破。
2. **阶段 2（纯自监督最强几何方案）**：跑 **方案 ①（`nested` 双裁剪 + `principal_point` + `xview=0.5` + `equiv=0.1` + `anchor=1e-3`）**，并可同步叠加 **方案 ③ `soft`**，检验自监督相机等变性与表征收益。
3. **阶段 3（真实物理焦距标定方案）**：用独立侧车环境一次性跑完 `tools/extract_imagenet_teacher_camera.py --teacher geocalib`（约 15 分钟）+ `extract_imagenet_exif_camera.py` 合并成 `hybrid_exif_geocalib` `.npz`，跑 **方案 ②（`ratio_wide_xy`）** 及终极王牌组合 **② + ③（软/硬规范）** 或 **① + ②**。

---

# 7. 面向 Codex 的逐文件修改清单与完整 CLI 规范

## 7.1 新建隔离包目录结构（严禁改动 `versions/imagenet_paper_exact_v2_20261202`）

```text
versions/imagenet_paper_exact_v2_cam_symbreak_20261203/
├── README_ZH.md                                # 套件说明、三方案预设命令与指标解释
├── source_seal.json                            # 全部源码 SHA-256 封存（测试通过后生成）
├── launch_1x8.sh                               # 1x8 DDP 统一启动入口（支持 --preset 快速切换 ①/②/③）
├── launch_2x8.sh                               # 2x8 便捷封装
├── src/
│   ├── __init__.py
│   └── paper_exact_gmae.py                     # 升级版模型：M-matrix、xy_bound、dual-crop、canonical soft/hard、cam_sup 损失
├── training/
│   ├── __init__.py
│   ├── schedule.py                             # 直接复用 v2 WarmupCosineSchedule
│   ├── imagenet_data.py                        # 新增 PhotometricRandAugment、DualCropImageNetDataset、TrackedPretrainTransform、CameraLabelCache、CameraSupervisedImageNetDataset
│   └── train_cam_symbreak_ddp.py               # 升级版 DDP 训练器：支持 ①/②/③ 及组合、反事实均值相机验证、双裁剪等变验证、全量断点续训
├── tools/
│   ├── __init__.py
│   ├── extract_imagenet_exif_camera.py         # 方案②A：纯 PIL 多进程 EXIF 焦距离线提取器
│   └── extract_imagenet_teacher_camera.py      # 方案②B：可插拔单目教师（GeoCalib/MoGe/Hybrid/Mock）离线提取器
└── tests/
    └── test_cam_symbreak.py                    # 6 大项 CPU + 真卡 A100 + DDP + 断点续训全自动验收测试

scripts/
└── launch_imagenet_pe2_cam_symbreak_1x8.sh     # 根目录便捷转发脚本
```

## 7.2 逐文件改动详细规格

### 文件 1：`src/paper_exact_gmae.py`
- **新增常量**：
  - `CAMERA_SHIFT_MODES = ("world_xy", "principal_point")`
  - `CAMERA_Z_MODES = ("fixed", "dolly_zoom")`
  - `CANONICAL_MODES = ("none", "soft", "hard")`
  - `CANONICAL_WEIGHT_MODES = ("opacity", "uniform")`
  - `CANONICAL_HARD_SCALE_MODES = ("independent_s0", "coupled_with_rxy")`
- **`PaperExactGMAEBase.__init__` 新增参数（全部给 Paper-Exact v2 兼容默认值）**：
  - `camera_shift_mode: str = "world_xy"`
  - `camera_z_mode: str = "fixed"`
  - `camera_max_log_focal_delta: float = 0.0`
  - `camera_max_shift: float = 0.0`
  - `xy_bound: float = 1.0`
  - `canonical_mode: str = "none"`
  - `canonical_weight_mode: str = "opacity"`
  - `canonical_hard_scale_mode: str = "independent_s0"`
  - `canonical_r0: float = 0.70`
  - `canonical_s0: float = 0.08`
  - `canonical_s_delta_max: float = 0.8`
  - `batched_rasterize: bool = False`（默认 `False` 严格兼容 v2；`True` 时用批处理 `gsplat` 提速）
- **新增 / 改造方法**：
  - `_effective_camera_parameters(camera_parameters) -> Tensor[B, 3]`：应用可选 `tanh` 平滑上下界。
  - `_camera_from_parameters(camera_parameters, base_focal_length) -> Tensor[B, 3]`：基于生效参数生成 `(focal, s1, s2)`。
  - `decode_gaussian_params(gaussian_params, scale_factor=1.0)`：支持 `xy_bound`、方案 ③ `hard` 硬商空间投影，并返回 `canonical_stats` 字典（`centroid_xy_norm, centroid_z_abs, r_xy, log_s_mean, log_s_var, gscale`；**同时保留向后兼容 5 元组或提供 `return_stats=False` 参数**，避免破坏任何旧调用方！）。
  - `compute_canonical_prior_loss(stats, *, center_w, spread_w, scale_w, svar_w) -> tuple[Tensor, dict]`：方案 ③ `soft` 软先验损失。
  - `rasterize(...)` & `render_view_batch(...)`：实现 2.1 节精确 FP32 `M`-matrix 折叠（零 `Ks.grad`、零 `viewmat.grad`、零 TF32 `@` 误差），支持 `world_xy`、`principal_point` 与 `dolly_zoom`，并支持逐图/批处理双模式。
  - `predict_view_state(...)`：单视图完整编解码 + 高斯 + 相机输出（供单图、双裁剪及验证期反事实消融共用）。
  - `forward(...)`：保持原签名 100% 兼容，新增可选参数 `cam_sup_targets=None, cam_sup_valid=None, cam_sup_conf=None, cam_sup_cfg=None, canonical_loss_cfg=None`，在 `aux` 中补充 `canonical_loss`、`cam_sup_loss` 及全部高斯几何统计量。
  - `forward_dual_crop(img_a, img_b, crop_meta, *, focal_length, scale_factor, loss_target, dual_cfg, canonical_loss_cfg=None, ...)`：实现 3.3 节完整双视图自重建 + 交叉重投影 + 相对相机等变 + 批均值零漂移锚定，返回 `(total_loss, aux)`。
  - **额外支持 `--cam-sup-detach-encoder`**：在 `CameraHeadPaperExactGMAE` / `CameraTokenPaperExactGMAE` 中支持可选参数 `detach_camera_backbone_for_sup`（仅影响辅助监督分支，不影响主重建光栅化梯度，可通过传入 `camera_params_for_sup` 或在 `CameraHead`/`CameraToken` 内部提供 `predict_camera_from_detached(...)` 实现）。

### 文件 2：`training/imagenet_data.py`
- 保留原版 `TimmStyleRandAugment`、`build_pretrain_transform`、`build_eval_transform`、`ImageNetPretrainDataset`、`ExactStepDistributedSampler` 100% 不动。
- 新增：
  - `PhotometricRandAugment(TimmStyleRandAugment)`：仅保留 9 个纯光度增强算子。
  - `PairedDualCropTransform`：实现 3.2.2 节 `nested` 与 `overlap` 两种正方形重叠双裁剪采样、共享水平翻转、精确 $(\alpha, \tilde{\beta})$ 与收缩 2px 的重叠像素框计算。
  - `DualCropImageNetDataset(Dataset)`：返回 `(img_a, img_b, crop_meta_dict, label, index)`，其中 `crop_meta_dict` 全为固定形状 `Tensor`，`DataLoader` 默认 collate 零额外开销。
  - `CameraLabelCache`：加载 `.npz` 离线相机缓存，**严格校验 `train_paths_sha256` / `val_paths_sha256`**（非 strict 测试模式可关闭校验），提供 `get_train(index)` / `get_val(index)` 与 `recommended_focal_ref`。
  - `TrackedPretrainTransform` & `TrackedEvalTransform`：实现 4.3 节 `RandomResizedCrop` / `CenterCrop` + `HFlip` 的精确 `(f_eff, px, py)` 内参变换。
  - `CameraSupervisedImageNetDataset(Dataset)`：结合 `CameraLabelCache` 与 `TrackedPretrainTransform` / `TrackedEvalTransform`，返回 `(img, cam_target_3, cam_valid_3, cam_conf, label, index)`；并支持**与双裁剪组合**的 `DualCropCameraSupervisedDataset`（两裁剪同时带精确 `crop_meta` 与 `cam_target_a / cam_target_b`，轻松支持 ① + ② 联合训练！）。

### 文件 3：`training/train_cam_symbreak_ddp.py`
- **新增 CLI 参数组（全部默认关闭，确保零开关时与 Paper-Exact v2 完全一致）**：
  - **公共相机几何参数**：
    - `--camera-shift-mode {world_xy, principal_point}`（默认 `world_xy`；启用方案 ① 或 ② 主点监督时自动/建议设为 `principal_point`）
    - `--camera-z-mode {fixed, dolly_zoom}`（默认 `fixed`）
    - `--camera-max-log-focal-delta FLOAT`（默认 `0.0`；破缺预设推荐 `1.2`）
    - `--camera-max-shift FLOAT`（默认 `0.0`；破缺预设推荐 `1.5`）
    - `--xy-bound FLOAT`（默认 `1.0`；破缺预设推荐 `2.5`）
    - `--batched-rasterize / --no-batched-rasterize`（默认 `False`）
  - **方案 ① 参数（`--dual-crop`）**：
    - `--dual-crop / --no-dual-crop`（默认 `False`）
    - `--dual-crop-sampling {nested, overlap}`（默认 `nested`）
    - `--dual-crop-symmetric / --no-dual-crop-symmetric`（默认 `True`）
    - `--dual-crop-randaug {photometric, none}`（默认 `photometric`）
    - `--dual-crop-min-overlap FLOAT`（默认 `0.30`）
    - `--xview-loss-weight FLOAT`（默认 `0.5`）
    - `--xview-warmup-epochs FLOAT`（默认 `10.0`）
    - `--xview-detach-gaussians / --no-xview-detach-gaussians`（默认 `False`）
    - `--equiv-loss-weight FLOAT`（默认 `0.1`）
    - `--equiv-shift-weight FLOAT`（默认 `1.0`）
    - `--cam-anchor-weight FLOAT`（默认 `1e-3`）
  - **方案 ② 参数（`--cam-sup-cache`）**：
    - `--cam-sup-cache PATH`（默认 `None`，传入 `.npz` 即启用弱相机监督）
    - `--cam-sup-geom-mode {ratio_wide_xy, dolly_zoom}`（默认 `ratio_wide_xy`）
    - `--cam-sup-focal-ref FLOAT`（默认 `0.0` 表示自动从缓存 `train_median_norm_focal` 推算，也可手动指定如 `320.0`）
    - `--cam-sup-weight FLOAT`（默认 `0.05`）
    - `--cam-sup-focal-weight FLOAT`（默认 `1.0`）
    - `--cam-sup-shift-weight FLOAT`（默认 `0.5`；若用纯 EXIF 且不想监督裁剪主点可设 `0.0`）
    - `--cam-sup-huber-beta FLOAT`（默认 `0.1`）
    - `--cam-sup-randaug {photometric, full, none}`（默认 `photometric`）
    - `--cam-sup-detach-encoder / --no-cam-sup-detach-encoder`（默认 `False`）
    - `--cam-sup-sparse-scale / --no-cam-sup-sparse-scale`（默认 `True`）
  - **方案 ③ 参数（`--canonical-mode`）**：
    - `--canonical-mode {none, soft, hard}`（默认 `none`）
    - `--canonical-weight-mode {opacity, uniform}`（默认 `opacity`）
    - `--canonical-hard-scale-mode {independent_s0, coupled_with_rxy}`（默认 `independent_s0`）
    - `--canonical-r0 FLOAT`（默认 `0.70`）
    - `--canonical-s0 FLOAT`（默认 `0.08`）
    - `--canonical-s-delta-max FLOAT`（默认 `0.8`）
    - `--canon-center-weight FLOAT`（默认 `0.05`）
    - `--canon-spread-weight FLOAT`（默认 `0.05`）
    - `--canon-scale-weight FLOAT`（默认 `0.05`）
    - `--canon-svar-weight FLOAT`（默认 `0.005`）
    - `--canon-warmup-epochs FLOAT`（默认 `0.0`）
  - **验证期诊断参数**：
    - `--cf-eval-samples INT`（默认 `512`，固定分层子集反事实均值/错配相机消融）
    - `--cf-eval-every-epochs INT`（默认 `1`）
- **断点恢复保护（`RESUME_INVARIANT_KEYS`）**：
  - **必须将上述全部新增模型/数据/损失超参加入 `RESUME_INVARIANT_KEYS`**（同时纳入 `cam_sup_cache_sha256` 校验，避免续训误换伪标签缓存）。
- **指标记录（`csv_fields`、`events.jsonl`、`progress.json`）**：
  - 训练新增列：`train_xview_mse`, `train_equiv_loss`, `train_anchor_loss`, `train_cam_sup_loss`, `train_canon_loss`；
  - 验证新增列：`val_focal_cv`, `val_shift_rms`, `val_cf_pred_cam_mse`, `val_cf_mean_cam_mse`, `val_cf_delta_mse`, `val_cf_shuffle_delta_mse`, `val_gauss_centroid_xy_rms`, `val_gauss_centroid_z_abs`, `val_gauss_rxy_mean`, `val_gauss_rxy_std`, `val_gauss_gscale_mean`, `val_gauss_gscale_std`, `val_dual_xview_mse`, `val_dual_logf_mae`, `val_dual_shift_mae`, `val_dual_focal_corr`, `val_cam_sup_logf_mae`, `val_cam_sup_focal_corr`, `val_cam_sup_shift_mae`。
  - **选优指标不变**：`best.pt` 的 `selection_mse` 仍严格采用主单图验证集 `masked_mse`（确保与 Paper-Exact v2 统一可比）。

### 文件 4：`launch_1x8.sh` & 预设配置（一键启动 4 类实验）

`launch_1x8.sh` 支持便捷语法：
```bash
bash scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh --check-only <preset> [variant]
bash scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh <preset> {fixed|camera_head|camera_token} [extra flags...]
bash scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh --status
```
内置 5 个开箱即用的标准预设 `<preset>`（统一 `RUN_ROOT=/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_cam_symbreak_20261203`）：

| Preset 名 | 对应方案 | 核心启用参数 | Batch 配平（1×8） |
|---|---|---|---|
| `baseline_v2` | 回归对照（零改动） | 全部破缺开关关闭 | `128 × 4 = 4096` |
| `s1_dual_crop` | **方案 ①** | `--dual-crop --dual-crop-sampling nested --camera-shift-mode principal_point --xy-bound 2.5 --camera-max-log-focal-delta 1.2 --camera-max-shift 1.5 --xview-loss-weight 0.5 --xview-warmup-epochs 10 --equiv-loss-weight 0.1 --cam-anchor-weight 1e-3 --batched-rasterize` | `64 × 8 = 4096` |
| `s2_weak_sup` | **方案 ②** | `--cam-sup-cache <NPZ> --camera-shift-mode principal_point --cam-sup-geom-mode ratio_wide_xy --xy-bound 2.5 --camera-max-log-focal-delta 1.2 --camera-max-shift 1.5 --cam-sup-weight 0.05 --cam-sup-focal-weight 1.0 --cam-sup-shift-weight 0.5` | `128 × 4 = 4096` |
| `s3_canon_soft` | **方案 ③（软）** | `--canonical-mode soft --canonical-weight-mode opacity --camera-shift-mode principal_point --xy-bound 2.5 --camera-max-log-focal-delta 1.2 --camera-max-shift 1.5 --canon-center-weight 0.05 --canon-spread-weight 0.05 --canon-scale-weight 0.05 --canon-svar-weight 0.005` | `128 × 4 = 4096` |
| `s3_canon_hard` | **方案 ③（硬）** | `--canonical-mode hard --canonical-weight-mode opacity --canonical-hard-scale-mode independent_s0 --camera-shift-mode principal_point --xy-bound 2.5 --camera-max-log-focal-delta 1.2 --camera-max-shift 1.5 --canonical-r0 0.70 --canonical-s0 0.08 --canonical-s-delta-max 0.8` | `128 × 4 = 4096` |
| `s13_dual_canon_soft` | **王牌组合 ①+③** | `s1_dual_crop` + `s3_canon_soft` | `64 × 8 = 4096` |

---

# 8. 强制自动化验证与验收测试清单（Codex 交付前必须全部跑通）

Codex 完成代码编写后，必须编写并运行 `versions/imagenet_paper_exact_v2_cam_symbreak_20261203/tests/test_cam_symbreak.py`，并在本机 `.venv/bin/python` + A100 上**全部 PASS**，最后生成 `source_seal.json`：

1. **`test_v2_backward_compat_step0_bit_identical`（CPU + CUDA）**：
   - 关闭全部破缺开关（`baseline_v2`）时，三变体 Step-0 loss 与渲染像素严格相等，且与 `versions/imagenet_paper_exact_v2_20261202` 在同种子同输入下完全逐 bit 对齐。
2. **`test_principal_point_m_matrix_and_batched_cuda_parity`（真卡 A100）**：
   - 验证任意 `(focal, px, py)` 下，逐元素 IEEE FP32 `M`-matrix 折叠与原生 `gsplat Ks(focal, cx, cy)` 渲染最大误差 **`< 1e-5`**；
   - 验证 `batched_rasterize=True` 与 `False` 渲染最大误差 **`< 1e-5`**；
   - 验证 `viewmat` 与 `Ks` 均保持 `requires_grad=False`，同时 `log_f / px / py` 梯度全部有限且非零（覆盖有高斯落出画幅 `radii <= 0` 的极端情形，确保零 CUDA Warp 崩溃）。
3. **`test_scheme1_dual_crop_geometry_and_grad`（CPU + CUDA）**：
   - 构造带唯一二维坐标编码的合成 RGB 网格图，验证 `PairedDualCropTransform` 输出的 $(\alpha_{A\to B}, \tilde{\beta}_{x}, \tilde{\beta}_{y})$ 与重叠框 $M_{A\to B}$ 映射原图像素的误差 `< 1e-3`；
   - 在 `camera_head`、`camera_token` 与 `fixed` 上各跑 `forward_dual_crop` + `backward`，验证所有可训练参数梯度有限、无未使用参数（兼容 DDP `find_unused_parameters=False`）。
4. **`test_scheme2_exif_mock_crop_transform_and_sparse_ddp`（CPU + CUDA）**：
   - 跑通 `extract_imagenet_exif_camera.py`（在真实 ImageNet 子集上验证能解析出 `FocalLengthIn35mmFilm` / `FocalPlaneXResolution` 并产出合法 `.npz`）与 `extract_imagenet_teacher_camera.py --teacher mock`；
   - 验证 `TrackedPretrainTransform` 在 `RandomResizedCrop` + `HFlip` 下对 `(f_eff, px, py)` 的解析公式（含翻转后 `px` 取反与 `Dual-Crop` 等变恒等式完全自洽）；
   - 验证 **全 0 有效掩码批次（模拟 3% 稀疏 EXIF 的空批边界）** 下无 NaN、无除零、且 `camera_pose_head` 仍正常获得重建梯度不断图。
5. **`test_scheme3_canonical_hard_invariants_and_symmetry_break_toy`（真卡 A100 — 核心破缺功能实证！）**：
   - 数学不变量校验：`canonical_mode="hard"` 下对随机张量执行 `decode_gaussian_params`，断言不透明度加权 $|\bar{\mu}_{xy}| < 10^{-5}$、$|\bar{\mu}_z| < 10^{-5}$、$|r_{xy} - r_0| < 10^{-4}$、$|\bar{g}_s - s_0| < 10^{-4}$、$z_i + z_c > 2.5$；并断言追加 20 个 `opacity ≈ 1e-4` 极远干扰点不会扰动有效质心。
   - **20–40 步迷你真破缺冒烟测试**：构造 8 张包含不同尺度（小圆/大圆）与不同位置（左上/右下偏心）的合成图，分别跑 `s1_dual_crop` 与 `s3_canon_hard`（`camera_head`），断言训练后：`focal_cv > 0.03`、`shift_rms > 0.03` 且 **`cf_delta_mse > 0`**（真正打破了相机坍塌！）。
6. **`test_real_cuda_capacity_and_autoresume`（真卡 A100）**：
   - 全量 ViT-Base（`768d-12L / 512d-8L / 512 Gaussians`）在真实 ImageNet-1K 图像上实测 `s1_dual_crop (bs=64)`、`s2_weak_sup (bs=128)`、`s3_canon_hard (bs=128)` 的 `bf16` 峰值显存与吞吐（确保安全低于 `80 GiB`）；
   - 跑通 CLI 两阶段 `--max-steps 2` → `--auto-resume` 完整训练、验证（含反事实消融指标输出）、`metrics.csv`、`completion.json` 校验，并对全部preset 执行 `--check-only` 通过；
   - 生成最终 `source_seal.json` 且确保 `git status` 中原封存目录 `versions/imagenet_paper_exact_v2_20261202/` **零改动**。

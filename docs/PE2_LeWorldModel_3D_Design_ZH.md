---
title: "PE2 3D 相机 LeWorldModel（路线 III）：状态空间 SIGReg 与相机动作潜动力学实施规范"
subtitle: "面向 Codex 自动化开发的逐文件技术设计、DDP 数学契约与验收清单"
date: "2026-12-09"
lang: zh-CN
target_package: "/personal_fast_storage/GMAE/versions/imagenet_pe2_lewm_3d_20261209"
source_baseline: "/personal_fast_storage/GMAE/versions/imagenet_paper_exact_v2_cam_symbreak_20261203"
---

# 1. 背景、实验动机与路线定位

## 1.1 前期 ImageNet-1K 实证结论（为什么要做路线 III）
截至 2026-12-08 的统一冻结下游评测与预训练曲线揭示了四项核心事实：
1. **无对称破缺的 `pe2_head_400ep` 彻底坍缩为全局常数焦距**：`mean_camera = [470.70, 0.0008, 0.0005]`，`focal_std = 0.063 px`（`focal_cv ≈ 0.013%`），`cf_delta_mse = +0.00000`；但其语义表征并未受损（Cached LP `58.69%` vs `pe2_fixed` `58.20%`，Online LP@ep49 `59.34%` vs `58.81%`），唯独 kNN 略低（`24.18%` vs `26.84%`）。
2. **旧版双裁剪 `s13_head_400ep` 虽然实现真破缺，但表征与几何严重退化**：`dual_focal_corr = 0.979`、`cf_delta_mse = +0.026`，但 Online LP 跌至 `51.92%`（掉 ~7.5 pp）、kNN 跌至 `15.64%`、50K 重建 `rFID` 恶化至 `214.24`、VOC 跌至 `0.2559`、BSDS 跌至 `0.2649`。
3. **三项修复版双裁剪 `s1_fix_head` 已大幅扭转主重建与破缺**：引入共享光度增强（`photometric_shared`）+ `--xview-detach-gaussians` + 低权重（`xview=0.1, equiv=0.05`）后，仅 75 轮验证 `masked_mse = 0.01802` 即超越 400 轮 `s13_head`（`0.01900`），且反事实依赖度 `cf_delta_mse = +0.0493` 提升 +75%。
4. **遗留核心问题**：
   - 相机等变损失仅约束相对变化（$\log f_B - \log f_A = \log \alpha$），此前靠手工 `cam_anchor_weight` 防漂移，缺乏对整个相机边际分布（零均值、目标方差、三分量去相关）的原则性正则；
   - 像素级跨视角重建对高频纹理与遮挡敏感，缺少潜空间动作动力学约束与抗特征维度坍塌护盾（以拉升 kNN / Frozen LP）。

## 1.2 路线 III 核心思想（改动位点 `1 + 3 + 4 + 5`）
将 **LeJEPA / LeWorldModel 的 `SIGReg`（Sketched Isotropic Gaussian Regularization）与潜空间动作预测** 引入 GMAE 双裁剪框架，构建 **3D 相机 LeWorldModel**：
- **位点 1（相机输出状态空间 `SIGReg(c/σ)`）**：对归一化有效相机参数 $c / \sigma \in \mathbb{R}^3$ 施加跨 batch `SIGReg`，以单一原则性统计约束替代手工 `cam_anchor_weight`，从数学上根除常数坍塌与通道耦合；配合双裁剪等变性保证几何可辨识（避免纯单视图无锁时的“规范哈希伪破缺”）。
- **位点 3（ViT 编码器表征状态空间 `SIGReg(z)`）**：对无输出 LayerNorm 的潜状态投影 $z \in \mathbb{R}^{D_{\text{wm}}}$ 施加跨 batch `SIGReg`，强制潜空间各向同性满秩，防止几何任务诱发维度坍塌。
- **位点 4（双视角相机动作世界模型 Predictor $P(z_A, a_{A\to B}) \to z_B$）**：将双裁剪精确几何变换 $a_{A\to B} = [\log \alpha_{a2b},\; \beta_{x,a2b},\; \beta_{y,a2b}] \in \mathbb{R}^3$ 视作世界模型动作，以 AdaLN-Zero 残差 MLP 对称预测另一视角的潜状态，将潜空间动力学与 3D 高斯显式渲染统一于同一模型。
- **位点 5（梯度解耦边界）**：保留 `--xview-detach-gaussians`，并提供 `--wm-stopgrad-target`（默认 `False`，纯 LeWorldModel 双向梯度；可开作 BYOL/JEPA 对照）与 `--cam-equiv-detach-encoder`（可选切断相机分支对 ViT 编码器的反向传播）两项正交解耦开关。

> **重要避坑说明**：本方案**不对**单图内部 512 个 3D 高斯的空间坐标 $(x_k, y_k, z_k)$ 施加各向同性 `SIGReg`——自然场景前景/背景是多模态聚簇结构，强拉为各向同性球会破坏物体边界并打崩 VOC/BSDS。

---

# 2. 硬性红线与目录隔离规范

1. **严禁修改任何已封存目录或共享 Python 环境**：
   - 禁止修改 `/personal_fast_storage/GMAE/versions/imagenet_paper_exact_v2_20261202`
   - 禁止修改 `/personal_fast_storage/GMAE/versions/imagenet_paper_exact_v2_cam_symbreak_20261203`
   - 禁止修改 `/personal_fast_storage/GMAE/versions/imagenet_unified_downstream_20261205`
   - 禁止修改 `/personal_fast_storage/GMAE/.venv`（全部使用现有 PyTorch 实现，**零新增第三方包**）
2. **新建独立版本包**：
   - 完整复制 `/personal_fast_storage/GMAE/versions/imagenet_paper_exact_v2_cam_symbreak_20261203/` 下的 `src/`、`training/`、`tests/`、`launch_1x8.sh` 到：
     ```text
     /personal_fast_storage/GMAE/versions/imagenet_pe2_lewm_3d_20261209/
     ├── launch_1x8.sh
     ├── src/
     │   ├── __init__.py
     │   ├── sigreg.py               # [新增] DDP 精确可微 Epps-Pulley SIGReg 与有效秩诊断
     │   ├── world_model.py          # [新增] LatentProjector + AdaLN-Zero CameraActionPredictor
     │   └── paper_exact_gmae.py     # [修改] 接入位点 1 + 3 + 4 + 5，保持推理接口完全向后兼容
     ├── training/
     │   ├── __init__.py
     │   ├── imagenet_data.py        # [修改] 同步 photometric_shared 共享光度增强
     │   └── train_cam_symbreak_ddp.py # [修改] 参数/日志/DDP动态统计/验证集动作反事实诊断
     └── tests/
         ├── test_cam_symbreak.py    # 保留并确保原有回归测试继续通过
         ├── test_cache_contracts.py # 保留
         └── test_lewm_3d.py         # [新增] 8 项核心数学、DDP、零未用参数与续训验收测试
     ```
   - 新增顶层转发脚本：`/personal_fast_storage/GMAE/scripts/launch_imagenet_pe2_lewm_3d_1x8.sh`
   - 运行产物默认隔离输出到：`/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_lewm_3d_20261209/`
3. **推理与下游评估向后兼容契约**：
   - `encode_visible`、`predict_view_state`、`decode_gaussian_params`、`render_view_batch` 的原有参数与返回键必须 100% 保留；
   - `build_paper_exact_gmae_model` 默认参数下（`wm_enabled=False`）行为与封存版 `imagenet_paper_exact_v2_cam_symbreak_20261203` 逐比特一致；
   - 新增的 `wm_projector` / `wm_predictor` 仅在训练和双裁剪诊断阶段使用，不改变单图下游推理接口。

---

# 3. 数学公式与 DDP 精确性契约

## 3.1 总损失函数
给定双裁剪视图 $(x_A, x_B)$、精确裁剪几何元数据 `meta`，定义对称动作向量（`float32`）：

$$
a_{A\to B} = \begin{bmatrix} \log \alpha_{a2b} \\ \beta_{x, a2b} \\ \beta_{y, a2b} \end{bmatrix} \in \mathbb{R}^3,
\qquad
a_{B\to A} = \begin{bmatrix} \log \alpha_{b2a} \\ \beta_{x, b2a} \\ \beta_{y, b2a} \end{bmatrix} \in \mathbb{R}^3
$$

拼接双视图有效相机参数 $c_{\text{all}} = [e_A;\; e_B] \in \mathbb{R}^{2B \times 3}$ 与编码器潜状态 $z_{\text{all}} = [z_A;\; z_B] \in \mathbb{R}^{2B \times D_{\text{wm}}}$，总训练损失为：

$$
\mathcal{L}_{\text{total}}
= \mathcal{L}_{\text{recon}}
+ \lambda_{\text{xview}} \, \mathcal{L}_{\text{xview}}(\text{detach\_gauss})
+ \lambda_{\text{equiv}} \, \mathcal{L}_{\text{equiv}}
+ \lambda_{\text{anchor}} \, \mathcal{L}_{\text{anchor}}
+ \lambda_{\text{cam\_sig}} \, \text{SIGReg}\!\left(\frac{c_{\text{all}}}{\sigma_{\text{cam}}}\right)
+ \lambda_{\text{wm\_pred}} \, \mathcal{L}_{\text{wm\_pred}}
+ \lambda_{\text{wm\_sig}} \, \text{SIGReg}(z_{\text{all}})
$$

其中：
- 潜空间动作预测损失（当 `dual_crop_symmetric=True` 时对称计算）：
  $$
  \mathcal{L}_{\text{wm\_pred}} = \frac{1}{2}\Big(\text{MSE}\big(P(z_A, a_{A\to B}),\; \tilde{z}_B\big) + \text{MSE}\big(P(z_B, a_{B\to A}),\; \tilde{z}_A\big)\Big)
  $$
  默认 $\tilde{z} = z$（无 stop-grad / 无 EMA）；开启 `--wm-stopgrad-target` 时 $\tilde{z} = \text{sg}(z)$。
- 若同时开启可选的 `--canonical-mode soft` 或 `--cam-sup-cache`，按原有方式继续累加。

## 3.2 Epps–Pulley `SIGReg` 精确定义与尺度约定
给定批样本 $X \in \mathbb{R}^{N_{\text{loc}} \times D}$（强制在 `fp32` 下计算）：
1. **同步随机单位投影（Cramér–Wold）**：采样 $U \in \mathbb{R}^{D \times M}$ 并按列单位化 $\Vert u_m \Vert_2 = 1$；DDP 模式下**必须 `dist.broadcast(U, src=0)`**，确保所有 rank 在同一批随机方向上计算特征函数。
2. **1D 投影与全局经验特征函数**：$P = X U \in \mathbb{R}^{N_{\text{loc}} \times M}$。在对称积分节点 $t_k \in [-t_{\max}, t_{\max}]$（`2 * num_knots - 1` 个等距节点，或等价半轴 $[0, t_{\max}]$ 偶对称公式）上计算局部均值：
   $$
   c_{\text{loc}}(m, k) = \frac{1}{N_{\text{loc}}} \sum_{i=1}^{N_{\text{loc}}} \cos(t_k P_{i,m}), \qquad
   s_{\text{loc}}(m, k) = \frac{1}{N_{\text{loc}}} \sum_{i=1}^{N_{\text{loc}}} \sin(t_k P_{i,m})
   $$
   DDP 模式下经 `_DDPAllReduceMean` 求跨卡全局均值 $\bar{C}, \bar{S}$（对应全局批大小 $N_{\text{global}} = W \cdot N_{\text{loc}}$，在 8 卡双裁剪 `bs=64` 下 $N_{\text{global}} = 1024$）。
3. **无缩放 Epps–Pulley 加权 $L^2$ 积分**：令标准正态特征函数与核权均为 $\phi_0(t) = e^{-t^2/2}$，梯形法则权重为 $w_k$（步长 $\Delta t$，首尾节点乘 $0.5$）：
   $$
   \text{SIGReg}(X) = \frac{1}{M} \sum_{m=1}^{M} \sum_{k} w_k \, \phi_0(t_k) \Big[\big(\bar{C}(m,k) - \phi_0(t_k)\big)^2 + \bar{S}(m,k)^2\Big]
   $$
4. **为什么默认使用无缩放积分（`scale_by_batch=False`）**：
   - 完全坍塌（$X \equiv 0$）时，$\int_{-\infty}^{\infty}(1 - e^{-t^2/2})^2 e^{-t^2/2}\,dt = \sqrt{2\pi} - 2\sqrt{\pi} + \sqrt{2\pi/3} \approx 0.409$；
   - 符合 $\mathcal{N}(0, I)$ 且 $N_{\text{global}}=1024$ 时，统计底噪 $\approx 0.0015$；
   - 对参数 $\theta$ 的梯度 $\sum_i \frac{\partial T}{\partial x_i}\frac{\partial x_i}{\partial \theta}$ 天然带 $\frac{1}{N}$ 平均，与 `mean`-reduced 重建 MSE 完全同量级，且**对 `world_size` 和 `batch_size` 严格不变**（若乘以 $N_{\text{global}}=1024$ 会放大 1024 倍导致相对 pixel MSE `0.02` 梯度爆炸）。

## 3.3 DDP 反向梯度推导（为什么 `_DDPAllReduceMean.backward` 必须是 Identity）
设共有 $W$ 张卡，每张卡的局部经验特征函数为 $\phi_r(\theta)$，全局均值 $\bar{\phi} = \frac{1}{W}\sum_{r=1}^W \phi_r$，标量损失 $\mathcal{L}(\bar{\phi})$。真实总梯度为：

$$
\frac{\partial \mathcal{L}}{\partial \theta}
= \frac{\partial \mathcal{L}}{\partial \bar{\phi}} \cdot \frac{1}{W} \sum_{r=1}^{W} \frac{\partial \phi_r}{\partial \theta}
$$

在 PyTorch DDP 中，各 rank 反向后会自动对本地参数梯度 $g_r$ 做全局平均 $\bar{g} = \frac{1}{W}\sum_{r=1}^W g_r$。因此每张卡必须得到 $g_r = \frac{\partial \mathcal{L}}{\partial \bar{\phi}} \frac{\partial \phi_r}{\partial \theta}$——即 `_DDPAllReduceMean` 的 `backward` **必须直接返回 `grad_output`（Identity），绝不可再除以 $W$**。梯度累积（`no_sync()`）场景下各 micro-batch 同样逐卡累加再于同步步平均，数学上严格等价。

---

# 4. 逐文件实施规范

## 4.1 新增 `src/sigreg.py`

### 必须提供的符号与接口
1. `class _DDPAllReduceMean(torch.autograd.Function)`:
   - `forward(ctx, x: torch.Tensor) -> torch.Tensor`: `dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1` 时 `y = x.clone(); dist.all_reduce(y, op=dist.ReduceOp.AVG); return y`，否则 `return x`。
   - `backward(ctx, grad_output: torch.Tensor) -> torch.Tensor`: `return grad_output`。
2. `def sigreg_loss(x: torch.Tensor, *, num_slices: int = 256, num_knots: int = 17, t_max: float = 3.0, sync_ddp: bool = True, scale_by_batch: bool = False, generator: torch.Generator | None = None) -> torch.Tensor`:
   - 校验 `x.ndim == 2` 且 `x.shape[0] >= 2`、`num_slices >= 1`、`num_knots >= 2`、`t_max > 0`。
   - 全程位于 `with torch.amp.autocast(device_type=x.device.type, enabled=False):`，先转 `x_f32 = x.float()`。
   - 生成单位切片 `U: [D, num_slices]`（`float32`），若 `sync_ddp` 且已初始化分布式且 `world_size > 1`，执行 `dist.broadcast(U, src=0)`。
   - 使用对称节点 `t = torch.linspace(-t_max, t_max, 2 * num_knots - 1, device=x.device, dtype=torch.float32)` 与梯形权重 `w`（内部 `dt`，首尾 `0.5 * dt`）。
   - 计算 `c_loc`, `s_loc` 并在 `sync_ddp` 下通过 `_DDPAllReduceMean.apply` 同步。
   - 计算 Epps–Pulley 加权 $L^2$ 积分并返回标量 `float32` Tensor；若 `scale_by_batch=True`，再乘以全局样本数 `N_loc * world_size`。
3. `def latent_collapse_metrics(z: torch.Tensor) -> dict[str, float]`:
   - 在 `torch.no_grad()` 下输入 `z: [N, D]`（`float32`），返回：
     - `z_std_mean`: 各维标准差均值；
     - `z_std_min`: 各维标准差最小值；
     - `z_eff_rank`: 中心化协方差矩阵 $\text{Cov}(z)$ 非负特征值归一化概率分布的谱熵指数 $\exp(-\sum_i p_i \log p_i)$。

## 4.2 新增 `src/world_model.py`

### 必须提供的类与初始化契约
1. `class LatentProjector(nn.Module)`:
   - 构造参数：`(in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 2)`
   - 结构：`num_layers == 1` 时为 `LayerNorm(in_dim, eps=1e-6) -> Linear(in_dim, out_dim)`；`num_layers == 2` 时为 `LayerNorm(in_dim, eps=1e-6) -> Linear(in_dim, hidden_dim) -> GELU() -> Linear(hidden_dim, out_dim)`。
   - **约束**：最后一层之后**严禁**加 `LayerNorm`、`BatchNorm` 或 L2 归一化；权重按 MAE 规范初始化（`xavier_uniform_` + `zeros_` bias）。
2. `class AdaLNResidualBlock(nn.Module)`:
   - 构造参数：`(dim: int, mlp_ratio: float = 4.0)`
   - 子模块：
     - `norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)`
     - `mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))`
     - `adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))`
   - **零初始化契约**：`adaLN_modulation[-1]` 的 `weight` 与 `bias` 全部零初始化，保证初始 `shift = scale = gate = 0`。
   - 前向：`shift, scale, gate = self.adaLN_modulation(cond).chunk(3, dim=-1)`；`h = self.norm(z) * (1.0 + scale) + shift`；`return z + gate * self.mlp(h)`。
3. `class CameraActionPredictor(nn.Module)`:
   - 构造参数：`(dim: int, action_dim: int = 3, depth: int = 2, mlp_ratio: float = 4.0)`
   - 子模块：
     - `action_embed = nn.Sequential(nn.Linear(action_dim, dim), nn.SiLU(), nn.Linear(dim, dim))`
     - `blocks = nn.ModuleList([AdaLNResidualBlock(dim, mlp_ratio=mlp_ratio) for _ in range(depth)])`
     - `out_norm = nn.LayerNorm(dim, eps=1e-6)`
     - `out_proj = nn.Linear(dim, dim)`（**零初始化 `weight` 与 `bias`**，确保初始输出严格满足 `P(z, a) == z`）
   - 前向：`forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor`：在 `float32` 下计算 `cond = self.action_embed(action.float())`，经所有 `blocks` 后返回 `z.float() + self.out_proj(self.out_norm(h))`。

## 4.3 修改 `src/paper_exact_gmae.py`

1. **导入新模块**：引入 `sigreg_loss`（来自 `src.sigreg`）和 `LatentProjector, CameraActionPredictor`（来自 `src.world_model`）。
2. **`PaperExactGMAEBase.__init__` 新增可选参数**（默认值确保向后兼容）：
   - `wm_enabled: bool = False`
   - `wm_predictor_enabled: bool = False`
   - `wm_feat_mode: str = "mean_cls"`（校验在 `("cls", "mean", "mean_cls")` 中）
   - `wm_dim: int = 256`
   - `wm_projector_hidden_dim: int = 512`
   - `wm_predictor_depth: int = 2`
   - 按条件挂载模块（命名必须以 `wm_` 开头，切勿用 `camera_` 前缀）：
     - `self.wm_projector = LatentProjector(...) if self.wm_enabled else None`
     - `self.wm_predictor = CameraActionPredictor(...) if (self.wm_enabled and self.wm_predictor_enabled) else None`
3. **新增方法 `extract_wm_latent(self, encoded_tokens: torch.Tensor) -> torch.Tensor`**：
   - `cls_tok = encoded_tokens[:, 0]`
   - `mean_tok = encoded_tokens[:, 1:].mean(dim=1)`
   - 按 `self.wm_feat_mode` 构造输入特征（`cls_tok` / `mean_tok` / `torch.cat((mean_tok, cls_tok), dim=-1)`），返回 `self.wm_projector(feat)`。
4. **更新 `predict_view_state`（原第 913–950 行）**：
   - 新增参数 `detach_camera_backbone_for_equiv: bool = False`。
   - 当 `detach_camera_backbone_for_equiv and self.camera_variant != "fixed"` 时，计算：
     ```python
     params_for_equiv = self._effective_camera_parameters(
         self._predict_camera_parameters(
             encoded_tokens.detach(), decoded_tokens.detach(), visible_count_with_cls
         )
     )
     ```
     否则 `params_for_equiv = effective`。
   - 若 `self.wm_projector is not None`，计算 `wm_latent = self.extract_wm_latent(encoded_tokens)`；否则 `wm_latent = None`。
   - 在返回字典中增加 `"camera_parameters_for_equiv": params_for_equiv` 和 `"wm_latent": wm_latent`。
5. **更新 `forward`（原第 1003–1045 行）与 `forward_dual_crop`（原第 1059–1128 行）**：
   - 两者均增加可选参数 `wm_cfg: dict | None = None` 并透传。
   - 在 `forward_dual_crop` 中：
     - 构造 `state_kwargs` 时传入 `detach_camera_backbone_for_equiv=bool(wcfg.get("cam_equiv_detach_encoder", False))`。
     - 计算 `equiv` 与 `cam_sigreg` 时，使用 `ea_eq = a["camera_parameters_for_equiv"]`、`eb_eq = b["camera_parameters_for_equiv"]`（未开启 detach 时与原 `ea, eb` 完全一致）。
     - **位点 1（相机空间 `SIGReg`）**：
       ```python
       cam_sigreg = reconstruction * 0.0
       cam_sigreg_w = float(wcfg.get("cam_sigreg_weight", 0.0))
       if self.camera_variant != "fixed" and (cam_sigreg_w > 0.0 or wcfg.get("cam_sigreg_active", False)):
           sigma = ea_eq.new_tensor([
               float(wcfg.get("cam_sigreg_focal_std", 0.20)),
               float(wcfg.get("cam_sigreg_shift_std", 0.15)),
               float(wcfg.get("cam_sigreg_shift_std", 0.15)),
           ], dtype=torch.float32)
           cam_all = torch.cat((ea_eq, eb_eq), dim=0).float() / sigma
           cam_sigreg = sigreg_loss(
               cam_all,
               num_slices=int(wcfg.get("cam_sigreg_slices", 64)),
               num_knots=int(wcfg.get("sigreg_knots", 17)),
               t_max=float(wcfg.get("sigreg_tmax", 3.0)),
               sync_ddp=bool(wcfg.get("sync_ddp", True)),
           )
       ```
     - **位点 3 & 4（编码器潜空间 `SIGReg` + 相机动作 Predictor）**：
       ```python
       wm_pred = reconstruction * 0.0
       wm_sigreg = reconstruction * 0.0
       if self.wm_projector is not None:
           za = a["wm_latent"].float()
           zb = b["wm_latent"].float()
           z_all = torch.cat((za, zb), dim=0)
           wm_sigreg = sigreg_loss(
               z_all,
               num_slices=int(wcfg.get("wm_sigreg_slices", 256)),
               num_knots=int(wcfg.get("sigreg_knots", 17)),
               t_max=float(wcfg.get("sigreg_tmax", 3.0)),
               sync_ddp=bool(wcfg.get("sync_ddp", True)),
           )
           if self.wm_predictor is not None:
               act_a2b = torch.stack(
                   (meta["alpha_a2b"].float().log(), meta["beta_x_a2b"].float(), meta["beta_y_a2b"].float()),
                   dim=-1,
               )
               stopgrad = bool(wcfg.get("wm_stopgrad_target", False))
               tb = zb.detach() if stopgrad else zb
               wm_pred = F.mse_loss(self.wm_predictor(za, act_a2b), tb)
               if symmetric:
                   act_b2a = torch.stack(
                       (meta["alpha_b2a"].float().log(), meta["beta_x_b2a"].float(), meta["beta_y_b2a"].float()),
                       dim=-1,
                   )
                   ta = za.detach() if stopgrad else za
                   wm_pred = 0.5 * (wm_pred + F.mse_loss(self.wm_predictor(zb, act_b2a), ta))
       ```
     - **DDP 关键注意**：即便 `wcfg["wm_pred_weight"] == 0.0`（例如 `step == 0` 的 warmup 期），只要 `self.wm_predictor is not None`，**必须执行前向并以 `float(wcfg.get("wm_pred_weight", 0.0)) * wm_pred` 加到 `total`**（同理 `wm_sigreg`），保证 `DDP(find_unused_parameters=False)` 永不报错。
     - 将 `wm_pred_loss=wm_pred.detach()`、`wm_sigreg_loss=wm_sigreg.detach()`、`cam_sigreg_loss=cam_sigreg.detach()` 写入 `aux`。
   - 在单视图 `forward` 中：若 `self.wm_projector is not None` 且 `wcfg.get("wm_sigreg_weight", 0.0) > 0`（或 `cam_sigreg` 开启），同样计算单视图 `wm_sigreg` / `cam_sigreg` 并累加，确保单视图消融可用；同时在 `aux` 中始终补齐 `wm_pred_loss`、`wm_sigreg_loss`、`cam_sigreg_loss`（未启用时为 `0`）。

## 4.4 修改 `training/imagenet_data.py`

更新 `PairedDualCropTransform`（原第 436–517 行）：
- 允许 `randaug_mode in ("photometric", "photometric_shared", "none")`；
- `base_mode = "photometric" if randaug_mode == "photometric_shared" else randaug_mode`；
- 在 `__call__` 中：
  - 若 `self.randaug is not None and self.randaug_mode == "photometric_shared"`，在 `source = TF.hflip(img) if flipped else img` 之后、裁剪 `(a, b)` 之前执行 `source = self.randaug(source)`；
  - 裁剪循环内仅当 `self.randaug is not None and self.randaug_mode != "photometric_shared"` 时对单个 `view` 执行 `self.randaug(view)`。

## 4.5 修改 `training/train_cam_symbreak_ddp.py`

1. **`SOURCE_FILES`**：追加 `"src/sigreg.py"` 与 `"src/world_model.py"`。
2. **`SYMBREAK_OPTIONS`**：
   - 将 `"dual_crop_randaug"` 合法值扩展为 `("photometric", "photometric_shared", "none")`；
   - 新增如下选项（全部自动纳入 CLI 参数与 `RESUME_INVARIANT_KEYS`）：

| CLI 参数 | 类型 | 默认值 | 说明 |
| :--- | :---: | :---: | :--- |
| `--cam-equiv-detach-encoder` | `bool` | `False` | 切断相机等变与 `SIGReg(c)` 对 ViT 编码器的反向梯度 |
| `--cam-sigreg-weight` | `float` | `0.0` | 相机状态空间 `SIGReg(c/σ)` 权重 |
| `--cam-sigreg-warmup-epochs` | `float` | `0.0` | 相机 `SIGReg` 线性预热轮数 |
| `--cam-sigreg-focal-std` | `float` | `0.20` | 目标 $\Delta \log f$ 先验标准差 $\sigma_f$ |
| `--cam-sigreg-shift-std` | `float` | `0.15` | 目标 $(s_x, s_y)$ 先验标准差 $\sigma_s$ |
| `--cam-sigreg-slices` | `int` | `64` | 相机 3D 空间随机切片数 |
| `--wm-feat-mode` | `str` | `"mean_cls"` | 编码器状态提取模式（`cls \| mean \| mean_cls`） |
| `--wm-dim` | `int` | `256` | 潜状态空间维度 $D_{\text{wm}}$ |
| `--wm-projector-hidden-dim` | `int` | `512` | `LatentProjector` 隐层维度 |
| `--wm-predictor-depth` | `int` | `2` | `CameraActionPredictor` AdaLN 残差块层数 |
| `--wm-pred-weight` | `float` | `0.0` | 潜空间相机动作预测损失权重 |
| `--wm-sigreg-weight` | `float` | `0.0` | 编码器潜空间 `SIGReg(z)` 权重 |
| `--wm-warmup-epochs` | `float` | `10.0` | `wm_pred` 线性预热轮数（`wm_sigreg` 不延迟） |
| `--wm-sigreg-slices` | `int` | `256` | 潜空间随机切片数 |
| `--wm-stopgrad-target` | `bool` | `False` | 是否对预测目标 $z_B$ 做 stop-grad（默认 `False`） |
| `--sigreg-knots` | `int` | `17` | Epps–Pulley 单侧积分节点数 |
| `--sigreg-tmax` | `float` | `3.0` | Epps–Pulley 积分半宽 $t_{\max}$ |

3. **`MODEL_SYMBREAK_KEYS` 与 `model_and_camera_configs`**：
   - 将 `wm_feat_mode`, `wm_dim`, `wm_projector_hidden_dim`, `wm_predictor_depth` 加入 `MODEL_SYMBREAK_KEYS`；
   - 在 `model_and_camera_configs` 中显式写入：
     - `wm_enabled = bool(args.wm_pred_weight > 0.0 or args.wm_sigreg_weight > 0.0)`
     - `wm_predictor_enabled = bool(args.wm_pred_weight > 0.0 and args.dual_crop)`
   - 参数合法性校验：若 `args.wm_pred_weight > 0 and not args.dual_crop` 则 `parser.error(...)`；所有权重/warmup `>= 0`，所有维度/切片数/节点数/`std`/`tmax` `> 0`。
4. **`loss_configs(args, epoch_fraction)`**：
   - 返回 4 元组 `(dual, canonical, supervision, wm_cfg)`：
     - `wm_pred_weight = args.wm_pred_weight * ramp(args.wm_warmup_epochs)`
     - `wm_sigreg_weight = args.wm_sigreg_weight`（从第 1 步全额生效，第一时间锁死反坍塌）
     - `cam_sigreg_weight = args.cam_sigreg_weight * ramp(args.cam_sigreg_warmup_epochs)`
     - `cam_sigreg_active = bool(args.cam_sigreg_weight > 0.0)`
     - `sync_ddp = True`
   - 在训练循环 `ddp_model(...)` 调用中传入 `wm_cfg=wm_cfg`。
5. **动态统计张量与日志键（必改防坑点）**：
   - `TRAIN_EXTRA_KEYS` 扩展为：
     `("xview_mse", "equiv_loss", "anchor_loss", "cam_sup_loss", "canon_loss", "wm_pred_loss", "wm_sigreg_loss", "cam_sigreg_loss")`
   - **修复原第 1324 行硬编码**：`accum_stats = torch.zeros(5 + len(TRAIN_EXTRA_KEYS), device=device, dtype=torch.float64)`，累加循环使用 `enumerate(TRAIN_EXTRA_KEYS, 5)`。
   - `VAL_EXTRA_KEYS` 追加：
     `("wm_pred_mse", "wm_null_mse", "wm_action_shuffle_delta", "wm_z_std_mean", "wm_z_std_min", "wm_z_eff_rank", "wm_sigreg", "cam_sigreg")`
6. **验证集世界模型与反坍塌诊断（`evaluate_validation`）**：
   - 在现有 `if do_cf and args.dual_crop:` 块中（复用已计算好的 `a, b` 字典，几乎零额外算力）：
     - 若 `raw_model.wm_projector is not None`：
       - 收集每个 batch 的 `za = a["wm_latent"].float()`、`zb = b["wm_latent"].float()` 与 `act_a2b`；
       - 若 `raw_model.wm_predictor is not None`：累加 `wm_pred_mse`、`wm_null_mse = (za - zb).square().mean(-1)`；在跨卡 `all_gather` 合并全部 512 对验证样本后，计算整体验证集上的 `wm_action_shuffle_delta = MSE(P(Z_A, roll(A, 1)), Z_B) - wm_pred_mse`；
       - 用全部收集到的 `Z_all = cat([Z_A, Z_B])`（1024 样本）计算 `latent_collapse_metrics(Z_all)`（`wm_z_std_mean / wm_z_std_min / wm_z_eff_rank`）和 `sigreg_loss(Z_all, sync_ddp=False)`（`wm_sigreg`）。
     - 若 `args.variant != "fixed"` 且 `args.cam_sigreg_weight > 0`：用收集到的 1024 个验证有效相机参数按 `sigma` 归一化后计算 `cam_sigreg`。
7. **配方名称**：`run_config["recipe"] = "paper_exact_v2_lewm_3d"`。

## 4.6 启动脚本与默认预设（`launch_1x8.sh` & `scripts/launch_imagenet_pe2_lewm_3d_1x8.sh`）

1. 在 `versions/imagenet_pe2_lewm_3d_20261209/launch_1x8.sh` 中：
   - 默认 `RUN_ROOT="${GMAE_RUN_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_lewm_3d_20261209}"`；
   - 默认 `REPO_DIR="${GMAE_REPO_DIR:-/personal_fast_storage/GMAE}"`；
   - 新增两个预设：
     - **`lewm3d_s1_fix`**（路线 III 主模型）：
       ```bash
       BATCH=64
       PRESET_ARGS+=(
           --dual-crop --dual-crop-sampling nested
           --dual-crop-randaug photometric_shared
           --batched-rasterize
           --xview-detach-gaussians
           --xview-loss-weight 0.1 --xview-warmup-epochs 10
           --equiv-loss-weight 0.05
           --cam-anchor-weight 0.0
           --cam-sigreg-weight 0.02 --cam-sigreg-focal-std 0.20 --cam-sigreg-shift-std 0.15 --cam-sigreg-slices 64
           --wm-feat-mode mean_cls --wm-dim 256 --wm-projector-hidden-dim 512 --wm-predictor-depth 2
           --wm-pred-weight 0.02 --wm-sigreg-weight 0.05 --wm-warmup-epochs 10 --wm-sigreg-slices 256
       )
       ```
     - **`lewm3d_s1_fix_detach_cam`**（位点 5 相机解耦变体）：在 `lewm3d_s1_fix` 基础上额外追加 `--cam-equiv-detach-encoder`。
   - 同步保留 `lewm3d_s1_fix` 搭配 `--camera-shift-mode principal_point --xy-bound 2.5 --camera-max-log-focal-delta 1.2 --camera-max-shift 1.5`。
2. 新建 `/personal_fast_storage/GMAE/scripts/launch_imagenet_pe2_lewm_3d_1x8.sh`（可执行权限 `chmod +x`）：
   ```bash
   #!/usr/bin/env bash
   set -euo pipefail
   REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
   exec bash "${REPO_DIR}/versions/imagenet_pe2_lewm_3d_20261209/launch_1x8.sh" "$@"
   ```

---

# 5. 6 项关键工程防坑清单（Codex 实施必查）

| # | 风险点 | 强制要求 |
| :---: | :--- | :--- |
| 1 | **`DDP(find_unused_parameters=False)` + Warmup** | `step == 0` 时 `ramp(0) == 0.0`，仍必须执行 `self.wm_predictor(...)` 并用 `0.0 * wm_pred` 乘入 `total`，禁止 `if eff_w > 0:` 跳过前向；单视图模式不实例化 `wm_predictor`。 |
| 2 | **DDP 随机切片不同步** | `train_cam_symbreak_ddp.py` 每步按 `rank` 派生随机种子，`sigreg_loss` 采样 $U$ 后必须 `dist.broadcast(U, src=0)`。 |
| 3 | **DDP 梯度二次除以 `world_size`** | `_DDPAllReduceMean.backward` 必须是 Identity（直接返回 `grad_output`），必须用双进程/模拟单测校验梯度逐元素等价。 |
| 4 | **`bf16` 下三角函数与指数精度丢失** | `sigreg_loss`、`CameraActionPredictor` 与 `latent_collapse_metrics` 内部必须关闭 autocast 并强制 `float32`。 |
| 5 | **硬编码 `accum_stats` 长度与源码快照** | 原 `torch.zeros(10, ...)` 必须改为 `torch.zeros(5 + len(TRAIN_EXTRA_KEYS), ...)`；`SOURCE_FILES` 必须加入 `src/sigreg.py` 与 `src/world_model.py`。 |
| 6 | **优化器学习率分组** | 新模块名以 `wm_` 开头（不以 `camera_` 开头），使其自动走主干 `peak_lr`（`lr_scale = 1.0`）且 `bias`/LayerNorm/AdaLN 参数遵循 `wd_exclude_norm_bias`。 |

---

# 6. 自动化验收测试规范（`tests/test_lewm_3d.py`）

Codex 完成修改后，必须使用 `/personal_fast_storage/GMAE/.venv/bin/python` 跑通以下 **8 项验收测试 + 原有回归测试**：

1. **`test_sigreg_gaussian_vs_collapsed`（CPU）**：
   - 标准正态 $X \sim \mathcal{N}(0, I_{16})$（$N=4096$）：`sigreg_loss < 0.005`；
   - 常数坍塌 $X \equiv c$：`sigreg_loss > 0.35`（接近理论值 `0.409`）；
   - 维度坍塌（16 维中 14 维置零）：`sigreg_loss` 显著大于标准正态（`> 0.15`）；
   - 全部输出有限（无 `NaN/Inf`）。
2. **`test_sigreg_ddp_gradient_equivalence`（CPU `gloo` 2-rank `torch.multiprocessing.spawn`）**：
   - 单进程输入 `[2B, D]` 计算 loss 与参数梯度；
   - 2-rank DDP 各输入 `[B, D]`（同步 $U$ + `_DDPAllReduceMean`），DDP 平均后梯度与单进程大 batch 梯度逐元素一致（`torch.allclose(..., atol=1e-5, rtol=1e-4)`）。
3. **`test_sigreg_batch_size_invariance`（CPU）**：
   - 对比 $B=32$ 与 $B=512$ 下坍塌输入的 loss 值及梯度范数处于同一量级（比值在 `[0.8, 1.25]` 内）。
4. **`test_photometric_shared_zero_conflict`（CPU）**：
   - `PairedDualCropTransform(224, randaug_mode="photometric_shared")` 在同框 `(box, box)` 下 View A 与 View B 最大像素差 `== 0.0`，且跨多随机种子相对 `none` 确实改变像素。
5. **`test_lewm3d_forward_backward_zero_unused_params`（GPU 若可用，否则 CPU 小模型）**：
   - 覆盖以下 5 种配置，全部验证 `loss.backward()` 成功、梯度有限且 `unused_params == 0`：
     1. `camera_head` + `lewm3d_s1_fix`（正常权重）
     2. `camera_head` + `lewm3d_s1_fix`（`wm_pred_weight = 0.0` 模拟 warmup step 0）
     3. `camera_head` + `lewm3d_s1_fix` + `cam_equiv_detach_encoder=True`
     4. `camera_head` + `lewm3d_s1_fix` + `wm_stopgrad_target=True`
     5. `fixed` + `lewm3d_s1_fix`（验证 `cam_sigreg == 0` 且 `wm_projector / wm_predictor` 正常反传）
6. **`test_lewm3d_predictor_identity_init`（CPU）**：
   - 新初始化的 `CameraActionPredictor` 在任意非零动作 $a$ 下输出满足 `(P(z, a) - z).abs().max() < 1e-5`。
7. **`test_lewm3d_resume_and_inference_compat`（CPU 端到端小图）**：
   - 跑 2 步写入 `last.pt` → `--auto-resume` 续跑 2 步无 `RESUME_INVARIANT_KEYS` 报错；
   - 单图 `predict_view_state(img)` 推理输出与旧版 `symbreak` 契约完全兼容（`means / quats / scales / opacities / colors / cameras / effective_camera_parameters` 形状与类型一致）。
8. **生产 ImageNet-1K `--check-only` 预检**：
   ```bash
   bash /personal_fast_storage/GMAE/scripts/launch_imagenet_pe2_lewm_3d_1x8.sh --check-only lewm3d_s1_fix camera_head --max-steps 31200
   bash /personal_fast_storage/GMAE/scripts/launch_imagenet_pe2_lewm_3d_1x8.sh --check-only lewm3d_s1_fix fixed --max-steps 31200
   bash /personal_fast_storage/GMAE/scripts/launch_imagenet_pe2_lewm_3d_1x8.sh --check-only lewm3d_s1_fix_detach_cam camera_head --max-steps 31200
   ```
   全部必须输出 `"status": "preflight_ok"`、`"effective_batch_size": 4096`、`"per_gpu_batch_size": 64`、`"grad_accum_steps": 8`、`"batched_rasterize": true`、`"dual_crop_randaug": "photometric_shared"`。

---

# 7. 上机实验矩阵与 50–100 轮定量成功判据

## 7.1 推荐首跑实验（`1×8 A100-80GB low_priority`，接力或单跑）
1. **主实验**：`lewm3d_s1_fix / camera_head` 先跑 **100 轮**（`--epochs 400 --max-steps 31200`，8 卡约 ~19–20 小时，余弦日程保持 400 轮方便胜出后续训）。
2. **核心对照**：`lewm3d_s1_fix / fixed`（同配 `fixed` 相机对照 100 轮）与 `lewm3d_s1_fix_detach_cam / camera_head`（相机梯度解耦对照）。

## 7.2 50–100 轮成功判据
| 维度 | 核心监测指标 | 验收目标 |
| :--- | :--- | :--- |
| **相机真破缺 & 分布健康** | `val_focal_cv` / `val_dual_focal_corr` / `val_cf_delta_mse` / `val_cam_sigreg` | `focal_cv ≈ 16%–24%`，`dual_focal_corr > 0.94`，`cf_delta_mse > +0.03`，`cam_sigreg` 趋近 `0` |
| **世界模型动作动力学** | `val_wm_pred_mse` vs `val_wm_null_mse`、`val_wm_action_shuffle_delta` | `wm_pred_mse < wm_null_mse` 且 **`wm_action_shuffle_delta > 0`**（证明非恒等偷懒） |
| **潜空间零维度坍塌** | `val_wm_z_std_min`、`val_wm_z_eff_rank`、`val_wm_sigreg` | `z_std_min > 0.7`，`z_eff_rank > 180 / 256`，`wm_sigreg` 稳定低位 |
| **重建与冻结下游双赢** | `val_masked_mse` + 100 轮 Stage 1 冻结体检（kNN / Cached LP / VOC） | `val_masked_mse < 0.018`（持平或优于 `s1_fix`），冻结 **kNN / Cached LP** 显著反超不加 LeWM 的 `s1_fix` |

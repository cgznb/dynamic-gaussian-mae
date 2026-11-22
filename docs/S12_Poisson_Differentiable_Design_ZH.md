---
title: "S1/S2 联合训练：Poisson 可微化双方案"
subtitle: "技术设计、梯度定义与逐文件实施规范"
date: "2026 年 11 月 17 日"
lang: zh-CN
---

# 阅读说明与实施结论

本文件面向 `cgznb/dynamic-gaussian-mae` 仓库的 **S1＋S2 联合训练**。S1 指位置条件的强度读取，S2 指位置条件的 Gaussian Query 生成；本文不引入 S3，不增加 baseline 网络、收益预测器、物体槽或其他可学习预测头。新增文件主要封装采样数学、数据结构和损失分支，而不是新增模型能力模块。

仓库核对基准为 `main` 提交 `dbb45b00847f4087b0f9c8aeaef19a7860276a36`，提交时间为 2026-11-16。本文是实施设计，不代表已修改远端代码、运行正式训练或获得性能改善。文末列出的 10 项 CPU 数学原语检查已在独立脚本中执行；未做仓库级集成或 CUDA 渲染测试。

**方案 A：Poisson 事件连续松弛。** 用候选事件的软存在权重代替整数数量决定，将重建梯度传给强度。它必须同时改 decoder 的 key 参与权重和渲染 opacity；只生成一个浮点数量再转整数不可行。

**方案 B：Poisson 总量＋可微连续位置。** 保留总数量的条件 Poisson，将离散网格分配改为连续密度的可微位置采样。空间分配获得路径梯度，但总数量仍是离散变量，第一版保留一个仅针对总数的 score-function 项，不增加预测网络。

**组合方案 A＋B：有界数量松弛＋连续位置。** 用原有条件 Poisson 的累积分布产生软存在权重，再用方案 B 产生位置。它无需任何 REINFORCE 项；硬采样时保留原总数量分布，但有限温度训练仍有松弛偏差，空间分布也已改变。

| 实施模式 | 数量梯度 | 空间梯度 | 与原模型的关系 |
|---|---|---|---|
| `legacy_joint_score` | 原联合 REINFORCE | 原联合 REINFORCE | 完全保留原路径，作为回归检查 |
| `event_cells`（A） | 事件存在权重的路径梯度 | 每格事件强度的路径梯度 | 有限候选导致每格删失计数，不是原条件分布 |
| `transport_score`（B） | 仅总数量的 score-function | 连续位置的路径梯度 | 保留原总数分布；替换空间分布 |
| `transport_relaxed`（A＋B） | 有界 CDF 存在权重的路径梯度 | 连续位置的路径梯度 | 硬总数分布不变；软训练是近似 |

**推荐落地顺序：** 先建立共同接口和独立模式，完成 B 的连续位置与梯度测试；A 可在独立实验中验证存在性机制；需要完全取消 REINFORCE 时，再启用 A＋B。不要把三个模式同时改进的结果笼统归因于“换了 Poisson 采样”。这不是要求大规模消融，而是确保每个版本的概率模型和梯度含义可追溯。

# 1. 仓库定位：必须改对 S1/S2 联合代码

## 1.1 已核对的真实入口

根目录 `src/spatial_gmae.py` 的 `SpatialIntensityGMAE(model_stage="dual_ca")` 同时包含 intensity reader 与 query reader。但根目录 `training/train_dynamic.py` 当前把 `dual_ca` 限定为阶段迁移或恢复，不能不加修改就从头启动 S1/S2 联合训练。[R2][R3]

仓库中的 `versions/fixed_count_b_20261115/training/train_dynamic.py` 已有明确的 `--joint-s12-from-scratch` 参数。它的 `fixed_gaussians` 默认值为 `None`；不传 `--fixed-gaussians` 时，模型仍走动态 Poisson 路径。该文件因此可作为现成的 S1/S2 联合训练器母版，而不是继续修改 S1/S2/S3 联合训练器。[R4][R5]

| 位置 | 已有职责 | 本次处理 |
|---|---|---|
| `src/spatial_gmae.py` | 可见编码、双 reader、placement、解码渲染 | 作为公共实现参照 |
| `src/intensity_gmae.py` | 条件 Poisson、原位置生成、padding decoder | 复用统计函数和参数，不破坏 legacy |
| `versions/fixed_count_b_20261115/` | 含从头联合入口的独立 S1/S2 快照 | 复制必要源码建立新实验版本 |
| `versions/joint_s123_20261110/` | 包含收益分支的 S1/S2/S3 联合版 | 不修改、不导入 |
| `versions/fixed_count_b_20261115/launch_2gpu.sh` | 固定数量实验套件启动 | 不复用，避免自动传入固定数量配置 |

建议建立新的独立目录：

```text
versions/s12_poisson_reparam_20261117/
    src/
    training/
    repro/paper_schedule.py
    tests/
    scripts/launch_s12_reparam.sh
    docs/S12_POISSON_REPARAM.md
    source_origin.json
```

从已核对的 S1/S2 快照复制必要依赖，不复制旧运行输出、检查点、GPU 锁或固定数量套件配置。本文后续的 `src/...`、`training/...` 均相对于这个新目录。保留现有快照不变，避免影响进行中的训练和源码哈希校验。

启动器必须打印 `src.spatial_gmae.__file__` 与 `training.train_dynamic.__file__`，确认导入的是新目录，不能由于 `PYTHONPATH` 或当前工作目录错误又导入仓库根目录。禁止仅修改一个同名文件而让训练实际执行另一个副本。

## 1.2 现有计算与张量契约

默认图像为 208×176，patch 为 8×8，总 patch 数 572；75% mask 下可见 patch 数为 143。特征维度 D=384，强度网格 8×8，J=64；初始未条件化总强度 512，原总数量上限 M=1024。[R2][R4]

```text
encode_visible(image, visible_indices)
    -> VisibleContext
predict_intensity_from_context(context)
    -> rates [B,J], cell_features [B,J,D]
sample_counts(rates)
    -> cell_counts, totals, joint_log_prob, expected_count
make_base_placement(...)
    -> anchors、valid_mask、source cell IDs
make_gaussian_queries(context, placement)
    -> queries [B,Kpad,D]
decode_and_render(context, placement)
    -> 重建图像、高斯参数
```

输入特征必须保持 visible-only。新的采样器只能使用 `rates`、模型配置和独立随机噪声；不能使用完整目标图、隐藏区域残差或 GT 驱动的选点。[R2][R6]

## 1.3 原数量分布与损失

原分布可以写成：

$$
q_M(\mathbf n\mid\boldsymbol\lambda)
=\frac{\prod_j\lambda_j^{n_j}/n_j!}{Z_M(\Lambda)},
\quad \Lambda=\sum_j\lambda_j,
\quad \sum_j n_j\le M,
$$

$$
Z_M(\Lambda)=\sum_{k=0}^{M}\frac{\Lambda^k}{k!}.
$$

等价地，先采样有界总数，再进行空间分配：

$$
q_M(K)=\operatorname{softmax}_{k=0,\ldots,M}
\big[k\log\Lambda-\log\Gamma(k+1)\big],
\qquad \pi_j=\lambda_j/\Lambda.
$$

给定 K 后，网格数量服从 Multinomial(K,π)。当前策略损失使用整张图的误差与联合 `count_log_prob`，数量成本使用条件期望 E[K]，不是未截断的 Λ。[R1][R4]

这几个概念后续不得混用：未条件化强度 Λ、硬数量 K、软存在权重之和、候选计算槽数 Kpad、条件期望 E[K]。

# 2. 两套方案共同需要的代码接口

## 2.1 保留 legacy，给新采样状态单独定义数据结构

原 `GaussianPlacement` 把数量、来源网格和前缀有效位置绑定在一起。软门控和连续位置不完全符合这套语义，因此不要把浮点数量塞进原 `totals`，也不要用伪造的 `cell_ids` 绕过校验。[R2][R6]

在新增 `src/sampling_types.py` 中定义无可学习参数的数据结构：

```python
@dataclass(frozen=True)
class SamplingState:
    positions: Tensor           # [B,Q,2]，可带坐标梯度
    slot_valid: Tensor          # bool [B,Q]，仅表示真实存储槽/补齐
    gates: Tensor               # [B,Q]，soft 存在程度或 hard 0/1
    log_gates: Tensor           # [B,Q]，稳定 attention 权重
    hard_active: Tensor         # bool [B,Q]，同噪声的硬决定，诊断用
    expected_hard_count: Tensor # [B]，当前硬计数模型的解析期望
    raw_rate_sum: Tensor        # [B]，Lambda
    total_log_prob: Tensor | None
    source_cell_ids: Tensor | None
    mode: str
```

`source_cell_ids` 在 A 中有真实含义；B 中可为 `None`。B 的实际落点分箱只用于日志，不参与概率损失。旧 `GaussianPlacement` 及其验证逻辑留给 legacy，不修改 S3 调用契约。

软训练时 `slot_valid=True` 不等于高斯一定存在。不得用 `gates > 0.5` 替代 `slot_valid`，否则在训练时提前裁掉候选并切断梯度。

新增 `decode_sampling_state()` 与 `make_queries_from_positions()`，供新模式使用；原 `decode_and_render()` 与 `make_base_placement()` 保留。二者复用同一个 query reader、dynamic query MLP、decoder 和高斯参数头，不复制可学习权重。

## 2.2 保留位置梯度与原几何参数化

`positions` 经 Fourier 编码、query reader 和最终中心偏移的路径不能 `detach()`、转 NumPy 或从 Python 数值重新构造。`.item()` 只可用于硬推理的长度控制和日志。

第一版继续使用现有局部位置残差和世界坐标变换：

$$
\mathbf u_i^{\mathrm{final}}
=\operatorname{clamp}\big(\mathbf u_i+\delta_i,0,1\big).
$$

B 中的残差尺度仍可取原网格宽度的一半，但它现在只是局部修正尺度，不再表示“必须属于来源 cell”。`clamp` 边界会令部分位置梯度消失，必须记录边界命中比例；不要同时改相机或残差函数，以免扩大本轮变更范围。[R6]

## 2.3 不增加新的可学习参数

采样器只含固定常量、确定性表和随机数。温度、密度带宽、均匀底噪为配置，不在第一版设为可学习参数。各新模式的可学习参数数目应与 `dual_ca` 主干一致；自动测试应验证这一点。

保持原图像处理、mask 比例、优化器、学习率、全图 MSE、固定验证 mask 和数据划分。新增行为仅在明确的 `poisson_mode` 分支中生效。

# 3. 方案 A：事件连续松弛的数学与实现

## 3.1 从事件到数量，再从硬存在到软存在

每个网格采样与参数无关的单位指数噪声：

$$
E_{j,r}\sim\operatorname{Exp}(1),\qquad
S_{j,r}=\sum_{v=1}^{r}E_{j,v},\qquad
T_{j,r}=S_{j,r}/\lambda_j.
$$

原硬事件为 h[j,r]=1[T[j,r]≤1]；无限事件序列下，它们的和服从 Poisson(λ[j])。松弛为：

$$
g_{j,r}=\sigma\left((1-T_{j,r})/\tau\right).
$$

事件时间只是生成计数的辅助变量，不是视频时间。Poisson VAE 给出了相应到达时间松弛；本文将其中的软事件解释为高斯候选的存在权重，而不是只求一个软计数。[P1]

在固定噪声下：

$$
\frac{\partial g_{j,r}}{\partial\lambda_j}
=g_{j,r}(1-g_{j,r})\frac{S_{j,r}}{\tau\lambda_j^2}.
$$

因此，重建损失可以经存在权重传给强度，再回到 S1。它不是对原离散重建目标的自动无偏估计，而是对有限温度松弛目标的路径梯度。

## 3.2 有限候选的真实分布：必须先说明再编码

实际代码只能生成每格 R 个候选。硬计数变成：

$$
N_j^{(R)}=\min\{N_j,R\},\qquad N_j\sim\operatorname{Poisson}(\lambda_j).
$$

这是 **每格删失／封顶**，不是 Poisson 条件于 N[j]≤R，更不是原模型条件于总数≤M。R 位置的概率包含全部超出 R 的尾部质量。A 独立模式必须记录：

```text
count_distribution = independent_poisson_censored_per_cell
candidate_slots = J * R
local_count_cap = R
global_conditioning = false
```

以 J=64、R=16 为原型时，候选槽数为 1024，硬总数不会超过 1024，但每格最多 16 个。这比原模型的全局上限更严格，热点区域可能受限。R=16 仅用于控制原型规模，不是推荐的最终最优参数。

增加 R 会增加训练的实际 Query 数量。若 J×R 超过当前 `max_gaussians`，配置检查应报错；用户必须显式提高容量并重新测试显存。禁止悄悄截取前 1024 个、按 cell 顺序丢弃后部候选，或把容量溢出隐藏为普通 padding。

**要求保留原总数分布时，不把 A 独立模式包装成等价替换；直接采用第 7 节的有界 CDF＋连续位置组合。**

## 3.3 采样函数与固定候选身份

新增 `src/poisson_relaxation.py::sample_cell_events()`。它只返回数学状态，无参数表：

```python
# 核心逻辑；外围需补齐形状、有限值与配置检查。
with torch.autocast(device_type=rates.device.type, enabled=False):
    lam = rates.float().clamp_min(1e-8)             # [B,J]
    uniform = torch.rand(
        B, J, R, device=lam.device, generator=generator
    ).clamp_min(torch.finfo(torch.float32).tiny)
    exp_noise = -uniform.log()
    arrival = exp_noise.cumsum(-1) / lam[..., None]
    gate_logits = (1.0 - arrival) / temperature
    log_gates = F.logsigmoid(gate_logits)
    gates = log_gates.exp()
    hard_active = arrival <= 1.0
```

不要在采样函数里用当前 loss 调温度；也不要将 `lam` detach。用于数值检查时允许显式传入 `exp_noise`，保证有限差分两侧使用同一噪声。

每个候选由 `(cell_id, ordinal)` 标识。其位置独立于事件噪声：训练时网格内均匀采样；可复现推理时使用固定的网格内前缀序列。候选位置不能依赖当前激活数量，例如不要继续使用 `(ordinal+0.5)/current_count`，否则数量变化会移动旧候选。

新增槽只是无参数的采样候选，不是固定可学习 Query 表。Query 仍由现有 S2 和 dynamic query MLP 从可见特征与坐标生成。

## 3.4 Decoder 必须理解“软存在”

对每一层 self-attention，将可见 token 的存在权重设为 1，将 Gaussian token 的权重设为 g。令原 score 为 l[u,v]：

$$
A_{u,v}=\frac{g_v\exp(l_{u,v})}
{\sum_w g_w\exp(l_{u,w})}.
$$

等价地，对 logits 加 `log_gates`。采用 sampler 返回的 `F.logsigmoid(gate_logits)`，不要先把极小 g 截到固定正数再取 log；固定正下界会让大量本应消失的 token 继续参与。

在新增 decoder 函数中复用旧层的参数：

```python
# Q/K/V 与原 decoder 来自同一组参数。
with torch.autocast(device_type=tokens.device.type, enabled=False):
    score = (q.float() @ k.float().transpose(-1, -2)) * scale
    score = score + token_log_gates[:, None, None, :]
    score = score.masked_fill(~slot_valid[:, None, None, :], -torch.inf)
    weight = torch.softmax(score, dim=-1)
    attended = attention.dropout(weight) @ v.float()
# 再转换回原激活精度，执行原 to_out、残差与逐 token FFN。
```

每张图有可见 token，所以不会出现所有 keys 均无效。padding 坐标与 token 在进入位置编码或 LayerNorm 前必须遮零，避免 NaN/Inf 哨兵污染。

这里门控的是 key/value 被读取的贡献；不要额外在每层残差路径反复乘 g，也不要同时把 q、k、v 全部缩放一遍。重复缩放会产生另一种无法与硬删除对应的模型。

当 g 全为 1 时，新 decoder 应与原 decoder 等价；当 g 只取 0/1、dropout 关闭时，保留 token 的输出应与真实移除零权重 token 后一致。权重为零的候选可以读取可见特征，但不能影响其他 token；配合渲染权重为零即可移除。

## 3.5 渲染端与软／硬两条执行路径

保持原高斯参数解码，只修改：

$$
\alpha_i^{\mathrm{effective}}=g_i\alpha_i.
$$

颜色、大小、旋转不再重复乘 g。g 是候选存在程度，α 是存在时的 opacity；两者存在一定可辨识性问题，因此需要联合数量成本和硬推理评价，不能只看训练 MSE。

软训练必须渲染所有真实候选槽，不能使用 `hard_active.sum()` 决定循环长度。硬推理先根据 h gather 出实际候选，再补齐 batch；A 的激活位置在 cell-major 展平后不一定形成整条序列的连续前缀，不能简单取 `parameters[:K]`。压缩后保留高斯的 gate 全设为 1。

gsplat 自身可能对极低 opacity 或极小投影使用内部筛选，导致极弱候选的有效梯度很小或为零。先检查仓库锁定版本上的真实 CUDA 梯度，不把解析门控公式直接等同于渲染器的全局光滑性。[R7]

## 3.6 A 的数量成本与训练损失

因为 A 的硬数量分布已经变成每格封顶，应使用匹配的解析期望：

$$
\mathbb E[N_j^{(R)}]=\sum_{r=1}^{R}P(N_j\ge r).
$$

其中低阶 Poisson PMF/CDF 可由 λ 直接计算。实现时使用 FP32 稳定概率运算，并用 FP64 枚举检查；小尾概率出现舍入时应记录数值误差，不能把原 `bounded_poisson_statistics()` 的全局条件期望拿来替代。

定义第一版目标：

$$
\mathcal L_A=
\mathcal L_{\mathrm{RGB}}^{\mathrm{soft}}
+\beta\frac{\sum_j\mathbb E[N_j^{(R)}]}{K_{\mathrm{ref}}}.
$$

不再加原联合 `log_prob` 项，不训练 baseline 网络。上述成本是硬执行数量的期望，重建使用软过程，两者的差异通过日志和配对硬推理监测；不要声称这是原离散目标的无偏优化。

至少记录 raw rate、期望硬数量、实际硬数量、soft gate sum、每格到达 R 的概率、末槽 gate、软硬重建差。若多数热点 cell 已经触及 R，则应优先判定候选容量不足，而不是断言动态分配没有效果。

## 3.7 温度与可选平滑函数

可从 EAT 温度 0.15→0.03 的预设日程开始做工程验证，按 optimizer step 而不是 microbatch 更新；这些数值没有在仓库正式训练中调优。过低温度会让绝大多数候选位于低梯度区，不能把降温到零作为必然目标。

可选 cubic smoothstep：设 z=(1−T)/τ，w=clamp((z+1)/2,0,1)，g=3w²−2w³。文献中的均值性质针对其假设下的事件过程；有限 R、高斯 decoder 和实际渲染目标不能据此宣称无偏。[P2]

cubic 的精确零值须用安全分支构造 `log_gates`，防止 log(0) 反向产生 NaN；零 gate 不应被统一替换为可见的正权重。第一版先实现 sigmoid，cubic 作为独立配置，不同时改变其他训练设置。

# 4. 方案 A 的逐文件修改清单

| 文件 | 修改内容 | 必须保留 |
|---|---|---|
| `src/poisson_relaxation.py`（新增） | EAT、门控、删失期望、温度计算 | 无可学习参数；可注入噪声 |
| `src/sampling_types.py`（新增） | 软槽／硬数量分离的数据结构 | 不修改原 placement 语义 |
| `src/intensity_gmae.py` | 增加带 log gate 的 decoder 函数，复用旧层 | 原 `_decode_with_padding_mask()` 不变 |
| `src/spatial_gmae.py` | 新采样分支、坐标生成、软解码／硬压缩 | visible-only 编码与两个 reader |
| `training/reparam_objectives.py`（新增） | `event_cells` 的重建＋期望成本 | 不调用旧 joint score loss |
| `training/train_dynamic.py` | 模式分派、参数校验、日志与恢复 | 原累积、数据、验证隔离 |
| `tests/poisson_event_checks.py`（新增） | 门控、分布、attention 删除等价性 | CPU 不冒充真实渲染 |

A 前向伪代码：

```python
context = model.encode_visible(image, visible_indices=visible_indices)
rates, cell_features = model.predict_intensity_from_context(context)
state = sample_cell_events_and_positions(rates, sampling_config, noise)
result = model.decode_sampling_state(context, state)
rec = full_image_mse_per_image(result.reconstructions, image)
loss = rec.mean() + count_cost * state.expected_hard_count.mean() / reference_budget
```

`cell_features` 可以保留用于日志，不需要额外接收益头。完整目标与所有网络仍在同一个 optimizer step 中更新。

# 5. 方案 B：总数量 Poisson＋可微连续位置

## 5.1 分离总量和空间形状，但复用同一个强度头

仍由 S1 输出原来的正 rates，无新增输出头：

$$
\Lambda=\sum_j\lambda_j,\qquad
w_j=\lambda_j/\Lambda.
$$

总数量仍来自原条件分布 q_M(K;Λ)。位置由归一化密度 pθ(x,y) 产生，且给定可见特征后，计数随机数与位置随机数独立。

改变所有 λ 的公共倍数只改变总量，不改变 w；这也是为什么空间位置梯度本身无法训练总容量。B 独立模式必须保留总数梯度，见 5.5 节。

## 5.2 第一版选定一种可实现的密度，不留下“找个可微采样器”的空白

本文选用 **固定的可分离截断 Gaussian 基函数＋少量均匀密度**。这些只是二维密度的固定数学基，不是新增待渲染高斯，也不是另一个预测网络。

设纵向基为 φ_a(y)，横向基为 ψ_b(x)，均截断、归一化在 [0,1]；中心仍位于原 8×8 网格中心。固定带宽建议起点为 σ[y]=0.65/Gh、σ[x]=0.65/Gw，均匀权重 ε=0.001。这些值只用于首版验证，需保存配置。[设计选择]

一维基函数及其 CDF 为：

$$
\phi_a(t)=
\frac{\varphi((t-c_a)/\sigma)}
{\sigma[\Phi((1-c_a)/\sigma)-\Phi(-c_a/\sigma)]},
$$

$$
C_a(t)=
\frac{\Phi((t-c_a)/\sigma)-\Phi(-c_a/\sigma)}
{\Phi((1-c_a)/\sigma)-\Phi(-c_a/\sigma)}.
$$

φ、Φ 分别为标准正态 PDF、CDF。二维密度定义为：

$$
p_\theta(x,y)=\varepsilon+
(1-\varepsilon)\sum_{a,b}w_{a,b}\phi_a(y)\psi_b(x).
$$

单位正方形面积为 1，所以它的积分严格为 1。ε 让密度保持正值，改善逆 CDF 的数值条件；它也是明确的建模假设，不可当作毫无影响的数值细节。

注意：w 是重叠基函数的权重，不再严格等于原 cell 的概率质量。均匀 w 也不保证固定截断 Gaussian 基的混合密度处处严格均匀。基函数平滑的是空间资源分布，不是可见图像特征；但带宽过大仍会限制空间集中程度。不要把这些建模差异隐藏为“完全等价的采样优化”。

## 5.3 二维采样必须走边缘／条件链，不能独立抽 x、y

先构造纵向边缘：

$$
p_Y(y)=\varepsilon+(1-\varepsilon)
\sum_a\left(\sum_b w_{a,b}\right)\phi_a(y),
$$

$$
F_Y(y)=\varepsilon y+(1-\varepsilon)
\sum_a\left(\sum_b w_{a,b}\right)C_a(y).
$$

取 u,v∼Uniform(0,1)，先求 y=F_Y⁻¹(u)。给定这个 y，横向条件分布是一个混合分布，其权重为：

$$
\eta_0(y)=\varepsilon/p_Y(y),
\qquad
\eta_b(y)=\frac{(1-\varepsilon)\sum_a w_{a,b}\phi_a(y)}{p_Y(y)}.
$$

其中 η[0] 对应均匀基，其他权重对应 ψ_b，且权重之和为 1。再求：

$$
x=F_{X\mid Y=y}^{-1}(v).
$$

这样输出坐标按现有 reader 契约排为 `(x,y)`，不是 `(y,x)`。多维条件标准化与隐式重参数化是已有方法；此处固定基、权重组织和模型接入为本文设计。[P3]

**必须保留 y→η(y)→x 的梯度。** 把 y detach 后再计算条件权重，会得到错误的二维链式梯度。先用 multinomial 选一个整数 cell 再在格内移动，也没有解决空间概率的梯度。

## 5.4 逆 CDF：前向数值求根，反向隐式求导

对任一混合分布 Fθ，有 Fθ(z)=u，因此：

$$
\frac{\partial z}{\partial\theta}
=-\frac{\partial F_\theta(z)/\partial\theta}{p_\theta(z)}.
$$

由于密度严格为正，可以在 [0,1] 中二分。建议 FP32 前向 32 次迭代，记录最大 CDF 残差；FP64 gradcheck 用更多迭代。仅在 `no_grad()` 中完成二分而直接返回结果，会切断梯度；必须接入隐式反向。[P3]

第一阶训练可以采用下面的透明实现，避免先编写复杂的自定义 backward：

```python
def implicit_inverse_cdf(u, weights, basis, iterations=32):
    # u 是外部随机噪声，本实现不对 u 求导。
    with torch.no_grad():
        lo, hi = torch.zeros_like(u), torch.ones_like(u)
        for _ in range(iterations):
            mid = (lo + hi) * 0.5
            below = mixture_cdf(mid, weights, basis) < u
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        root = (lo + hi) * 0.5

    cdf = mixture_cdf(root, weights, basis)  # weights 保留梯度
    pdf = mixture_pdf(root, weights, basis).detach()
    check_positive_finite(pdf)
    # 数值等于 root；一阶导数为 -dCDF/dtheta / PDF。
    return root - (cdf - cdf.detach()) / pdf
```

这里的 detach 是有意实现隐式一阶导数，不是对整数数量使用直通估计。该实现不宣称支持正确的二阶导数；若未来任务需要二阶梯度，应单独实现并验证。

不要把 pdf 无条件 clamp 到一个较大的值来隐藏密度退化；先用 ε 和配置约束改善条件。如果触发极小分母保护，应记录次数并视为数值事件。训练实际使用 FP32；测试函数应允许 FP64，不要在 gradcheck 内强制转换成 FP32。

## 5.5 总数量采样与唯一需要保留的 score 项

新增 `sample_total_count()`，直接复用原 `bounded_poisson_statistics(rates, M)` 返回的 logits 和 E[K]。采样 K 的分支可以 detach logits，因为离散总数通过下面的 score 项学习。

只计算总数概率：

$$
\log q_M(K)
=K\log\Lambda-\log\Gamma(K+1)-\log Z_M(\Lambda).
$$

**不得继续使用原联合网格 log probability。** 新位置已经通过路径导数训练，根本没有采样旧的 cell count 向量；把位置分箱后代入旧公式，会产生错误的梯度项。

目标为：

$$
\mathcal L_B=\overline{L_{\mathrm{RGB}}}+
\overline{\operatorname{sg}(L_{\mathrm{RGB}}-b)\log q_M(K)}
+\beta\,\overline{\mathbb E[K]}/K_{\mathrm{ref}}.
$$

b 可以继续使用当前训练器已有的 microbatch leave-one-out／上一更新组 EMA，不增加任何 baseline 网络。策略系数保持 1，不按当前 batch 的 advantage 标准差随意归一化。解析数量成本仍使用原有界期望。[R4]

B 比原模型少的是高维离散空间分配的 score 项，不是把所有离散问题都消除了。总量变化的损失贡献与固定 K 下位置、Query、decoder 的直接梯度相加，才构成对应目标的完整梯度估计。

K=0 时仍返回白背景；位置分支可没有该样本的路径梯度，但总数 score 项仍能学习。不要强行把 K 最小值改成 1 后继续声称分布不变。

## 5.6 布局、padding、诊断与确定性推理

根据 K 生成前 K 个独立位置噪声，在 batch 内补齐；padding 坐标在任何 CDF、Fourier 或 reader 运算前遮零。数量采样噪声和二维位置噪声应有明确的 RNG 状态，不能误用同一个标量同时控制总数和位置。

原 `cell_counts` 可在新模式中改名为 `spatial_histogram`：用 detached 最终坐标分箱，仅用于可视化，不进入损失。预测的基权重 w、密度 p、实际 anchors 的直方图分别报告，不能把它们都命名为 intensity。

确定性评价保持 K=round(E[K]) 的明确口径；位置使用独立固定 seed 生成的二维低差异前缀，例如固定 scramble 的 Sobol 序列，再通过相同逆 CDF 映射。缓存长度为 M 的表，取前 K 个，避免旧布局随 K 改变而重新排列。保存序列版本、seed 与坐标顺序；它是确定性数值规则，不是独立同分布 Poisson 点过程样本。

额外进行随机硬采样评价，才能检查实际分布与随机性能；不能用确定性点集的统计性质替代随机采样测试。

# 6. 方案 B 的逐文件修改清单

| 文件 | 修改内容 | 禁止行为 |
|---|---|---|
| `src/continuous_density.py`（新增） | 固定基、解析 CDF/PDF、条件采样、隐式梯度 | 不增加预测网络；不 detach 条件 y |
| `src/poisson_relaxation.py` | 有界总数统计与 `sample_total_count` | 不采样旧 multinomial cell IDs |
| `src/sampling_types.py` | 硬数量＋可微坐标状态 | 不伪造来源网格概率 |
| `src/spatial_gmae.py` | `transport_score` 分支、位置 Query 与渲染 | 不切断位置梯度 |
| `training/reparam_objectives.py` | 仅 total log probability 的 score 项 | 不叠加旧 joint score loss |
| `training/train_dynamic.py` | 新模式元数据、日志、评价与恢复 | 不以 soft count 替代硬数量 |
| `tests/continuous_density_checks.py`（新增） | 归一化、分布、二维链梯度、数值残差 | 不用“能 backward”代替正确性检查 |

B 前向伪代码：

```python
context = model.encode_visible(image, visible_indices=visible_indices)
rates, _ = model.predict_intensity_from_context(context)
count = sample_total_count(rates, maximum=M, mode=count_mode)
weights = rates / rates.sum(-1, keepdim=True)
positions = sample_continuous_positions(weights, xy_noise, density_config)
state = make_hard_state(positions, count.totals, count.expected,
                        total_log_prob=count.log_prob)
result = model.decode_sampling_state(context, state)
rec = full_image_mse_per_image(result.reconstructions, image)
loss = total_count_objective(rec, count.log_prob, count.expected,
                            existing_baseline_state, count_cost)
```

空间采样器接收 `[B,Gh,Gw]` 权重，输出 `[B,Q,2]` 坐标；query reader 参数、decoder 参数和强度头形状无需变化。固定密度基和低差异序列使用 buffer／配置管理，不加入 optimizer。

# 7. 组合方案：保留有界总数的软存在＋连续位置

## 7.1 为什么不能直接把普通 EAT 裁到 M

`min(Poisson(Λ), M)` 与 `Poisson(Λ) | K≤M` 是不同分布。简单裁剪、超额拒绝后忽略条件化梯度、或按网格顺序丢弃，都不能算原分布的无偏重参数化。

要保留原有界硬计数，复用原 q_M(k)，令：

$$
F_k=\sum_{n=0}^{k}q_M(n),\qquad
u\sim U(0,1),\qquad
h_r=\mathbf1[u>F_{r-1}],\;r=1,\ldots,M.
$$

则 K=Σh[r] 精确服从原有界分布。所有候选共享一个 u；这是逆 CDF 采样的另一种写法，不需要独立学习门控。

连续松弛：

$$
g_r=\sigma\left((u-F_{r-1})/\tau_{\mathrm{CDF}}\right).
$$

这是针对现有模型的有界 CDF 松弛设计，不是把普通指数到达时间公式原样用于条件分布。有限温度下 soft gate sum 不再服从 q_M。

## 7.2 代码核心与独立噪声

```python
logits, _, expected = bounded_poisson_statistics(rates, M)
prob = torch.softmax(logits.float(), dim=-1)
cdf = prob.cumsum(-1)[:, :-1]             # [B,M] = F_0 ... F_(M-1)
u = torch.rand(B, 1, device=rates.device, generator=count_generator)
gate_logits = (u - cdf) / tau_cdf
log_gates = F.logsigmoid(gate_logits)
gates = log_gates.exp()
hard_active = u > cdf

# xy_noise 与 u 独立，positions 按方案 B 生成。
positions = sample_continuous_positions(spatial_weights, xy_noise, config)
```

这里不能对 logits、prob 或 cdf detach。门控是有序前缀，r 越大存在权重不增。训练处理 M 个候选，硬推理只处理激活前缀；两者使用同一顺序的独立位置样本。

τ[CDF] 位于概率单位，不能直接复用 EAT 的时间单位温度。建议先试 0.02→0.005，观察软硬数量差和梯度，不把示例数值视为最优配置。接近 u=0/1 或长 CDF 平台时，sigmoid 可能产生许多弱贡献候选；必须统计 gate mass 与软硬差。

## 7.3 联合目标与准确表述

$$
\mathcal L_{A+B}=\mathcal L_{\mathrm{RGB}}^{\mathrm{soft}}
+\beta\,\mathbb E_{q_M}[K]/K_{\mathrm{ref}}.
$$

不再保留任何 count score loss，也不使用 S3。数量和空间分别通过 gates 与 positions 回传到同一强度头。数量惩罚是原硬模型的解析期望；重建是软模型，仍存在松弛偏差。

正确表述为：“硬推理的总数量分布保留原条件 Poisson；训练采用可微存在性近似，空间采样改为连续密度。”不能表述为“严格保持原模型，同时得到了无偏普通反传”。

该组合复用 A 的 gated decoder 和 B 的位置采样器；不增加第四个网络或额外训练阶段。它更接近用户期望的统一端到端架构，但训练仍按 M 个候选计算，不承诺训练更快。

# 8. 统一训练器、启动参数与损失路由

## 8.1 单一模式开关，拒绝语义不明的组合

新增：

```text
--poisson-mode {legacy_joint_score,event_cells,transport_score,transport_relaxed}
--event-slots-per-cell 16
--event-temperature-start 0.15
--event-temperature-end 0.03
--cdf-temperature-start 0.02
--cdf-temperature-end 0.005
--temperature-anneal-steps 20000
--density-bandwidth-cells 0.65
--density-uniform-mix 0.001
--inverse-cdf-iterations 32
--eval-position-seed 2044
```

日程均按成功完成的 optimizer update 计数，定义起止与超出范围后的固定终值。20000 步只是首版工程起点；不绑定全训练预算，也不自动以验证集选择温度。

配置校验必须满足：new mode 只允许 `model_stage=dual_ca`；`fixed_gaussians=None`；A 的候选 J×R≤max_gaussians；ε 在 (0,1) 内；带宽为有限正数；温度为有限正数。模式不使用的参数也要在配置中明确标为 inactive，避免报告混乱。

| 模式 | 重建 | 策略项 | 数量成本 |
|---|---|---|---|
| legacy | 原硬重建 | 原联合 log P(cell counts) | 原条件 E[K] |
| A | soft gates 重建 | 无 | Σ E[min(Poisson(λ[j]),R)] |
| B | 有界 K＋连续位置硬重建 | 仅 log q_M(K) | 原条件 E[K] |
| A＋B | 有界 CDF soft gates＋连续位置 | 无 | 原条件 E[K] |

实现 `reparam_objective(aux, args, baseline_state)` 明确分派，不允许 soft 模式返回一个假的零 `count_log_prob` 后继续悄悄调用原目标。日志中 `policy_loss=0` 可作数值占位，但 `policy_estimator="none"` 必须明确记录。

## 8.2 梯度累积、AMP、随机数和检查点

保留现有训练器的真实样本数加权：每个 microbatch 损失乘 `microbatch_samples / optimizer_group_samples`。最后不足一个完整累积组时不简单除以固定累积次数。optimizer、EMA baseline 和温度日程只在完整组边界更新。[R4]

采样统计、指数累计、CDF/PDF、逆变换、attention 门控加法和 opacity×gate 在关闭 autocast 的 FP32 区域执行；encoder、MLP 与可兼容的主干计算可继续 BF16。独立 FP64 数学测试不代表 BF16/CUDA 已验证。沿用仓库锁定的运行环境，不为实现这两个方案顺手升级 PyTorch 或 gsplat。[R8]

在训练器中为 count/event noise 与 position noise 建立独立且持久的 `torch.Generator`。验证使用独立 RNG 上下文和固定 mask，不消耗训练状态；检查点保存所有新增 generator 的状态。恢复必须复现相同 mask、数量噪声、位置噪声和温度，而不只是模型权重。

新增状态纳入 `SOURCE_FILES`、`RESUME_KEYS`、manifest、checkpoint payload 和验证逻辑：模式、分布类型、R/M、温度参数与 step、密度基版本与带宽、ε、逆求根精度、确定性点列版本、噪声状态、hard/soft 评价协议、源码哈希。

主模型的 `model_stage` 可继续使用 `dual_ca`，但 `variant` 必须加入新模式版本。旧 checkpoint 只能作为 weights-only 迁移并写入新 outdir，不能把旧 optimizer/RNG 当作新模式完整恢复。不得用 `strict=False` 静默跳过未知权重；应核对参数 key/shape，明确记录允许的新固定 buffers。

## 8.3 从头训练入口与命令模板

新的独立目录复用实际已有的 `--joint-s12-from-scratch`。不要使用不存在于当前根目录的 `--joint-s12`，也不要调用 `JointGMAE`。[R4][R5]

以下命令仅在上述代码实现完成后可用；本文件没有启动训练。路径变量由用户填入，输出目录必须全新：

```bash
cd versions/s12_poisson_reparam_20261117
python training/train_dynamic.py \
  --image-dir "$IMAGE_DIR" --partition-file "$PARTITION_FILE" \
  --outdir "$NEW_RUN_DIR" \
  --model-stage dual_ca --joint-s12-from-scratch \
  --poisson-mode transport_score \
  --epochs 200 --warmup-epochs 0 --lr 1e-4 --min-lr 1e-4 \
  --batch-size 4 --gradient-accumulation 8 --precision bf16 \
  --intensity-grid 8 8 --initial-expected-count 512 \
  --max-gaussians 1024 --count-cost 0.001 --reference-budget 512 \
  --seed 44 --val-seed 1044 --val-samples 256 \
  --val-every 1000 --save-every 500
```

A 将模式改成 `event_cells`，明确传 `--event-slots-per-cell 16`；A＋B 改成 `transport_relaxed`。不要加 `--fixed-gaussians`。示例学习率仅延续仓库已有固定学习率实验风格，最终应与选定对照配方一致。

先使用全新临时输出目录加 `--train-limit 64 --max-steps 2` 做入口检查，再做最大候选容量测试。禁止新启动器自动占用已有训练使用的 GPU，也不修改原训练目录或其进程生命周期。

若需要加载已有 B 权重，新增显式 `--weights-only-from`，与 init/transfer/resume 互斥，并明确放宽从头标记的冲突校验；第一版可只支持从头训练和新模式自身 resume，不能宣称已有加载器自然支持所有模式迁移。

# 9. 共同的逐文件实施与兼容性要求

| 文件 | 共同职责与实施要点 |
|---|---|
| `src/sampling_types.py` | 新状态契约、验证、硬压缩；区分候选槽、存在性和数量 |
| `src/poisson_relaxation.py` | EAT、删失期望、仅总数采样、有界 CDF gates；函数无可学习参数 |
| `src/continuous_density.py` | 密度基、条件混合、逆 CDF 与固定推理点列 |
| `src/intensity_gmae.py` | 只新增 gated decoder，原概率统计和 legacy 方法保留 |
| `src/spatial_gmae.py` | forward 路由、位置 Query、soft/hard render；复用全部主干参数 |
| `training/reparam_objectives.py` | 四种损失的显式路由与诊断 |
| `training/train_dynamic.py` | build_model、args、manifest、累积、验证、checkpoint、RNG |
| `training/checkpoint_loading.py` | 有需要时增加显式 weights-only 规则，不改旧严格恢复 |
| `scripts/launch_s12_reparam.sh` | 新运行目录、真实导入路径、配方记录、已有任务保护 |
| `tests/*reparam*` | 数学、梯度隔离、状态语义、恢复和渲染验收 |

版本快照的 `src/intensity_gmae.py` 已有 fixed-count 功能，新增模式不能被这个分支误截获；args 层先拒绝冲突，模型层再校验。根目录代码可以后续在测试完成后同步，但不要一开始同时编辑所有重复副本。[R4]

# 10. 验证指标：区分是否正确、是否学到、是否更快

## 10.1 所有模式共同记录

记录 full/visible/masked MSE、hard Gaussian 数量的均值与分位数、raw Λ、期望 hard K、Kpad、padding 比例、各分支梯度范数、单步训练时间和峰值显存。数量少不自动意味着 dense attention 更快；soft 模式的训练成本尤其由候选槽数决定。

检查当前 intensity head 末层的零权重初始化：第一次反向的 reader 梯度可能为零，至少在后续更新再判断是否断图。[R2]

验证模型选择先沿用所选对照的硬重建指标；同时报告数量成本后的目标。不能只用 soft MSE 选 best，再对外报告 hard 推理性能。统一 mask、精度、样本集、数据预算与评价位置规则；A 的概率模型变化需要在结果标题中明确标记。

## 10.2 A／组合模式特有指标

每图记录 `soft_count=sum(g)`、`hard_count`、0.05<g<0.95 的候选数、soft-hard MSE gap、弱 opacity 的比例、gate 与 opacity 的乘积贡献、硬压缩前后输出差。A 额外记录每格 R 上限概率及被删失的数量尾部；组合模式记录 q_M(M) 与 CDF 平台区间。

配对 soft/hard 测试应固定同一 visible context、同一事件／CDF 噪声、同一位置噪声。训练随机性可以单独研究，但不要在软硬比较中连 mask 都换掉。

## 10.3 B 特有指标

记录二维密度积分误差、CDF 求根残差、最小 PDF、条件混合权重和偏差、坐标边界命中率、采样直方图与理论密度的偏差、位置路径对 rates 的梯度范数、仅总数 score 梯度范数。

诊断可在固定输入上分别计算两种梯度而不进行额外 optimizer 更新；不要把一个总梯度范数误当成“空间路径已经工作”。共同缩放所有 rates 应保持 w 和位置变换不变，但改变 q_M(K)。

# 11. 自动测试与交付验收

## 11.1 必须编写的测试

| 测试组 | 核心通过条件 |
|---|---|
| Legacy 回归 | 新模式关闭时，同状态、同 RNG 下输出与梯度不变 |
| 参数数目 | 新 sampler 不引入额外可学习参数，reader/decoder 权重共享 |
| EAT 数学 | 固定噪声的 soft gates 通过 FP64 gradcheck；hard 分布匹配删失而非条件分布 |
| Gate 参与 | g 全 1 等价原 attention；g 取 0/1 等价真实删点；不存在 NaN 梯度 |
| 软槽语义 | soft forward 不依赖 hard_count 决定候选长度，不执行阈值删点 |
| 有界计数 | K=0、M、强度很小／很大均合法；CDF 共享 u 精确产生目标硬类别 |
| 连续密度 | 基与混合积分为 1；二维条件链保留 y→x 梯度 |
| 逆变换 | 一维、二维 FP64 gradcheck 和固定噪声有限差分通过，求根残差满足阈值 |
| 梯度路由 | B 只使用 total logp；A／组合没有遗留 score 项；位置梯度不被 detach |
| 输入隔离 | 固定可见 patches，改变隐藏 RGB 不改变采样状态；GT 只改变损失 |
| Padding/零数 | 混合数量、K=0、NaN padding 哨兵、不同 batch size 均稳定 |
| AMP 与 CUDA | 仓库锁定环境上真实 gsplat 的 FP32/BF16 前后向有限，gate/position 梯度非伪造 |
| 累积与恢复 | 非整齐累积按样本加权；恢复后噪声、温度、优化器与数据位置一致 |
| 硬推理 | 真正 gather/compact；记录总时延而非只记录高斯数 |

有限差分必须对同一连续目标使用相同随机噪声。不能用 hard step 的几乎处处零数值导数，否定 soft 路径的正确性；反过来也不能因为 soft gradcheck 通过，就声称离散目标梯度无偏。

梯度累积对等性测试应注入相同逐样本 mask 和噪声，必要时关闭 dropout；否则 RNG 调用形状变化造成的差异不能直接判为累积错误。CUDA 渲染若存在非确定性，应使用已说明的容差，而非承诺 bitwise 相等。

## 11.2 本文实际完成的独立检查

执行环境：CPU，PyTorch 2.10.0+cpu，数学检查使用 float64，seed=17011。它不同于仓库锁定的 CUDA 训练环境，不能替代集成验收。

| 检查 | 实际结果 |
|---|---|
| 有限 EAT soft 目标 gradcheck | 通过 |
| EAT hard 删失计数分布，60000 次样本 | 最大类别概率误差 0.002357 |
| 有界 CDF 各类别中点精确映射 | 通过，含强度远超上限情形 |
| 有界 CDF soft gates 梯度与前缀单调性 | 通过 |
| 截断 Gaussian＋均匀基归一化 | 最大积分误差 2.32×10⁻⁹ |
| 一维隐式逆 CDF gradcheck | 通过；最大求根残差 1.67×10⁻¹⁴ |
| 二维条件传输完整链 gradcheck | 通过，包含 y 对条件 x 的作用 |
| 硬 0/1 attention 与物理删除 | 最大差异 0（本测试精度下） |
| rates 公共倍数不改变空间比例 | 通过 |
| 二维采样均值与解析混合均值，40000 次样本 | 最大均值误差 0.001608 |

这些检查验证数学原语和少量代数性质。尚未验证：完整 Query/decoder 集成、真实 opacity 筛选、训练稳定性、最终数量自适应、重建或下游性能、端到端速度。

# 12. 可直接交给 Codex 的实施任务顺序

## 任务 0：建立隔离版本与行为基线

固定本文审计 commit，复制已确认支持 `--joint-s12-from-scratch` 的 S1/S2 训练依赖，创建新目录与 `source_origin.json`。保留所有旧训练目录、运行任务和 checkpoint。先让 `legacy_joint_score` 在新入口通过原有数学、spatial、runner、accumulation 测试，确认真实导入路径。

## 任务 1：完成共同数据契约与解码重用

新增 `SamplingState`、坐标 Query 接口、soft/hard render 接口；legacy 不经过新路由。用全 1 gates 和相同 placement 检查输出、loss 与参数梯度的等价性。新接口不得接收 GT 内容。

## 任务 2A：独立实现 A

实现 EAT、R 槽身份、删失计数期望、全层 attention key gate、opacity gate、硬压缩和独立损失。通过有限噪声 gradcheck 与物理删点等价测试。配置显式标注分布变化；禁止静默把 A 作为原条件 Poisson 的等价替换。

## 任务 2B：独立实现 B

实现固定可分离截断 Gaussian 密度、边缘／条件逆 CDF 和隐式一阶梯度；复用原有界总数采样，策略概率改为 total-only。通过二维链式 gradcheck、采样分布与零数量测试后，再接入真实 S2。任务 2A 和 2B 是独立模式，不互相覆盖。

## 任务 3：实现可选组合

在 B 位置采样基础上加入有界 CDF gates，复用 A 的 gated decoder；彻底移除该模式的 score 项。验证硬计数分布、软硬重建差与容量上限。默认不使用 straight-through，不把 soft_count 取整来控制训练张量长度。

## 任务 4：训练器闭环与交付

补齐 CLI、配置拒绝、manifest、日志、独立 RNG、温度日程、硬推理验证、checkpoint 与恢复。先完成 CPU/mock 测试，再在确认空余资源的 GPU 上做真实短测和最大容量测试。输出测试命令、退出码和范围；没有执行的项明确写未执行，不把短测完成标记为完整预训练完成。

实施完成后应交付：可运行的新源码；模式与概率语义说明；默认关闭新模式的回归结果；独立新目录中的运行脚本；数学与真实渲染测试记录。未获得同预算结果前，不写“更优”“更快”或“无偏”的结论。

# 13. 最终设计边界与决策建议

A 的价值是直接训练“高斯是否存在”，而不是增加一个控制头；但有限候选、attention 和 opacity 的共同参与方式，使它不是简单把 `sample()` 换成 `rsample()`。

B 的价值是让空间分配通过坐标获得梯度，保留原来的 Poisson 总容量思想。它的独立版本仍含一个总数 score 项，这是有意保留的数学需求，不是实现遗漏。

组合版本最接近“一个强度场、一个重建目标、没有辅助预测器”的形式：总量通过有界存在性松弛学习，位置通过连续密度传输学习，属性由已有 S2＋decoder 学习。其主要代价是软训练偏差和固定候选计算量，而不是参数量。

优先级建议是：先把 B 的空间梯度做正确，再判断总数量噪声是否仍为主要瓶颈；若希望直接探索完全无 REINFORCE 的主线，则采用组合模式，并把硬推理质量作为核心验收指标。A 独立的每格事件版本可作为技术路线，但要接受它改变计数模型这一事实。

# 参考资料与源码依据

以下代码引用固定于审计 commit；论文只作为采样或梯度技术依据，不代表相同结论已在本高斯重建任务中成立。

**[R1]** `src/intensity_gmae.py`：条件 Poisson 统计、联合概率、原 counts 与 positions、padding decoder。[固定提交源码](https://github.com/cgznb/dynamic-gaussian-mae/blob/dbb45b00847f4087b0f9c8aeaef19a7860276a36/src/intensity_gmae.py)。

**[R2]** `src/spatial_gmae.py` 与 `docs/SPATIAL_ATTENTION.md`：visible-only 接口、双 reader、placement、坐标残差与阶段契约。[模型源码](https://github.com/cgznb/dynamic-gaussian-mae/blob/dbb45b00847f4087b0f9c8aeaef19a7860276a36/src/spatial_gmae.py)；[阶段说明](https://github.com/cgznb/dynamic-gaussian-mae/blob/dbb45b00847f4087b0f9c8aeaef19a7860276a36/docs/SPATIAL_ATTENTION.md)。

**[R3]** 根目录 `training/train_dynamic.py` 与 `training/checkpoint_loading.py`：原阶段限制、目标函数、恢复与初始化规则。[训练器](https://github.com/cgznb/dynamic-gaussian-mae/blob/dbb45b00847f4087b0f9c8aeaef19a7860276a36/training/train_dynamic.py)；[加载器](https://github.com/cgznb/dynamic-gaussian-mae/blob/dbb45b00847f4087b0f9c8aeaef19a7860276a36/training/checkpoint_loading.py)。

**[R4]** `versions/fixed_count_b_20261115/training/train_dynamic.py`：已有 `joint_s12_from_scratch`、可选 fixed_gaussians、目标函数、训练与恢复。[联合入口源码](https://github.com/cgznb/dynamic-gaussian-mae/blob/dbb45b00847f4087b0f9c8aeaef19a7860276a36/versions/fixed_count_b_20261115/training/train_dynamic.py)。

**[R5]** `versions/fixed_count_b_20261115/README_ZH.md`：S1＋S2 固定数量实验的范围和启动限制。[版本说明](https://github.com/cgznb/dynamic-gaussian-mae/blob/dbb45b00847f4087b0f9c8aeaef19a7860276a36/versions/fixed_count_b_20261115/README_ZH.md)。

**[R6]** `versions/fixed_count_b_20261115/src/spatial_gmae.py`：本次独立版本母版的 `forward()`、`decode_and_render()` 与数据契约。[母版模型源码](https://github.com/cgznb/dynamic-gaussian-mae/blob/dbb45b00847f4087b0f9c8aeaef19a7860276a36/versions/fixed_count_b_20261115/src/spatial_gmae.py)。

**[R7]** `src/gmae.py`：14 维参数、opacity、正交渲染和 FP32 渲染边界。[渲染封装源码](https://github.com/cgznb/dynamic-gaussian-mae/blob/dbb45b00847f4087b0f9c8aeaef19a7860276a36/src/gmae.py)。

**[R8]** 仓库 `README.md`：锁定环境、验证范围、dense attention 的效率限制。[项目说明](https://github.com/cgznb/dynamic-gaussian-mae/blob/dbb45b00847f4087b0f9c8aeaef19a7860276a36/README.md)。

**[P1]** Vafaii, H., Galor, D., & Yates, J. L. *Poisson Variational Autoencoder*. arXiv:2405.14473v2, 2024. 使用其指数到达时间与平滑阈值思想；本文的逐候选高斯门控为适配设计。[论文](https://arxiv.org/html/2405.14473v2)。

**[P2]** Ibrahim, M., et al. *A hitchhiker’s guide to Poisson gradient estimation*. arXiv:2602.03896v2, 2026-05-29. 仅引用其 EAT 平滑函数与矩性质讨论；有限候选、高斯 attention 和渲染目标不继承文中所有性质。[论文](https://arxiv.org/html/2602.03896v2)。

**[P3]** Figurnov, M., Mohamed, S., & Mnih, A. *Implicit Reparameterization Gradients*. NeurIPS 2018；arXiv:1805.08498v4, 2019. 使用隐式逆 CDF 与条件标准化思想；本文固定空间基、第一阶实现和 S1/S2 接入为设计方案。[论文](https://arxiv.org/html/1805.08498v4)。

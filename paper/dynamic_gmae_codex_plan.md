# Dynamic Gaussian MAE：位置条件交叉注意力与重建收益预测器

## 文档用途与代码基准

这是交给 Codex 的实现规格，不是已经完成或经过训练验证的补丁。不需要做池化核大小消融，也不需要建立大规模对照矩阵；按 S1、S2、S3 顺序实现和训练，每个版本必须可以独立保存、恢复与运行。

审查基准：`cgznb/dynamic-gaussian-mae`，提交 `11766487640ed5b44024fcfb6b7f2ac36d200a32`。实施前检查本地差异，不覆盖用户未提交的修改。若代码已变化，按函数职责适配，不能盲目依赖行号。

下文的新增文件、参数、接口、命令均为待实现规格。超参数是工程起点，不是已验证最优配置。不修改环境锁定版本，不因为新增模块自动升级 PyTorch 或 gsplat。

## 1. 分阶段交付边界

| 阶段 | 强度预测读取 | Gaussian Query 读取 | 额外决策 | 训练范围 |
|---|---|---|---|---|
| legacy | 原 5×5 特征场 | 原 5×5 特征场 | 无 | 保留现有行为 |
| S1 / `intensity_ca` | 位置条件交叉注意力 | 暂用原特征场 | 无 | 新空间模块与主模型联合训练 |
| S2 / `dual_ca` | 位置条件交叉注意力 | 独立的位置条件交叉注意力 | 无 | 从 S1 迁移，联合训练 |
| S3 / `gain` | 冻结的 S2 | 冻结的 S2 | 预测追加高斯组的收益并决定是否执行 | 只训练收益预测器 |

S3 分为代码可独立验收的两个子步骤：S3a 训练收益预测器；S3b 用同一预测器进行收益驱动的迭代推理。S3b 不需要另起主模型训练。第一版不做联合优化、剪枝、split、Gumbel、强化学习收益控制器或真实稀疏 attention。

S1 只移除“强度预测”路径中的固定平均；S2 才移除整个新模型前向中的固定平均特征场。保留 legacy 是兼容要求，不要求用户额外训练它做消融。

## 2. 文件级修改

尽量保持 `src/gmae.py` 与 `src/intensity_gmae.py` 的现有 legacy 计算路径不变。新增派生类，复用有界 Poisson 数学、decoder、Gaussian 属性解码与渲染接口，避免同时改坏旧模型。

```text
src/
  spatial_reader.py           新增 SpatialCrossAttentionReader、坐标/Fourier 工具
  spatial_gmae.py             新增 SpatialIntensityGMAE(IntensityGMAE)
                             VisibleContext / GaussianPlacement / DecodeResult
  gain_predictor.py           新增 ReconstructionGainPredictor
  gain_controller.py          新增确定性追加动作与纯推理控制器
training/
  train_dynamic.py            修改工厂、CLI、配置记录、检查点迁移和指标
  checkpoint_loading.py       新增阶段迁移加载器与严格键验证
  gain_supervision.py         新增真实收益标签计算；唯一可访问 target 的收益模块
  train_gain.py               新增冻结 S2、训练收益预测器的入口
scripts/
  eval_gain.py                新增独立闭环评价入口
  verify_cuda.py             扩展以覆盖 S1/S2 reader 和 S3 一次追加
                              默认保持旧检查入口兼容
tests/
  spatial_reader_checks.py    新增 CPU 注意力、坐标、padding 检查
  spatial_model_checks.py     新增阶段模型、梯度、内容隔离检查
  gain_checks.py              新增标签、动作、控制器与冻结检查
  runner_checks.py            扩展迁移、恢复、新配置与 RNG 检查
docs/
  SPATIAL_ATTENTION.md        新增 S1/S2 方法、配置、形状、启动方式
  GAIN_PREDICTOR.md           新增 S3 标签含义、成本、限制、训练与推理
```

不新增强制依赖。测试沿用项目现有脚本式风格即可。

## 3. 公共数据接口：把观测、放置、重建、监督拆开

不要让收益探测通过连续调用 `model(img)` 实现，因为这样会重新采样遮挡、数量和位置。

在新模型中建立以下数据结构；可以用 dataclass，但含义不能改变：

```python
@dataclass
class VisibleContext:
    features: Tensor             # [B, Nv, D]
    global_feature: Tensor       # [B, D]
    visible_indices: Tensor      # [B, Nv], int64，真实图像 patch 索引
    visible_positions: Tensor    # [B, Nv, 2], FP32, (x, y), [0,1]
    visible_rgb: Tensor          # [B, 3, H, W]，不可见像素严格为 0
    visible_pixel_mask: Tensor   # [B, 1, H, W], bool, True=可见
    masked_indices: Tensor      # [B, Nm]，仅坐标，不含隐藏像素
    image_hw: tuple[int, int]

@dataclass
class GaussianPlacement:
    positions: Tensor           # [B, Kpad, 2]，解码前的二维 anchor
    valid_mask: Tensor          # [B, Kpad], bool
    cell_ids: Tensor            # [B, Kpad], int64, 无效项 -1
    cell_counts: Tensor         # [B, J], int64，按 anchor 来源网格统计
    totals: Tensor              # [B], int64

@dataclass
class DecodeResult:
    reconstructions: Tensor     # [B, 3, H, W]
    raw_parameters: Tensor      # [B, Kpad, 14]
    gaussian_means: Tensor      # [B, Kpad, 3]
    colors: Tensor              # [B, Kpad, 3]
```

建议提供：

```python
encode_visible(image, *, visible_indices=None, generator=None) -> VisibleContext
predict_intensity_from_context(context) -> (rates, cell_features)
make_base_placement(cell_counts, totals, count_mode, generator=None) -> GaussianPlacement
make_gaussian_queries(context, placement) -> Tensor
decode_and_render(context, placement, *, focal_length=150.0, scale_factor=0.15) -> DecodeResult
```

`decode_and_render` 不接收 target/image，只使用 context 与 placement。`forward(img, ...)` 是训练兼容包装：编码一次→预测强度→采样放置→解码渲染→在最后单独计算与 `img` 的 MSE。

`visible_indices` 未提供时，按现有 masking_ratio 随机采样；显式提供时必须完整复用，不再随机生成。校验 dtype、范围、唯一性、batch 和 Nv，至少保留一个可见 patch；不默默修复无效索引。第一版每个 batch 的 Nv 相同即可。

新编码器建议先 patchify，再按索引取出可见原始 patch，再做 patch embedding 与编码。真实 patch 的位置编码按 visible_indices gather；CLS 使用原来的 CLS 位置。这样预测路径不会读取隐藏 patch 的内容。`visible_rgb` 用显式 bool mask 构造，不缓存完整 image 或完整 RGB patches 到 context。

两次对同一 context 的 decode 必须不重复编码、不修改 context、不重新采样 mask。不能对 context 做跨 batch 或跨 optimizer step 的长期缓存。

## 4. 坐标与附加位置编码

真实 patch 索引 i 映射为：

```python
ph = image_height // patch_height
pw = image_width // patch_width
x = (visible_indices.remainder(pw).float() + 0.5) / pw
y = (visible_indices.div(pw, rounding_mode="floor").float() + 0.5) / ph
visible_positions = torch.stack([x, y], dim=-1)
```

所有坐标统一为 `(x,y)`，不是 `(row,column)`。Fourier 编码沿用 bands=4，维度 `2+4*bands=18`，三角函数和坐标差先以 FP32 计算，再转换到网络使用的 dtype。

旧模型的 `patch_features + self.feat_pos_emb.weight` 按随机可见列表顺序添加位置向量。新 S1/S2 不使用这个表；在派生类中删除或不注册该无用参数，改为：

```python
observed = context.features + self.observed_pos_proj(
    fourier_encode(context.visible_positions).to(context.features.dtype)
)
```

`observed_pos_proj = nn.Linear(pos_dim, D)`，权重和 bias 初始化为 0。编码器已经携带真实位置，因此零初始化不会抹去编码器中的位置信息。迁移时对旧 `feat_pos_emb.weight` 的跳过要明确记录；不要默默吞掉其他不匹配参数。该规则在所有新阶段保持一致，legacy 不变。

## 5. 位置条件交叉注意力模块

### 5.1 接口与默认配置

```python
class SpatialCrossAttentionReader(nn.Module):
    def forward(
        self,
        query_positions: Tensor,       # [B,Q,2]
        visible_features: Tensor,      # [B,Nv,D]
        visible_positions: Tensor,     # [B,Nv,2]
        global_feature: Tensor,        # [B,D]
        query_valid_mask: Tensor | None = None,
        visible_valid_mask: Tensor | None = None,
        return_attention: bool = False,
    ):
        ...  # [B,Q,D]；诊断时额外返回注意力摘要/选定 query 的权重
```

默认：`D=384, heads=8, head_dim=48, depth=1, ffn_ratio=4, dropout=0.0, query_chunk_size=128`。要求 D 可整除 heads。使用标准 PyTorch 操作，不引入 FlashAttention 包或新版 API 依赖。

### 5.2 精确计算约定

令 γ 为位置 Fourier 编码，g 为 global_feature：

```text
q0(p) = MLP_seed(concat(γ(p), g))                      # D
h_norm_i = LayerNorm(h_i)
q = Wq(LayerNorm(q0))
k_i = Wk(h_norm_i + pos_key_proj(γ(p_i)))
v_i = Wv(h_norm_i)
score_h(p,i) = dot(q_h(p), k_h(i))/sqrt(head_dim) + bias_h(p,p_i)
a_h = softmax_i(score_h)
u = q0 + Wo(concat_h(sum_i a_h v_h))
r = LayerNorm(u + FFN(LayerNorm(u)))
```

前 7 个头使用可学习空间偏置：

```text
sigma_h = 0.02 + 0.98 * sigmoid(raw_sigma_h)
bias_h(p,p_i) = -||p-p_i||²/(2*sigma_h²)
```

sigma 初始化为 0.25。最后一个头 `bias=0`，作为非局部通路。只偏好邻近位置，不做 5×5 硬窗口，不限制只能读取相邻可见 patch，不添加隐藏 RGB 到 key/value。

第一版推荐显式矩阵乘法 + softmax，便于调试与导出诊断。score、空间距离、softmax、加权求和采用 FP32，必要时显式关闭局部 autocast；随后转回模块 dtype 做输出投影。不能只写 `.float()` 却让外层 autocast 把矩阵乘法重新降精度。

`visible_valid_mask=True` 表示有效，非法 key 填 `-inf`；必须拒绝一张图没有任何有效 key 的情况，不能产生全 `-inf` 的 softmax。无效 query 输出在残差和 FFN 后再次置零。Q=0 时返回 `[B,0,D]`，不执行 softmax。

分块只沿 query 维度，先计算一次 K/V，每块共享 K/V，再拼接输出；每个 query 的 key 集相同。新 reader 不在 query 之间做 self-attention，因此分块不会改变其数学定义。训练不 detach K/V，缓存只限一次 forward。正常训练不返回完整注意力矩阵；诊断时允许取少量 query。

若后续改用 SDPA，要自行核对项目锁定的 PyTorch 2.1 API，正确处理 float bias、bool mask 与 eval dropout；不得因优化代码改变语义。

## 6. S1：只替换强度预测读取

### 6.1 模型组织

新增 `SpatialIntensityGMAE(IntensityGMAE)`，接受 `model_stage="intensity_ca" | "dual_ca"`。继承 Poisson 实现、dynamic_query、intensity_head、decoder、Gaussian 解码与渲染函数；加入 intensity_reader 与 observed_pos_proj。`query_reader` 只在 dual_ca 注册。

`predict_intensity_from_context`：

```python
centers = self.intensity_cell_centers.float()[None].expand(batch, -1, -1)
cell_features = self.intensity_reader(
    centers, context.features, context.visible_positions, context.global_feature
)
inputs = torch.cat([
    cell_features,
    self.fourier_encode(centers).to(cell_features),
    context.global_feature[:, None].expand(-1, centers.shape[1], -1),
], dim=-1)
rates = F.softplus(self.intensity_head(inputs).squeeze(-1).float()).clamp_min(1e-8)
```

默认输入维度维持 `2*384+18=786`，rates 为 `[B,64]`；λ 仍然是网格单元的计数强度，而不是 softmax 概率。

S1 的 `make_gaussian_queries` 暂时调用继承的 `_visible_feature_field()` 与 `_sample_field()`；这里保留旧 Query 分支是阶段定义，不是遗漏。

### 6.2 不改的部分

有界 Poisson 的联合分布、实际条件期望、采样策略、确定性最大余数分配、max_gaussians、14 维 Gaussian 属性、投影残差、渲染背景与 full-image MSE 均保留。原始可见 token 继续进入 decoder。

训练继续使用原 `count_objective`：

```text
L = mean(reconstruction_loss)
  + mean((stopgrad(reconstruction_loss) - stopgrad(baseline)) * count_log_prob)
  + count_cost * mean(expected_count) / reference_budget
```

不能只用 reconstruction_loss.backward()，否则强度读取路径不能通过离散采样获得正确的数量学习反馈。保持采样 detach 与 log_prob 的可微路径各自职责。

注意旧 intensity_head 最后一层权重为 0 的初始化：第一步 reader 的上游梯度可能为 0，这是该初始化的数学结果，不是永久断图。不要为了让单步测试通过更改 Poisson 目标。梯度检查先更新 intensity_head 一次，再检查 reader；或者明确在测试中设置非零输出层权重。

保留 forward 原有返回选项与 aux 字段语义；新增 `model_stage`、可选 `cell_features`、reader 诊断数据，不默认保留大图。

## 7. S2：替换动态 Gaussian Query 读取

从 S1 的已训练权重迁移。新增独立 `query_reader`，初始化为 intensity_reader 参数的深拷贝，之后两个 reader 独立训练，不能引用同一个模块对象。

```python
local = self.query_reader(
    placement.positions,
    context.features,
    context.visible_positions,
    context.global_feature,
    query_valid_mask=placement.valid_mask,
)
inputs = torch.cat([
    local,
    self.fourier_encode(placement.positions).to(local),
    context.global_feature[:, None].expand(-1, local.shape[1], -1),
], dim=-1)
queries = self.dynamic_query(inputs)
queries = queries.masked_fill(~placement.valid_mask[..., None], 0.0)
```

继续复用已有 dynamic_query MLP，而不是删除它或创建按最大高斯数索引的参数表。S2 完整 forward 不调用 `_visible_feature_field()`、`_sample_field()`，也不先读取 8×8 cell_features 再插值给高斯；每个高斯 anchor 都直接向原始可见编码 token 查询。

decoder 仍输入 observed tokens 与 Gaussian Queries，沿用有效 key mask；渲染只处理 valid Gaussian。可见 token 不经过 reader 聚合后替代原值。K=0、混合 K、padding 路径都必须保留。

intensity_reader 主要经数量策略项学习；query_reader 主要经重建的连续路径学习；共享编码器可能同时收到两条路径梯度。不要在普通 S2 训练中 detach context 或 query_reader 输出。

## 8. 检查点迁移与训练器

新增 `--model-stage legacy|intensity_ca|dual_ca`，默认 legacy，保持现有命令兼容。通过模型工厂创建对应类。记录完整 reader 配置，而不只是 stage 名。

将三类初始化严格区分，互斥：

```text
--init-from      现有语义：仅共享的 step0/epoch0 未训练初始化
--transfer-from  新增语义：跨阶段只迁移已训练模型参数，重置 optimizer、scheduler、step、RNG、EMA
--resume         同阶段断点续训：严格恢复完整状态与配置
```

不要用原 warmstart 加载 S1 best.pt，因为现有函数会拒绝已训练 checkpoint；也不要取消原 resume 的配置与源码保护来冒充跨阶段训练。

迁移允许集合：

- legacy/shared snapshot → S1：加载形状匹配的公共 backbone、decoder、Gaussian head；若来源为已训练 dynamic 模型，则额外允许加载 intensity_head、dynamic_query。记录跳过的 feat_pos_emb 等旧键。
- S1 → S2：现有新模型公共权重必须完全匹配；唯一新增的 reader 从 intensity_reader 深拷贝；不得随机重置 backbone 或已有 intensity_head。
- S2 → S3：冻结加载完整 S2，不修改其参数，收益预测器单独初始化。

任何不在明确白名单中的缺失键、形状不一致、额外键都应报错，不用不受控的 `strict=False` 掩盖问题。

检查点增加 model_stage、model_format_version、reader 配置、数据摘要、父 checkpoint SHA256 与迁移清单。跨阶段使用新 outdir。更新 SOURCE_FILES、源码复制、RESUME_KEYS、manifest 和 checkpoint variant；新增文件不能遗漏源码哈希。

恢复 gain 训练还须保存收益预测器/optimizer/scheduler/scaler、gain_scale、teacher hash、动作定义、采样/rollout RNG、数据遍历状态和 best metric。修改教师权重或动作定义必须拒绝 resume。

## 9. S3：重建收益预测器的严格定义

### 9.1 第一个版本采用固定动作

不从一开始预测“增加任意数量高斯”的连续收益。定义动作 a_j：

> 在第 j 个强度网格中，追加固定 ΔK=8 个二维 anchor；重新生成这些 anchor 对应的 Queries，并与原 Queries 一起走同一个冻结 S2 decoder 和渲染器。

所有旧 anchor 原样保留；但因为 decoder 有联合 self-attention，重新解码后旧高斯的属性也可能改变。因此标签是“执行该追加动作后的整体模型重建收益”，不是“独立增加 8 个已固定属性高斯的纯渲染贡献”，更不是经优化后的理论最优收益。

第一版只追加，不删除；基础数量仍来自 S2 条件 Poisson 的确定性推理。此版本总数是“原有动态基础数 + 收益决定的可选追加数”，并不宣称实现了全局最优数量控制。

默认 block_size=8，max_rounds=4，最多额外 32 个，始终不超过模型 max_gaussians。若剩余容量不足 8，则停止，不临时改成不足 8 的动作，因为那属于不同标签定义。

### 9.2 保持可复用、确定性的动作

`append_cell_block(placement, selected_cells, block_size)` 必须返回新的 placement，不原地修改输入。

旧 positions、valid_mask、cell_ids 的有效前缀不变；新点追加到每张图有效序列尾部。cell_counts 在所选 cell 增加 8，totals 增加 8，padding 重新分配但不改变其他图像的有效内容。

新点位置只依赖 cell_id、该 cell 当前 count、固定动作版本与 ordinal，不能依赖 GT、收益标签、训练随机数或本轮其他候选的计算顺序。例如可采用以下确定性非学习坐标规则：

```text
r = current_cell_count + arange(8) + 1
u = frac(r * (sqrt(5)-1)/2)
v = frac(r * (sqrt(2)-1))
x = (cell_col + u) / grid_width
y = (cell_row + v) / grid_height
```

实现时 FP32；相同 helper 用于标签和正式推理。动作对象建议显式保存 cell_id 与具体 added_positions，保证真正执行时逐点复用。

禁止简单修改 cell_counts 后再次调用旧 `_positions_from_counts` 生成所有位置：旧确定性排布使用 per_cell count 作分母，修改数量会移动已有 anchors，从而污染“追加动作”的含义。基础 placement 只生成一次，后续只 append。

### 9.3 收益标签

在固定的可见上下文 C、placement P、冻结教师 θ 下：

```text
I_hat0 = R_theta(C,P)
I_hatj = R_theta(C,append(P,a_j))
Delta_j = MSE(I_hat0, I_target) - MSE(I_hatj, I_target)
```

正值表示该动作改善重建，负值表示变差。不能裁成非负，不能取绝对值，不把区域误差 E_j 直接当作 Delta_j。

所有候选共用同一个 C、相同初始 P、相同 base reconstruction、相同 teacher、相同 render 设置。不能让第二个候选从第一个候选的结果继续添加；它们都独立从当前状态出发。

教师必须 `eval()` 且全部 `requires_grad=False`。候选解码用 `torch.no_grad()`，避免训练 head 时 inference-mode tensor 被错误保存用于 backward。所有标签 detach。标签计算默认 FP32；建议 S3 teacher 推理也统一 FP32，训练与推理数值设定必须一致。

每张图独立算标量标签，不先对整个 batch 求均值。可直接计算逐像素 squared_error 的差再求均值，以减少先汇总再相减的数值损失。

第一版不进行逐图高斯优化、inner-loop SGD 或 GT 颜色拟合。否则标签表达了推理时没有执行的额外优化，失去一致性。

### 9.4 预测器可访问什么

`ReconstructionGainPredictor` 不接受完整 target，不访问隐藏像素、全图真实残差、目标边缘图或教师强度之外的特权输入。接口接收当前可见 context、当前重建和当前 placement。

图像分支输入固定为 10 通道：

```text
current_reconstruction                                3 通道
visible_rgb                                           3 通道
visible_pixel_mask.float()                            1 通道
visible_rgb - current_reconstruction * visible_mask   3 通道
```

后三通道是仅可见位置的残差；不可见位置严格为零。不要先计算全图误差再把误差作为网络输入。

图像分支建议 `Conv2d(10,32,3,stride=2,padding=1) → GELU → Conv2d(32,64,3,stride=2,padding=1) → GELU`，不使用 BatchNorm 或 dropout。保留二维输出，通过双线性采样在 64 个 cell 中心得到 `[B,64,64]` 状态特征。这里读取的是学习到的当前重建状态，不是把原始可见编码特征先固定平均后替代主分支。

每个 cell 的输入拼接：

```text
S2 intensity_reader 的 cell_features.detach()           D=384
context.global_feature.detach()                         D=384
Fourier(cell_center)                                    18
当前重建状态图像分支特征                                64
log1p(cell_count)/log1p(max_gaussians)                    1
current_total/max_gaussians                             1
合计                                                    852
```

处理 max_gaussians=0 的测试边界，分母使用安全值；正常 S3 max_gaussians 必须为正。cell_count 按 anchor 来源 cell 统计，而不是按重建后可能发生偏移的位置重新分箱。

投影 852→384，接一个 8 头、FFN ratio=4、dropout=0 的 64-token self-attention block，让每个 cell 了解其他区域当前的容量与状态，最后 `Linear(384,128) → GELU → Linear(128,1)`，输出 `[B,64]`。

此 self-attention 仅属于收益状态建模；不要混入 SpatialReader 的 query 分块假设。输出不使用 sigmoid、softplus、ReLU，可为负。

### 9.5 标签尺度与损失

额外 8 个高斯导致的 full-image MSE 差可能较小。先用固定训练子集 pilot 计算：

```text
gain_scale = max(sqrt(mean(Delta_train**2)), 1e-6)
```

建议固定训练集前 256 张、固定 mask seed、每状态 4 个候选作为 pilot；teacher eval，记录全部样本标识和配置。只用训练集，不从验证集/测试集估计该尺度。pilot RNG 与正式训练 RNG 分离，不改变后续训练数据序列；恢复直接使用 checkpoint 中的尺度，不重新计算。

scale 只做除法归一化，不减均值，保持真实 0 的含义。网络输出 normalized_gain u，真实预测收益 `predicted_gain = gain_scale * u`。

默认损失：

```text
L_gain = mean_valid( (u_selected - Delta_selected/gain_scale)**2 )
```

只对真实执行探测的候选监督，不能把未探测 cell 填零当负样本。没有有效候选的 batch 要显式跳过更新并记录，而不是除零。

S3 的 optimizer 只包含 gain_predictor 参数。不要调用原 `count_objective`，不要用收益损失更新 teacher、Poisson head、reader、decoder 或 Gaussian 参数。

### 9.6 多轮状态分布：训练必须看到追加后的状态

每个训练样本先由冻结 S2 生成确定性的基础数量和 placement，但训练样本的可见 mask 仍可随机生成一次。

每个 batch 抽一个 rollout_depth t ∈ {0,...,max_rounds-1}。从基础状态出发做 t 次“训练用前缀追加”，构造预测器即将学习的当前状态。前缀动作采用 50% 均匀随机 cell、50% 当前预测器 argmax 的混合策略，不读取真实收益选择动作；训练探索允许执行当前预测收益为负的动作，以覆盖停止边界。这种探索规则只用于训练状态采集，不用于验证或正式推理。

每次前缀追加后重新解码渲染，保存当前 placement/reconstruction；达到容量上限则停止构造。

在最终当前状态，从有效 cells 均匀无放回采样 m=4 个候选。分别从相同当前状态尝试一次追加，得到 4 个标签，训练预测器。候选计算顺序不能修改后续候选的起点。为控制显存，逐候选或小块解码，不同时保留所有候选图像的计算图。

总成本约为一次基础 decode + t 次前缀 decode + m 次候选 decode；encoder 每图只运行一次。该训练明显比一次普通 S2 forward 昂贵，日志必须报告真实时间与显存，不宣称省算力。

### 9.7 正式推理控制器

提供不接收 target 的纯推理接口，例如：

```python
predict_with_gain(context, teacher, gain_predictor, config) -> GainInferenceResult
```

先由 teacher 计算基础 rates/expected_count/deterministic counts/placement/render。然后最多 4 轮：

```text
1. 如果 K+8 > max_gaussians，停止。
2. 基于当前状态预测所有 64 个 cell 的真实尺度收益。
3. j = argmax(predicted_gain)，相同值按 cell_id 稳定打破平局。
4. 若 predicted_gain[j] <= count_cost * 8 / reference_budget，停止。
5. 调用与标签生成完全相同的动作 helper，只追加到 j。
6. 重新 decode+render，更新状态，进入下一轮。
```

默认沿用父 S2 的 count_cost=0.001、reference_budget=512 时，阈值是 `0.000015625`，单位为 full-image MSE。该规则对应比较 `MSE + count_cost*K/reference_budget` 的预测一步变化。它不是“预测误差越大越多加”，也不保证真实收益一定正；预测器可能不准，需报告校准与闭环结果。

所有模型在 eval 模式。不能用目标 MSE 决定接受、撤销、选候选或停止；GT 只能在控制器返回之后用于评价。不能看到实际变差就用 GT 回退到旧图。max_rounds=0 必须完全等价于 S2 基础推理。

每个 batch 样本独立维护 stopped、K 与 rounds_used；不能一个样本停止就停止整个 batch。每轮可以只解码尚活跃的子 batch，再 scatter 回结果。

S3 最多执行基础 + 4 次 decode/render；不是单次前向加速方案。只有实际选中的 cell 才做下一次解码，推理不枚举渲染 64 个候选。

### 9.8 输出语义

新增：

```text
base_expected_count       S2 原条件期望，不包括控制器追加
base_count                实际基础数量
added_count               实际追加数量
final_count               base_count + added_count
rounds_used
selected_cells            每轮 cell_id，未执行为 -1
selected_predicted_gains   每轮真实尺度预测收益
stop_reason               predicted_gain / capacity / max_rounds
```

不要把 base_expected_count 命名为“最终数量期望”；不要声称原 Poisson count_log_prob 是最终控制器输出的概率。若保持通用 counts 字段，令它等于 final_count，并同时明确 base_count；S3 不把这些 aux 送入旧 count_objective。

## 10. CLI、训练顺序和示例命令

以下命令要在实现对应参数之后才能运行。IMAGE_DIR、PARTITION_FILE 使用用户真实路径。除了下面明确更改的部分，沿用原数据裁剪、分割、mask ratio、optimizer 和验证随机数处理。

S1 初始配置建议继续使用原训练配方；已有训练权重也可以走 transfer，而不是 init-from。S2 示例是继续训练起点，不表示固定轮数足以收敛。

```bash
# S1：只替换强度分支
python training/train_dynamic.py \
  --image-dir "$IMAGE_DIR" --partition-file "$PARTITION_FILE" \
  --outdir runs/s1_intensity_ca \
  --model-stage intensity_ca \
  --init-from runs/shared_initialization.pt \
  --reader-heads 8 --reader-depth 1 --reader-chunk-size 128 \
  --epochs 200 --warmup-epochs 20 --lr 1e-4 \
  --batch-size 32 --precision bf16 \
  --intensity-grid 8 8 --initial-expected-count 512 \
  --max-gaussians 1024 --count-cost 0.001 --reference-budget 512

# S2：再替换 Query 分支；重置优化器与新阶段日程
python training/train_dynamic.py \
  --image-dir "$IMAGE_DIR" --partition-file "$PARTITION_FILE" \
  --outdir runs/s2_dual_ca \
  --model-stage dual_ca \
  --transfer-from runs/s1_intensity_ca/best.pt \
  --reader-heads 8 --reader-depth 1 --reader-chunk-size 128 \
  --epochs 50 --warmup-epochs 5 --lr 5e-5 \
  --batch-size 32 --precision bf16 \
  --intensity-grid 8 8 --initial-expected-count 512 \
  --max-gaussians 1024 --count-cost 0.001 --reference-budget 512

# S3a：冻结 S2，只训练收益头。teacher 配置从父 checkpoint 读取
python training/train_gain.py \
  --image-dir "$IMAGE_DIR" --partition-file "$PARTITION_FILE" \
  --outdir runs/s3_gain \
  --teacher-checkpoint runs/s2_dual_ca/best.pt \
  --gain-block-size 8 --gain-max-rounds 4 \
  --gain-candidates-per-state 4 --gain-exploration-prob 0.5 \
  --gain-scale-pilot-images 256 \
  --epochs 20 --warmup-epochs 2 --lr 1e-4 \
  --batch-size 8 --precision fp32 --teacher-precision fp32

# S3b：闭环评价，独立验证集；不使用真实误差做决策
python scripts/eval_gain.py \
  --image-dir "$IMAGE_DIR" --partition-file "$PARTITION_FILE" \
  --teacher-checkpoint runs/s2_dual_ca/best.pt \
  --gain-checkpoint runs/s3_gain/best.pt \
  --outdir runs/s3_gain/evaluation \
  --split validation --val-samples 256 --val-seed 1044
```

reader dropout 与位置偏置范围可以先作为明确写入配置的固定默认值；depth 第一版只允许 1，其他值显式报错，不默默忽略。训练器参数校验应覆盖除数、次数、概率、heads 可整除、capacity。第三阶段 block_size/rounds/cost 等推理配置默认从 checkpoint 加载，任何覆盖必须记录；改变 block_size 要重新生成标签训练，不作为任意推理旋钮。

训练期间固定官方数据划分；收益标签只从训练集生成，验证只评价和选择 checkpoint，测试不参与任何训练、尺度估计、阈值选择或 checkpoint 选择。

## 11. 日志和可视化

S1/S2 保留原指标，并增加 intensity_reader_grad_norm、query_reader_grad_norm（S1 为不适用）、visible_mse、masked_mse。masked/visible MSE 分母按真实像素与颜色通道数计算。保留 expected_count 与 sampled_count 的区别。固定验证 mask，验证不得改变后续训练 RNG。

S3 至少报告：gain_loss、gain_scale、真实标签均值/标准差、真实正收益比例、所选动作预测收益、所选动作实际收益（仅事后诊断）、停止原因比例、base/final MSE、base/added/final count、教师冻结校验、速度与显存。

保存当前重建、最终重建、原强度图、预测收益图、所选网格序列和 counts。图中真实误差/真实收益只能标注为 evaluation diagnostic，不回传控制器。

推荐以验证集的 `mean(final_mse + count_cost*final_count/reference_budget)` 选择 S3 best checkpoint，同时独立报告纯 MSE 与数量。可保存固定验证样本的全候选真实收益用于诊断，但这不是正式推理策略，也不能参与动作选择。验证收益预测误差使用固定探测动作和状态，保证可比较。

阶段训练的作用是连续升级模型，不把 S1 与 S2 的数值差异自动解释为严格因果归因，因为它们的训练时长和初始化不同。

## 12. 必须通过的验收测试

### 12.1 Reader 与坐标

- 非方形网格：首末 patch 的坐标正确，x/y 未互换，Fourier 维度正确。
- 改变 query 坐标，非退化权重下输出会改变；不是所有 query 共享一个平均向量。
- 同时打乱 visible_features 与 visible_positions，reader 输出不变（浮点容差内）。
- 分块与不分块在 eval/dropout=0 下输出、梯度一致；K/V 只计算一次。
- padding query 输出为零；padding key 极端值不影响有效输出；Q=0 正确；全无效 key 明确报错。
- CPU FP32 测试，CUDA BF16/FP32 smoke，均无 NaN/Inf。

### 12.2 S1/S2 模型

- legacy 原测试全部通过，旧 checkpoint 加载行为不变。
- S1/S2 aux 中有效 mask、counts、cell_counts、positions 一致，无固定 Gaussian Query 参数表。
- S1 强度路径确实调用 reader；S1 Query 仍用旧场；S2 给 `_visible_feature_field` 和 `_sample_field` 临时替换为抛异常函数后依然能前向运行。
- S1 在解决输出层零初始化的测试条件后，策略目标可给 intensity_reader 非零有限梯度；S2 的 reconstruction loss 可给 query_reader 非零有限梯度。
- S2 两个 reader 的数值可相同，但 Parameter/data_ptr 必须不同；改变一个不会直接改变另一个。
- padding 不改变有效解码输出；K=0、混合 K、max_count 边界正确。
- 显式固定 visible_indices 后，只改隐藏像素，rates、Query、重建不变；目标损失允许变化。

### 12.3 标签与追加动作

- append 不原地修改 base，旧 anchors 逐点完全相同，新增点在指定 cell 内，counts 增加恰好 8。
- 候选 A、B 顺序互换不改变各自的标签；所有候选从同一当前状态出发。
- 训练标签与推理执行使用同一动作函数，added_positions 完全一致。
- 用可控 mock renderer 验证正、负、零收益的符号和 full-image MSE 数值；不能裁负值。
- 在相同 visible context 下更改隐藏 target：gain 网络输入、预测、动作不变，但监督 Delta 可以改变。
- gain backward 后只有 head 参数有梯度，教师参数与 state_dict 完全不变；teacher 无 BN/dropout 状态更新。
- 只监督候选索引；未探测 cell 不被填充零标签。

### 12.4 控制器、恢复、真实 GPU

- 模拟 predictor 全负值时不追加，capacity 不足时不追加，精确阈值平局时按约定停止。
- 两个样本可在不同轮次停止；final_count=base+added，added_count=8*rounds_used。
- max_rounds=0 与 S2 基础推理一致；eval 不读取目标 MSE 作控制。
- 从 S1 迁移 S2 时公共权重逐项匹配，query_reader 正确深拷贝；错误 shape/stage 明确失败。
- 同阶段 resume 恢复完整 RNG、sampler、step、优化器、日程、教师 hash、gain_scale；跨阶段误用 resume 明确失败。
- CPU mock 通过不等于真实 CUDA 通过。必须另外运行真实 renderer 的前向/反向与 gain 两个候选的有限值 smoke；没有 GPU/数据时如实报告未执行，不伪造训练结果。

## 13. Codex 交付与实施顺序

首次收到本文件时，仅执行第一批：公共接口、reader、S1、S1 初始化/恢复和对应测试。S2/S3 是预留接口与后续规格，不在首次修改中实现，不自动启动全量训练。交付可启动命令及修改文件清单。

第二批实现 S2 与跨阶段迁移；确保新模型彻底不走固定池化场，交付单独 checkpoint 格式和命令。

第三批先实现收益动作/标签生成及 S3a，再实现 S3b 控制器；冻结教师和无隐藏内容泄漏测试先于长训练。

每批交付说明：改了哪些文件、模块的输入/输出、运行命令、实际执行的测试、未执行的检查、已知成本和限制。不能把测试通过写成重建质量提升；不自动启动长时间全量训练、不覆盖原实验目录、不提交无关环境改动。

## 14. 依据与范围

代码事实来自上述固定提交的 `src/intensity_gmae.py`、`src/gmae.py`、`training/train_dynamic.py`、`tests/intensity_model_checks.py` 和项目方法说明。位置相关上下文读取可参考 Attentive Neural Processes（arXiv:1901.05761），但本文 reader 结构、三阶段训练和收益控制器是为本项目提出的实现方案，不是该论文的原算法或已验证结果。

如采用 SDPA，参考 PyTorch 2.1 的 `torch.nn.functional.scaled_dot_product_attention` 官方 API，而不是仅依据当前新版示例。收益模块使用有限动作的实际模型反事实重建差作为监督；它预测固定教师、固定追加规则下的收益，不保证获取被遮挡的真实细节，也不保证优于 S2。

# GMAE CelebA 下游八卡训练与验证

准备好的共享目录入口：

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_downstream_celeba_20261112/launch_8gpu.sh
```

命令在八卡机器执行。默认自动选择当前可见的八张 GPU，每张卡执行一个独立任务，最多同时运行八个任务。它先校验源码、权重、标注和图像名单，再检查八卡 UUID、其他计算进程与可用显存，并对每卡执行真实尺寸的容量检查。容量检查通过后提取特征和训练任务头。当前节点的 CPU 检查不代表目标八卡容量已经验证。

仅检查 CPU、数据、封存源码和权重，不启动 CUDA：

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_downstream_celeba_20261112/launch_8gpu.sh --check-only
```

默认前台运行，形式与项目其他多卡启动入口一致。若需要脱离终端：

```bash
nohup bash /projects/xts0030/public/cxx/planned_tasks/gmae_downstream_celeba_20261112/launch_8gpu.sh > /projects/xts0030/public/cxx/planned_tasks/gmae_downstream_celeba_20261112/controller.log 2>&1 &
```

不要同时执行前台和后台命令。suite 锁会拒绝重复启动。中断后用原命令恢复；完整特征缓存和完成任务经过回执及哈希校验后跳过，未完成特征缓存重新提取，任务头从最近完成的 epoch 恢复。只会向本启动器创建的子进程发出停止信号，不修改原预训练任务。

## 固定实验设计

| 候选编号 | 模型 | 预训练预算 | 来源 |
|---|---|---:|---|
| 3 | baseline200：原版 GMAE | 200 轮 | 从头训练，warmup20＋余弦 |
| 11 | spatial_s1_140：空间 S1 | 累计140轮，正式早停 | 固定学习率S1原50轮＋续训90轮 |
| 10 | spatial_s2_100：旧分阶段空间 S2 | S1 50＋S2 50轮预算 | 另一条余弦S1支线迁移后训练S2 |

这三组是用户选择的现有权重比较，训练预算与学习率配方不同。编号11不是编号10的父模型；该S2真正的父模型是候选编号9的余弦学习率S1。本次不会把它们解释为只改变一个结构因素的消融。

所有导出均来自已经完成预训练的验证最优 checkpoint。预算是完整训练成本；选中的 best checkpoint 实际步数可能早于最后一轮，S2 继承的 S1 best 实际位置另记于 `suite.json` 的 lineage。三个下游种子不等于三个预训练种子：预训练种子均为 44。

三个模型 × 两个任务 × 两个标签比例 × 三个种子 = **36 个任务头训练**。每个任务头随后在完整输入、50% patch 遮挡、75% patch 遮挡三个条件下评估，共 **108 项测试评价**。

- 属性：40 项多标签分类，固定 encoder 的 patch 均值特征 384 维，单层线性分类头；训练目标 BCE，干净验证集宏平均 AP 选 checkpoint。各属性的 F1 阈值仅由该 checkpoint 的干净验证集确定，遮挡测试沿用阈值。
- 五点定位：固定 encoder 的 4×4 空间池化特征 6144 维，单层线性回归头；训练目标 SmoothL1。标签中心裁剪偏移 `(1,5)`，坐标按宽176、高208归一化。验证和测试 NME 在像素坐标中计算，以每图真实双眼间距归一化；失败阈值为 NME > 0.1。
- 标签比例：100% 与 10%；种子 `[17,44,203]`。同一比例/种子对各模型使用相同训练图像名单；均值、标准差只在选中的训练子集拟合。
- 训练：任务头 AdamW，lr `0.001`，weight decay `0.01`，batch1024，最多50轮，连续10轮验证主指标不改善则停止。encoder 始终冻结。
- 预处理：原 aligned CelebA，中心裁剪208×176、RGB `[0,1]`、patch8；不增加 resize 或训练增强。
- 遮挡：以文件名、固定种子1044独立生成，跨模型、批量、GPU一致。隐藏 patch 不进入 encoder；75%遮挡的可见集合是50%遮挡的子集。训练头只使用完整输入；遮挡项衡量已训练头的鲁棒性。
- 特征推理使用 FP32、关闭 TF32，磁盘缓存 float16；一律采用公共 encoder 接口，跳过 renderer 与 decoder。

使用官方 train162770 / val19867 / test19962 划分。**所有36个任务头完成干净验证集选优后才提取测试图像特征、执行测试指标**，选定权重的哈希保存在 `validation_selection_complete.json`。不把预训练反复使用的256张验证子集当作最终测试集。

本套件比较 CelebA 预训练得到的 encoder 表征，不是 ImageNet 论文复现，也不能衡量 S3 的推理追加收益。分类与定位是本项目新增任务。当前不会更新 Gaussian 数量策略、reader、encoder 或预训练 checkpoint。后续 Gaussian 表征读出、分割、LPIPS 与完整方法延迟需独立协议。本套件的特征提取耗时仅代表 encoder 提取成本。

## 产物和恢复

默认输出在入口目录 `run/`：

- `cpu_preflight.json`：CPU准备检查；`launch_verification.json`：目标八卡真实容量证据。
- `matrix.json`：控制器心跳、每个任务的状态、PID、GPU UUID、命令及回执哈希。
- `logs/`：每个提取、训练、评估任务的日志。
- `probes/`：36个任务头的 best/last、验证指标、完整选择名单和训练历史。
- `evaluations/`：每项测试的总体/逐属性指标、预测、图像名单和回执。
- `results_per_seed.csv`、`results_summary.json`：逐种子结果和均值/SD。SD反映下游头初始化和10%子集变化，不代表预训练多种子不确定性。
- `completion.json`：全套36项训练与108项评价结束才写入。仅有PID、容量检查或训练日志不代表完成。

缓存主要是3套完整训练/验证/测试特征及两种遮挡测试特征，约9.5GB（十进制），建议为整套产物至少留20GB空间。原JPEG与原训练权重继续从共享目录读取，encoder已另存独立副本。

## 可选路径与环境

共享目录机器优先使用 `/personal_fast_storage/GMAE/.venv/bin/python`。也可设置 `GMAE_PYTHON=/path/to/python`。仅依赖 CUDA PyTorch>=2.1、NumPy<2、Pillow 和 einops，无需 gsplat、sklearn 或额外渲染环境。新机器已有 CUDA PyTorch 时，可运行入口旁 `setup_env.sh` 创建继承系统包的独立环境。

可用 `--gpus 0,1,2,3,4,5,6,7` 指定物理卡，默认尊重 `CUDA_VISIBLE_DEVICES`；`--data-root`、`--outdir` 可改变数据与产物位置。改变 batch、轮数或耐心值须使用新的输出目录，避免混合协议。目标八卡机器尚未实际验证，因此不承诺运行时长或显存峰值。原 `launch_4gpu.sh` 仍可用于四卡机器。

源码开发入口在 `/personal_fast_storage/GMAE/versions/downstream_celeba_20261112/`；准备后的 `source/` 和根启动入口均有 SHA256 封存。该套件不改写既有训练源文件或 checkpoint，也不执行 Git push。

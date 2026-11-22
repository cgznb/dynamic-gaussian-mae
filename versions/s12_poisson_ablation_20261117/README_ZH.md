# S1＋S2 连续空间采样：四卡独立对照

本目录从 `../s12_poisson_reparam_20261117/` 独立复制并扩展。
原双卡版本、既有训练及检查点不变，来源哈希见 `source_origin.json`。

## 一条命令运行四组

```bash
bash /personal_fast_storage/GMAE/versions/s12_poisson_ablation_20261117/launch_4gpu.sh
```

默认每张物理卡一个独立进程，不使用 DDP。

| GPU | 实验目录 | 总数 K | 空间梯度 | count_cost |
|---|---|---|---|---:|
| 0 | transport_cost001 | 有界 Poisson | 连续坐标反传 | 0.001 |
| 1 | transport_cost0 | 有界 Poisson | 连续坐标反传 | 0 |
| 2 | transport_fixed512 | 固定512 | 连续坐标反传 | 0 |
| 3 | density_score_fixed512 | 固定512 | 连续密度 REINFORCE | 0 |

四组均为 `dual_ca`，从相同 seed44 随机参数开始联合训练 S1＋S2；
BF16，物理 batch16、累积2、有效 batch32；固定学习率1e-4，无warmup；
AdamW betas=(0.9,0.95)、weight_decay=0.05；最多200轮，完成轮次早停耐心10。
使用75%遮挡、8×8强度网格、初始强度和512、动态数量上限1024。
数据为现有官方 CelebA 训练划分，固定256张验证图、val_seed1044；不使用测试集选模。
每1000步验证、500步存盘，按确定性验证全图 RGB MSE 选择 best。

输出根目录：
`/projects/xts0030/public/cxx/gaussian_mae/experiments/s12_poisson_ablation_4gpu_20261117/`。
每组的正式模型为 `<实验目录>/joint_s12/`，训练日志为 `<实验目录>/training.log`。
总计划为 `plan.json`，实时状态为 `suite_status.json`；四组终止回执均通过验证后才生成总 `completion.json`。

```bash
# 只检查，不启动 CUDA 或训练
bash /personal_fast_storage/GMAE/versions/s12_poisson_ablation_20261117/launch_4gpu.sh --check-only

# 查看状态
bash /personal_fast_storage/GMAE/versions/s12_poisson_ablation_20261117/launch_4gpu.sh --status

# 中断后按四组各自 last.pt 恢复，并跳过已验证完成的阶段
bash /personal_fast_storage/GMAE/versions/s12_poisson_ablation_20261117/launch_4gpu.sh --resume
```

需在能访问上述代码、Python环境和数据路径的四卡节点执行。
可用 `--gpus 0 1 2 3` 或四个完整GPU UUID选择设备；`GMAE_PYTHON` 可覆盖默认解释器。
`--image-dir`、`--partition-file`、`--outdir` 支持显式路径覆盖，恢复时必须与首次启动相同。

本入口在前台运行，要求四张卡均无计算进程、利用率不超过5%、空闲显存至少90%。
不足四张卡或任一卡被占用时拒绝启动，不会自动排队或停止其他任务。
获得与既有 GMAE 启动器兼容的GPU锁后，再次确认设备空闲并按UUID绑定。
源码、配方、数据划分和GPU绑定写入计划；恢复或进入下一阶段时核对源码。

阶段依次为：四组各自真实 CUDA 检查全部通过 → 四组真实数据两步试跑全部通过 →
四组正式训练。CUDA检查涵盖 FP32/BF16 的三次更新、梯度路径及完整模型容量；
容量检查的物理batch也为16；动态组强制 K=1024，固定组使用 K=512。
真实数据试跑使用64张训练图、8张验证图和独立目录；正式训练重新初始化，试跑权重不会带入。

## 两个固定512对照的科学含义

四组共享相同固定截断Gaussian基和均匀密度混合：带宽0.65格、uniform_mix=0.001，
二分逆CDF32次。没有额外可学习参数，S1/S2读取器、decoder和渲染逻辑相同。

令 `r` 为S1输出，`w=r/sum(r)`，`p_w(x,y)` 为归一化连续密度，`L` 为每张图的重建MSE。

- 动态 B：`K ~ Poisson(sum(r)) | K <= 1024`，目标梯度由重建坐标反传、
  `stopgrad(L-b)*log q(K)` 与 `count_cost*E[K]/512` 共同提供。
- 固定512坐标反传：总数固定，无总数采样、总数score及数量成本；仅优化重建MSE。
- 固定512连续密度REINFORCE：使用与上一组相同的逆CDF前向采样，但固定采样坐标的梯度，
  添加 `stopgrad(L-b)*sum_i log p_w(x_i,y_i)`。对512个位置求和，不能取平均；
  密度可以大于1，log密度允许为正。保持S2/decoder/渲染参数的普通重建梯度。

batch>1使用microbatch内leave-one-out baseline；单张microbatch使用此前更新的EMA。
当前microbatch为16。与此前4×累积8相比，有效batch仍为32，但组内baseline及随机采样
分组会改变，因此不保证逐步相同的训练轨迹；真实显存容量须在目标设备验证。
固定组不消耗总数随机数，位置使用独立且同种子的随机数流。
两种固定分支在相同参数、随机数和输入下前向一致，仅估计空间梯度的方法不同。
对照不是简单去掉梯度，不能省略空间log密度项。

固定512两组的比较检验梯度估计方法；与现有旧固定512实验比较，可进一步观察空间分布变化。
旧固定512是网格多项分配，仍使用空间REINFORCE，不能称为纯坐标反传。
本套件没有重复启动旧固定512，也没有混入固定1024或其他训练种子。

验证对固定组使用K=512和同一个固定Sobol前缀，对动态组使用rounded E[K]及同一位置序列。
另记录独立随机采样验证，每次1个draw，不用于选择best；训练RNG不受验证影响。
最终比较应统一数据、训练步数及评估口径，同时报告平均高斯数、耗时、显存及重建质量。
尚未开展新的下游评估或证明效果提升。

## 验证与兼容边界

`transport_score`支持动态或固定总数；`density_score`仅支持固定总数。
固定组必须设置count_cost=0；所有连续模式均要求从零联合训练或恢复自身检查点。
检查点记录模式、固定K、密度配置、源码哈希及独立count/position RNG；不允许跨模式静默恢复，
也不能把旧双卡套件的检查点直接接到此目录继续训练。

CPU检查入口：

```bash
CUDA_VISIBLE_DEVICES='' /personal_fast_storage/GMAE/.venv/bin/python \
  /personal_fast_storage/GMAE/versions/s12_poisson_ablation_20261117/scripts/run_cpu_checks.py \
  --outdir /tmp/s12_ablation_cpu_new
```

12组检查包括解析期望的两种梯度对照、前向等价、固定数量与总数RNG隔离、
动态B与母版的前向/梯度一致性、两种固定分支精确恢复、原有回归及四卡阶段顺序。
四卡测试使用设备/进程fixtures；CPU渲染使用可微mock，不能代表真实CUDA容量或训练效果。
实际执行范围以 `validation/` 回执及训练输出目录的状态为准。

## 两项早停后，迁移到双卡继续

当 `transport_cost0` 与 `density_score_fixed512` 已正式早停完成时，使用新的双卡入口，
分别在一张卡上续训 `transport_cost001` 与 `transport_fixed512`。
这仍是两项独立单卡训练，每项 batch16、累积2、有效 batch32；不使用 DDP。

先在原四卡任务的终端按 Ctrl+C 并等待退出，或在平台停止原任务并确认已结束。
然后申请能访问同一代码、环境、数据和输出目录的双卡任务，执行：

```bash
# 只读检查；原任务仍活跃或目标卡忙时会报告未就绪，不启动训练
bash /personal_fast_storage/GMAE/versions/s12_poisson_ablation_20261117/launch_2gpu.sh --check-only

# 确认原平台任务已停止后，在新的双卡任务执行
bash /personal_fast_storage/GMAE/versions/s12_poisson_ablation_20261117/launch_2gpu.sh --previous-task-stopped

# 查看各实验的实际进度与双卡续训状态
bash /personal_fast_storage/GMAE/versions/s12_poisson_ablation_20261117/launch_2gpu.sh --status
```

默认使用目标节点的 GPU0 和 GPU1；可用 `--gpus 0 1` 或两个完整 GPU UUID指定。
`--previous-task-stopped` 表示操作者已确认原任务停止，它不会发送停止信号，也不会绕过锁、
活跃写入或显存检查。共享目录上的锁可能无法反映另一节点的进程，不能仅凭锁空闲判断旧任务已结束。
入口要求训练文件至少120秒没有更新，并在正式执行前再次观察其是否稳定；刚停止时可稍后重试。

恢复使用两个原训练目录各自的 `last.pt`，继承模型、AdamW、随机数、采样游标、
学习率调度、累计轮次和早停计数。学习率仍为1e-4，上限仍为累计200轮；不会再增加200轮。
两个已完成实验只核验回执，不再启动。原四卡计划保留，换卡及容量检查记录单独保存在
原输出根目录的 `resume_migrations/` 下；原 CUDA 检查和试跑回执也保留。

原训练器每500次更新、轮末及验证改善时原子保存断点；停止信号不会额外保存当时的计算，
恢复时会重算最近一次完整保存之后的部分。续训前会检查断点是否可读，以及采样、调度和早停状态是否一致。
如检查失败，入口拒绝启动；不要修改已封存训练源码、删除原断点或把 `best.pt` 当成迁移断点。

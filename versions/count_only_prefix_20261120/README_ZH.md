# S1 只预测数量，原始 GMAE 查询取前 K 个

本版本是新的独立预训练实验。两组从随机初始化开始，查询库容量分别为1024和512，
每张图启用前K个查询；K由S1根据可见图像内容决定，不是固定生成1024或512个高斯。

## 启动

```bash
bash /personal_fast_storage/GMAE/versions/count_only_prefix_20261120/launch_2gpu.sh
```

一个前台控制器启动两个独立训练进程，每张卡一组，不使用DDP。
第一张卡运行`count_only_max1024`，第二张卡运行`count_only_max512`。
默认使用环境中恰好两张`CUDA_VISIBLE_DEVICES`指定的卡；未指定时使用物理GPU0和GPU1。
也可以添加`--gpus 0 1`或两个完整GPU UUID。

```bash
bash /personal_fast_storage/GMAE/versions/count_only_prefix_20261120/launch_2gpu.sh --check-only
bash /personal_fast_storage/GMAE/versions/count_only_prefix_20261120/launch_2gpu.sh --status
```

`--check-only`只做CPU导入、训练参数、源码封存、数据划分/样本存在性和GPU状态检查。
它不会创建正式实验目录或启动CUDA计算。正式启动要求两张卡无计算进程、利用率不高于5%、
空闲显存不少于90%；不满足会退出，不排队，也不停止其他任务。
在持有与既有GMAE入口兼容的GPU锁后，再次检查空闲并按UUID绑定。
先完成两卡真实CUDA检查，再完成两组真实数据短试跑，最后才开始两组正式训练。
容量检查使用实际全尺寸模型、BF16、batch32、累积1，强制K等于各自容量上限。
短试跑及容量检查的更新均丢弃；正式训练重新初始化。

## 模型与训练设置

| 项目 | 设置 |
|---|---|
| S1 | 保留8×8可见特征读取及强度预测，仅使用64个强度的总和Lambda |
| 数量分布 | K ~ Poisson(Lambda)，条件为0 <= K <= 查询库容量 |
| 查询 | 可学习向量库，每张图启用前K个；批内padding在解码器attention中屏蔽 |
| 初始化 | seed44；两组共有参数完全一致，前512个查询初值也完全一致 |
| 中心预测 | 原始GMAE解码器直接预测，使用原版tanh变换；没有初始锚点或半格偏移约束 |
| 移除 | S2 query_reader、动态位置查询MLP、空间分配、位置采样及空间REINFORCE |
| 损失 | 全图RGB MSE + 总数量REINFORCE + 0.001 × E[K]/512 |
| 批次 | 每卡物理batch32，累积1，各组有效batch32；BF16 |
| 优化器 | AdamW，lr=1e-4恒定，无warmup，betas=(0.9,0.95)，weight_decay=0.05 |
| 预算 | 最多200轮；按完整epoch统计，10轮不改善早停 |
| 数据 | 官方CelebA训练162770张，固定前256张官方验证图；测试集不参与 |
| 验证 | 每个完整epoch结束验证一次；固定遮挡随机种子1044，K=round(条件期望)，按全图RGB MSE选择best |
| 记录 | 每20步日志、500步及每轮末保存；不自动做下游评估 |

默认`--val-every 0`表示仅在完整epoch结束验证；训练开始时及epoch中途停止时不额外验证。
恢复后继续该epoch，在其结束时验证一次。初始检查点仍会保存；首次验证前没有best.pt，
验证结果字段为null。默认64张图、2步的短试跑也恰好完成一轮并验证一次。
数量REINFORCE的leave-one-out基线现在按32张图计算；有效batch仍为32。

两组初始原始总强度Lambda均为512。由于条件分布的上限不同，初始条件期望并不相同：
容量1024时约为512.0，容量512时约为494.3633。`initial_expected_count`沿用旧参数名，
实际指定的是原始Lambda，不是条件期望。数量成本始终除以同一参考预算512。

固定前缀意味着较后查询在K较小时不参与计算，得到重建梯度的机会较少；未激活查询仍是
同一个AdamW参数张量的一部分。这是本实验规定的查询选择规则。512与1024版本的查询
参数量也不同，因此这组比较同时改变查询上限、查询参数量及有界数量分布的支持集。
可视化中的64格热图仅表示总强度的各项贡献，不代表各格被分配多少个高斯。

## 输出与恢复

默认输出：
`/projects/xts0030/public/cxx/gaussian_mae/experiments/count_only_prefix_2gpu_20261120/`

每组包括`cuda_checks.json`、`probe/`、`training/`及对应阶段日志。
正式训练目录内有配置、数据清单、初始化来源、CSV曲线、best.pt、last.pt和结束回执。
只有两组均有匹配源码、配置、检查点哈希的正式结束回执，才生成套件`completion.json`。

中断后，确认两卡空闲，可用同一命令添加`--resume`恢复；GPU UUID绑定、数据、训练参数
及源码必须与首次启动一致。恢复继承优化器、随机数、采样进度、数量基线和早停状态。
512和1024检查点不可互换，也不能将旧S1/S2检查点当作本版本的续训父本。

## CPU验证

```bash
CUDA_VISIBLE_DEVICES='' /personal_fast_storage/GMAE/.venv/bin/python /personal_fast_storage/GMAE/versions/count_only_prefix_20261120/tests/model_checks.py
CUDA_VISIBLE_DEVICES='' /personal_fast_storage/GMAE/.venv/bin/python /personal_fast_storage/GMAE/versions/count_only_prefix_20261120/tests/runner_checks.py
```

模型检查包括原版固定K前向等价、混合K与零K、padding、前缀梯度、只依赖总强度的数量
分布、可见信息隔离，以及两组完整模型的初始化匹配。训练器检查包括真实训练循环的
CPU替代渲染测试、精确恢复优化器/RNG/采样/早停状态、跨容量恢复拒绝和启动阶段屏障。
CPU替代渲染测试不代表真实CUDA容量、收敛或效果；这些需要执行启动命令后另行验证。

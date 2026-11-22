# 旧 countcost0 B：最佳 checkpoint 起点，学习率减半续训

在单卡资源分配中执行：

```bash
bash /projects/xts0030/public/cxx/planned_tasks/gmae_countcost0_b_halflr_1gpu_20261118/launch_1gpu.sh
```

这是旧版 `spatial_countcost0_gpu1_20261111/b_joint_s12/joint_s12` 的独立续训分支。准备时冻结的最佳 checkpoint 为 step **516000**，累计约 **101.435 轮**，验证全图 RGB MSE **0.006364516033499967**。父文件保存在封存任务包的 `parents/parent_best.pt`，SHA256 为 `50b6b4a081643ed4aff3feea886ba6fe980435147d02baaf37db225aac1717a4`。之后原任务产生的新最佳点不会自动替换这个起点。

学习率从固定 `1e-4` 降为固定 **`5e-5`**，无 warmup。继承最佳点的模型、AdamW 状态、随机数状态、采样器位置、累计 step 和 count baseline；从当时的优化器更新边界继续。早停以父最佳 MSE 为初始参照，重新累计 patience=10、min_delta=0。累计上限仍是 **200 轮**，包括父模型已经训练的部分。

保留原实验的**实际 batch4、梯度累积8、有效 batch32**，BF16、seed44、`dual_ca` joint S1+S2、`count_cost=0`、动态 bounded Poisson 总数和旧版网格分配。AdamW betas=(0.9,0.95)、weight decay=0.05；最大高斯数1024，参考预算及初始期望数512。仅学习率变化，不改成新的 batch32 模型或连续坐标模型。

验证使用官方 CelebA 划分中固定256张验证图像，val_seed1044，不使用测试集选择模型。每1000步验证、500步存盘、20步记录；按验证全图 RGB MSE 保存最佳模型。若续训没有超过父最佳结果，仍保留父最佳模型供最终选择。

原任务继续运行。新任务使用独立源码、缓存、日志、计划和 checkpoint，默认输出：

```text
/projects/xts0030/public/cxx/gaussian_mae/experiments/spatial_countcost0_b_halflr_1gpu_20261118/b_halflr/joint_s12
```

入口要求 `nvidia-smi` 恰好暴露1张物理 GPU，索引为0；只设置 `CUDA_VISIBLE_DEVICES` 不会隐藏 `nvidia-smi` 中的其他 GPU。任务等待所分配 GPU 空闲，在目标设备上以相同模型、batch4/累积8执行最大1024高斯的真实渲染、反向和两步 AdamW 容量预检，通过后开始正式续训。容量预检的更新全部丢弃，正式任务从冻结父 checkpoint 开始。

启动器校验源码、父 checkpoint、数据划分和入口的 SHA256。GPU UUID 在第一次正式启动时绑定；执行后不会自动更换设备。已有输出若与封存协议不同则拒绝覆盖。

- 默认前台运行；追加 `--background` 可分离 supervisor。
- `--check-only`：只读校验及 GPU 清单，不启动 CUDA 工作。
- `--prepare-only`：仅建立计划，不启动 worker。
- `--status`：查看 suite 和训练链状态。
- 同一 GPU 分配重跑同一命令可从本分支 checkpoint 接续；检查失败原因后可追加 `--retry-failed`。

训练达到累计200轮或合法早停，且完成记录、模型阶段与 checkpoint 哈希核验通过后，才写 suite `completion.json`。不包含下游评估。准备阶段的 CPU 验证不代表目标 GPU 容量已经通过。

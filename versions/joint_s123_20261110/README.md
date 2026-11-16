# GMAE：S1 / S2 / S3 联合训练

独立实验版本：从头同时训练空间强度 reader、高斯 query reader 和重建收益预测器。原有实验保持各自的源码和运行目录。

本次配方为 200 轮、无 warmup、学习率从 `1e-4` 余弦衰减到零，seed 44，物理 batch4 累积8次。收益损失回传到共享图像特征；反事实收益标签停止梯度。离散追加动作没有直接可微梯度。

运行入口：

```bash
bash scripts/launch_joint.sh --help
```

启动器会在共享存储创建独立运行目录、封存源码，并等待空闲 GPU 后先测量真实容量，再启动训练。已有计算进程的 GPU 不会被新任务占用。

本次用户进一步指定直接在 GPU0 启动，因此实际使用另一个显式共卡入口 `scripts/launch_joint_gpu0.py`，为已核实的原 S2 保留完整显存额度，先检查真实容量再训练。默认的空闲卡启动入口仍保留。

完整的结构、损失、数值设置、数据与检查点口径见 [联合训练说明](docs/JOINT_TRAINING.md)。

核心文件：

- `src/joint_gmae.py`：联合模块、在线收益监督与不读取目标的追加推理。
- `training/train_joint.py`：训练、验证与完整状态恢复。
- `scripts/launch_joint.sh`：自动排队启动入口。
- `scripts/profile_joint.py`：真实 GPU 容量和梯度检查。

复用上游 Gaussian MAE 模块及原项目许可，见 `LICENSE`。

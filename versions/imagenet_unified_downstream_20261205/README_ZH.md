# ImageNet 停止实验：统一阶段性下游评估

用户已选择7条已停止实验各自的原始best.pt，并授权合并提交一个Zenith单节点四卡standard任务。这些是未满400轮的预训练checkpoint，下游结果必须标为阶段性结果。

| 模型 | 选定best epoch | 停止时完整验证epoch |
|---|---:|---:|
| count_head1024 | 245 | 245 |
| count_head512 | 125 | 312 |
| count_token1024 | 233 | 234 |
| count_fixed1024 | 387 | 389 |
| s1_head | 43 | 43 |
| s3_head | 50 | 50 |
| s3_fixed | 57 | 57 |

每个模型有独立checkpoint和完整训练源码快照；原始best、快照文件、checkpoint内源码hash全部核验。直接使用训练期间选出的best，不在下游验证集重新挑预训练checkpoint。

## 运行协议

- 7模型各5个在线冻结编码器线性头，共35头，mask0，90轮。LARS Mean、CLS、Mean+CLS及AdamW Mean、CLS。以第90轮为主结果，最佳验证轮为次结果。
- 4卡与旧8卡的增强随机流不同，不保证逐图裁剪或位级数值相同；本套件在构建分类头前固定head seed44。
- 每卡两次512图冻结编码器前向，拼接1024份特征后统一GlobalBN和头更新，4卡有效batch4096，每轮312次优化器更新。不是对两次小批BN的梯度累积。
- 在线数据增强为随机裁剪与水平翻转；验证resize256/center224。输入RGB[0,1]，各模型内部归一化完全沿用对应源码。
- 每模型另做ImageNet val50K重建MSE/PSNR/SSIM与本地Inception实现rFID、mask0/75相机干预、VOC2012前景/定位、BSDS500边界及控制、固定视图kNN和缓存线性探测。
- Count-only验证按round(E[K])确定数量，渲染按实际K处理；S3先对完整高斯集合规范化，再做子集分层，避免改变几何。
- 推理评估每模型单GPU，最多4模型并行；在线探测逐模型使用全部4GPU。两类运行阶段不重叠。
- 所有模型先做GPU smoke检查：原实现/适配渲染一致性、分类4卡容量及批统计。smoke写独立回执，不计入正式90轮结果。

## 入口与结果

正式提交使用隔离封存后的绝对入口：

```bash
bash /projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/source/launch_4gpu.sh
```

提交环境设置GMAE_ZENITH_JOB=1。入口要求恰好4张平台分配的GPU；本地CPU检查加--check-only，不执行GPU。--status只读查看回执。

结果根目录：/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/results/<model_id>/。
每模型evaluation/下各项有contract/completion、产物hash和摘要；online_linear_probe_90ep/含逐轮曲线、best/final指标、逐图预测及每轮last.pt断点。整个suite只有核验全部科学回执与产物后才写completion.json。

重启同一套件会校验输入和协议再跳过已完成部分。在线探测按完整epoch恢复；推理按独立任务回执恢复，未完成子任务可重算。套件锁阻止重复实例同时写入。

评估依赖只安装在本套件runtime/python_deps，不修改现有预训练使用的.venv。基础Python/Torch/gsplat沿用已验证环境。代码、输入和结果分开封存。

## 比较边界

不同模型的预训练轮数不同，不能把性能差异完全归因于结构。旧版3模型400轮结果作为历史参照，不在此重复训练；这些探测头共享预训练seed44，35个头不是35次独立预训练复现。VOC是前景/定位协议，非21类全监督语义分割；本任务不包含COCO检测。rFID沿用旧本地实现，不能直接当成其他仓库默认FID。

在线探测根据旧8卡每模型约5小时推算，7模型约280卡时，4卡约70小时，另加推理/缓存探测。此为估算，实际吞吐以新任务为准。提交使用project资金，不切换执行类；平台若因卡时中断可使用已保存断点继续。

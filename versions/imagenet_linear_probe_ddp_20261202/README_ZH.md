# ImageNet-1K 90-Epoch Online Linear Probing (1×8 DDP Suite)

本目录封装了针对已完成 400-epoch ImageNet-1K ViT-Base 相机实验套件（`fixed`、`camera_head`、`camera_token`）的标准 **90-epoch 在线数据增强 ImageNet-1K Linear Probing** `1×8` DDP 评测代码。

## 核心评测协议（严格对齐 MAE Table 10 & GMAE 论文 Table 1 / Appendix A）

- **冻结编码器**：严格加载各变体 `best.pt`（`strict=True`），全程 `eval()` + `torch.no_grad()` + `masking_ratio=0.0` + `bf16`；输入严格保持 `[0, 1]` RGB（与 GMAE 预训练完全一致，不额外叠加 ImageNet 均值方差归一化）。
- **在线训练增强**：`RandomResizedCrop(224, scale=(0.08, 1.0), BICUBIC, antialias=True)` + `RandomHorizontalFlip()` + `ToTensor()`。
- **验证集**：完整 `50,000` 张 ImageNet-1K Val（`Resize(256, BICUBIC) + CenterCrop(224) + ToTensor()`），8 卡无重复分片并精确全局 `all_reduce`。
- **单次前向五头并行探测（零参数共享、零梯度干扰）**：
  - `lars_mean`：Mean Patch (`768d`)，`GlobalBatchNorm1d(affine=False, eps=1e-6) + Linear`，MAE 标准 `LARS(blr=0.1 → lr=1.6 @ B=4096, momentum=0.9, wd=0.0)`
  - `lars_cls`：CLS Token (`768d`)，同上 MAE 标准 `LARS`
  - `lars_mean_cls`：Mean+CLS (`1536d`)，同上 MAE 标准 `LARS`
  - `adamw_mean`：Mean Patch (`768d`)，GMAE Appendix A 推荐 `AdamW(blr=1e-4 → lr=1.6e-3 @ B=4096, wd=0.0)`
  - `adamw_cls`：CLS Token (`768d`)，同上 `AdamW`
- **训练调度**：`90 epochs`、`10-epoch` 线性预热 + 余弦退火至 `0`，有效批大小 `4096`（`8 GPU × 512 × grad_accum=1`），每 epoch 自动原子保存 `last.pt`，低优抢占后无缝续跑并跳过已完成的变体。

## 运行命令

```bash
# 检查三个权重与数据集索引
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_linear_probe_1x8.sh --check-only

# 在 1×8 GPU 上依次跑完 fixed -> camera_head -> camera_token
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_linear_probe_1x8.sh all

# 查看实时进度与结果汇总
bash /personal_fast_storage/GMAE/scripts/launch_imagenet_linear_probe_1x8.sh --status
```

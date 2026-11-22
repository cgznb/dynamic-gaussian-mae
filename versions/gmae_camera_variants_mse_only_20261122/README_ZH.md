# GMAE camera variants: reconstruction-only supervision

本版本删除 `camera_prior`、focal/translation 的人工 hard bound，以及相机标签监督。相机头输出 `[log(focal / 150), tx, ty]`，训练目标只有最终渲染图像的 RGB MSE；150 只是零初始化时的参考焦距，不是监督目标。

训练协议为最多 200 个 epoch，每个 epoch 结束验证一次；完成第 100 个 epoch 的验证后，学习率从 `1e-4` 降为 `5e-5`。验证 MSE 连续 15 个 epoch 没有改善时提前停止，`patience=15` 不会被取消。

三个独立单卡实验：

```bash
bash /personal_fast_storage/GMAE/versions/gmae_camera_variants_mse_only_20261122/launch_1gpu.sh --variant fixed
bash /personal_fast_storage/GMAE/versions/gmae_camera_variants_mse_only_20261122/launch_1gpu.sh --variant camera_head
bash /personal_fast_storage/GMAE/versions/gmae_camera_variants_mse_only_20261122/launch_1gpu.sh --variant camera_token
```

查看状态：

```bash
bash /personal_fast_storage/GMAE/versions/gmae_camera_variants_mse_only_20261122/launch_1gpu.sh --status
```

输出目录为 `/projects/xts0030/public/cxx/gaussian_mae/runs/gmae_camera_variants_mse_only_20261122/`。旧的 `gmae_camera_variants_20261121` 和 `gmae_camera_token_retry_20261121` 结果不属于本实验，不能用新代码续训。

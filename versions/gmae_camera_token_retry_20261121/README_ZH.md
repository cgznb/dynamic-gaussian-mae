# GMAE camera_token retry

直接提交：

```bash
bash /personal_fast_storage/GMAE/versions/gmae_camera_token_retry_20261121/launch_1gpu.sh
```

该入口固定运行 `camera_token`，使用独立输出目录，并自动等待空闲 GPU。训练日志位于：

```text
/projects/xts0030/public/cxx/gaussian_mae/runs/gmae_camera_token_retry_20261121/launcher.log
```

查看状态：

```bash
bash /personal_fast_storage/GMAE/versions/gmae_camera_token_retry_20261121/launch_1gpu.sh --status
```

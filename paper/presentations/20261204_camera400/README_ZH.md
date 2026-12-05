# 400轮相机GMAE：网络、任务与结果

12页中文演示：10页主讲、2页附录。PPT文字、数字表格、网络框图可编辑，科学曲线和真实图像示例为高清图片。PDF已嵌入中文字体。

范围严格限定为20261130版ImageNet-1K 400-epoch Fixed / Camera Head / Camera Token三个已完成实验，不含Paper-Exact v2。在线线性探测纳入2026-12-03完成的15个探针头，以统一第90轮结果为主，最佳轮次另列。

## 页面

1. 研究问题与任务总览
2. 共享主干：可见patch、Encoder、Gaussian Decoder、渲染
3. 三种相机来源：Fixed、Encoder CLS、Decoder可见特征
4. 完整图像重建：MSE、PSNR、SSIM、本地rFID
5. 相机反事实：原生、全局均值、强制固定
6. VOC前景分割与单物体框定位
7. BSDS分层边缘与随机分组/RGB对照
8. k-NN及缓存线性探测
9. 在线90轮线性探测
10. 按任务归纳结果及证据边界
11. 附录A：预训练与在线探针验证曲线
12. 附录B：最终Top-1/Top-5与最佳Top-1轮次

## 文件

- `GMAE_400轮相机三模型_网络与评测_20261204.pptx`
- `GMAE_400轮相机三模型_网络与评测_20261204.pdf`
- `讲者备注.md`：逐页讲解与出处，亦写入PPT讲者备注。
- `verification.json`：PPT/PDF页数、文字完整性、越界、乱码、ZIP完整性与SHA256。
- `source_manifest.json`及`evidence/`：生成时的小型原始结果快照。不重新加载或哈希大checkpoint。
- `preview/`：逐页渲染和联系表。

## 重建

在GMAE仓库执行：

```bash
python paper/presentations/20261204_camera400/assets_generated/build_assets.py
python paper/presentations/20261204_camera400/assets_generated/build_ppt_assets.py
python paper/presentations/20261204_camera400/build_deck.py
FONTCONFIG_FILE=/personal_fast_storage/GMAE/paper/presentations/20261112_gmae_improvements/fontconfig.xml libreoffice -env:UserInstallation=file:///personal_fast_storage/GMAE/paper/presentations/20261204_camera400/.lo-profile --headless --convert-to pdf --outdir /personal_fast_storage/GMAE/paper/presentations/20261204_camera400 /personal_fast_storage/GMAE/paper/presentations/20261204_camera400/GMAE_400轮相机三模型_网络与评测_20261204.pptx
python paper/presentations/20261204_camera400/verify_deck.py
```

全部制作与校验仅使用CPU读取既有源码、JSON、CSV和图像，不启动训练或模型推理。

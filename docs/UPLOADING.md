# 上传到自己的 GitHub 仓库

本仓库已包含整理后的发布入口与开发历史。已跟踪的技术报告和演示文稿随源码同步；数据、checkpoint、虚拟环境、缓存和未跟踪的运行产物不在上传范围内。Git 远端由你自己的仓库地址决定。

## 使用 Git 上传

先在 GitHub 创建空仓库，例如 `dynamic-gaussian-mae`。空仓库无需预先添加 README 或 LICENSE，本目录已包含它们。

在本目录打开终端，依次执行：

```bash
# 整理版本已初始化为 main 分支；首次提交前设置自己的提交署名。
git config user.name "YOUR_NAME"
git config user.email "YOUR_GITHUB_EMAIL"

git status --short
git add .
git diff --cached --stat
git commit -m "Release intensity-driven dynamic Gaussian MAE"

# 将下列地址替换为自己的仓库地址。
git remote add origin https://github.com/YOUR_USERNAME/dynamic-gaussian-mae.git
git push -u origin main
```

提交前可运行 `git status --short --ignored` 查看忽略规则。新增数据或权重请继续放在 `data/`、`runs/`、`checkpoints/` 等被忽略的目录下。

如果已有 `origin`，用 `git remote -v` 检查，再通过 `git remote set-url origin <自己的仓库地址>` 修改。首次推送由 Git 使用本机已有的登录方式进行认证。

## 使用网页上传

也可以将发布压缩包解压后，在 GitHub 空仓库选择 **Add file → Upload files**，上传解压后的源码内容。压缩包保留 `.gitignore`；选择文件时注意包含隐藏文件。无需上传 `.git/`。

上传后的 README 已包含安装、训练、恢复、CPU 检查和来源说明。代码沿用上游 MIT 许可，请保留 LICENSE 中的原版权声明。

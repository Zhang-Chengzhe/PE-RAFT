# 创建 GitHub 仓库与上传代码、权重

本目录已按推理发布整理。默认目标为 `Zhang-Chengzhe/PE-RAFT`，权重通过 GitHub Release 分发，不进入 Git 历史。

## 一次性准备

1. 从 [GitHub CLI 官网](https://cli.github.com/) 安装 `gh`。项目本身不需要 GitHub CLI，只有维护者发布需要。
2. 在当前终端登录目标 GitHub 账号：

```bash
# 如果本地准备过程附带了 CLI，可先将它加入当前终端 PATH。
# .tools 不进入 Git；从 GitHub 克隆的用户需要自己安装 gh。
if [ -x .tools/gh/bin/gh ]; then
  export PATH="$PWD/.tools/gh/bin:$PATH"
fi
gh auth login --hostname github.com --web
gh auth status --hostname github.com
```

登录时在浏览器完成授权，不要把访问令牌写入仓库或聊天。

## 一键创建并发布

在本地 `PE-RAFT-public` 目录中执行：

```bash
python scripts/check_release.py --require-weights
bash scripts/publish_github.sh Zhang-Chengzhe/PE-RAFT v1.0.0
```

脚本将执行以下操作：验证本地权重；初始化 `main`；只暂存指定的推理源码和文档；创建提交；创建公开 GitHub 仓库；推送代码与版本标签；创建 Release 并上传 `pe_raft_t1brain.pth` 和 `SHA256SUMS`。脚本不会强制推送、覆盖其他 origin、切换其他分支、覆盖已有 Release 附件或更改已有私有仓库的可见性。

默认要求登录账号与仓库 owner 相同。更换仓库名时，修改 `model_card.json` 的 `repository`、两个 README 中的仓库链接，以及发布命令参数。更换发布版本时，同步修改模型卡版本、文档示例和发布说明。

如果远端已有不同历史，推送会安全失败。先检查远端内容并处理历史差异，再重试，不要直接添加 `--force`。

## 手动发布替代方案

在 GitHub 网页创建空的公开仓库 `PE-RAFT`，不要初始化 README 或其他文件。本地执行：

```bash
git init -b main
git add .
git status --short
python scripts/check_release.py --require-weights
git commit -m "Release PE-RAFT inference code"
git remote add origin https://github.com/Zhang-Chengzhe/PE-RAFT.git
gh auth setup-git
git push -u origin main
```

检查暂存列表，只应出现源码和文档，不应出现医学图像、完整训练 checkpoint、缓存、`.so` 或本机路径。若本机没有 Git 提交身份，根据自己的账号设置该仓库的 `user.name` 和 GitHub noreply 邮箱；一键脚本会使用登录账号的 noreply 身份创建提交。

然后打开 GitHub 的 **Releases → Create a new release**，建立标签 `v1.0.0` 并选择 `main`，附加 `weights/pe_raft_t1brain.pth` 和 `weights/SHA256SUMS`，发布说明可使用 `docs/RELEASE_NOTES.md`。

## 发布后核对

```bash
gh repo view Zhang-Chengzhe/PE-RAFT --web
gh release view v1.0.0 --repo Zhang-Chengzhe/PE-RAFT
```

从新目录克隆仓库，按 README 安装和编译，执行 `python scripts/download_weights.py`，再运行一个有权使用的本地被试。权重下载成功且校验通过后，检查严格加载、输出空间和脑覆盖范围；不要将用户数据作为 GitHub 验证附件上传。

本地离线检查不等价于已在 GitHub 成功创建仓库，也不等价于 CUDA 推理通过。远端仓库和 Release 的实际状态以 GitHub 查询结果为准。

官方参考：[gh repo create](https://cli.github.com/manual/gh_repo_create)、[gh release create](https://cli.github.com/manual/gh_release_create)。

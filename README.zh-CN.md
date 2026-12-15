# PE-RAFT 推理说明

[English](README.md) · [模型配置与权重校验信息](model_card.json) · [创建仓库和上传教程](docs/PUBLISHING.zh-CN.md)

本项目使用已配准的畸变 b0 与去颅骨 T1，通过相邻三层构成的 2.5D 输入预测标量 VDM，再输出校正后的 b0。本次提供 **T1brain 实验在第 45,000 步、按验证集 MI 最大值选出的权重**，不包含训练数据和训练流程。记录的模型选择分数不代表公开基准测试结果。

## 安装

需要 **Linux、NVIDIA GPU 和 CUDA**；当前 `corr_sampler` 没有 CPU 实现。

参考环境为 Python **3.7.6**、PyTorch **1.11.0+cu113**、NumPy **1.21.5** 和 SciPy **1.7.3**。下面使用单独环境，避免直接安装带有本机 `file://` 路径的完整训练环境导出文件。

```bash
git clone https://github.com/Zhang-Chengzhe/PE-RAFT.git
cd PE-RAFT

conda create -n pe-raft python=3.7.6 pip -y
conda activate pe-raft

python -m pip install torch==1.11.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt

# 将路径替换为与 PyTorch CUDA 11.3 构建匹配的实际 Toolkit 路径
export CUDA_HOME=/path/to/cuda-11.3
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version

python -m pip install --no-build-isolation ./sampler
python -c "import torch, corr_sampler; print(torch.__version__, torch.cuda.is_available())"
```

PyTorch wheel 不包含 `nvcc` 编译器。还需要匹配的 CUDA Toolkit 和受其支持的 C++ 编译器；不要将本机 CUDA 12.x 编译器直接用于参考环境的 CUDA 11.3 PyTorch。若编译时没有可见 GPU，需要按最终运行的 GPU 配置 `TORCH_CUDA_ARCH_LIST`。本项目公开扩展源码，不分发绑定某台机器/Python 版本的 `.so`。其他软件组合尚未完成发布验证。

## 下载权重

维护者发布 `v1.0.0` Release 后执行：

```bash
python scripts/download_weights.py
```

默认下载至 `weights/pe_raft_t1brain.pth`，并根据 `model_card.json` 验证文件大小和 SHA-256。使用其他仓库时可添加 `--repo 用户名/仓库名`。文件约 **46.62 MiB**，仅保留模型参数。

## 输入要求

```text
inputs/
└── subject_001/
    ├── b0.nii.gz
    ├── T1_brain.nii.gz
    ├── brain_mask.nii.gz      # 可选
    └── acqparams.txt
```

- b0 和 T1 必须为同一空间网格、方向和头部位置上的 **3D** 图像。脚本不执行配准、去颅骨、自动重定向或重采样；仅有相同 shape 不足以确认对齐。
- 该权重使用 `T1_brain.nii.gz`。只有等价输入改了文件名时才需要 `--t1_name`。
- mask 如存在，需与图像同网格；缺失时使用全 1 mask。只有添加 `--mask_output` 才会将 mask 外的预测置零。
- `acqparams.txt` 每行格式是 `PE_x PE_y PE_z TotalReadoutTime`，时间单位为秒。默认读取第 1 行，即 `--acqparams_line_idx 0`。
- PE 只能位于输入数组的体素轴 **0 或 1**，不支持切片轴 2。重定向图像后需重新核对 PE 信息，不能仅根据 AP/PA 名称填写。

示例行如下，实际方向和时间应取自对应采集：

```text
0 -1 0 0.078203
```

## 推理

```bash
python inference.py \
  --input_path ./inputs \
  --checkpoint ./weights/pe_raft_t1brain.pth \
  --output_dir ./outputs \
  --gpu 0 \
  --batch_size 1 \
  --num_workers 0 \
  --strict_load
```

`--input_path` 既支持单被试目录，也支持直接包含多个被试子目录的根目录。公开版默认参数已与权重对应：T1 文件名 `T1_brain.nii.gz`、`max_disp_model=18`、12 次迭代、工作尺寸 `128×128×80`、相邻层偏移 `[-1,0,1]`、采样方向 +1、开启 Jacobian 强度调制。

因此可以省略 `--max_disp_model`；若显式填写，使用 **18**。该参数会改变输出计算，不能随意改为 24。模型结构参数详见 `model_card.json`。批次内可能混合不同 PE 轴时保留 batch size 1。`--mixed_precision` 可选，可能引入小的数值差异。

## 输出与适用限制

```text
outputs/subject_001/
├── pred_vdm.nii.gz
└── pred_b0_corrected.nii.gz
```

VDM 为 **voxel 单位的标量位移**，模型已除去 PE 符号。它不是 mm 位移、三通道形变场或 Hz 场图。校正 b0 时沿 PE 轴使用 `PE_sign × VDM` 进行采样。Jacobian 强度调制被截断至 `[0,10]`，不代表位移折叠已被修复。

输入分别进行 min-max 归一化，并中心裁剪/补零至 `128×128×80`，不改变体素尺寸。输出恢复到 b0 原始 shape 和空间头信息；如果原图超过工作尺寸，被裁掉的区域恢复时填零，不能恢复未处理的组织。请检查脑覆盖范围。

按本项目约定可计算 `fieldmap_Hz = VDM / 总读出时间（秒）`。**fieldmap 接入 eddy 的流程尚未完成验证**，此前报告的直接 b0 校正与 eddy 输出不一致问题仍待定位，不能据此宣称已验证完整 DWI 预处理流程。

## 验证状态

```bash
python scripts/check_release.py --require-weights
```

该脚本检查 Python 语法、权重大小/SHA-256，以及 Git 索引中不含数据或二进制权重。安装 Python 依赖后，可增加 `--check-model` 在 CPU 上验证严格参数加载。打包会话中 NVIDIA 驱动不可用，未重新完成整例 CUDA 推理。新环境仍需使用一例数据检查输出几何与覆盖范围；本发布不新增跨中心或临床验证结论。

## 许可和来源

维护者暂未给原创代码、修改、文档和权重指定额外许可证，详见 [LICENSE](LICENSE)。RAFT-Stereo 衍生组件保留原 MIT 许可证，完整文本见 [third_party/RAFT-Stereo-LICENSE](third_party/RAFT-Stereo-LICENSE)，来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。PE-RAFT 自身论文引用信息尚未提供。

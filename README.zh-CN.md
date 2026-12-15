# PE-RAFT 推理说明

[English](README.md) · [模型配置与权重校验信息](model_card.json) · [创建仓库和上传教程](docs/PUBLISHING.zh-CN.md)

本项目使用已配准的畸变 b0 与去颅骨 T1，通过相邻三层构成的 2.5D 输入预测标量 VDM，再输出校正后的 b0。
## 安装

需要 **Linux、NVIDIA GPU 和 CUDA**；当前 `corr_sampler` 没有 CPU 实现。

参考环境为 Python **3.7.6**、PyTorch **1.11.0+cu113**、NumPy **1.21.5** 和 SciPy **1.7.3**。下面使用单独环境。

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


## 下载权重

```bash
python scripts/download_weights.py
```

默认下载至 `weights/pe_raft_t1brain.pth`，并根据 `model_card.json` 验证文件大小和 SHA-256。使用其他仓库时可添加 `--repo 用户名/仓库名`。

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
```

## 输出与适用限制

```text
outputs/subject_001/
├── pred_vdm.nii.gz
└── pred_b0_corrected.nii.gz
```

fieldmap_Hz = VDM / 总读出时间（秒）


## 许可和来源

维护者暂未给原创代码、修改、文档和权重指定额外许可证，详见 [LICENSE](LICENSE)。RAFT-Stereo 衍生组件保留原 MIT 许可证，完整文本见 [third_party/RAFT-Stereo-LICENSE](third_party/RAFT-Stereo-LICENSE)，来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。PE-RAFT 自身论文引用信息尚未提供。

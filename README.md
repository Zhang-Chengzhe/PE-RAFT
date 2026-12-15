# PE-RAFT inference guide

[中文说明](README.zh-CN.md) · [Model configuration and weight checksums](model_card.json) · [Repository creation and publishing guide](docs/PUBLISHING.zh-CN.md)

This project uses a distorted b0 image and a registered, brain-extracted T1 image to predict a scalar VDM from three adjacent slices forming a 2.5D input, then produces a corrected b0 volume.

## Installation

Requires **Linux, an NVIDIA GPU, and CUDA**. The current `corr_sampler` extension has no CPU implementation.

The reference environment uses Python **3.7.6**, PyTorch **1.11.0+cu113**, NumPy **1.21.5**, and SciPy **1.7.3**. Create a separate environment as shown below.

```bash
git clone https://github.com/Zhang-Chengzhe/PE-RAFT.git
cd PE-RAFT

conda create -n pe-raft python=3.7.6 pip -y
conda activate pe-raft

python -m pip install torch==1.11.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt

# Replace this with the actual Toolkit path matching the PyTorch CUDA 11.3 build.
export CUDA_HOME=/path/to/cuda-11.3
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version

python -m pip install --no-build-isolation ./sampler
python -c "import torch, corr_sampler; print(torch.__version__, torch.cuda.is_available())"
```

## Download weights

```bash
python scripts/download_weights.py
```

By default, the weights are downloaded to `weights/pe_raft_t1brain.pth`. The file size and SHA-256 are verified against `model_card.json`. To use a different repository, add `--repo OWNER/REPOSITORY`.

## Input requirements

```text
inputs/
└── subject_001/
    ├── b0.nii.gz
    ├── T1_brain.nii.gz
    ├── brain_mask.nii.gz      # optional
    └── acqparams.txt
```

- b0 and T1 must be **3D** images with the same spatial grid, orientation, and head position. The script does not perform registration, skull stripping, automatic reorientation, or resampling. Matching array shapes alone do not establish spatial alignment.
- These weights use `T1_brain.nii.gz`. Use `--t1_name` only when the equivalent input has a different filename.
- If provided, the mask must match the image grid. If absent, an all-ones mask is used. Predictions outside the mask are zeroed only when `--mask_output` is supplied.
- Each row of `acqparams.txt` follows the format `PE_x PE_y PE_z TotalReadoutTime`, with time in seconds. The first row is selected by default (`--acqparams_line_idx 0`).

An example row is shown below. Use the direction and readout time from the actual acquisition:

```text
0 -1 0 0.078203
```

## Inference

```bash
python inference.py \
  --input_path ./inputs \
  --checkpoint ./weights/pe_raft_t1brain.pth \
  --output_dir ./outputs \
  --gpu 0 \
  --batch_size 1 \
  --num_workers 0
```

## Outputs and limitations

```text
outputs/subject_001/
├── pred_vdm.nii.gz
└── pred_b0_corrected.nii.gz
```

`fieldmap_Hz = VDM / TotalReadoutTime_seconds`

## License and attribution

The owner has not yet specified an additional license for original code, modifications, documentation, or model weights; see [LICENSE](LICENSE). RAFT-Stereo-derived components retain their original MIT license, reproduced in [third_party/RAFT-Stereo-LICENSE](third_party/RAFT-Stereo-LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution. Citation information for the PE-RAFT paper has not yet been provided.

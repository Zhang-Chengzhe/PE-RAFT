# PE-RAFT inference

[中文说明](README.zh-CN.md) · [Model configuration](model_card.json) · [Publishing guide](docs/PUBLISHING.zh-CN.md)

PE-RAFT predicts a scalar phase-encoding displacement map from a distorted b0 image and a registered brain-extracted T1 image. It processes three adjacent axial slices at a time and reconstructs a 3D VDM and a corrected b0 volume.

This repository packages the **T1brain** inference checkpoint selected at training step **45,000** by maximum validation mutual information. It does not include training data or a training pipeline. The recorded selection score is not a public benchmark or an estimate of performance on a new dataset.

## Installation

The current implementation requires Linux and an NVIDIA CUDA GPU. The `corr_sampler` extension has no CPU implementation. The legacy `--cpu` flag therefore reports an explicit unsupported-device error.

The recorded reference environment uses Python **3.7.6**, PyTorch **1.11.0+cu113**, NumPy **1.21.5**, and SciPy **1.7.3**. Recreate a separate environment instead of using the archived full training environment. The direct dependency versions are in `requirements.txt`; the original freeze's machine-specific `file://` paths have been removed from the portable environment record.

```bash
git clone https://github.com/Zhang-Chengzhe/PE-RAFT.git
cd PE-RAFT

conda create -n pe-raft python=3.7.6 pip -y
conda activate pe-raft

python -m pip install torch==1.11.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
```

Build the extension from source in this environment:

```bash
# Point CUDA_HOME to an installed CUDA Toolkit compatible with PyTorch's CUDA 11.3 build.
# The PyTorch wheel alone does not install the nvcc compiler.
export CUDA_HOME=/path/to/cuda-11.3
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version

python -m pip install --no-build-isolation ./sampler
python -c "import torch, corr_sampler; print(torch.__version__, torch.cuda.is_available())"
```

Use a supported C++ compiler for that CUDA Toolkit. A local CUDA 12.x Toolkit must not be silently substituted for the reference PyTorch CUDA 11.3 build. If building without a visible GPU, configure `TORCH_CUDA_ARCH_LIST` for the GPU on which inference will run. Changing Python, PyTorch, CUDA, or GPU architecture can require rebuilding the extension. No precompiled `.so` is distributed.

Other software combinations have not been validated for this release. See [PyTorch's previous-version installation instructions](https://pytorch.org/get-started/previous-versions/) for the reference wheel.

## Download weights

Once the `v1.0.0` release has been published, run:

```bash
python scripts/download_weights.py
```

The script downloads `weights/pe_raft_t1brain.pth` and verifies its byte count and SHA-256 against `model_card.json`. If you host a fork, use `--repo OWNER/REPOSITORY`. The weight file is a dictionary containing `model` tensors only, without optimizer state or training arguments. It is approximately **46.62 MiB**.

## Prepare inputs

Pass either one subject directory or a directory whose immediate children are subject directories:

```text
inputs/
└── subject_001/
    ├── b0.nii.gz
    ├── T1_brain.nii.gz
    ├── brain_mask.nii.gz        # optional
    └── acqparams.txt
```

Input requirements:

- b0 and T1 must be **3D** and already registered to the same spatial grid, voxel orientation, and head position. This script does not perform registration, skull stripping, resampling, or automatic reorientation. Equal array dimensions alone do not establish alignment.
- Use the brain-extracted `T1_brain.nii.gz` for the released T1brain weights. Use `--t1_name` only when the equivalent input has a different filename.
- The optional mask must match the image grid. If absent, the script uses an all-ones mask. It zeros output outside the mask only when `--mask_output` is supplied.
- `acqparams.txt` uses FSL rows `PE_x PE_y PE_z TotalReadoutTime`, with readout time in **seconds**. The default selected row is the first row (`--acqparams_line_idx 0`). Use the actual metadata for that acquisition.
- Only PE along input voxel axis **0 or 1** is supported. PE along slice axis 2 is not supported. Do not infer the row solely from AP/PA names after reorienting data.

For example, this row describes a negative direction along voxel axis 1; the readout time below is illustrative and must match the actual scan:

```text
0 -1 0 0.078203
```

## Run inference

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

The public script defaults now match the released checkpoint:

| Setting | Value |
| --- | --- |
| T1 filename | `T1_brain.nii.gz` |
| Model displacement parameter | `--max_disp_model 18` |
| Iterations | `--iters 12` |
| Working shape | `--target_shape 128 128 80` |
| Slice offsets | `-1 0 1` |
| Sampling direction | `+1` |
| Jacobian intensity modulation | enabled |

`--max_disp_model` can be omitted because its public default is 18. This parameter affects the output calculation; using 24 with these weights changes predictions. Architecture settings must also match `model_card.json`. Keep batch size 1 unless every item in a batch has the same PE axis. `--mixed_precision` is optional and can cause small numerical differences.

## Outputs and limitations

```text
outputs/subject_001/
├── pred_vdm.nii.gz
└── pred_b0_corrected.nii.gz
```

`pred_vdm.nii.gz` is a **scalar displacement in voxel units**, not a 3-channel displacement field, millimetre warp, or Hz fieldmap. The model removes the PE sign from the scalar output. The b0 resampling applies `PE_sign × VDM` along the selected voxel axis; the default sampling direction is +1. Jacobian intensity modulation is clamped to `[0, 10]` and does not repair folding in the displacement field.

Input images are independently min-max normalized and center-cropped/padded to `128 × 128 × 80`, without changing voxel size. Predictions are restored to the original array shape and b0 geometry. If the original image is larger than the working shape, cropped-out regions are filled with zero on restoration; restoration does not recover unprocessed tissue. Verify coverage before inference.

Under the project's VDM convention, `fieldmap_Hz = VDM / TotalReadoutTime_seconds`. Downstream use still requires correct spatial reference, PE metadata, and readout scaling. **The fieldmap-to-eddy workflow is not validated in this release**: a reported discrepancy between direct b0 correction and eddy remains unresolved.

## Validation status

Run offline release checks with:

```bash
python scripts/check_release.py --require-weights
```

This checks Python syntax, checkpoint hash/size, and the source-only Git index. After installing the Python dependencies, add `--check-model` to also verify strict model parameter loading on CPU. Full CUDA inference was not rerun in the packaging session because the NVIDIA driver was unavailable. Before using a new environment, run a subject through inference and inspect both geometry and brain coverage. No new cross-site accuracy or clinical validation is claimed.

## License and attribution

The owner has not yet selected an additional license for original code, modifications, documentation, or weights. See [LICENSE](LICENSE). RAFT-Stereo-derived components retain their upstream MIT license, reproduced in [third_party/RAFT-Stereo-LICENSE](third_party/RAFT-Stereo-LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Upstream method: [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo), *Multilevel Recurrent Field Transforms for Stereo Matching* (3DV 2021). PE-RAFT paper/citation information has not been supplied with this release.

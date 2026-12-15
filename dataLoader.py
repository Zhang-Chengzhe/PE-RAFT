from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

from augmentor import SliceAugmentor


TARGET_SHAPE = (128, 128, 80)


# =========================================================
# Pad / Crop / Restore utils
# =========================================================

@dataclass
class SpatialTransformInfo:
    original_shape: Tuple[int, int, int]
    target_shape: Tuple[int, int, int]

    crop_x_start: int
    crop_x_end: int
    crop_y_start: int
    crop_y_end: int
    crop_z_start: int
    crop_z_end: int

    pad_x_before: int
    pad_x_after: int
    pad_y_before: int
    pad_y_after: int
    pad_z_before: int
    pad_z_after: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_shape": self.original_shape,
            "target_shape": self.target_shape,
            "crop_x_start": self.crop_x_start,
            "crop_x_end": self.crop_x_end,
            "crop_y_start": self.crop_y_start,
            "crop_y_end": self.crop_y_end,
            "crop_z_start": self.crop_z_start,
            "crop_z_end": self.crop_z_end,
            "pad_x_before": self.pad_x_before,
            "pad_x_after": self.pad_x_after,
            "pad_y_before": self.pad_y_before,
            "pad_y_after": self.pad_y_after,
            "pad_z_before": self.pad_z_before,
            "pad_z_after": self.pad_z_after,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SpatialTransformInfo":
        return cls(
            original_shape=tuple(d["original_shape"]),
            target_shape=tuple(d["target_shape"]),
            crop_x_start=int(d["crop_x_start"]),
            crop_x_end=int(d["crop_x_end"]),
            crop_y_start=int(d["crop_y_start"]),
            crop_y_end=int(d["crop_y_end"]),
            crop_z_start=int(d["crop_z_start"]),
            crop_z_end=int(d["crop_z_end"]),
            pad_x_before=int(d["pad_x_before"]),
            pad_x_after=int(d["pad_x_after"]),
            pad_y_before=int(d["pad_y_before"]),
            pad_y_after=int(d["pad_y_after"]),
            pad_z_before=int(d["pad_z_before"]),
            pad_z_after=int(d["pad_z_after"]),
        )


def _compute_axis_crop_pad(
    orig_len: int,
    target_len: int,
    random_crop: bool = False,
    random_pad: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[int, int, int, int]:
    """
    Returns:
        crop_start, crop_end, pad_before, pad_after
    """
    if rng is None:
        rng = np.random.default_rng()

    if orig_len >= target_len:
        max_start = orig_len - target_len
        if random_crop and max_start > 0:
            crop_start = int(rng.integers(0, max_start + 1))
        else:
            crop_start = max_start // 2
        crop_end = crop_start + target_len
        pad_before = 0
        pad_after = 0
    else:
        crop_start = 0
        crop_end = orig_len
        deficit = target_len - orig_len
        if random_pad and deficit > 0:
            pad_before = int(rng.integers(0, deficit + 1))
        else:
            pad_before = deficit // 2
        pad_after = deficit - pad_before

    return crop_start, crop_end, pad_before, pad_after


def compute_spatial_transform(
    original_shape: Tuple[int, int, int],
    target_shape: Tuple[int, int, int] = TARGET_SHAPE,
    random_patch: bool = False,
    random_pad_jitter: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> SpatialTransformInfo:
    ox, oy, oz = original_shape
    tx, ty, tz = target_shape

    cx0, cx1, px0, px1 = _compute_axis_crop_pad(
        ox, tx, random_crop=random_patch, random_pad=random_pad_jitter, rng=rng
    )
    cy0, cy1, py0, py1 = _compute_axis_crop_pad(
        oy, ty, random_crop=random_patch, random_pad=random_pad_jitter, rng=rng
    )
    cz0, cz1, pz0, pz1 = _compute_axis_crop_pad(
        oz, tz, random_crop=random_patch, random_pad=random_pad_jitter, rng=rng
    )

    return SpatialTransformInfo(
        original_shape=original_shape,
        target_shape=target_shape,
        crop_x_start=cx0,
        crop_x_end=cx1,
        crop_y_start=cy0,
        crop_y_end=cy1,
        crop_z_start=cz0,
        crop_z_end=cz1,
        pad_x_before=px0,
        pad_x_after=px1,
        pad_y_before=py0,
        pad_y_after=py1,
        pad_z_before=pz0,
        pad_z_after=pz1,
    )


def crop_and_pad_array(
    arr: np.ndarray,
    transform_info: SpatialTransformInfo,
    pad_value: float = 0.0,
) -> np.ndarray:
    arr = arr[
        transform_info.crop_x_start:transform_info.crop_x_end,
        transform_info.crop_y_start:transform_info.crop_y_end,
        transform_info.crop_z_start:transform_info.crop_z_end,
    ]

    arr = np.pad(
        arr,
        (
            (transform_info.pad_x_before, transform_info.pad_x_after),
            (transform_info.pad_y_before, transform_info.pad_y_after),
            (transform_info.pad_z_before, transform_info.pad_z_after),
        ),
        mode="constant",
        constant_values=pad_value,
    )
    return arr.astype(np.float32)


def restore_to_original_shape(arr: np.ndarray, transform_info: SpatialTransformInfo) -> np.ndarray:
    x0 = transform_info.pad_x_before
    x1 = transform_info.target_shape[0] - transform_info.pad_x_after
    y0 = transform_info.pad_y_before
    y1 = transform_info.target_shape[1] - transform_info.pad_y_after
    z0 = transform_info.pad_z_before
    z1 = transform_info.target_shape[2] - transform_info.pad_z_after

    if arr.ndim == 3:
        cropped = arr[x0:x1, y0:y1, z0:z1]
        restored = np.zeros(transform_info.original_shape, dtype=cropped.dtype)
        restored[
            transform_info.crop_x_start:transform_info.crop_x_end,
            transform_info.crop_y_start:transform_info.crop_y_end,
            transform_info.crop_z_start:transform_info.crop_z_end,
        ] = cropped
        return restored

    elif arr.ndim == 4:
        cropped = arr[:, x0:x1, y0:y1, z0:z1]
        restored = np.zeros((arr.shape[0], *transform_info.original_shape), dtype=cropped.dtype)
        restored[
            :,
            transform_info.crop_x_start:transform_info.crop_x_end,
            transform_info.crop_y_start:transform_info.crop_y_end,
            transform_info.crop_z_start:transform_info.crop_z_end,
        ] = cropped
        return restored

    elif arr.ndim == 5:
        cropped = arr[:, :, x0:x1, y0:y1, z0:z1]
        restored = np.zeros((arr.shape[0], arr.shape[1], *transform_info.original_shape), dtype=cropped.dtype)
        restored[
            :,
            :,
            transform_info.crop_x_start:transform_info.crop_x_end,
            transform_info.crop_y_start:transform_info.crop_y_end,
            transform_info.crop_z_start:transform_info.crop_z_end,
        ] = cropped
        return restored

    else:
        raise ValueError(f"Unsupported ndim={arr.ndim}")


def restore_tensor_to_original_shape(
    tensor: torch.Tensor,
    transform_info: SpatialTransformInfo,
) -> torch.Tensor:
    x0 = transform_info.pad_x_before
    x1 = transform_info.target_shape[0] - transform_info.pad_x_after
    y0 = transform_info.pad_y_before
    y1 = transform_info.target_shape[1] - transform_info.pad_y_after
    z0 = transform_info.pad_z_before
    z1 = transform_info.target_shape[2] - transform_info.pad_z_after

    if tensor.ndim == 3:
        cropped = tensor[x0:x1, y0:y1, z0:z1]
        restored = torch.zeros(transform_info.original_shape, dtype=tensor.dtype, device=tensor.device)
        restored[
            transform_info.crop_x_start:transform_info.crop_x_end,
            transform_info.crop_y_start:transform_info.crop_y_end,
            transform_info.crop_z_start:transform_info.crop_z_end,
        ] = cropped
        return restored

    elif tensor.ndim == 4:
        cropped = tensor[:, x0:x1, y0:y1, z0:z1]
        restored = torch.zeros(
            (tensor.shape[0], *transform_info.original_shape),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        restored[
            :,
            transform_info.crop_x_start:transform_info.crop_x_end,
            transform_info.crop_y_start:transform_info.crop_y_end,
            transform_info.crop_z_start:transform_info.crop_z_end,
        ] = cropped
        return restored

    elif tensor.ndim == 5:
        cropped = tensor[:, :, x0:x1, y0:y1, z0:z1]
        restored = torch.zeros(
            (tensor.shape[0], tensor.shape[1], *transform_info.original_shape),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        restored[
            :,
            :,
            transform_info.crop_x_start:transform_info.crop_x_end,
            transform_info.crop_y_start:transform_info.crop_y_end,
            transform_info.crop_z_start:transform_info.crop_z_end,
        ] = cropped
        return restored

    else:
        raise ValueError(f"Unsupported ndim={tensor.ndim}")


# =========================================================
# IO / preprocessing
# =========================================================

def load_nifti(path: str, dtype=np.float32) -> np.ndarray:
    img = nib.load(path)
    data = img.get_fdata().astype(dtype)
    if data.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI, got shape={data.shape}, file={path}")
    return data, img.affine, img.header


def minmax_normalize(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    vmin = float(arr.min())
    vmax = float(arr.max())
    if vmax - vmin < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - vmin) / (vmax - vmin + eps)).astype(np.float32)


def read_acqparams(acqparams_path: str, line_idx: int = 0):
    rows = np.loadtxt(acqparams_path, dtype=np.float32)
    if rows.ndim == 1:
        rows = rows[None, :]
    if line_idx >= len(rows):
        raise IndexError(f"line_idx={line_idx} out of range for {acqparams_path}")

    row = rows[line_idx]
    pe_vec = row[:3].astype(np.float32)

    pe_axis = int(np.argmax(np.abs(pe_vec)))
    pe_sign = float(np.sign(pe_vec[pe_axis])) if pe_vec[pe_axis] != 0 else 1.0
    readout_time = float(row[3]) if row.shape[0] > 3 else 0.0

    return pe_vec, pe_axis, pe_sign, readout_time


def _safe_slice_index(z: int, depth: int, mode: str = "replicate") -> int:
    if mode == "replicate":
        return min(max(z, 0), depth - 1)
    if mode == "reflect":
        if depth <= 1:
            return 0
        if z < 0:
            return 1
        if z >= depth:
            return depth - 2
        return z
    raise ValueError(f"Unknown boundary mode: {mode}")


def make_2p5d_stack(
    arr: np.ndarray,
    z: int,
    offsets: Tuple[int, int, int] = (-1, 0, 1),
    boundary_mode: str = "replicate",
) -> np.ndarray:
    """
    Convert a 3D volume [H, W, Z] to a 2.5D slice stack [C, H, W].
    Default channels are [z-1, z, z+1].
    """
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array [H,W,Z], got shape={arr.shape}")

    depth = arr.shape[2]
    slices = []
    for offset in offsets:
        zi = _safe_slice_index(z + offset, depth, mode=boundary_mode)
        slices.append(arr[:, :, zi])

    return np.stack(slices, axis=0).astype(np.float32)


def make_center_slice(arr: np.ndarray, z: int) -> np.ndarray:
    """
    Convert a 3D volume [H, W, Z] to center slice [1, H, W].
    """
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array [H,W,Z], got shape={arr.shape}")

    return np.expand_dims(arr[:, :, z], axis=0).astype(np.float32)


# =========================================================
# Scan subject folders
# =========================================================

def scan_subjects_from_root(
    root_dir: str,
    filenames: Optional[Dict[str, str]] = None,
    acqparams_line_idx: int = 0,
    strict: bool = True,
) -> List[Dict[str, Any]]:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Root dir not found: {root_dir}")

    default_filenames = {
        "b0_dist": "b0.nii.gz",
        "t1": "T1_brain.nii.gz",
        "vdm_gt": "VDM.nii.gz",
        "b0_corr_gt": "b0_corrected.nii.gz",
        "mask": "brain_mask.nii.gz",
        "acqparams": "acqparams.txt",
    }
    if filenames is not None:
        default_filenames.update(filenames)

    samples = []
    subject_dirs = sorted([p for p in root.iterdir() if p.is_dir()])

    if len(subject_dirs) == 0:
        raise RuntimeError(f"No subject folders found under: {root_dir}")

    for subj_dir in subject_dirs:
        subject_id = subj_dir.name
        paths = {k: subj_dir / v for k, v in default_filenames.items()}
        missing = [k for k, p in paths.items() if not p.exists()]

        if missing:
            msg = f"[Missing files] subject={subject_id}, missing={missing}"
            if strict:
                raise FileNotFoundError(msg)
            else:
                print(msg)
                continue

        pe_vec, pe_axis, pe_sign, readout_time = read_acqparams(
            str(paths["acqparams"]),
            line_idx=acqparams_line_idx,
        )

        samples.append({
            "subject_id": subject_id,
            "b0_dist": str(paths["b0_dist"]),
            "t1": str(paths["t1"]),
            "vdm_gt": str(paths["vdm_gt"]),
            "b0_corr_gt": str(paths["b0_corr_gt"]),
            "mask": str(paths["mask"]),
            "acqparams_path": str(paths["acqparams"]),
            "subject_dir": str(subj_dir),
            "pe_vec": pe_vec.tolist(),
            "pe_axis": int(pe_axis),
            "pe_sign": float(pe_sign),
            "trt": float(readout_time),
        })

    return samples


# =========================================================
# Dataset
# =========================================================

class DistortionCorrectionDataset(Dataset):
    """
    2.5D dataset with full subject preloading.

    This version is optimized for speed:
        1) all subjects are loaded during Dataset initialization;
        2) each subject is center-cropped / padded once to target_shape;
        3) __getitem__ only extracts 2.5D slices from memory;
        4) slice-level augmentation is still applied on-the-fly.

    Each sample corresponds to one center slice z.

    Model inputs:
        b0_input: [3, H, W] = [z-1, z, z+1]
        t1_input: [3, H, W] = [z-1, z, z+1]

    Supervision:
        vdm_gt: [1, H, W] = center slice z
        b0_corr_gt: [1, H, W] = center slice z
        mask: [1, H, W] = center slice z

    Important:
        Use num_workers=0 first. With num_workers>0, every worker may hold
        its own copy of all preloaded data, which can multiply memory usage.
    """

    def __init__(
        self,
        root_dir: str,
        mode: str = "train",
        target_shape: Tuple[int, int, int] = TARGET_SHAPE,
        filenames: Optional[Dict[str, str]] = None,
        acqparams_line_idx: int = 0,
        strict: bool = True,
        enable_augmentation: bool = True,
        random_seed: Optional[int] = None,
        slice_offsets: Tuple[int, int, int] = (-1, 0, 1),
        boundary_mode: str = "replicate",
        slice_aug_probability: float = 0.5,
        translation_pixels: int = 5,
        crop_scale_range: Tuple[float, float] = (0.5, 0.9),
        gaussian_noise_sigma: float = 0.05,
        subject_cache_size: int = 0,
        preload_all: bool = True,
        preload_to_target_shape: bool = True,
    ) -> None:
        if mode not in {"train", "test"}:
            raise ValueError(f"mode must be one of ['train', 'test'], got {mode}")

        if len(slice_offsets) != 3:
            raise ValueError(f"slice_offsets should contain 3 offsets, got {slice_offsets}")

        self.root_dir = root_dir
        self.mode = mode
        self.target_shape = tuple(target_shape)
        self.enable_augmentation = enable_augmentation
        self.rng = np.random.default_rng(random_seed)

        self.slice_offsets = slice_offsets
        self.boundary_mode = boundary_mode
        self.subject_cache_size = int(subject_cache_size)  # kept for API compatibility
        self._subject_cache: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()

        self.preload_all = bool(preload_all)
        self.preload_to_target_shape = bool(preload_to_target_shape)
        if not self.preload_all:
            raise ValueError(
                "This dataloader version is intended for preload_all=True. "
                "Use dataLoader_2p5D_cached.py for lazy per-worker caching."
            )
        if not self.preload_to_target_shape:
            raise ValueError(
                "This dataloader version is intended for preload_to_target_shape=True."
            )

        self.slice_augmentor = SliceAugmentor(
            p=slice_aug_probability,
            translation_pixels=translation_pixels,
            crop_scale_range=crop_scale_range,
            gaussian_noise_sigma=gaussian_noise_sigma,
        )

        self.samples = scan_subjects_from_root(
            root_dir=root_dir,
            filenames=filenames,
            acqparams_line_idx=acqparams_line_idx,
            strict=strict,
        )

        # Load every subject once and center crop/pad to target_shape.
        self.subject_data_list: List[Dict[str, Any]] = []
        for subject_idx in range(len(self.samples)):
            self.subject_data_list.append(self._load_and_preprocess_subject(subject_idx))

        self.index_map: List[Tuple[int, int]] = []
        depth = int(self.target_shape[2])
        for subject_idx in range(len(self.samples)):
            for z_idx in range(depth):
                self.index_map.append((subject_idx, z_idx))

    def __len__(self) -> int:
        return len(self.index_map)

    def _load_and_preprocess_subject(self, subject_idx: int) -> Dict[str, Any]:
        """
        Load one subject, normalize b0/T1, binarize mask, and center crop/pad
        all volumes to self.target_shape. This is called once during __init__.
        """
        s = self.samples[subject_idx]

        b0_dist_raw, affine, header = load_nifti(s["b0_dist"])
        t1_raw, _, _ = load_nifti(s["t1"])
        vdm_gt, _, _ = load_nifti(s["vdm_gt"])
        b0_corr_gt, _, _ = load_nifti(s["b0_corr_gt"])
        mask, _, _ = load_nifti(s["mask"])

        if not (
            b0_dist_raw.shape == t1_raw.shape ==
            vdm_gt.shape == b0_corr_gt.shape == mask.shape
        ):
            raise ValueError(
                f"Shape mismatch in subject={s['subject_id']}: "
                f"b0={b0_dist_raw.shape}, t1_raw={t1_raw.shape}, "
                f"vdm={vdm_gt.shape}, b0corr={b0_corr_gt.shape}, mask={mask.shape}"
            )

        original_shape = tuple(b0_dist_raw.shape)

        # Fixed center crop/pad. No random 3D crop here; speed is the priority.
        transform_info = compute_spatial_transform(
            original_shape=original_shape,
            target_shape=self.target_shape,
            random_patch=False,
            random_pad_jitter=False,
            rng=self.rng,
        )

        # Normalize before crop/pad, consistent with the original dataloader.
        b0_input = minmax_normalize(b0_dist_raw)
        t1_input = minmax_normalize(t1_raw)
        mask = (mask > 0).astype(np.float32)

        subject_data = {
            "b0_dist_raw": crop_and_pad_array(b0_dist_raw, transform_info, pad_value=0.0),
            "t1_raw": crop_and_pad_array(t1_raw, transform_info, pad_value=0.0),
            "vdm_gt": crop_and_pad_array(vdm_gt, transform_info, pad_value=0.0),
            "b0_corr_gt": crop_and_pad_array(b0_corr_gt, transform_info, pad_value=0.0),
            "mask": crop_and_pad_array(mask, transform_info, pad_value=0.0),
            "b0_input": crop_and_pad_array(b0_input, transform_info, pad_value=0.0),
            "t1_input": crop_and_pad_array(t1_input, transform_info, pad_value=0.0),
            "affine": affine,
            "header": header,
            "original_shape": original_shape,
            "target_shape": self.target_shape,
            "transform_info": transform_info,
        }
        return subject_data

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        subject_idx, z_idx = self.index_map[idx]
        s = self.samples[subject_idx]
        subj = self.subject_data_list[subject_idx]

        # All arrays are already [target_H, target_W, target_Z] in memory.
        b0_input_2p5d = make_2p5d_stack(
            subj["b0_input"],
            z=z_idx,
            offsets=self.slice_offsets,
            boundary_mode=self.boundary_mode,
        )
        t1_input_2p5d = make_2p5d_stack(
            subj["t1_input"],
            z=z_idx,
            offsets=self.slice_offsets,
            boundary_mode=self.boundary_mode,
        )

        b0_dist_raw_center = make_center_slice(subj["b0_dist_raw"], z=z_idx)
        vdm_gt_center = make_center_slice(subj["vdm_gt"], z=z_idx)
        b0_corr_gt_center = make_center_slice(subj["b0_corr_gt"], z=z_idx)
        t1_raw_center = make_center_slice(subj["t1_raw"], z=z_idx)
        mask_center = make_center_slice(subj["mask"], z=z_idx)

        arrays = {
            "b0_input": b0_input_2p5d,
            "t1_input": t1_input_2p5d,
            "t1_raw": t1_raw_center,
            "b0_dist_raw": b0_dist_raw_center,
            "vdm_gt": vdm_gt_center,
            "b0_corr_gt": b0_corr_gt_center,
            "mask": mask_center,
        }

        aug_name = "none"
        is_train_aug = (self.mode == "train") and self.enable_augmentation
        if is_train_aug:
            # Only 2D / 2.5D slice augmentation remains on-the-fly.
            arrays, aug_name = self.slice_augmentor(arrays, self.rng)

        item = {
            "subject_id": s["subject_id"],
            "slice_idx": torch.tensor(z_idx, dtype=torch.long),

            "b0_dist_raw": torch.from_numpy(arrays["b0_dist_raw"]).float(),
            "t1_raw": torch.from_numpy(arrays["t1_raw"]).float(),

            "b0_input": torch.from_numpy(arrays["b0_input"]).float(),
            "t1_input": torch.from_numpy(arrays["t1_input"]).float(),

            "mask": torch.from_numpy(arrays["mask"]).float(),
            "mask_dil": torch.from_numpy(arrays["mask"]).float(),

            "vdm_gt": torch.from_numpy(arrays["vdm_gt"]).float(),
            "b0_corr_gt": torch.from_numpy(arrays["b0_corr_gt"]).float(),

            "pe_vec": torch.tensor(s["pe_vec"], dtype=torch.float32),
            "pe_axis": torch.tensor(s["pe_axis"], dtype=torch.long),
            "pe_sign": torch.tensor(s["pe_sign"], dtype=torch.float32),
            "trt": torch.tensor([s["trt"]], dtype=torch.float32),
            "original_shape": tuple(subj["original_shape"]),
            "target_shape": tuple(self.target_shape),
            "transform_info": subj["transform_info"].to_dict(),
            "subject_dir": s["subject_dir"],
            "acqparams_path": s["acqparams_path"],
            "mode": self.mode,
            "augmentation": aug_name,
        }
        return item

class PEAxisBatchSampler(Sampler):
    """
    Batch sampler that keeps every batch on one in-plane PE axis.

    Mixed AP/PA and LR/RL batches are invalid for the PE-aware cost volume
    because the recurrent update is constrained to one PE axis per forward.
    """

    def __init__(
        self,
        dataset: DistortionCorrectionDataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(int(seed))

        self.axis_to_indices: Dict[int, List[int]] = {}
        for dataset_idx, (subject_idx, _) in enumerate(dataset.index_map):
            axis = int(dataset.samples[subject_idx]["pe_axis"])
            self.axis_to_indices.setdefault(axis, []).append(dataset_idx)

        unsupported = sorted([axis for axis in self.axis_to_indices if axis not in (0, 1)])
        if unsupported:
            raise ValueError(f"Only in-plane pe_axis 0/1 are supported, got {unsupported}")

    def __iter__(self):
        batches = []
        for axis in sorted(self.axis_to_indices):
            indices = list(self.axis_to_indices[axis])
            if self.shuffle:
                order = torch.randperm(len(indices), generator=self.generator).tolist()
                indices = [indices[i] for i in order]

            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                if len(batch) == self.batch_size or (batch and not self.drop_last):
                    batches.append(batch)

        if self.shuffle and len(batches) > 1:
            order = torch.randperm(len(batches), generator=self.generator).tolist()
            batches = [batches[i] for i in order]

        for batch in batches:
            yield batch

    def __len__(self) -> int:
        total = 0
        for indices in self.axis_to_indices.values():
            full = len(indices) // self.batch_size
            remainder = len(indices) % self.batch_size
            total += full
            if remainder and not self.drop_last:
                total += 1
        return total


# =========================================================
# Build loaders
# =========================================================

def build_train_loader(
    train_root: str,
    batch_size: int = 1,
    num_workers: int = 0,
    pin_memory: bool = True,
    target_shape: Tuple[int, int, int] = TARGET_SHAPE,
    filenames: Optional[Dict[str, str]] = None,
    acqparams_line_idx: int = 0,
    strict: bool = True,
    enable_augmentation: bool = True,
    random_seed: Optional[int] = None,
    slice_offsets: Tuple[int, int, int] = (-1, 0, 1),
    boundary_mode: str = "replicate",
    slice_aug_probability: float = 0.5,
    translation_pixels: int = 5,
    crop_scale_range: Tuple[float, float] = (0.5, 0.9),
    gaussian_noise_sigma: float = 0.05,
    subject_cache_size: int = 0,
    preload_all: bool = True,
    preload_to_target_shape: bool = True,
) -> DataLoader:
    dataset = DistortionCorrectionDataset(
        root_dir=train_root,
        mode="train",
        target_shape=target_shape,
        filenames=filenames,
        acqparams_line_idx=acqparams_line_idx,
        strict=strict,
        enable_augmentation=enable_augmentation,
        random_seed=random_seed,
        slice_offsets=slice_offsets,
        boundary_mode=boundary_mode,
        slice_aug_probability=slice_aug_probability,
        translation_pixels=translation_pixels,
        crop_scale_range=crop_scale_range,
        gaussian_noise_sigma=gaussian_noise_sigma,
        subject_cache_size=subject_cache_size,
        preload_all=preload_all,
        preload_to_target_shape=preload_to_target_shape,
    )
    batch_sampler = PEAxisBatchSampler(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        seed=random_seed,
    )
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def build_test_loader(
    data_root: str,
    batch_size: int = 1,
    num_workers: int = 0,
    pin_memory: bool = True,
    target_shape: Tuple[int, int, int] = TARGET_SHAPE,
    filenames: Optional[Dict[str, str]] = None,
    acqparams_line_idx: int = 0,
    strict: bool = True,
    slice_offsets: Tuple[int, int, int] = (-1, 0, 1),
    boundary_mode: str = "replicate",
    subject_cache_size: int = 0,
    preload_all: bool = True,
    preload_to_target_shape: bool = True,
) -> DataLoader:
    dataset = DistortionCorrectionDataset(
        root_dir=data_root,
        mode="test",
        target_shape=target_shape,
        filenames=filenames,
        acqparams_line_idx=acqparams_line_idx,
        strict=strict,
        enable_augmentation=False,
        random_seed=None,
        slice_offsets=slice_offsets,
        boundary_mode=boundary_mode,
        subject_cache_size=subject_cache_size,
        preload_all=preload_all,
        preload_to_target_shape=preload_to_target_shape,
    )
    batch_sampler = PEAxisBatchSampler(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        seed=None,
    )
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


# =========================================================
# Example
# =========================================================

if __name__ == "__main__":
    train_loader = build_train_loader(
        train_root="./data/train",
        batch_size=32,
        num_workers=0,
        enable_augmentation=True,
        random_seed=42,
        pin_memory=False,
    )

    val_loader = build_test_loader(
        data_root="./data/val",
        batch_size=1,
        num_workers=0,
        pin_memory=False,
    )

    test_loader = build_test_loader(
        data_root="./data/test",
        batch_size=1,
        num_workers=0,
        pin_memory=False,
    )

    print("train batches:", len(train_loader))
    print("val batches:", len(val_loader))
    print("test batches:", len(test_loader))

    batch = next(iter(train_loader))
    print("mode:", batch["mode"])
    print("subject_id:", batch["subject_id"])
    print("slice_idx:", batch["slice_idx"])
    print("augmentation:", batch["augmentation"])
    print("b0_dist_raw:", batch["b0_dist_raw"].shape)
    print("b0_input:", batch["b0_input"].shape) # H = x, W = y
    print("t1_input:", batch["t1_input"].shape)
    print("vdm_gt:", batch["vdm_gt"].shape)
    print("mask:", batch["mask"].shape)
    print("pe_vec:", batch["pe_vec"].shape)

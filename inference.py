from __future__ import annotations

import argparse
import inspect
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model import PERAFT, PERAFTConfig
from dataLoader import (
    TARGET_SHAPE,
    compute_spatial_transform,
    crop_and_pad_array,
    make_2p5d_stack,
    make_center_slice,
    minmax_normalize,
    read_acqparams,
    restore_to_original_shape,
)
from loss import generate_corrected_b0_from_vdm


try:
    from torch.cuda.amp import autocast
except Exception:
    class autocast:  # type: ignore
        def __init__(self, enabled: bool = False):
            self.enabled = enabled
        def __enter__(self):
            return None
        def __exit__(self, *args):
            return False


# -----------------------------------------------------------------------------
# Inference dataset
# -----------------------------------------------------------------------------

class Subject2p5DInferenceDataset(Dataset):
    """
    Slice-level 2.5D inference dataset.

    Expected input structure:

        input_root/
            subject_001/
                b0.nii.gz
                T1.nii.gz
                brain_mask.nii.gz        # optional, all-ones mask is used if missing
                acqparams.txt
            subject_002/
                ...

    A single subject directory can also be passed as --input_path.
    """

    def __init__(
        self,
        input_path: str,
        target_shape: Tuple[int, int, int] = TARGET_SHAPE,
        b0_name: str = "b0.nii.gz",
        t1_name: str = "T1.nii.gz",
        mask_name: str = "brain_mask.nii.gz",
        acqparams_name: str = "acqparams.txt",
        acqparams_line_idx: int = 0,
        slice_offsets: Tuple[int, int, int] = (-1, 0, 1),
        boundary_mode: str = "replicate",
    ) -> None:
        self.input_path = Path(input_path)
        self.target_shape = tuple(target_shape)
        self.slice_offsets = tuple(slice_offsets)
        self.boundary_mode = boundary_mode

        if not self.input_path.exists():
            raise FileNotFoundError(f"Input path does not exist: {self.input_path}")

        subject_dirs = self._find_subject_dirs(
            self.input_path,
            b0_name=b0_name,
            t1_name=t1_name,
            acqparams_name=acqparams_name,
        )
        if len(subject_dirs) == 0:
            raise RuntimeError(
                f"No valid subjects found under {self.input_path}. "
                f"Each subject needs {b0_name}, {t1_name}, and {acqparams_name}."
            )

        self.subjects: List[Dict[str, Any]] = []
        self.index_map: List[Tuple[int, int]] = []

        for subject_idx, subject_dir in enumerate(subject_dirs):
            subject_id = subject_dir.name
            b0_path = subject_dir / b0_name
            t1_path = subject_dir / t1_name
            mask_path = subject_dir / mask_name
            acqparams_path = subject_dir / acqparams_name

            b0_img = nib.load(str(b0_path))
            t1_img = nib.load(str(t1_path))
            b0_raw = b0_img.get_fdata().astype(np.float32)
            t1_raw = t1_img.get_fdata().astype(np.float32)

            if b0_raw.ndim != 3 or t1_raw.ndim != 3:
                raise ValueError(f"Subject {subject_id}: b0 and T1 must be 3D volumes.")
            if b0_raw.shape != t1_raw.shape:
                raise ValueError(
                    f"Subject {subject_id}: shape mismatch, "
                    f"b0={b0_raw.shape}, T1={t1_raw.shape}"
                )

            if mask_path.exists():
                mask_raw = nib.load(str(mask_path)).get_fdata().astype(np.float32)
                if mask_raw.shape != b0_raw.shape:
                    raise ValueError(
                        f"Subject {subject_id}: mask shape {mask_raw.shape} "
                        f"does not match b0 shape {b0_raw.shape}"
                    )
                mask_raw = (mask_raw > 0).astype(np.float32)
            else:
                logging.warning(f"Subject {subject_id}: mask not found, using all-ones mask.")
                mask_raw = np.ones_like(b0_raw, dtype=np.float32)

            _, pe_axis, pe_sign, readout_time = read_acqparams(
                str(acqparams_path), line_idx=acqparams_line_idx
            )
            if int(pe_axis) not in (0, 1):
                raise ValueError(
                    f"Subject {subject_id}: only in-plane pe_axis 0/1 is supported, got {pe_axis}"
                )

            transform_info = compute_spatial_transform(
                original_shape=tuple(b0_raw.shape),
                target_shape=self.target_shape,
                random_patch=False,
                random_pad_jitter=False,
            )

            b0_input = minmax_normalize(b0_raw)
            t1_input = minmax_normalize(t1_raw)

            b0_raw_t = crop_and_pad_array(b0_raw, transform_info, pad_value=0.0)
            b0_input_t = crop_and_pad_array(b0_input, transform_info, pad_value=0.0)
            t1_input_t = crop_and_pad_array(t1_input, transform_info, pad_value=0.0)
            mask_t = crop_and_pad_array(mask_raw, transform_info, pad_value=0.0)

            self.subjects.append(
                {
                    "subject_id": subject_id,
                    "subject_dir": str(subject_dir),
                    "b0_path": str(b0_path),
                    "t1_path": str(t1_path),
                    "mask_path": str(mask_path) if mask_path.exists() else None,
                    "acqparams_path": str(acqparams_path),
                    "affine": b0_img.affine,
                    "header": b0_img.header.copy(),
                    "original_shape": tuple(b0_raw.shape),
                    "transform_info": transform_info,
                    "pe_axis": int(pe_axis),
                    "pe_sign": float(pe_sign),
                    "trt": float(readout_time),
                    "b0_raw_t": b0_raw_t,
                    "b0_input_t": b0_input_t,
                    "t1_input_t": t1_input_t,
                    "mask_t": mask_t,
                }
            )

            depth = int(self.target_shape[2])
            for z_idx in range(depth):
                self.index_map.append((subject_idx, z_idx))

    @staticmethod
    def _find_subject_dirs(
        input_path: Path,
        b0_name: str,
        t1_name: str,
        acqparams_name: str,
    ) -> List[Path]:
        # input_path itself is a subject directory
        if (input_path / b0_name).exists() and (input_path / t1_name).exists() and (input_path / acqparams_name).exists():
            return [input_path]

        # input_path is a root containing subject directories
        dirs = []
        for p in sorted(input_path.iterdir()):
            if not p.is_dir():
                continue
            if (p / b0_name).exists() and (p / t1_name).exists() and (p / acqparams_name).exists():
                dirs.append(p)
        return dirs

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        subject_idx, z_idx = self.index_map[idx]
        s = self.subjects[subject_idx]

        b0_input = make_2p5d_stack(
            s["b0_input_t"], z=z_idx, offsets=self.slice_offsets, boundary_mode=self.boundary_mode
        )
        t1_input = make_2p5d_stack(
            s["t1_input_t"], z=z_idx, offsets=self.slice_offsets, boundary_mode=self.boundary_mode
        )
        b0_dist_raw = make_center_slice(s["b0_raw_t"], z=z_idx)
        mask = make_center_slice(s["mask_t"], z=z_idx)

        return {
            "subject_idx": torch.tensor(subject_idx, dtype=torch.long),
            "slice_idx": torch.tensor(z_idx, dtype=torch.long),
            "subject_id": s["subject_id"],
            "b0_input": torch.from_numpy(b0_input).float(),
            "t1_input": torch.from_numpy(t1_input).float(),
            "b0_dist_raw": torch.from_numpy(b0_dist_raw).float(),
            "mask": torch.from_numpy(mask).float(),
            "pe_axis": torch.tensor(s["pe_axis"], dtype=torch.long),
            "pe_sign": torch.tensor(s["pe_sign"], dtype=torch.float32),
        }


# -----------------------------------------------------------------------------
# Model / checkpoint helpers
# -----------------------------------------------------------------------------

def build_model(args) -> nn.Module:
    config = PERAFTConfig(
        hidden_dim=args.hidden_dim,
        corr_levels=args.corr_levels,
        corr_radius=args.corr_radius,
        n_downsample=args.n_downsample,
        n_gru_layers=args.n_gru_layers,
        context_norm=args.context_norm,
        slow_fast_gru=args.slow_fast_gru,
        mixed_precision=args.mixed_precision,
        max_disp=args.max_disp_model,
    )
    return PERAFT(config)


def load_model_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device, strict: bool = True) -> None:
    # The public release contains tensors only. Load on CPU first to avoid
    # allocating a second model-sized copy on the GPU.
    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = True
    checkpoint = torch.load(checkpoint_path, **load_kwargs)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint

    cleaned = {}
    for k, v in state_dict.items():
        cleaned[k.replace("module.", "", 1) if k.startswith("module.") else k] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=strict)
    if not strict:
        if missing:
            logging.warning(f"Missing checkpoint keys: {missing}")
        if unexpected:
            logging.warning(f"Unexpected checkpoint keys: {unexpected}")


def choose_device(args) -> torch.device:
    if args.cpu:
        raise RuntimeError("CPU inference is not supported by the corr_sampler CUDA extension.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and your PyTorch CUDA installation.")
    try:
        import corr_sampler
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import corr_sampler. Build it in this Python environment with "
            "'python -m pip install --no-build-isolation ./sampler'."
        ) from exc

    if args.gpu is not None:
        torch.cuda.set_device(int(args.gpu))
        return torch.device(f"cuda:{int(args.gpu)}")

    return torch.device("cuda")


# -----------------------------------------------------------------------------
# Inference
# -----------------------------------------------------------------------------

@torch.no_grad()
def run_inference(args) -> None:
    device = choose_device(args)
    logging.info(f"Using device: {device}")

    dataset = Subject2p5DInferenceDataset(
        input_path=args.input_path,
        target_shape=tuple(args.target_shape),
        b0_name=args.b0_name,
        t1_name=args.t1_name,
        mask_name=args.mask_name,
        acqparams_name=args.acqparams_name,
        acqparams_line_idx=args.acqparams_line_idx,
        slice_offsets=tuple(args.slice_offsets),
        boundary_mode=args.boundary_mode,
    )

    # Batch size defaults to 1 because the model expects each batch to have one PE axis.
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )

    model = build_model(args)
    load_model_checkpoint(model, args.checkpoint, device=device, strict=args.strict_load)
    model.to(device)
    model.eval()
    if hasattr(model, "freeze_bn"):
        model.freeze_bn()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_shape = tuple(args.target_shape)
    predictions: List[Dict[str, np.ndarray]] = []
    for s in dataset.subjects:
        predictions.append(
            {
                "vdm": np.zeros(target_shape, dtype=np.float32),
                "b0_corrected": np.zeros(target_shape, dtype=np.float32),
                "mask": np.zeros(target_shape, dtype=np.float32),
            }
        )

    for batch in tqdm(loader, desc="inference"):
        b0_input = batch["b0_input"].to(device, non_blocking=True)
        t1_input = batch["t1_input"].to(device, non_blocking=True)
        b0_dist_raw = batch["b0_dist_raw"].to(device, non_blocking=True)
        pe_axis = batch["pe_axis"].to(device, non_blocking=True)
        pe_sign = batch["pe_sign"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        with autocast(enabled=args.mixed_precision and device.type == "cuda"):
            _, vdm_pred = model(
                b0_input=b0_input,
                t1_input=t1_input,
                pe_axis=pe_axis,
                pe_sign=pe_sign,
                iters=args.iters,
                test_mode=True,
            )

        # Generate corrected b0 for the same center slice.
        b0_corrected, _, _ = generate_corrected_b0_from_vdm(
            b0_distorted=b0_dist_raw.float(),
            vdm=vdm_pred.float(),
            pe_axis=pe_axis,
            pe_sign=pe_sign.float(),
            apply_jacobian=args.apply_jacobian,
            sample_direction=args.sample_direction,
        )

        vdm_np = vdm_pred.detach().float().cpu().numpy()[:, 0]
        b0_corr_np = b0_corrected.detach().float().cpu().numpy()[:, 0]
        mask_np = mask.detach().float().cpu().numpy()[:, 0]
        subject_indices = batch["subject_idx"].cpu().numpy().astype(int)
        slice_indices = batch["slice_idx"].cpu().numpy().astype(int)

        for bi, (subject_idx, z_idx) in enumerate(zip(subject_indices, slice_indices)):
            predictions[subject_idx]["vdm"][:, :, z_idx] = vdm_np[bi]
            predictions[subject_idx]["b0_corrected"][:, :, z_idx] = b0_corr_np[bi]
            predictions[subject_idx]["mask"][:, :, z_idx] = mask_np[bi]

    for subject_idx, subject in enumerate(dataset.subjects):
        subject_id = subject["subject_id"]
        subject_out = out_dir / subject_id
        subject_out.mkdir(parents=True, exist_ok=True)

        transform_info = subject["transform_info"]
        affine = subject["affine"]
        header = subject["header"]

        pred_vdm = restore_to_original_shape(predictions[subject_idx]["vdm"], transform_info)
        pred_b0_corr = restore_to_original_shape(predictions[subject_idx]["b0_corrected"], transform_info)
        pred_mask = restore_to_original_shape(predictions[subject_idx]["mask"], transform_info)

        pred_vdm = np.nan_to_num(pred_vdm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        pred_b0_corr = np.nan_to_num(pred_b0_corr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        pred_mask = np.nan_to_num(pred_mask, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        # Optional: keep the corrected b0 inside the mask only.
        if args.mask_output:
            pred_vdm = pred_vdm * (pred_mask > 0.5)
            pred_b0_corr = pred_b0_corr * (pred_mask > 0.5)

        vdm_path = subject_out / "pred_vdm.nii.gz"
        b0_corr_path = subject_out / "pred_b0_corrected.nii.gz"

        nib.save(nib.Nifti1Image(pred_vdm, affine, header), str(vdm_path))
        nib.save(nib.Nifti1Image(pred_b0_corr, affine, header), str(b0_corr_path))

        logging.info(f"Saved subject={subject_id}")
        logging.info(f"  VDM:          {vdm_path}")
        logging.info(f"  corrected b0: {b0_corr_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="PE-RAFT 2.5D inference")

    parser.add_argument("--input_path", required=True, help="Subject directory or root directory containing subject folders.")
    parser.add_argument("--checkpoint", default=str(Path(__file__).resolve().parent / "weights" / "pe_raft_t1brain.pth"), help="Path to the released inference checkpoint.")
    parser.add_argument("--output_dir", default="inference_outputs", help="Directory for predicted NIfTI outputs.")

    parser.add_argument("--b0_name", default="b0.nii.gz")
    parser.add_argument("--t1_name", default="T1_brain.nii.gz")
    parser.add_argument("--mask_name", default="brain_mask.nii.gz")
    parser.add_argument("--acqparams_name", default="acqparams.txt")
    parser.add_argument("--acqparams_line_idx", type=int, default=0)

    parser.add_argument("--target_shape", type=int, nargs=3, default=list(TARGET_SHAPE))
    parser.add_argument("--slice_offsets", type=int, nargs=3, default=[-1, 0, 1])
    parser.add_argument("--boundary_mode", default="replicate", choices=["replicate", "reflect"])

    parser.add_argument("--batch_size", type=int, default=1, help="Use 1 unless you know batches have the same PE axis.")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--pin_memory", action="store_true")

    parser.add_argument("--gpu", type=int, default=None, help="GPU id to use. Omit to use default CUDA device.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--mixed_precision", action="store_true")
    parser.add_argument("--strict_load", action="store_true")

    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--sample_direction", type=float, default=1.0)
    parser.add_argument("--apply_jacobian", action="store_true", default=True)
    parser.add_argument("--no_apply_jacobian", dest="apply_jacobian", action="store_false")
    parser.add_argument("--mask_output", action="store_true", help="Zero outputs outside brain_mask.")

    # Must match the training model config.
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--corr_levels", type=int, default=4)
    parser.add_argument("--corr_radius", type=int, default=4)
    parser.add_argument("--n_downsample", type=int, default=2)
    parser.add_argument("--n_gru_layers", type=int, default=3)
    parser.add_argument("--context_norm", default="batch")
    parser.add_argument("--slow_fast_gru", action="store_true")
    parser.add_argument("--max_disp_model", type=float, default=18.0)

    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    )
    run_inference(parse_args())

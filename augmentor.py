from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, MutableMapping, Sequence, Tuple

import numpy as np


ArrayDict = MutableMapping[str, np.ndarray]


@dataclass
class SliceAugmentor:
    """
    On-the-fly 2D / 2.5D slice augmentation.

    Supported augmentations:
        1) integer translation up to +/- translation_pixels in H and W
        2) random square crop, then zero-padding back to original size
        3) additive Gaussian noise for model inputs only

    Expected array format:
        Every input array should be CHW, e.g.
            b0_input:      [3, H, W]
            t1_input:      [3, H, W]
            vdm_gt:        [1, H, W]
            b0_corr_gt:    [1, H, W]
            mask:          [1, H, W]
            b0_dist_raw:   [1, H, W]
    """

    p: float = 0.5
    translation_pixels: int = 5
    crop_scale_range: Tuple[float, float] = (0.5, 0.9)
    gaussian_noise_sigma: float = 0.05
    aug_names: Tuple[str, ...] = ("translate", "square_crop", "gaussian_noise")
    input_keys: Tuple[str, ...] = ("b0_input", "t1_input")
    spatial_keys: Tuple[str, ...] = (
        "b0_input",
        "t1_input",
        "b0_dist_raw",
        "vdm_gt",
        "b0_corr_gt",
        "mask",
    )
    noise_clip: bool = True
    pad_value: float = 0.0

    def __call__(
        self,
        arrays: Mapping[str, np.ndarray],
        rng: np.random.Generator,
    ) -> Tuple[Dict[str, np.ndarray], str]:
        """
        Apply one random augmentation with probability self.p.

        Args:
            arrays: Dict of CHW numpy arrays.
            rng: np.random.Generator controlled by the dataset.

        Returns:
            augmented_arrays, augmentation_name
        """
        out: Dict[str, np.ndarray] = {
            key: value.astype(np.float32, copy=True)
            for key, value in arrays.items()
        }

        if float(rng.random()) >= self.p:
            return out, "none"

        aug_name = str(rng.choice(self.aug_names))

        if aug_name == "translate":
            shift_h = randint_inclusive(rng, -self.translation_pixels, self.translation_pixels)
            shift_w = randint_inclusive(rng, -self.translation_pixels, self.translation_pixels)
            for key in self.spatial_keys:
                if key in out:
                    out[key] = translate_chw(out[key], shift_h, shift_w, pad_value=self.pad_value)

        elif aug_name == "square_crop":
            params = sample_square_crop_params(
                reference=next(iter(out.values())),
                rng=rng,
                crop_scale_range=self.crop_scale_range,
            )
            for key in self.spatial_keys:
                if key in out:
                    out[key] = square_crop_zero_pad_chw(
                        out[key],
                        params=params,
                        pad_value=self.pad_value,
                    )

        elif aug_name == "gaussian_noise":
            for key in self.input_keys:
                if key in out:
                    out[key] = add_gaussian_noise_chw(
                        out[key],
                        rng=rng,
                        sigma=self.gaussian_noise_sigma,
                        clip=self.noise_clip,
                    )

        else:
            raise RuntimeError(f"Unknown augmentation name: {aug_name}")

        return out, aug_name


def randint_inclusive(rng: np.random.Generator, low: int, high: int) -> int:
    return int(rng.integers(low, high + 1))


def _check_chw(arr: np.ndarray) -> None:
    if arr.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got shape={arr.shape}")


def translate_chw(
    arr: np.ndarray,
    shift_h: int,
    shift_w: int,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Integer translation for CHW arrays. Empty regions are zero-padded."""
    _check_chw(arr)

    out = np.full_like(arr, fill_value=pad_value, dtype=np.float32)
    _, h, w = arr.shape

    src_h0 = max(0, -shift_h)
    src_h1 = min(h, h - shift_h) if shift_h >= 0 else h
    dst_h0 = max(0, shift_h)
    dst_h1 = dst_h0 + max(0, src_h1 - src_h0)

    src_w0 = max(0, -shift_w)
    src_w1 = min(w, w - shift_w) if shift_w >= 0 else w
    dst_w0 = max(0, shift_w)
    dst_w1 = dst_w0 + max(0, src_w1 - src_w0)

    if dst_h1 > dst_h0 and dst_w1 > dst_w0:
        out[:, dst_h0:dst_h1, dst_w0:dst_w1] = arr[:, src_h0:src_h1, src_w0:src_w1]

    return out.astype(np.float32)


def sample_square_crop_params(
    reference: np.ndarray,
    rng: np.random.Generator,
    crop_scale_range: Tuple[float, float] = (0.5, 0.9),
) -> Dict[str, int]:
    """Sample one crop window so all aligned arrays can use exactly the same crop."""
    _check_chw(reference)

    _, h, w = reference.shape
    min_hw = min(h, w)
    scale = float(rng.uniform(*crop_scale_range))
    side = max(1, min(min_hw, int(round(scale * min_hw))))

    top = randint_inclusive(rng, 0, h - side)
    left = randint_inclusive(rng, 0, w - side)
    dst_top = (h - side) // 2
    dst_left = (w - side) // 2

    return {
        "top": top,
        "left": left,
        "side": side,
        "dst_top": dst_top,
        "dst_left": dst_left,
        "h": h,
        "w": w,
    }


def square_crop_zero_pad_chw(
    arr: np.ndarray,
    params: Dict[str, int],
    pad_value: float = 0.0,
) -> np.ndarray:
    """Apply square crop using pre-sampled params, then zero-pad back to CHW size."""
    _check_chw(arr)

    c, h, w = arr.shape
    if h != params["h"] or w != params["w"]:
        raise ValueError(
            f"Crop params expect H,W=({params['h']},{params['w']}), got ({h},{w})"
        )

    top = params["top"]
    left = params["left"]
    side = params["side"]
    dst_top = params["dst_top"]
    dst_left = params["dst_left"]

    cropped = arr[:, top:top + side, left:left + side]
    out = np.full((c, h, w), fill_value=pad_value, dtype=np.float32)
    out[:, dst_top:dst_top + side, dst_left:dst_left + side] = cropped

    return out.astype(np.float32)


def add_gaussian_noise_chw(
    arr: np.ndarray,
    rng: np.random.Generator,
    sigma: float = 0.05,
    clip: bool = True,
) -> np.ndarray:
    """Add Gaussian noise to normalized CHW model input arrays."""
    _check_chw(arr)

    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    out = arr.astype(np.float32, copy=False) + noise

    if clip:
        out = np.clip(out, 0.0, 1.0)

    return out.astype(np.float32)

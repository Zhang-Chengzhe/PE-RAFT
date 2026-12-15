from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple, Union

import torch
import torch.nn.functional as F


def _valid_vdm_mask(
    vdm_gt: torch.Tensor,
    valid: torch.Tensor,
    max_disp: float,
) -> torch.Tensor:
    if vdm_gt.ndim != 4 or vdm_gt.shape[1] != 1:
        raise ValueError(f"vdm_gt should be [B,1,H,W], got {tuple(vdm_gt.shape)}")
    if valid.ndim != 4 or valid.shape[1] != 1:
        raise ValueError(f"valid should be [B,1,H,W], got {tuple(valid.shape)}")
    if valid.shape != vdm_gt.shape:
        raise ValueError(f"valid shape {tuple(valid.shape)} does not match vdm_gt {tuple(vdm_gt.shape)}")

    return (valid >= 0.5) & torch.isfinite(vdm_gt) & (vdm_gt.abs() < max_disp)


def _sequence_weight(i: int, n_predictions: int, loss_gamma: float) -> float:
    if n_predictions <= 1:
        return 1.0
    adjusted_gamma = loss_gamma ** (15.0 / float(n_predictions - 1))
    return adjusted_gamma ** (n_predictions - i - 1)


def spatial_minmax_normalize(x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    spatial_dims = tuple(range(2, x.ndim))
    x_min = x.amin(dim=spatial_dims, keepdim=True)
    x_max = x.amax(dim=spatial_dims, keepdim=True)
    return (x - x_min) / (x_max - x_min + eps)


def weighted_mi_parzen_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight_mask: Optional[torch.Tensor] = None,
    num_bins: int = 32,
    sigma_ratio: float = 0.5,
    norm_mi: bool = False,
    norm_images: bool = True,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Differentiable Parzen-window MI loss adapted from EPINR.

    Returns negative MI/NMI so that minimizing this loss maximizes similarity.
    Supports PE-RAFT's 2D slice tensors [B,1,H,W].
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred and target should have same shape, got {tuple(pred.shape)} and {tuple(target.shape)}")
    if pred.ndim != 4 or pred.shape[1] != 1:
        raise ValueError(f"pred/target should be [B,1,H,W], got {tuple(pred.shape)}")
    if num_bins <= 1:
        raise ValueError(f"num_bins must be > 1, got {num_bins}")

    pred = pred.float()
    target = target.to(device=pred.device, dtype=pred.dtype)
    if norm_images:
        pred = spatial_minmax_normalize(pred, eps=eps)
        target = spatial_minmax_normalize(target, eps=eps)

    b, c, h, w = pred.shape
    n = h * w
    bin_centers = torch.linspace(0.0, 1.0, int(num_bins), device=pred.device, dtype=pred.dtype)
    sigma = (bin_centers[1] - bin_centers[0]) * float(sigma_ratio)
    sigma = sigma.clamp_min(eps)

    def parzen_probs(x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0.0, 1.0).reshape(b * c, n, 1)
        probs = torch.exp(-0.5 * ((x - bin_centers.view(1, 1, -1)) / sigma) ** 2)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(eps)
        return probs

    p_pred = parzen_probs(pred)
    p_target = parzen_probs(target)

    if weight_mask is not None:
        if weight_mask.shape != pred.shape:
            raise ValueError(
                f"weight_mask should match pred shape, got {tuple(weight_mask.shape)} and {tuple(pred.shape)}"
            )
        weights = weight_mask.to(device=pred.device, dtype=pred.dtype).reshape(b * c, n, 1)
        weights = weights / weights.amax(dim=1, keepdim=True).clamp_min(eps)
        p_pred = p_pred * weights

    p_joint = torch.bmm(p_pred.transpose(1, 2), p_target)
    p_joint = p_joint / p_joint.sum(dim=(1, 2), keepdim=True).clamp_min(eps)
    p_pred_marginal = p_joint.sum(dim=2)
    p_target_marginal = p_joint.sum(dim=1)

    h_pred = -(p_pred_marginal * p_pred_marginal.clamp_min(eps).log()).sum(dim=1)
    h_target = -(p_target_marginal * p_target_marginal.clamp_min(eps).log()).sum(dim=1)
    h_joint = -(p_joint * p_joint.clamp_min(eps).log()).sum(dim=(1, 2))

    if norm_mi:
        mi = (h_pred + h_target) / h_joint.clamp_min(eps)
    else:
        mi = h_pred + h_target - h_joint

    return -mi.mean()


def sequence_loss(
    vdm_preds: Iterable[torch.Tensor],
    vdm_gt: torch.Tensor,
    valid: torch.Tensor,
    loss_gamma: float = 0.9,
    max_disp: float = 700.0,
    loss_type: str = "l1",
    jac_fro_reg_weight: float = 0.0,
    bending_energy_reg_weight: float = 0.0,
    b0_t1_mi_weight: float = 0.0,
    b0_distorted: Optional[torch.Tensor] = None,
    t1_target: Optional[torch.Tensor] = None,
    pe_axis: Optional[Union[int, torch.Tensor]] = None,
    pe_sign: Optional[Union[float, torch.Tensor]] = None,
    b0_t1_mi_num_bins: int = 32,
    b0_t1_mi_sigma_ratio: float = 0.5,
    b0_t1_mi_norm_mi: bool = False,
    b0_t1_mi_norm_images: bool = True,
    b0_t1_mi_use_mask: bool = True,
    apply_jacobian: bool = True,
    sample_direction: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    RAFT-style sequence loss for VDM predictions, optionally augmented with
    EPINR-style deformation regularizers.

    Args:
        vdm_preds: recurrent predictions, each [B,1,H,W].
        vdm_gt: ground-truth VDM [B,1,H,W].
        valid: brain/valid mask [B,1,H,W].
        jac_fro_reg_weight: weight for squared Frobenius norm of the
            displacement Jacobian.
        bending_energy_reg_weight: weight for squared Frobenius norm of the
            displacement Hessian.
        b0_t1_mi_weight: weight for negative MI between VDM-corrected b0 and T1.

    Returns:
        loss tensor and scalar metrics. Later recurrent predictions receive
        larger weights, matching the RAFT training convention.
    """
    preds = list(vdm_preds)
    if not preds:
        raise ValueError("vdm_preds must contain at least one prediction")

    valid_bool = _valid_vdm_mask(vdm_gt, valid, max_disp=max_disp)
    valid_f = valid_bool.to(dtype=vdm_gt.dtype, device=vdm_gt.device)

    if valid_f.sum() < 1:
        zero = sum((p.sum() * 0.0) for p in preds)
        return zero, {
            "loss_total": 0.0,
            "loss_seq": 0.0,
            "loss_jac_fro": 0.0,
            "loss_bending": 0.0,
            "loss_b0_t1_mi": 0.0,
            "b0_t1_mi": 0.0,
            "jac_fro_reg": 0.0,
            "bending_energy_reg": 0.0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "1px": float("nan"),
            "3px": float("nan"),
            "5px": float("nan"),
            "valid_frac": 0.0,
        }

    total = vdm_gt.new_tensor(0.0)
    seq_total = vdm_gt.new_tensor(0.0)
    jac_fro_total = vdm_gt.new_tensor(0.0)
    bending_total = vdm_gt.new_tensor(0.0)
    b0_t1_mi_total = vdm_gt.new_tensor(0.0)
    n_predictions = len(preds)
    use_jac_fro = float(jac_fro_reg_weight) != 0.0
    use_bending = float(bending_energy_reg_weight) != 0.0
    use_b0_t1_mi = float(b0_t1_mi_weight) != 0.0
    if use_b0_t1_mi:
        missing = []
        if b0_distorted is None:
            missing.append("b0_distorted")
        if t1_target is None:
            missing.append("t1_target")
        if pe_axis is None:
            missing.append("pe_axis")
        if pe_sign is None:
            missing.append("pe_sign")
        if missing:
            raise ValueError(f"b0/T1 MI loss requires {missing}")

    for i, pred in enumerate(preds):
        if pred.shape != vdm_gt.shape:
            raise ValueError(
                f"Prediction {i} shape {tuple(pred.shape)} does not match GT {tuple(vdm_gt.shape)}"
            )
        if torch.isnan(pred).any() or torch.isinf(pred).any():
            raise FloatingPointError(f"Prediction {i} contains NaN or Inf")

        weight = _sequence_weight(i, n_predictions, loss_gamma)
        if loss_type == "l1":
            loss_map = (pred - vdm_gt).abs()
        elif loss_type == "smooth_l1":
            loss_map = F.smooth_l1_loss(pred, vdm_gt, reduction="none")
        else:
            raise ValueError(f"Unknown loss_type={loss_type}; expected 'l1' or 'smooth_l1'")

        seq_i = (loss_map * valid_f).sum() / valid_f.sum().clamp_min(1.0)
        seq_total = seq_total + weight * seq_i

        if use_jac_fro:
            jac_fro_total = jac_fro_total + weight * jac_fro_reg(pred)
        if use_bending:
            bending_total = bending_total + weight * bending_energy_reg(pred)
        if use_b0_t1_mi and i == n_predictions - 1:
            b0_corrected, _, _ = generate_corrected_b0_from_vdm(
                b0_distorted=b0_distorted.to(device=pred.device, dtype=pred.dtype),
                vdm=pred,
                pe_axis=pe_axis,
                pe_sign=pe_sign,
                apply_jacobian=apply_jacobian,
                sample_direction=sample_direction,
            )
            mi_mask = valid_f if b0_t1_mi_use_mask else None
            b0_t1_mi_total = weighted_mi_parzen_loss(
                b0_corrected,
                t1_target.to(device=pred.device, dtype=pred.dtype),
                weight_mask=mi_mask,
                num_bins=b0_t1_mi_num_bins,
                sigma_ratio=b0_t1_mi_sigma_ratio,
                norm_mi=b0_t1_mi_norm_mi,
                norm_images=b0_t1_mi_norm_images,
            )

    total = (
        seq_total
        + float(jac_fro_reg_weight) * jac_fro_total
        + float(bending_energy_reg_weight) * bending_total
        + float(b0_t1_mi_weight) * b0_t1_mi_total
    )

    final = preds[-1]
    with torch.no_grad():
        err = (final - vdm_gt).abs()
        err_valid = err[valid_bool]
        sq_valid = ((final - vdm_gt) ** 2)[valid_bool]
        final_jac_fro = jac_fro_reg(final)
        final_bending = bending_energy_reg(final)
        final_b0_t1_mi = -b0_t1_mi_total
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_seq": float(seq_total.detach().item()),
            "loss_jac_fro": float((float(jac_fro_reg_weight) * jac_fro_total).detach().item()),
            "loss_bending": float((float(bending_energy_reg_weight) * bending_total).detach().item()),
            "loss_b0_t1_mi": float((float(b0_t1_mi_weight) * b0_t1_mi_total).detach().item()),
            "b0_t1_mi": float(final_b0_t1_mi.detach().item()),
            "jac_fro_reg": float(final_jac_fro.detach().item()),
            "bending_energy_reg": float(final_bending.detach().item()),
            "mae": float(err_valid.mean().item()),
            "rmse": float(torch.sqrt(sq_valid.mean()).item()),
            "1px": float((err_valid < 1.0).float().mean().item()),
            "3px": float((err_valid < 3.0).float().mean().item()),
            "5px": float((err_valid < 5.0).float().mean().item()),
            "valid_frac": float(valid_f.mean().item()),
        }

    return total, metrics


def central_diff_2d(x: torch.Tensor, dim: int) -> torch.Tensor:
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"x should be [B,1,H,W], got {tuple(x.shape)}")

    dx = torch.zeros_like(x)
    if dim == 2:
        dx[:, :, 1:-1, :] = 0.5 * (x[:, :, 2:, :] - x[:, :, :-2, :])
        dx[:, :, 0, :] = x[:, :, 1, :] - x[:, :, 0, :]
        dx[:, :, -1, :] = x[:, :, -1, :] - x[:, :, -2, :]
    elif dim == 3:
        dx[:, :, :, 1:-1] = 0.5 * (x[:, :, :, 2:] - x[:, :, :, :-2])
        dx[:, :, :, 0] = x[:, :, :, 1] - x[:, :, :, 0]
        dx[:, :, :, -1] = x[:, :, :, -1] - x[:, :, :, -2]
    else:
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    return dx


def jac_fro_reg(vdm: torch.Tensor) -> torch.Tensor:
    """
    EPINR-style squared Frobenius norm of the displacement Jacobian.

    PE-RAFT predicts a scalar PE displacement VDM per 2D slice. The full 2D
    displacement vector has only one non-zero component, so ||J_u||_F^2 reduces
    to the squared spatial gradient magnitude of this scalar displacement field.
    """
    if vdm.ndim != 4 or vdm.shape[1] != 1:
        raise ValueError(f"vdm should be [B,1,H,W], got {tuple(vdm.shape)}")

    d_h = central_diff_2d(vdm, dim=2)
    d_w = central_diff_2d(vdm, dim=3)
    return (d_h.square() + d_w.square()).mean()


def bending_energy_reg(vdm: torch.Tensor) -> torch.Tensor:
    """
    EPINR-style bending energy using the squared Frobenius norm of the Hessian.

    For a 2D scalar displacement field u(h,w), this is
        mean(u_hh^2 + u_hw^2 + u_wh^2 + u_ww^2).
    The two mixed derivatives are kept as separate finite-difference estimates,
    matching the full Hessian Frobenius norm used by EPINR.
    """
    if vdm.ndim != 4 or vdm.shape[1] != 1:
        raise ValueError(f"vdm should be [B,1,H,W], got {tuple(vdm.shape)}")

    d_h = central_diff_2d(vdm, dim=2)
    d_w = central_diff_2d(vdm, dim=3)
    d_hh = central_diff_2d(d_h, dim=2)
    d_hw = central_diff_2d(d_h, dim=3)
    d_wh = central_diff_2d(d_w, dim=2)
    d_ww = central_diff_2d(d_w, dim=3)

    return (d_hh.square() + d_hw.square() + d_wh.square() + d_ww.square()).mean()


def generate_corrected_b0_from_vdm(
    b0_distorted: torch.Tensor,
    vdm: torch.Tensor,
    pe_axis: Union[int, torch.Tensor],
    pe_sign: Union[float, torch.Tensor] = 1.0,
    apply_jacobian: bool = True,
    sample_direction: float = 1.0,
    padding_mode: str = "border",
    mode: str = "bilinear",
    align_corners: bool = True,
    jacobian_min: float = 0.0,
    jacobian_max: float = 10.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Warp distorted b0 with a VDM to produce a corrected b0 center slice.

    pe_axis uses the same convention as dataLoader.py:
        0: in-plane tensor H direction, sampled through grid[..., 1]
        1: in-plane tensor W direction, sampled through grid[..., 0]
    """
    if b0_distorted.ndim != 4 or b0_distorted.shape[1] != 1:
        raise ValueError(f"b0_distorted should be [B,1,H,W], got {tuple(b0_distorted.shape)}")
    if vdm.ndim != 4 or vdm.shape[1] != 1:
        raise ValueError(f"vdm should be [B,1,H,W], got {tuple(vdm.shape)}")
    if b0_distorted.shape != vdm.shape:
        raise ValueError(
            f"b0_distorted and vdm should have same shape, got "
            f"{tuple(b0_distorted.shape)} and {tuple(vdm.shape)}"
        )

    b, _, h, w = b0_distorted.shape
    device = b0_distorted.device
    dtype = b0_distorted.dtype
    vdm = vdm.to(device=device, dtype=dtype)

    if torch.is_tensor(pe_axis):
        pe_axis_t = pe_axis.to(device=device).view(-1).long()
    else:
        pe_axis_t = torch.full((b,), int(pe_axis), device=device, dtype=torch.long)

    if torch.is_tensor(pe_sign):
        pe_sign_t = pe_sign.to(device=device, dtype=dtype).view(-1)
    else:
        pe_sign_t = torch.full((b,), float(pe_sign), device=device, dtype=dtype)

    if pe_axis_t.numel() == 1:
        pe_axis_t = pe_axis_t.expand(b)
    if pe_sign_t.numel() == 1:
        pe_sign_t = pe_sign_t.expand(b)
    if pe_axis_t.numel() != b or pe_sign_t.numel() != b:
        raise ValueError(
            f"pe_axis and pe_sign should have B elements or 1 element, got "
            f"{pe_axis_t.numel()} and {pe_sign_t.numel()}, B={b}"
        )

    pe_sign_t = torch.where(pe_sign_t == 0, torch.ones_like(pe_sign_t), pe_sign_t)
    displacement = vdm * pe_sign_t.view(b, 1, 1, 1)

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype),
        torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype),
        indexing="ij",
    )
    grid = torch.stack([xx, yy], dim=-1)[None].repeat(b, 1, 1, 1)
    jacobian = torch.ones((b, 1, h, w), device=device, dtype=dtype)

    for i in range(b):
        axis = int(pe_axis_t[i].item())
        if axis == 0:
            norm_factor = 2.0 / max(h - 1, 1)
            grid[i, :, :, 1] = grid[i, :, :, 1] + sample_direction * displacement[i, 0] * norm_factor
            jacobian[i:i + 1] = 1.0 + central_diff_2d(displacement[i:i + 1], dim=2)
        elif axis == 1:
            norm_factor = 2.0 / max(w - 1, 1)
            grid[i, :, :, 0] = grid[i, :, :, 0] + sample_direction * displacement[i, 0] * norm_factor
            jacobian[i:i + 1] = 1.0 + central_diff_2d(displacement[i:i + 1], dim=3)
        else:
            raise ValueError(f"Only in-plane pe_axis 0/1 are supported, got {axis}")

    b0_warped = F.grid_sample(
        b0_distorted,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )

    jacobian = torch.clamp(jacobian, min=jacobian_min, max=jacobian_max)
    if apply_jacobian:
        b0_corrected = b0_warped * jacobian
    else:
        b0_corrected = b0_warped

    return b0_corrected, jacobian, displacement

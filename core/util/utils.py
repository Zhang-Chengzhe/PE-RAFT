import torch
import torch.nn.functional as F
import numpy as np
from scipy import interpolate
from typing import Union, Tuple


class InputPadder:
    """ Pads images such that dimensions are divisible by 8 """
    def __init__(self, dims, mode='sintel', divis_by=8):
        self.ht, self.wd = dims[-2:]
        pad_ht = (((self.ht // divis_by) + 1) * divis_by - self.ht) % divis_by
        pad_wd = (((self.wd // divis_by) + 1) * divis_by - self.wd) % divis_by
        if mode == 'sintel':
            self._pad = [pad_wd//2, pad_wd - pad_wd//2, pad_ht//2, pad_ht - pad_ht//2]
        else:
            self._pad = [pad_wd//2, pad_wd - pad_wd//2, 0, pad_ht]

    def pad(self, *inputs):
        assert all((x.ndim == 4) for x in inputs)
        return [F.pad(x, self._pad, mode='replicate') for x in inputs]

    def unpad(self, x):
        assert x.ndim == 4
        ht, wd = x.shape[-2:]
        c = [self._pad[2], ht-self._pad[3], self._pad[0], wd-self._pad[1]]
        return x[..., c[0]:c[1], c[2]:c[3]]

def forward_interpolate(flow):
    flow = flow.detach().cpu().numpy()
    dx, dy = flow[0], flow[1]

    ht, wd = dx.shape
    x0, y0 = np.meshgrid(np.arange(wd), np.arange(ht))

    x1 = x0 + dx
    y1 = y0 + dy
    
    x1 = x1.reshape(-1)
    y1 = y1.reshape(-1)
    dx = dx.reshape(-1)
    dy = dy.reshape(-1)

    valid = (x1 > 0) & (x1 < wd) & (y1 > 0) & (y1 < ht)
    x1 = x1[valid]
    y1 = y1[valid]
    dx = dx[valid]
    dy = dy[valid]

    flow_x = interpolate.griddata(
        (x1, y1), dx, (x0, y0), method='nearest', fill_value=0)

    flow_y = interpolate.griddata(
        (x1, y1), dy, (x0, y0), method='nearest', fill_value=0)

    flow = np.stack([flow_x, flow_y], axis=0)
    return torch.from_numpy(flow).float()


def bilinear_sampler(img, coords, mode='bilinear', mask=False):
    H, W = img.shape[-2:]
    xgrid, ygrid = coords.split([1,1], dim=-1)
    xgrid = 2*xgrid/(W-1) - 1
    if H > 1:
        ygrid = 2*ygrid/(H-1) - 1

    grid = torch.cat([xgrid, ygrid], dim=-1)
    img = F.grid_sample(img, grid, align_corners=True)

    if mask:
        mask = (xgrid > -1) & (ygrid > -1) & (xgrid < 1) & (ygrid < 1)
        return img, mask.float()

    return img


def coords_grid(batch, ht, wd):
    coords = torch.meshgrid(torch.arange(ht), torch.arange(wd))
    coords = torch.stack(coords[::-1], dim=0).float()
    return coords[None].repeat(batch, 1, 1, 1)


def upflow8(flow, mode='bilinear'):
    new_size = (8 * flow.shape[2], 8 * flow.shape[3])
    return  8 * F.interpolate(flow, size=new_size, mode=mode, align_corners=True)

def gauss_blur(input, N=5, std=1):
    B, D, H, W = input.shape
    x, y = torch.meshgrid(torch.arange(N).float() - N//2, torch.arange(N).float() - N//2)
    unnormalized_gaussian = torch.exp(-(x.pow(2) + y.pow(2)) / (2 * std ** 2))
    weights = unnormalized_gaussian / unnormalized_gaussian.sum().clamp(min=1e-4)
    weights = weights.view(1,1,N,N).to(input)
    output = F.conv2d(input.reshape(B*D,1,H,W), weights, padding=N//2)
    return output.view(B, D, H, W)



import torch
import torch.nn.functional as F
from typing import Union, Tuple


def _as_batch_4d(x: torch.Tensor, name: str) -> Tuple[torch.Tensor, bool]:
    """
    Convert tensor to [B, C, H, W].
    Returns:
        tensor_4d, was_3d
    """
    if x.ndim == 2:
        # [H, W] -> [1, 1, H, W]
        return x[None, None], False
    if x.ndim == 3:
        # [C, H, W] -> [1, C, H, W]
        return x[None], True
    if x.ndim == 4:
        return x, False
    raise ValueError(f"{name} must be [H,W], [C,H,W], or [B,C,H,W], got {tuple(x.shape)}")


def _central_diff_2d(x: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Central finite difference for [B, 1, H, W].
    dim=2: derivative along H direction
    dim=3: derivative along W direction
    """
    if x.ndim != 4:
        raise ValueError(f"x must be [B,1,H,W], got {tuple(x.shape)}")

    dx = torch.zeros_like(x)

    if dim == 2:
        # H direction
        dx[:, :, 1:-1, :] = 0.5 * (x[:, :, 2:, :] - x[:, :, :-2, :])
        dx[:, :, 0, :] = x[:, :, 1, :] - x[:, :, 0, :]
        dx[:, :, -1, :] = x[:, :, -1, :] - x[:, :, -2, :]
    elif dim == 3:
        # W direction
        dx[:, :, :, 1:-1] = 0.5 * (x[:, :, :, 2:] - x[:, :, :, :-2])
        dx[:, :, :, 0] = x[:, :, :, 1] - x[:, :, :, 0]
        dx[:, :, :, -1] = x[:, :, :, -1] - x[:, :, :, -2]
    else:
        raise ValueError(f"dim must be 2 or 3, got {dim}")

    return dx


def generate_corrected_b0_from_vdm(
    b0_distorted: torch.Tensor,
    vdm: torch.Tensor,
    pe_axis: Union[int, torch.Tensor],
    pe_sign: Union[float, torch.Tensor] = 1.0,
    apply_jacobian: bool = True,
    padding_mode: str = "border",
    mode: str = "bilinear",
    align_corners: bool = True,
    displacement_scale: float = 1.0,
    sample_direction: float = 1.0,
    jacobian_min: float = 0.0,
    jacobian_max: float = 10.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate corrected b0 image from distorted b0 and VDM.

    Args:
        b0_distorted:
            Distorted b0 image.
            Shape can be [H,W], [C,H,W], or [B,C,H,W].

        vdm:
            VDM displacement field.
            Shape can be [H,W], [1,H,W], or [B,1,H,W].
            Unit should be pixel/voxel displacement along the PE direction.

        pe_axis:
            Phase encoding axis.
            0 means LR/RL direction, corresponding to tensor H axis.
            1 means AP/PA direction, corresponding to tensor W axis.

        pe_sign:
            Phase encoding sign from acqparams.
            Usually +1 or -1.
            The actual displacement applied to the image is:
                disp = vdm * pe_sign

        apply_jacobian:
            Whether to multiply the warped image by the Jacobian determinant.

        padding_mode:
            Padding mode for grid_sample. Usually "border" is safer for medical images.

        mode:
            Interpolation mode. Usually "bilinear".

        align_corners:
            Whether to use align_corners in grid_sample.

        displacement_scale:
            Optional scale factor for VDM. Use 1.0 if VDM is already in pixel units.

        sample_direction:
            Direction used when sampling the distorted image.
            Use +1.0 for grid = base + disp.
            Use -1.0 for grid = base - disp if your VDM convention is opposite.

        jacobian_min, jacobian_max:
            Clamp range for Jacobian determinant to avoid negative or exploding intensities.

    Returns:
        b0_corrected:
            Corrected b0 image, same shape as b0_distorted after batching.

        jacobian:
            Jacobian determinant, shape [B,1,H,W].

        displacement:
            Signed displacement field actually used, shape [B,1,H,W].
    """

    b0_4d, b0_was_3d = _as_batch_4d(b0_distorted, "b0_distorted")
    vdm_4d, _ = _as_batch_4d(vdm, "vdm")

    if vdm_4d.shape[1] != 1:
        raise ValueError(f"vdm must have one channel, got shape {tuple(vdm_4d.shape)}")

    if b0_4d.shape[0] != vdm_4d.shape[0]:
        if vdm_4d.shape[0] == 1:
            vdm_4d = vdm_4d.expand(b0_4d.shape[0], -1, -1, -1)
        else:
            raise ValueError(
                f"Batch size mismatch: b0 batch={b0_4d.shape[0]}, vdm batch={vdm_4d.shape[0]}"
            )

    B, C, H, W = b0_4d.shape

    if vdm_4d.shape[-2:] != (H, W):
        raise ValueError(
            f"Spatial size mismatch: b0 is {(H, W)}, vdm is {tuple(vdm_4d.shape[-2:])}"
        )

    device = b0_4d.device
    dtype = b0_4d.dtype

    vdm_4d = vdm_4d.to(device=device, dtype=dtype)

    if torch.is_tensor(pe_axis):
        pe_axis_t = pe_axis.to(device=device).view(-1).long()
    else:
        pe_axis_t = torch.full((B,), int(pe_axis), device=device, dtype=torch.long)

    if torch.is_tensor(pe_sign):
        pe_sign_t = pe_sign.to(device=device, dtype=dtype).view(-1)
    else:
        pe_sign_t = torch.full((B,), float(pe_sign), device=device, dtype=dtype)

    if pe_axis_t.numel() == 1:
        pe_axis_t = pe_axis_t.expand(B)
    if pe_sign_t.numel() == 1:
        pe_sign_t = pe_sign_t.expand(B)

    # Signed displacement in pixel units.
    # This is the physical displacement along the PE direction.
    displacement = vdm_4d * pe_sign_t.view(B, 1, 1, 1) * float(displacement_scale)

    # Base normalized grid.
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype),
        torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype),
        indexing="ij",
    )

    base_grid = torch.stack([xx, yy], dim=-1)  # [H, W, 2]
    grid = base_grid[None].repeat(B, 1, 1, 1)  # [B, H, W, 2]

    jacobian = torch.ones((B, 1, H, W), device=device, dtype=dtype)

    # Support mixed pe_axis in one batch, although your sampler normally prevents this.
    for b in range(B):
        axis = int(pe_axis_t[b].item())

        if axis == 0:
            # LR/RL: anatomical x direction.
            # In tensor [B,C,H,W], x corresponds to H.
            # In grid_sample, H direction is grid[..., 1].
            norm_factor = 2.0 / max(H - 1, 1)
            grid[b, :, :, 1] = grid[b, :, :, 1] + sample_direction * displacement[b, 0] * norm_factor

            # J = 1 + d(disp) / dx
            jacobian[b:b + 1] = 1.0 + _central_diff_2d(
                displacement[b:b + 1],
                dim=2,
            )

        elif axis == 1:
            # AP/PA: anatomical y direction.
            # In tensor [B,C,H,W], y corresponds to W.
            # In grid_sample, W direction is grid[..., 0].
            norm_factor = 2.0 / max(W - 1, 1)
            grid[b, :, :, 0] = grid[b, :, :, 0] + sample_direction * displacement[b, 0] * norm_factor

            # J = 1 + d(disp) / dy
            jacobian[b:b + 1] = 1.0 + _central_diff_2d(
                displacement[b:b + 1],
                dim=3,
            )

        else:
            raise ValueError(f"Only in-plane pe_axis 0/1 are supported, got pe_axis={axis}")

    b0_warped = F.grid_sample(
        b0_4d,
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
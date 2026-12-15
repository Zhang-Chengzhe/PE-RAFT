from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.corr import CorrBlockFast1D_H, CorrBlockFast1D_W
from core.extractor import BasicEncoder, MultiBasicEncoder
from core.update import BasicMultiUpdateBlock
from core.util.utils import coords_grid


try:
    autocast = torch.cuda.amp.autocast
except AttributeError:
    class autocast:  # type: ignore
        def __init__(self, enabled: bool = False):
            self.enabled = enabled

        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False


@dataclass
class PERAFTConfig:
    hidden_dim: int = 128
    corr_levels: int = 4
    corr_radius: int = 4
    n_downsample: int = 2
    n_gru_layers: int = 3
    context_norm: str = "batch"
    slow_fast_gru: bool = False
    mixed_precision: bool = False
    max_disp: Optional[float] = 18.0
    input_range: str = "zero_one"


class PERAFT(nn.Module):
    """
    PE-aware RAFT model for slice-level 2.5D EPI distortion correction.

    Inputs are normalized 2.5D b0/T1 stacks from dataLoader.py:
        b0_input: [B,3,H,W]
        t1_input: [B,3,H,W]

    The recurrent state remains a 2D flow field, but updates and outputs are
    constrained to the current phase-encoding axis. The final output is VDM:
        vdm_pred: [B,1,H,W]
    """

    def __init__(self, config: Optional[PERAFTConfig] = None, **kwargs):
        super().__init__()
        if config is None:
            config = PERAFTConfig(**kwargs)

        if config.n_gru_layers not in (1, 2, 3):
            raise ValueError(f"n_gru_layers must be 1, 2, or 3, got {config.n_gru_layers}")
        if config.n_downsample < 1:
            raise ValueError(f"n_downsample must be positive, got {config.n_downsample}")

        self.config = config
        hidden_dims = [int(config.hidden_dim)] * 3
        self.args = SimpleNamespace(
            corr_levels=int(config.corr_levels),
            corr_radius=int(config.corr_radius),
            n_downsample=int(config.n_downsample),
            n_gru_layers=int(config.n_gru_layers),
            context_norm=str(config.context_norm),
            slow_fast_gru=bool(config.slow_fast_gru),
            mixed_precision=bool(config.mixed_precision),
            hidden_dims=hidden_dims,
        )

        self.cnet = MultiBasicEncoder(
            output_dim=[hidden_dims, hidden_dims],
            norm_fn=self.args.context_norm,
            downsample=self.args.n_downsample,
        )
        self.fnet_b0 = BasicEncoder(
            output_dim=256,
            norm_fn="instance",
            downsample=self.args.n_downsample,
        )
        self.fnet_t1 = BasicEncoder(
            output_dim=256,
            norm_fn="instance",
            downsample=self.args.n_downsample,
        )
        self.update_block = BasicMultiUpdateBlock(self.args, hidden_dims=hidden_dims)
        self.context_zqr_convs = nn.ModuleList(
            [
                nn.Conv2d(hidden_dims[i], hidden_dims[i] * 3, kernel_size=3, padding=1)
                for i in range(self.args.n_gru_layers)
            ]
        )

    @property
    def max_disp(self) -> Optional[float]:
        return self.config.max_disp

    def freeze_bn(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    def _prepare_input(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"{name} should be [B,3,H,W], got {tuple(x.shape)}")
        x = x.contiguous()
        if self.config.input_range == "zero_one":
            return 2.0 * x - 1.0
        if self.config.input_range == "minus_one_one":
            return x
        raise ValueError(f"Unknown input_range={self.config.input_range}")

    def initialize_flow(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n, _, h, w = img.shape
        coords0 = coords_grid(n, h, w).to(img.device)
        coords1 = coords_grid(n, h, w).to(img.device)
        return coords0, coords1

    def upsample_flow(self, flow: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        factor = 2 ** self.args.n_downsample

        if mask is None:
            return factor * F.interpolate(
                flow,
                scale_factor=factor,
                mode="bilinear",
                align_corners=True,
            )

        n, d, h, w = flow.shape
        mask = mask.view(n, 1, 9, factor, factor, h, w)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(factor * flow, [3, 3], padding=1)
        up_flow = up_flow.view(n, d, 9, 1, 1, h, w)

        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(n, d, factor * h, factor * w)

    def _limit_disp(self, disp: torch.Tensor) -> torch.Tensor:
        if self.max_disp is None or self.max_disp <= 0:
            return disp
        max_disp = float(self.max_disp)
        return max_disp * torch.tanh(disp / max_disp)

    @staticmethod
    def _batch_axis_and_sign(
        pe_axis: torch.Tensor,
        pe_sign: torch.Tensor,
        batch_size: int,
    ) -> Tuple[int, torch.Tensor]:
        pe_axis_flat = pe_axis.view(-1).long()
        if pe_axis_flat.numel() == 1:
            pe_axis_flat = pe_axis_flat.expand(batch_size)
        if pe_axis_flat.numel() != batch_size:
            raise ValueError(f"pe_axis should have 1 or B elements, got {pe_axis_flat.numel()}")

        batch_pe_axis = int(pe_axis_flat[0].item())
        if not torch.all(pe_axis_flat == batch_pe_axis):
            raise ValueError(
                "All samples in one batch must share the same pe_axis. "
                f"Got {pe_axis_flat.detach().cpu().tolist()}"
            )
        if batch_pe_axis not in (0, 1):
            raise ValueError(f"Only in-plane pe_axis 0/1 is supported, got {batch_pe_axis}")

        pe_sign_flat = pe_sign.view(-1).to(dtype=torch.float32)
        if pe_sign_flat.numel() == 1:
            pe_sign_flat = pe_sign_flat.expand(batch_size)
        if pe_sign_flat.numel() != batch_size:
            raise ValueError(f"pe_sign should have 1 or B elements, got {pe_sign_flat.numel()}")

        pe_sign_flat = torch.where(
            pe_sign_flat == 0,
            torch.ones_like(pe_sign_flat),
            pe_sign_flat,
        )
        return batch_pe_axis, pe_sign_flat

    def forward(
        self,
        b0_input: Optional[torch.Tensor] = None,
        t1_input: Optional[torch.Tensor] = None,
        pe_axis: Optional[torch.Tensor] = None,
        pe_sign: Optional[torch.Tensor] = None,
        iters: int = 12,
        flow_init: Optional[torch.Tensor] = None,
        test_mode: bool = False,
        **kwargs,
    ) -> Union[Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        if kwargs:
            raise TypeError(f"Unexpected PERAFT forward kwargs: {sorted(kwargs.keys())}")
        if b0_input is None or t1_input is None or pe_axis is None or pe_sign is None:
            raise ValueError("b0_input, t1_input, pe_axis, and pe_sign are required.")

        batch_size = b0_input.shape[0]
        batch_pe_axis, pe_sign_flat = self._batch_axis_and_sign(pe_axis, pe_sign, batch_size)
        pe_sign_flat = pe_sign_flat.to(device=b0_input.device, dtype=b0_input.dtype)

        b0 = self._prepare_input(b0_input, "b0_input")
        t1 = self._prepare_input(t1_input, "t1_input")

        amp_enabled = bool(self.args.mixed_precision and b0.is_cuda)
        with autocast(enabled=amp_enabled):
            cnet_list = self.cnet(t1, num_layers=self.args.n_gru_layers)
            net_list = [torch.tanh(x[0]) for x in cnet_list]
            inp_list = [torch.relu(x[1]) for x in cnet_list]
            inp_list = [
                list(conv(i).split(split_size=conv.out_channels // 3, dim=1))
                for i, conv in zip(inp_list, self.context_zqr_convs)
            ]

            fmap_b0 = self.fnet_b0(b0)
            fmap_t1 = self.fnet_t1(t1)

        corr_block = CorrBlockFast1D_H if batch_pe_axis == 0 else CorrBlockFast1D_W
        corr_fn = corr_block(
            fmap_t1.float(),
            fmap_b0.float(),
            num_levels=self.args.corr_levels,
            radius=self.args.corr_radius,
        )

        coords0, coords1 = self.initialize_flow(net_list[0])
        if flow_init is not None:
            coords1 = coords1 + flow_init

        vdm_predictions: List[torch.Tensor] = []
        for itr in range(iters):
            coords1 = coords1.detach()
            corr = corr_fn(coords1)
            flow = coords1 - coords0

            with autocast(enabled=amp_enabled):
                if self.args.n_gru_layers == 3 and self.args.slow_fast_gru:
                    net_list = self.update_block(
                        net_list,
                        inp_list,
                        iter32=True,
                        iter16=False,
                        iter08=False,
                        update=False,
                    )
                if self.args.n_gru_layers >= 2 and self.args.slow_fast_gru:
                    net_list = self.update_block(
                        net_list,
                        inp_list,
                        iter32=self.args.n_gru_layers == 3,
                        iter16=True,
                        iter08=False,
                        update=False,
                    )
                net_list, up_mask, delta_flow = self.update_block(
                    net_list,
                    inp_list,
                    corr,
                    flow,
                    iter32=self.args.n_gru_layers == 3,
                    iter16=self.args.n_gru_layers >= 2,
                )

            if batch_pe_axis == 0:
                delta_flow[:, 0] = 0.0
            else:
                delta_flow[:, 1] = 0.0

            coords1 = coords1 + delta_flow

            if test_mode and itr < iters - 1:
                continue

            flow_up = self.upsample_flow(coords1 - coords0, up_mask)
            if batch_pe_axis == 0:
                flow_up[:, 0] = 0.0
                pe_disp = flow_up[:, 1:2]
            else:
                flow_up[:, 1] = 0.0
                pe_disp = flow_up[:, 0:1]

            pe_disp = self._limit_disp(pe_disp)
            vdm_pred = pe_disp / pe_sign_flat.view(batch_size, 1, 1, 1)
            vdm_predictions.append(vdm_pred)

        vdm_pred = vdm_predictions[-1]

        if test_mode:
            lowres_flow = coords1 - coords0
            if batch_pe_axis == 0:
                lowres_flow[:, 0] = 0.0
                lowres_pe_disp = lowres_flow[:, 1:2]
            else:
                lowres_flow[:, 1] = 0.0
                lowres_pe_disp = lowres_flow[:, 0:1]
            lowres_vdm = lowres_pe_disp / pe_sign_flat.view(batch_size, 1, 1, 1)
            return lowres_vdm, vdm_pred

        return {
            "vdm_pred": vdm_pred,
            "vdm_predictions": vdm_predictions,
            "pe_axis": pe_axis,
            "pe_sign": pe_sign,
        }


DistortionCorrectionNet = PERAFT

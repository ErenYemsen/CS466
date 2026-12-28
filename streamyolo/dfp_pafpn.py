"""Dual-Flow Perception PAFPN (DFPPAFPN) in pure PyTorch 2.x with optional attention hooks."""

from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamyolo.attention import build_attention
from streamyolo.darknet import CSPDarknet
from streamyolo.network_blocks import BaseConv, CSPLayer, DWConv


class DFPPAFPN(nn.Module):
    """StreamYOLO Dual-Flow Perception neck preserving pretrained state_dict keys."""

    def __init__(
        self,
        depth: float = 1.0,
        width: float = 1.0,
        in_features: tuple[str, ...] = ("dark3", "dark4", "dark5"),
        in_channels: Sequence[int] = (256, 512, 1024),
        depthwise: bool = False,
        act: str = "silu",
        attention: str = "none",
        attention_locations: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.backbone = CSPDarknet(
            depth,
            width,
            out_features=in_features,
            depthwise=depthwise,
            act=act,
            attention=attention,
            attention_locations=attention_locations,
        )
        self.in_features = in_features
        self.in_channels = list(in_channels)
        Conv = DWConv if depthwise else BaseConv
        loc_set = {loc.strip().lower() for loc in attention_locations}

        c0 = int(in_channels[0] * width)
        c1 = int(in_channels[1] * width)
        c2 = int(in_channels[2] * width)

        self.lateral_conv0 = BaseConv(c2, c1, 1, 1, act=act)
        self.C3_p4 = CSPLayer(2 * c1, c1, max(1, round(3 * depth)), False, depthwise=depthwise, act=act)

        self.reduce_conv1 = BaseConv(c1, c0, 1, 1, act=act)
        self.C3_p3 = CSPLayer(2 * c0, c0, max(1, round(3 * depth)), False, depthwise=depthwise, act=act)

        self.bu_conv2 = Conv(c0, c0, 3, 2, act=act)
        self.C3_n3 = CSPLayer(2 * c0, c1, max(1, round(3 * depth)), False, depthwise=depthwise, act=act)

        self.bu_conv1 = Conv(c1, c1, 3, 2, act=act)
        self.C3_n4 = CSPLayer(2 * c1, c2, max(1, round(3 * depth)), False, depthwise=depthwise, act=act)

        self.jian2 = Conv(c0, c0 // 2, ksize=1, stride=1, act=act)
        self.jian1 = Conv(c1, c1 // 2, ksize=1, stride=1, act=act)
        self.jian0 = Conv(c2, c2 // 2, ksize=1, stride=1, act=act)

        use_dfp_att = "dfp_out" in loc_set
        self.att_dfp2 = build_attention(attention, c0) if use_dfp_att else nn.Identity()
        self.att_dfp1 = build_attention(attention, c1) if use_dfp_att else nn.Identity()
        self.att_dfp0 = build_attention(attention, c2) if use_dfp_att else nn.Identity()

    def _extract_pan(self, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_features = self.backbone(frame)
        x2, x1, x0 = [out_features[f] for f in self.in_features]

        fpn_out0 = self.lateral_conv0(x0)
        f_out0 = F.interpolate(fpn_out0, size=x1.shape[2:4], mode="nearest")
        f_out0 = self.C3_p4(torch.cat([f_out0, x1], dim=1))

        fpn_out1 = self.reduce_conv1(f_out0)
        f_out1 = F.interpolate(fpn_out1, size=x2.shape[2:4], mode="nearest")
        pan_out2 = self.C3_p3(torch.cat([f_out1, x2], dim=1))

        p_out1 = self.bu_conv2(pan_out2)
        pan_out1 = self.C3_n3(torch.cat([p_out1, fpn_out1], dim=1))

        p_out0 = self.bu_conv1(pan_out1)
        pan_out0 = self.C3_n4(torch.cat([p_out0, fpn_out0], dim=1))
        return pan_out2, pan_out1, pan_out0

    def _fuse_dfp(
        self,
        curr_pan: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        prev_pan: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        curr2, curr1, curr0 = curr_pan
        prev2, prev1, prev0 = prev_pan
        pan_out2 = self.att_dfp2(torch.cat([self.jian2(curr2), self.jian2(prev2)], dim=1) + curr2)
        pan_out1 = self.att_dfp1(torch.cat([self.jian1(curr1), self.jian1(prev1)], dim=1) + curr1)
        pan_out0 = self.att_dfp0(torch.cat([self.jian0(curr0), self.jian0(prev0)], dim=1) + curr0)
        return pan_out2, pan_out1, pan_out0

    def off_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expects 6-channel tensor ``[curr_frame (t), prev_frame (t-1)]``."""
        curr_frame, prev_frame = torch.split(x, 3, dim=1)
        curr_pan = self._extract_pan(curr_frame)
        prev_pan = self._extract_pan(prev_frame)
        return self._fuse_dfp(curr_pan, prev_pan)

    def online_forward(
        self,
        x: torch.Tensor,
        buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        curr_pan = self._extract_pan(x)
        prev_pan = curr_pan if buffer is None else buffer
        return self._fuse_dfp(curr_pan, prev_pan), curr_pan

    def forward(
        self,
        x: torch.Tensor,
        buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        mode: str = "off_pipe",
    ):
        if mode == "off_pipe":
            if x.size(1) == 3:
                x = torch.cat([x, x], dim=1)
            elif x.size(1) != 6:
                raise ValueError(f"Expected 3-ch or 6-ch input in off_pipe mode, got {x.size(1)}")
            return self.off_forward(x)
        if mode == "on_pipe":
            if x.size(1) != 3:
                raise ValueError(f"Expected 3-ch input in on_pipe mode, got {x.size(1)}")
            return self.online_forward(x, buffer=buffer)
        raise ValueError(f"Unsupported mode: {mode}")

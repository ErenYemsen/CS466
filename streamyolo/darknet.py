"""CSPDarknet backbone for StreamYOLO in pure PyTorch 2.x with optional attention hooks."""

from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn

from streamyolo.attention import build_attention
from streamyolo.network_blocks import BaseConv, CSPLayer, DWConv, Focus, SPPBottleneck


class CSPDarknet(nn.Module):
    """CSPDarknet matching official StreamYOLO checkpoint keys."""

    def __init__(
        self,
        dep_mul: float,
        wid_mul: float,
        out_features: tuple[str, ...] = ("dark3", "dark4", "dark5"),
        depthwise: bool = False,
        act: str = "silu",
        attention: str = "none",
        attention_locations: Sequence[str] = (),
    ) -> None:
        super().__init__()
        assert out_features, "please provide output features of Darknet"
        self.out_features = out_features
        Conv = DWConv if depthwise else BaseConv

        base_channels = int(wid_mul * 64)
        base_depth = max(round(dep_mul * 3), 1)
        loc_set = {loc.strip().lower() for loc in attention_locations}

        self.stem = Focus(3, base_channels, ksize=3, act=act)

        self.dark2 = nn.Sequential(
            Conv(base_channels, base_channels * 2, 3, 2, act=act),
            CSPLayer(
                base_channels * 2,
                base_channels * 2,
                n=base_depth,
                depthwise=depthwise,
                act=act,
            ),
        )
        self.att_c2 = (
            build_attention(attention, base_channels * 2)
            if "backbone_c2" in loc_set
            else nn.Identity()
        )

        self.dark3 = nn.Sequential(
            Conv(base_channels * 2, base_channels * 4, 3, 2, act=act),
            CSPLayer(
                base_channels * 4,
                base_channels * 4,
                n=base_depth * 3,
                depthwise=depthwise,
                act=act,
            ),
        )
        self.att_c3 = (
            build_attention(attention, base_channels * 4)
            if "backbone_c3" in loc_set
            else nn.Identity()
        )

        self.dark4 = nn.Sequential(
            Conv(base_channels * 4, base_channels * 8, 3, 2, act=act),
            CSPLayer(
                base_channels * 8,
                base_channels * 8,
                n=base_depth * 3,
                depthwise=depthwise,
                act=act,
            ),
        )

        self.dark5 = nn.Sequential(
            Conv(base_channels * 8, base_channels * 16, 3, 2, act=act),
            SPPBottleneck(base_channels * 16, base_channels * 16, activation=act),
            CSPLayer(
                base_channels * 16,
                base_channels * 16,
                n=base_depth,
                shortcut=False,
                depthwise=depthwise,
                act=act,
            ),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = {}
        x = self.stem(x)
        outputs["stem"] = x
        x = self.att_c2(self.dark2(x))
        outputs["dark2"] = x
        x = self.att_c3(self.dark3(x))
        outputs["dark3"] = x
        x = self.dark4(x)
        outputs["dark4"] = x
        x = self.dark5(x)
        outputs["dark5"] = x
        return {k: v for k, v in outputs.items() if k in self.out_features}

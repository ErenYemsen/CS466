"""Core YOLOX/StreamYOLO building blocks and box utilities in pure PyTorch 2.x.

Module attribute names (``conv``, ``bn``, ``act``, ``conv1``, ``conv2``, ``conv3``,
``m``, ``dconv``, ``pconv``) intentionally match official YOLOX/StreamYOLO
checkpoints so RGB-pretrained ``StreamYOLO-s/m/l`` weights load directly without
requiring the legacy ``yolox==0.3`` package.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def get_activation(name: str = "silu", inplace: bool = True) -> nn.Module:
    if name == "silu":
        return nn.SiLU(inplace=inplace)
    if name == "relu":
        return nn.ReLU(inplace=inplace)
    if name == "lrelu":
        return nn.LeakyReLU(0.1, inplace=inplace)
    raise AttributeError(f"Unsupported activation type: {name}")


class BaseConv(nn.Module):
    """Conv2d -> BatchNorm2d -> Activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ksize: int,
        stride: int,
        groups: int = 1,
        bias: bool = False,
        act: str = "silu",
    ) -> None:
        super().__init__()
        pad = (ksize - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=ksize,
            stride=stride,
            padding=pad,
            groups=groups,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = get_activation(act, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    """Depthwise separable convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ksize: int,
        stride: int = 1,
        act: str = "silu",
    ) -> None:
        super().__init__()
        self.dconv = BaseConv(
            in_channels, in_channels, ksize=ksize, stride=stride, groups=in_channels, act=act
        )
        self.pconv = BaseConv(in_channels, out_channels, ksize=1, stride=1, groups=1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pconv(self.dconv(x))


class Bottleneck(nn.Module):
    """Standard CSP bottleneck."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        expansion: float = 0.5,
        depthwise: bool = False,
        act: str = "silu",
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        Conv = DWConv if depthwise else BaseConv
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv2 = Conv(hidden_channels, out_channels, 3, stride=1, act=act)
        self.use_add = shortcut and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.conv1(x))
        if self.use_add:
            y = y + x
        return y


class SPPBottleneck(nn.Module):
    """Spatial Pyramid Pooling layer used in CSPDarknet."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple[int, ...] = (5, 9, 13),
        activation: str = "silu",
    ) -> None:
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=activation)
        self.m = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes]
        )
        conv2_channels = hidden_channels * (len(kernel_sizes) + 1)
        self.conv2 = BaseConv(conv2_channels, out_channels, 1, stride=1, act=activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat([x] + [m(x) for m in self.m], dim=1)
        return self.conv2(x)


class CSPLayer(nn.Module):
    """C3 CSP layer with 3 convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        shortcut: bool = True,
        expansion: float = 0.5,
        depthwise: bool = False,
        act: str = "silu",
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv2 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv3 = BaseConv(2 * hidden_channels, out_channels, 1, stride=1, act=act)
        self.m = nn.Sequential(
            *[
                Bottleneck(hidden_channels, hidden_channels, shortcut, 1.0, depthwise, act=act)
                for _ in range(n)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_1 = self.m(self.conv1(x))
        x_2 = self.conv2(x)
        return self.conv3(torch.cat((x_1, x_2), dim=1))


class Focus(nn.Module):
    """Focus width and height information into channel space."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ksize: int = 1,
        stride: int = 1,
        act: str = "silu",
    ) -> None:
        super().__init__()
        self.conv = BaseConv(in_channels * 4, out_channels, ksize, stride, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patch_top_left = x[..., ::2, ::2]
        patch_top_right = x[..., ::2, 1::2]
        patch_bot_left = x[..., 1::2, ::2]
        patch_bot_right = x[..., 1::2, 1::2]
        x = torch.cat((patch_top_left, patch_bot_left, patch_top_right, patch_bot_right), dim=1)
        return self.conv(x)


def bboxes_iou(
    bboxes_a: torch.Tensor,
    bboxes_b: torch.Tensor,
    xyxy: bool = True,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute pairwise IoU matrix ``(N, M)`` between two box tensors."""
    if bboxes_a.shape[1] != 4 or bboxes_b.shape[1] != 4:
        raise IndexError(f"Expected (N, 4) boxes, got {bboxes_a.shape} and {bboxes_b.shape}")

    if xyxy:
        tl = torch.max(bboxes_a[:, None, :2], bboxes_b[:, :2])
        br = torch.min(bboxes_a[:, None, 2:], bboxes_b[:, 2:])
        area_a = torch.prod(torch.clamp(bboxes_a[:, 2:] - bboxes_a[:, :2], min=0.0), dim=1)
        area_b = torch.prod(torch.clamp(bboxes_b[:, 2:] - bboxes_b[:, :2], min=0.0), dim=1)
    else:
        tl = torch.max(
            bboxes_a[:, None, :2] - bboxes_a[:, None, 2:] / 2.0,
            bboxes_b[:, :2] - bboxes_b[:, 2:] / 2.0,
        )
        br = torch.min(
            bboxes_a[:, None, :2] + bboxes_a[:, None, 2:] / 2.0,
            bboxes_b[:, :2] + bboxes_b[:, 2:] / 2.0,
        )
        area_a = torch.prod(torch.clamp(bboxes_a[:, 2:], min=0.0), dim=1)
        area_b = torch.prod(torch.clamp(bboxes_b[:, 2:], min=0.0), dim=1)

    hw = torch.clamp(br - tl, min=0.0)
    area_i = hw[..., 0] * hw[..., 1]
    return area_i / (area_a[:, None] + area_b[None, :] - area_i + eps)


def bboxes_nwd(
    bboxes_a: torch.Tensor,
    bboxes_b: torch.Tensor,
    C: float = 6.0,
    xyxy: bool = False,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute pairwise Normalized Wasserstein Distance matrix ``(N, M)`` in ``(0, 1]``."""
    if xyxy:
        a_cx = (bboxes_a[:, 0] + bboxes_a[:, 2]) * 0.5
        a_cy = (bboxes_a[:, 1] + bboxes_a[:, 3]) * 0.5
        a_w = torch.clamp(bboxes_a[:, 2] - bboxes_a[:, 0], min=0.0)
        a_h = torch.clamp(bboxes_a[:, 3] - bboxes_a[:, 1], min=0.0)
        b_cx = (bboxes_b[:, 0] + bboxes_b[:, 2]) * 0.5
        b_cy = (bboxes_b[:, 1] + bboxes_b[:, 3]) * 0.5
        b_w = torch.clamp(bboxes_b[:, 2] - bboxes_b[:, 0], min=0.0)
        b_h = torch.clamp(bboxes_b[:, 3] - bboxes_b[:, 1], min=0.0)
    else:
        a_cx, a_cy, a_w, a_h = bboxes_a[:, 0], bboxes_a[:, 1], bboxes_a[:, 2], bboxes_a[:, 3]
        b_cx, b_cy, b_w, b_h = bboxes_b[:, 0], bboxes_b[:, 1], bboxes_b[:, 2], bboxes_b[:, 3]

    center_sq = (a_cx[:, None] - b_cx[None, :]) ** 2 + (a_cy[:, None] - b_cy[None, :]) ** 2
    size_sq = ((a_w[:, None] - b_w[None, :]) * 0.5) ** 2 + (
        (a_h[:, None] - b_h[None, :]) * 0.5
    ) ** 2
    w2_dist = torch.sqrt(torch.clamp(center_sq + size_sq, min=0.0) + eps)
    return torch.exp(-w2_dist / float(C))


class IOUloss(nn.Module):
    """Standard YOLOX IoU / GIoU loss expecting ``cxcywh`` boxes."""

    def __init__(self, reduction: str = "none", loss_type: str = "iou") -> None:
        super().__init__()
        self.reduction = reduction
        self.loss_type = loss_type

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.numel() == 0:
            return pred.new_zeros((0,))
        pred = pred.view(-1, 4)
        target = target.view(-1, 4)

        tl = torch.max(pred[:, :2] - pred[:, 2:] / 2.0, target[:, :2] - target[:, 2:] / 2.0)
        br = torch.min(pred[:, :2] + pred[:, 2:] / 2.0, target[:, :2] + target[:, 2:] / 2.0)

        area_p = torch.prod(torch.clamp(pred[:, 2:], min=0.0), dim=1)
        area_g = torch.prod(torch.clamp(target[:, 2:], min=0.0), dim=1)

        hw = torch.clamp(br - tl, min=0.0)
        area_i = hw[:, 0] * hw[:, 1]
        area_u = area_p + area_g - area_i
        iou = area_i / (area_u + 1e-16)

        if self.loss_type == "iou":
            loss = 1.0 - iou ** 2
        elif self.loss_type == "giou":
            c_tl = torch.min(pred[:, :2] - pred[:, 2:] / 2.0, target[:, :2] - target[:, 2:] / 2.0)
            c_br = torch.max(pred[:, :2] + pred[:, 2:] / 2.0, target[:, :2] + target[:, 2:] / 2.0)
            area_c = torch.prod(torch.clamp(c_br - c_tl, min=0.0), dim=1)
            giou = iou - (area_c - area_u) / area_c.clamp(min=1e-16)
            loss = 1.0 - giou.clamp(min=-1.0, max=1.0)
        else:
            raise ValueError(f"Unsupported loss_type: {self.loss_type}")

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def nms_boxes_xyxy(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.45,
) -> torch.Tensor:
    """Fast NMS using ``torchvision.ops.nms`` when available, with pure-PyTorch fallback."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0,), dtype=torch.long)

    try:
        from torchvision.ops import nms as tv_nms

        return tv_nms(boxes.float(), scores.float(), float(iou_threshold))
    except Exception:
        pass

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = torch.clamp(x2 - x1, min=0.0) * torch.clamp(y2 - y1, min=0.0)
    order = scores.argsort(descending=True)

    keep: list[int] = []
    while order.numel() > 0:
        i = int(order[0].item())
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(x1[i], x1[rest])
        yy1 = torch.maximum(y1[i], y1[rest])
        xx2 = torch.minimum(x2[i], x2[rest])
        yy2 = torch.minimum(y2[i], y2[rest])
        inter = torch.clamp(xx2 - xx1, min=0.0) * torch.clamp(yy2 - yy1, min=0.0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-7)
        order = rest[iou <= iou_threshold]

    return torch.tensor(keep, dtype=torch.long, device=boxes.device)

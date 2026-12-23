"""StreamYOLO-IRSTD model wrapper, pretrained weight loader, and detection postprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import torch
import torch.nn as nn

from streamyolo.dfp_pafpn import DFPPAFPN
from streamyolo.head import IRSTDStreamHead, RegLossType
from streamyolo.network_blocks import nms_boxes_xyxy

MODEL_SPECS: dict[str, tuple[float, float]] = {
    "streamyolo_s": (0.33, 0.50),
    "streamyolo_m": (0.67, 0.75),
    "streamyolo_l": (1.00, 1.00),
}


class StreamYOLOIRSTD(nn.Module):
    """StreamYOLO adapted for 2-frame ``(curr, prev) -> curr`` IRSTD detection."""

    def __init__(self, backbone: DFPPAFPN, head: IRSTDStreamHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(
        self,
        x: torch.Tensor,
        targets: torch.Tensor | None = None,
        buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        mode: str = "off_pipe",
    ):
        if mode == "off_pipe":
            fpn_outs = self.backbone(x, buffer=buffer, mode="off_pipe")
            if self.training and targets is not None:
                total_loss, reg_loss, conf_loss, cls_loss, l1_loss, num_fg = self.head(
                    fpn_outs, targets, x
                )
                return {
                    "total_loss": total_loss,
                    "reg_loss": reg_loss,
                    "conf_loss": conf_loss,
                    "cls_loss": cls_loss,
                    "l1_loss": l1_loss,
                    "num_fg": num_fg,
                }
            return self.head(fpn_outs)

        if mode == "on_pipe":
            fpn_outs, next_buffer = self.backbone(x, buffer=buffer, mode="on_pipe")
            outputs = self.head(fpn_outs)
            return outputs, next_buffer

        raise ValueError(f"Unsupported mode: {mode}")


def build_streamyolo(
    backbone_name: str = "streamyolo_s",
    num_classes: int = 1,
    loss_type: RegLossType = "nwd",
    nwd_c: float = 6.0,
    nwd_weight: float = 0.7,
    use_nwd_in_simota: bool = True,
    attention: str = "none",
    attention_locations: Sequence[str] = (),
    depthwise: bool = False,
    act: str = "silu",
) -> StreamYOLOIRSTD:
    """Build a StreamYOLO-IRSTD model matching official pretrained weight structure."""
    key = backbone_name.strip().lower()
    if key not in MODEL_SPECS:
        raise ValueError(f"Unknown backbone '{backbone_name}'. Choose from {sorted(MODEL_SPECS)}")
    depth, width = MODEL_SPECS[key]
    in_channels = (256, 512, 1024)
    backbone = DFPPAFPN(
        depth=depth,
        width=width,
        in_channels=in_channels,
        depthwise=depthwise,
        act=act,
        attention=attention,
        attention_locations=attention_locations,
    )
    head = IRSTDStreamHead(
        num_classes=num_classes,
        width=width,
        strides=(8, 16, 32),
        in_channels=in_channels,
        act=act,
        depthwise=depthwise,
        loss_type=loss_type,
        nwd_c=nwd_c,
        nwd_weight=nwd_weight,
        use_nwd_in_simota=use_nwd_in_simota,
    )
    return StreamYOLOIRSTD(backbone=backbone, head=head)


def load_pretrained_weights(
    model: nn.Module,
    ckpt_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load official RGB StreamYOLO or finetuned weights, skipping mismatched head shapes."""
    raw = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    if isinstance(raw, dict):
        state = raw.get("model", raw.get("state_dict", raw))
    else:
        raise ValueError(f"Unexpected checkpoint object type: {type(raw)}")

    model_state = model.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    skipped_shape: list[str] = []
    unexpected: list[str] = []

    for k, v in state.items():
        clean_k = k[7:] if k.startswith("module.") else k
        if clean_k not in model_state:
            unexpected.append(clean_k)
            continue
        if model_state[clean_k].shape != v.shape:
            skipped_shape.append(clean_k)
            continue
        filtered[clean_k] = v

    missing = [k for k in model_state.keys() if k not in filtered]
    model.load_state_dict(filtered, strict=False)
    return {
        "loaded": len(filtered),
        "skipped_shape": skipped_shape,
        "missing": missing,
        "unexpected": unexpected,
    }


def postprocess_detections(
    outputs: torch.Tensor,
    num_classes: int = 1,
    conf_thre: float = 0.1,
    nms_thre: float = 0.45,
    max_det: int = 100,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Decode ``[B, N, 5 + C]`` head outputs into per-image ``(boxes_xyxy, scores)``."""
    results: list[tuple[torch.Tensor, torch.Tensor]] = []
    for img_pred in outputs:
        cx, cy, w, h = img_pred[:, 0], img_pred[:, 1], img_pred[:, 2], img_pred[:, 3]
        boxes_xyxy = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=1)
        obj_conf = img_pred[:, 4]
        cls_conf = img_pred[:, 5 : 5 + num_classes].max(dim=1).values
        scores = obj_conf * cls_conf

        keep_mask = scores >= conf_thre
        boxes_f = boxes_xyxy[keep_mask]
        scores_f = scores[keep_mask]

        if boxes_f.numel() == 0:
            results.append((boxes_f.new_zeros((0, 4)), scores_f.new_zeros((0,))))
            continue

        if scores_f.numel() > 1000:
            top_idx = torch.topk(scores_f, k=1000).indices
            boxes_f = boxes_f[top_idx]
            scores_f = scores_f[top_idx]

        nms_keep = nms_boxes_xyxy(boxes_f, scores_f, iou_threshold=nms_thre)[:max_det]
        results.append((boxes_f[nms_keep], scores_f[nms_keep]))
    return results

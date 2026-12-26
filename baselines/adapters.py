"""Thin model adapters for BasicIRSTD (DNA-Net, ISTDU-Net), MISTNet, and SoftIoU+BCE loss."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
from typing import Any, Literal
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.natten_shim import ensure_natten_available

InputLayout = Literal["BCHW", "BTCHW", "BCTHW", "BTHW"]


def _add_sys_path(path: Path) -> None:
    resolved = str(path.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)


def extract_primary_mask_tensor(output: Any) -> torch.Tensor:
    """Extract the primary ``(B, 1, H, W)`` prediction tensor from single or deep-supervised outputs."""
    if isinstance(output, dict):
        for key in ("pred", "out", "mask", "logits"):
            if key in output:
                output = output[key]
                break
        else:
            output = next(iter(output.values()))

    if isinstance(output, (list, tuple)):
        # Deep-supervision heads (e.g. DNA-Net) return a list of tensors; pick the last full-res map.
        tensors = [t for t in output if isinstance(t, torch.Tensor)]
        if not tensors:
            raise TypeError(f"Expected Tensor(s) in model output, got {type(output)}")
        output = tensors[-1]

    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Expected Tensor output from baseline model, got {type(output)}")

    if output.ndim == 3:
        output = output.unsqueeze(1)
    elif output.ndim == 5:
        # If multi-frame model outputs per-frame masks (B, T, 1, H, W) or (B, 1, T, H, W), take last frame.
        if output.shape[2] == 1:
            output = output[:, -1]
        else:
            output = output[:, :, -1]
    return output


class MaskModelAdapter(nn.Module):
    """Uniform wrapper turning any IRSTD segmentation model into ``[0, 1]`` probability maps."""

    def __init__(
        self,
        model: nn.Module,
        outputs_are_probs: bool = False,
        input_layout: InputLayout = "BCHW",
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        self.model = model
        self.outputs_are_probs = bool(outputs_are_probs)
        self.input_layout = input_layout
        self.in_channels = int(in_channels)

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            # Single-frame (B, 1, H, W) -> optionally repeat to 3 channels if model expects RGB
            if self.in_channels == 3 and x.shape[1] == 1:
                return x.repeat(1, 3, 1, 1)
            return x
        if x.ndim == 5:
            # Dataset provides (B, T, 1, H, W)
            if self.in_channels == 3 and x.shape[2] == 1:
                x = x.repeat(1, 1, 3, 1, 1)
            if self.input_layout == "BTCHW":
                return x
            if self.input_layout == "BCTHW":
                return x.permute(0, 2, 1, 3, 4).contiguous()
            if self.input_layout == "BTHW":
                return x.squeeze(2)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prepared = self._prepare_input(x)
        raw = self.model(prepared)
        primary = extract_primary_mask_tensor(raw)
        if self.outputs_are_probs:
            return primary.clamp(1e-6, 1.0 - 1e-6)
        return torch.sigmoid(primary)


class SoftIoUBCELoss(nn.Module):
    """Combined SoftIoU + BCE loss operating on predicted probability maps in ``[0, 1]``."""

    def __init__(self, bce_weight: float = 0.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.eps = float(eps)

    def forward(self, pred_probs: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred_probs.device.type, enabled=False):
            if pred_probs.shape[-2:] != target_mask.shape[-2:]:
                pred_probs = F.interpolate(
                    pred_probs.float(), size=target_mask.shape[-2:], mode="bilinear", align_corners=False
                )
            p = pred_probs.float().clamp(self.eps, 1.0 - self.eps)
            t = target_mask.float()

            inter = (p * t).sum(dim=(1, 2, 3))
            union = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) - inter
            soft_iou_loss = (1.0 - (inter + self.eps) / (union + self.eps)).mean()
            bce_loss = F.binary_cross_entropy(p, t)
            return (1.0 - self.bce_weight) * soft_iou_loss + self.bce_weight * bce_loss


class MockMaskModel(nn.Module):
    """Tiny pure-PyTorch model for offline unit testing of single- and multi-frame pipelines."""

    def __init__(self, multi_frame: bool = False) -> None:
        super().__init__()
        self.multi_frame = bool(multi_frame)
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.multi_frame and x.ndim == 5:
            # Average temporal frames then refine last frame residual
            curr = x[:, -1]
            mean_prev = x.mean(dim=1)
            return self.net(curr + 0.25 * (curr - mean_prev))
        return self.net(x)


def _import_class_spec(class_spec: str) -> Any:
    if ":" not in class_spec:
        raise ValueError(f"Expected 'module.path:ClassName', got '{class_spec}'")
    mod_name, cls_name = class_spec.split(":", 1)
    module = importlib.import_module(mod_name)
    return getattr(module, cls_name)


def load_basicirstd_model(
    model_name: str,
    basicirstd_dir: str | Path | None = None,
    mode: str = "train",
    model_class: str | None = None,
) -> MaskModelAdapter:
    """Load ``dna_net`` or ``istdu_net`` from ``third_party/BasicIRSTD`` (or ``mock`` for tests)."""
    key = model_name.strip().lower().replace("-", "_")
    if key == "mock":
        return MaskModelAdapter(MockMaskModel(multi_frame=False), outputs_are_probs=False, input_layout="BCHW")

    if basicirstd_dir is None:
        raise ValueError("Provide --basicirstd-dir pointing to cloned XinyiYing/BasicIRSTD")
    repo = Path(basicirstd_dir)
    if not repo.exists():
        raise FileNotFoundError(
            f"BasicIRSTD directory not found: {repo}. Clone https://github.com/XinyiYing/BasicIRSTD.git first."
        )
    _add_sys_path(repo)

    if model_class is not None:
        cls = _import_class_spec(model_class)
        return MaskModelAdapter(cls(), outputs_are_probs=False, input_layout="BCHW")

    canonical_map = {
        "dna_net": "DNANet",
        "dnanet": "DNANet",
        "istdu_net": "ISTDU-Net",
        "istdunet": "ISTDU-Net",
    }
    if key not in canonical_map:
        raise ValueError(f"Unsupported BasicIRSTD model '{model_name}'. Choose dna_net or istdu_net.")
    basic_name = canonical_map[key]

    # Prefer BasicIRSTD's official Net factory (returns probabilities via sigmoid)
    try:
        net_mod = importlib.import_module("net")
        if hasattr(net_mod, "Net"):
            model = net_mod.Net(model_name=basic_name, mode=mode)
            return MaskModelAdapter(model, outputs_are_probs=True, input_layout="BCHW")
    except Exception:
        pass

    # Fallback to direct model module imports inside BasicIRSTD/model/
    if basic_name == "DNANet":
        mod = importlib.import_module("model.DNANet.model_DNANet")
        model = mod.DNANet(num_classes=1, input_channels=1)
        return MaskModelAdapter(model, outputs_are_probs=False, input_layout="BCHW")

    mod = importlib.import_module("model.ISTDUNet.model_ISTDUNet")
    cls = getattr(mod, "ISTDU_Net", None) or getattr(mod, "ISTDUNet")
    model = cls()
    return MaskModelAdapter(model, outputs_are_probs=False, input_layout="BCHW")


def load_mistnet_model(
    mist_dir: str | Path | None = None,
    clip_len: int = 5,
    input_layout: InputLayout = "BCTHW",
    in_channels: int = 1,
    outputs_are_probs: bool = False,
    model_class: str | None = None,
    use_mock: bool = False,
    force_natten_shim: bool = False,
) -> MaskModelAdapter:
    """Load MISTNet from ``third_party/MIST`` (with automatic pure-PyTorch NATTEN shim)."""
    if use_mock:
        adapter = MaskModelAdapter(
            MockMaskModel(multi_frame=True),
            outputs_are_probs=False,
            input_layout="BTCHW",
            in_channels=1,
        )
        adapter.natten_backend = "mock"  # type: ignore[attr-defined]
        return adapter

    if mist_dir is None:
        raise ValueError("Provide --mist-dir pointing to cloned ShuCvlab/MIST")
    repo = Path(mist_dir)
    if not repo.exists():
        raise FileNotFoundError(
            f"MIST directory not found: {repo}. Clone https://github.com/ShuCvlab/MIST.git first."
        )
    natten_backend = ensure_natten_available(force_shim=force_natten_shim)
    _add_sys_path(repo)

    def _instantiate(cls: Any) -> nn.Module:
        for kwargs in (
            {
                "num_frames": clip_len,
                "num_classes": 1,
                "in_channels": in_channels,
                "use_sufficiency_loss": False,
                "deep_supervision": False,
            },
            {"num_frames": clip_len, "in_channels": in_channels},
            {"num_frames": clip_len},
            {},
        ):
            try:
                return cls(**kwargs)
            except TypeError:
                continue
        return cls()

    def _wrap(model: nn.Module) -> MaskModelAdapter:
        adapter = MaskModelAdapter(
            model,
            outputs_are_probs=outputs_are_probs,
            input_layout=input_layout,
            in_channels=in_channels,
        )
        adapter.natten_backend = natten_backend  # type: ignore[attr-defined]
        return adapter

    if model_class is not None:
        cls = _import_class_spec(model_class)
        return _wrap(_instantiate(cls))

    # Official ShuCvlab/MIST path first, followed by generic fallbacks
    candidates = [
        ("deepmist.models.multiframe.MISTNet.model_MISTNet", "MISTNet"),
        ("deepmist.models", "MISTNet"),
        ("model.MISTNet", "MISTNet"),
        ("models.MISTNet", "MISTNet"),
        ("model.mistnet", "MISTNet"),
        ("models.mistnet", "MISTNet"),
        ("net", "MISTNet"),
        ("net", "Net"),
    ]
    last_err: Exception | None = None
    for mod_name, cls_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, cls_name):
                return _wrap(_instantiate(getattr(mod, cls_name)))
        except Exception as exc:
            last_err = exc

    raise ImportError(
        f"Could not auto-discover MISTNet inside {repo}. "
        f"Pass --model-class module.path:ClassName explicitly. Last error: {last_err}"
    )

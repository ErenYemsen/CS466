"""Standardized efficiency benchmark helpers: Params, FLOPs, and GPU FPS."""

from __future__ import annotations

import statistics
import time
from typing import Any
import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> dict[str, float | int]:
    """Return total and trainable parameter counts (raw and in millions)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "total_params_m": round(total / 1e6, 4),
    }


def _forward_model(model: nn.Module, example_inputs: Any) -> Any:
    if isinstance(example_inputs, (tuple, list)):
        return model(*example_inputs)
    if isinstance(example_inputs, dict):
        return model(**example_inputs)
    return model(example_inputs)


def measure_flops(model: nn.Module, example_inputs: Any) -> dict[str, Any]:
    """Measure FLOPs (GFLOPs) via ``thop`` or ``fvcore`` when installed."""
    model.eval()
    inputs_tuple = (
        tuple(example_inputs)
        if isinstance(example_inputs, (tuple, list))
        else (example_inputs,)
    )

    try:
        from thop import profile

        with torch.inference_mode():
            macs, params = profile(model, inputs=inputs_tuple, verbose=False)
        return {
            "backend": "thop",
            "macs_g": round(float(macs) / 1e9, 4),
            "flops_g": round(float(macs) * 2.0 / 1e9, 4),
            "params_m": round(float(params) / 1e6, 4),
        }
    except ImportError:
        pass

    try:
        from fvcore.nn import FlopCountAnalysis

        with torch.inference_mode():
            flops = FlopCountAnalysis(model, inputs_tuple).total()
        return {
            "backend": "fvcore",
            "macs_g": None,
            "flops_g": round(float(flops) / 1e9, 4),
            "params_m": count_parameters(model)["total_params_m"],
        }
    except ImportError:
        return {
            "backend": None,
            "macs_g": None,
            "flops_g": None,
            "params_m": count_parameters(model)["total_params_m"],
            "note": "Install 'thop' or 'fvcore' to compute FLOPs.",
        }


def measure_fps(
    model: nn.Module,
    example_inputs: Any,
    warmup: int = 30,
    iters: int = 200,
    use_fp16: bool = False,
) -> dict[str, Any]:
    """Benchmark steady-state single-sample inference latency and FPS."""
    model.eval()
    device = next(model.parameters()).device
    is_cuda = device.type == "cuda"
    device_name = torch.cuda.get_device_name(device) if is_cuda else str(device)

    def _sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(device)

    latencies_ms: list[float] = []
    with torch.inference_mode():
        with torch.amp.autocast("cuda", enabled=use_fp16 and is_cuda):
            for _ in range(warmup):
                _forward_model(model, example_inputs)
            _sync()

            for _ in range(iters):
                t0 = time.perf_counter()
                _forward_model(model, example_inputs)
                _sync()
                t1 = time.perf_counter()
                latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = statistics.mean(latencies_ms)
    std_ms = statistics.stdev(latencies_ms) if len(latencies_ms) > 1 else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "device": device_name,
        "fp16": bool(use_fp16 and is_cuda),
        "warmup": warmup,
        "iters": iters,
        "mean_latency_ms": round(mean_ms, 3),
        "std_latency_ms": round(std_ms, 3),
        "fps": round(fps, 2),
    }

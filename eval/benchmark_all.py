"""Standardized single-GPU benchmark across all trained StreamYOLO & baseline models.

Run once at the end of all experiments on a single target GPU (e.g., Colab T4)
to produce apples-to-apples Params (M), FLOPs (G), latency (ms), and FPS values
saved into ``final_comparison/benchmark_summary.json`` without modifying raw
``results/*_eval.json`` files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence
import torch

from baselines.adapters import load_basicirstd_model, load_mistnet_model
from eval.benchmark import count_parameters, measure_flops, measure_fps
from eval.visualize import parse_model_spec
from streamyolo.eval import _StreamYOLOOnPipeWrapper
from streamyolo.model import build_streamyolo, load_pretrained_weights


def _discover_checkpoint_specs(checkpoints_dir: Path) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for best_pt in sorted(checkpoints_dir.rglob("best.pt")):
        run_name = best_pt.parent.name
        ckpt = torch.load(str(best_pt), map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        if "backbone" in cfg or "streamyolo" in str(best_pt.parent.parent.name).lower():
            kind = "streamyolo"
        else:
            model_val = str(cfg.get("model", "")).lower()
            if "istdu" in model_val or "istdu" in run_name.lower():
                kind = "istdu_net"
            elif "mist" in model_val or "mist_net" in run_name.lower():
                kind = "mist_net"
            elif "mock" in model_val:
                kind = "mock_multi" if "clip_len" in cfg else "mock_single"
            else:
                kind = "dna_net"
        specs.append({
            "label": str(cfg.get("run_name") or run_name),
            "kind": kind,
            "checkpoint": best_pt,
        })
    return specs


def benchmark_model_specs(
    specs: Sequence[dict[str, Any]],
    img_size: int | None = None,
    warmup: int = 30,
    iters: int = 200,
    use_fp16: bool = False,
    basicirstd_dir: str | Path = "/content/third_party/BasicIRSTD",
    mist_dir: str | Path = "/content/third_party/MIST",
    device_str: str | None = None,
) -> dict[str, Any]:
    """Benchmark every model spec sequentially on the same device."""
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    rows: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}

    for spec in specs:
        run_name = spec["label"]
        kind = spec["kind"]
        ckpt_path: Path = spec["checkpoint"]
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        sz = int(img_size or cfg.get("img_size", 512))

        if kind == "streamyolo":
            model = build_streamyolo(
                backbone_name=cfg.get("backbone", "streamyolo_s"),
                num_classes=1,
                loss_type=cfg.get("loss", "nwd"),
                nwd_c=float(cfg.get("nwd_c", 6.0)),
                nwd_weight=float(cfg.get("nwd_weight", 0.7)),
                use_nwd_in_simota=bool(cfg.get("use_nwd_in_simota", True)),
                attention=cfg.get("attention", "none"),
                attention_locations=list(cfg.get("attention_locations", [])),
            )
            load_pretrained_weights(model, ckpt_path, map_location="cpu")
            model.to(device).eval()
            dummy_shape: tuple[int, ...] = (1, 3, sz, sz)
            dummy = torch.zeros(dummy_shape, device=device)
            bench_module: torch.nn.Module = _StreamYOLOOnPipeWrapper(model, dummy).to(device)
            bench_mode = "on_pipe"
        elif kind in ("mist_net", "mock_multi"):
            clip_len = int(cfg.get("clip_len", 5))
            model = load_mistnet_model(
                mist_dir=mist_dir,
                clip_len=clip_len,
                input_layout=cfg.get("input_layout", "BTCHW"),
                in_channels=int(cfg.get("in_channels", 1)),
                outputs_are_probs=bool(cfg.get("outputs_are_probs", False)),
                model_class=cfg.get("model_class"),
                use_mock=(kind == "mock_multi"),
            )
            state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(state, strict=False)
            model.to(device).eval()
            dummy_shape = (1, clip_len, 1, sz, sz)
            dummy = torch.zeros(dummy_shape, device=device)
            bench_module = model
            bench_mode = "multi_frame"
        else:
            model = load_basicirstd_model(
                model_name="mock" if kind == "mock_single" else kind,
                basicirstd_dir=basicirstd_dir,
                mode="test",
                model_class=cfg.get("model_class"),
            )
            state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(state, strict=False)
            model.to(device).eval()
            dummy_shape = (1, 1, sz, sz)
            dummy = torch.zeros(dummy_shape, device=device)
            bench_module = model
            bench_mode = "single_frame"

        params_info = count_parameters(model)
        fps_info = measure_fps(bench_module, dummy, warmup=warmup, iters=iters, use_fp16=use_fp16)
        flops_info = measure_flops(bench_module, dummy)

        entry = {
            "run_name": run_name,
            "kind": kind,
            "img_size": sz,
            "benchmark_mode": bench_mode,
            "params_m": params_info["total_params_m"],
            "flops_g": flops_info.get("flops_g"),
            "macs_g": flops_info.get("macs_g"),
            **fps_info,
        }
        if hasattr(model, "natten_backend"):
            entry["natten_backend"] = getattr(model, "natten_backend")
        rows.append(entry)
        by_name[run_name] = entry

        del model, dummy
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "device": device_name,
        "fp16": bool(use_fp16 and device.type == "cuda"),
        "img_size": img_size,
        "warmup": warmup,
        "iters": iters,
        "models": by_name,
        "rows": rows,
    }


def _format_benchmark_markdown(rows: Sequence[dict[str, Any]]) -> str:
    cols = ["run_name", "kind", "params_m", "flops_g", "mean_latency_ms", "std_latency_ms", "fps", "device", "fp16"]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark all models on a single GPU into final_comparison/.")
    parser.add_argument("--checkpoints-dir", type=Path, default=None, help="Auto-discover all */best.pt checkpoints.")
    parser.add_argument(
        "--model-spec",
        action="append",
        default=None,
        help="Optional explicit repeatable 'RunName=kind:checkpoint_path'.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory (e.g. final_comparison).")
    parser.add_argument("--img-size", type=int, default=None, help="Override img_size (defaults to each checkpoint's config).")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--basicirstd-dir", type=Path, default=Path("/content/third_party/BasicIRSTD"))
    parser.add_argument("--mist-dir", type=Path, default=Path("/content/third_party/MIST"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    specs: list[dict[str, Any]] = []
    if args.checkpoints_dir is not None:
        specs.extend(_discover_checkpoint_specs(args.checkpoints_dir))
    if args.model_spec:
        specs.extend(parse_model_spec(s) for s in args.model_spec)
    if not specs:
        raise SystemExit("Provide --checkpoints-dir and/or at least one --model-spec.")

    summary = benchmark_model_specs(
        specs=specs,
        img_size=args.img_size,
        warmup=args.warmup,
        iters=args.iters,
        use_fp16=args.fp16,
        basicirstd_dir=args.basicirstd_dir,
        mist_dir=args.mist_dir,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_out = args.output_dir / "benchmark_summary.json"
    md_out = args.output_dir / "benchmark_table.md"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_out.write_text(_format_benchmark_markdown(summary["rows"]), encoding="utf-8")
    print(f"Saved single-GPU benchmark to {json_out} and {md_out}")
    print(_format_benchmark_markdown(summary["rows"]))


if __name__ == "__main__":
    main()

"""Training CLI for the multi-frame MISTNet baseline via ShuCvlab/MIST."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
from torch.utils.data import DataLoader

from baselines.adapters import InputLayout, load_mistnet_model
from baselines.dataset import (
    BaselineMultiFrameDataset,
    baseline_collate_fn,
    baseline_worker_init_fn,
)
from baselines.train_basicirstd import run_mask_training_loop, set_seed
import torch


def train_mistnet(
    manifest_path: Path,
    image_root: Path,
    output_dir: Path,
    mask_root: Path | None = None,
    mist_dir: Path | None = Path("/content/third_party/MIST"),
    model_class: str | None = None,
    input_layout: InputLayout = "BCTHW",
    in_channels: int = 1,
    outputs_are_probs: bool = False,
    clip_len: int = 5,
    run_name: str = "mist_net",
    pretrained: Path | None = None,
    img_size: int = 512,
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    num_workers: int = 2,
    patience: int = 10,
    threshold: float = 0.1,
    use_amp: bool = True,
    resume: bool = True,
    augment: bool = True,
    overfit_samples: int | None = None,
    frame_stride: int = 1,
    val_frame_stride: int = 1,
    use_mock: bool = False,
    seed: int = 42,
    device_str: str | None = None,
) -> dict[str, Any]:
    set_seed(seed)
    model = load_mistnet_model(
        mist_dir=mist_dir,
        clip_len=clip_len,
        input_layout=input_layout,
        in_channels=in_channels,
        outputs_are_probs=outputs_are_probs,
        model_class=model_class,
        use_mock=use_mock,
    )
    val_split = "train" if overfit_samples is not None else "val"
    train_ds = BaselineMultiFrameDataset(
        manifest_path=manifest_path,
        split="train",
        image_root=image_root,
        mask_root=mask_root,
        clip_len=clip_len,
        img_size=(img_size, img_size),
        augment=(augment and overfit_samples is None),
        max_samples=overfit_samples,
        frame_stride=frame_stride if overfit_samples is None else 1,
        compute_gt_boxes=False,
        seed=seed,
    )
    val_ds = BaselineMultiFrameDataset(
        manifest_path=manifest_path,
        split=val_split,
        image_root=image_root,
        mask_root=mask_root,
        clip_len=clip_len,
        img_size=(img_size, img_size),
        augment=False,
        max_samples=overfit_samples,
        frame_stride=val_frame_stride if overfit_samples is None else 1,
        compute_gt_boxes=True,
        seed=seed,
    )
    print(
        f"[{run_name}] train_samples={len(train_ds)} (frame_stride={train_ds.frame_stride}), "
        f"val_samples={len(val_ds)}",
        flush=True,
    )
    use_cuda = (device_str or ("cuda" if torch.cuda.is_available() else "cpu")).startswith("cuda")
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    loader_kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": use_cuda,
        "collate_fn": baseline_collate_fn,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["worker_init_fn"] = baseline_worker_init_fn

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(1, len(train_ds))),
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, max(1, len(val_ds))),
        shuffle=False,
        **loader_kwargs,
    )
    run_config = {
        "run_name": run_name,
        "model": "mist_net",
        "model_class": model_class,
        "input_layout": input_layout,
        "in_channels": in_channels,
        "outputs_are_probs": outputs_are_probs,
        "clip_len": clip_len,
        "img_size": img_size,
        "frame_stride": frame_stride,
        "seed": seed,
    }
    return run_mask_training_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=output_dir,
        run_config=run_config,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        mask_threshold=threshold,
        use_amp=use_amp,
        resume=resume,
        pretrained=pretrained,
        device_str=device_str,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MISTNet multi-frame baseline.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mist-dir", type=Path, default=Path("/content/third_party/MIST"))
    parser.add_argument("--model-class", type=str, default=None)
    parser.add_argument("--input-layout", type=str, default="BCTHW", choices=("BTCHW", "BCTHW", "BTHW"))
    parser.add_argument("--in-channels", type=int, default=1)
    parser.add_argument("--outputs-are-probs", action="store_true")
    parser.add_argument("--clip-len", type=int, default=5)
    parser.add_argument("--run-name", type=str, default="mist_net")
    parser.add_argument("--pretrained", type=Path, default=None)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--overfit-samples", type=int, default=None)
    parser.add_argument("--frame-stride", type=int, default=1, help="Subsample every N-th training frame per sequence.")
    parser.add_argument("--val-frame-stride", type=int, default=1, help="Subsample every N-th validation frame per sequence.")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_mistnet(
        manifest_path=args.manifest,
        image_root=args.image_root,
        mask_root=args.mask_root,
        output_dir=args.output_dir,
        mist_dir=args.mist_dir,
        model_class=args.model_class,
        input_layout=args.input_layout,  # type: ignore[arg-type]
        in_channels=args.in_channels,
        outputs_are_probs=args.outputs_are_probs,
        clip_len=args.clip_len,
        run_name=args.run_name,
        pretrained=args.pretrained,
        img_size=args.img_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        patience=args.patience,
        threshold=args.threshold,
        use_amp=not args.no_amp,
        resume=not args.no_resume,
        augment=not args.no_augment,
        overfit_samples=args.overfit_samples,
        frame_stride=args.frame_stride,
        val_frame_stride=args.val_frame_stride,
        use_mock=args.mock,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

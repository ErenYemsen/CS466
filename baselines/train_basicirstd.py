"""Training CLI for BasicIRSTD single-frame baselines (DNA-Net, ISTDU-Net)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any
import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from baselines.adapters import SoftIoUBCELoss, load_basicirstd_model
from baselines.dataset import (
    BaselineSingleFrameDataset,
    baseline_collate_fn,
    baseline_worker_init_fn,
)
from baselines.eval_baseline import collect_baseline_predictions
from eval.metrics import BoxDetectionEvaluator


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_mask_training_loop(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    output_dir: Path,
    run_config: dict[str, Any],
    epochs: int = 50,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    patience: int = 10,
    mask_threshold: float = 0.1,
    use_amp: bool = True,
    resume: bool = True,
    save_every: int = 5,
    pretrained: Path | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Shared training loop for mask baselines with AMP, auto-resume, and early stopping."""
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = bool(use_amp and device.type == "cuda")
    model = model.to(device)

    output_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = output_dir / "last.pt"
    best_ckpt_path = output_dir / "best.pt"

    criterion = SoftIoUBCELoss(bce_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 0
    best_score = -1.0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(str(last_ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if amp_enabled and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history = list(ckpt.get("history", []))
        print(f"Resumed '{run_config.get('run_name')}' from epoch {start_epoch} (best_score={best_score:.4f})")
    elif pretrained is not None:
        if pretrained.exists():
            raw = torch.load(str(pretrained), map_location=device, weights_only=False)
            state = raw.get("model", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
            model.load_state_dict(state, strict=False)
            print(f"Loaded pretrained baseline weights from {pretrained}")
        else:
            print(f"WARNING: --pretrained path not found: {pretrained} (training from scratch)")

    stopped_early = False
    for epoch in range(start_epoch, epochs):
        t_train_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps = 0
        train_iter = (
            tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{epochs} [train]",
                dynamic_ncols=True,
                leave=False,
            )
            if tqdm is not None
            else train_loader
        )
        for batch in train_iter:
            inputs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                probs = model(inputs)
            loss = criterion(probs, masks)

            if not torch.isfinite(loss):
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1
            if tqdm is not None:
                train_iter.set_postfix(loss=f"{running_loss / steps:.4f}", refresh=False)

        scheduler.step()
        train_sec = time.perf_counter() - t_train_start
        avg_loss = running_loss / max(1, steps)

        t_val_start = time.perf_counter()
        val_records = collect_baseline_predictions(
            model=model,
            loader=val_loader,
            device=device,
            mask_threshold=mask_threshold,
            progress_desc=f"Epoch {epoch + 1}/{epochs} [val]",
        )
        ev = BoxDetectionEvaluator(criterion="center_distance", threshold=3.0)
        for rec in val_records:
            ev.update(
                image_id=rec["image_id"],
                height=rec["height"],
                width=rec["width"],
                gt_boxes=rec["gt_boxes"],
                pred_boxes=rec["pred_boxes"],
                pred_scores=rec["pred_scores"],
            )
        val_metrics = ev.compute()
        val_sec = time.perf_counter() - t_val_start
        val_score = float(val_metrics["f1"]) if val_metrics["f1"] > 0 else -avg_loss * 1e-4

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "val_Pd": round(val_metrics["Pd"], 4),
            "val_Fa_per_frame": round(val_metrics["Fa_per_frame"], 4),
            "val_f1": round(val_metrics["f1"], 4),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_sec": round(train_sec, 1),
            "val_sec": round(val_sec, 1),
        })
        print(
            f"Epoch {epoch + 1}/{epochs} | loss={avg_loss:.4f} | "
            f"val_Pd={val_metrics['Pd']:.4f} val_Fa={val_metrics['Fa_per_frame']:.4f} "
            f"val_F1={val_metrics['f1']:.4f} | train={train_sec:.1f}s val={val_sec:.1f}s",
            flush=True,
        )

        improved = val_score > best_score
        if improved:
            best_score = val_score
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        should_stop = patience > 0 and epochs_no_improve >= patience
        if improved or not best_ckpt_path.exists():
            best_payload = {
                "epoch": epoch,
                "model": model.state_dict(),
                "best_score": best_score,
                "config": run_config,
            }
            torch.save(best_payload, str(best_ckpt_path))

        should_save_last = (
            (save_every > 0 and (epoch + 1) % save_every == 0)
            or epoch == epochs - 1
            or should_stop
        )
        if should_save_last:
            payload = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if amp_enabled else None,
                "best_score": best_score,
                "epochs_no_improve": epochs_no_improve,
                "config": run_config,
                "history": history,
            }
            torch.save(payload, str(last_ckpt_path))

        if should_stop:
            stopped_early = True
            print(f"Early stopping triggered at epoch {epoch + 1} (patience={patience}).")
            break

    (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "run_name": run_config.get("run_name"),
        "epochs_completed": len(history),
        "best_score": best_score,
        "stopped_early": stopped_early,
        "best_checkpoint": best_ckpt_path.as_posix(),
        "last_checkpoint": last_ckpt_path.as_posix(),
        "history": history,
    }


def train_basicirstd(
    model_name: str,
    manifest_path: Path,
    image_root: Path,
    output_dir: Path,
    mask_root: Path | None = None,
    basicirstd_dir: Path | None = Path("/content/third_party/BasicIRSTD"),
    model_class: str | None = None,
    run_name: str | None = None,
    pretrained: Path | None = None,
    img_size: int = 512,
    epochs: int = 50,
    batch_size: int = 8,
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
    seed: int = 42,
    device_str: str | None = None,
) -> dict[str, Any]:
    set_seed(seed)
    model = load_basicirstd_model(
        model_name=model_name,
        basicirstd_dir=basicirstd_dir,
        mode="train",
        model_class=model_class,
    )
    val_split = "train" if overfit_samples is not None else "val"
    train_ds = BaselineSingleFrameDataset(
        manifest_path=manifest_path,
        split="train",
        image_root=image_root,
        mask_root=mask_root,
        img_size=(img_size, img_size),
        augment=(augment and overfit_samples is None),
        max_samples=overfit_samples,
        frame_stride=frame_stride if overfit_samples is None else 1,
        compute_gt_boxes=False,
        seed=seed,
    )
    val_ds = BaselineSingleFrameDataset(
        manifest_path=manifest_path,
        split=val_split,
        image_root=image_root,
        mask_root=mask_root,
        img_size=(img_size, img_size),
        augment=False,
        max_samples=overfit_samples,
        frame_stride=1,
        compute_gt_boxes=True,
        seed=seed,
    )
    print(
        f"[{run_name or model_name}] train_samples={len(train_ds)} (frame_stride={train_ds.frame_stride}), "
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
        "run_name": run_name or model_name,
        "model": model_name,
        "model_class": model_class,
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
    parser = argparse.ArgumentParser(description="Train DNA-Net or ISTDU-Net via BasicIRSTD.")
    parser.add_argument("--model", type=str, required=True, choices=("dna_net", "istdu_net", "mock"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--basicirstd-dir", type=Path, default=Path("/content/third_party/BasicIRSTD"))
    parser.add_argument("--model-class", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--pretrained", type=Path, default=None)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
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
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_basicirstd(
        model_name=args.model,
        manifest_path=args.manifest,
        image_root=args.image_root,
        mask_root=args.mask_root,
        output_dir=args.output_dir,
        basicirstd_dir=args.basicirstd_dir,
        model_class=args.model_class,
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
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

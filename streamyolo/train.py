"""Training CLI for StreamYOLO-IRSTD with AMP, early stopping, and automatic checkpoint resume."""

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
import yaml

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from eval.metrics import BoxDetectionEvaluator
from streamyolo.dataset import (
    StreamYOLOIRSTDDataset,
    streamyolo_collate_fn,
    streamyolo_worker_init_fn,
)
from streamyolo.eval import collect_streamyolo_predictions
from streamyolo.model import build_streamyolo, load_pretrained_weights


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_experiment_preset(config_path: Path | None, experiment_name: str | None) -> dict[str, Any]:
    if config_path is None or experiment_name is None or not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    exps = cfg.get("streamyolo_experiments", {})
    if experiment_name not in exps:
        raise KeyError(f"Experiment '{experiment_name}' not found in {config_path}. Available: {sorted(exps)}")
    return dict(exps[experiment_name])


def train_streamyolo(
    manifest_path: Path,
    image_root: Path,
    output_dir: Path,
    mask_root: Path | None = None,
    run_name: str = "streamyolo_s_nwd",
    backbone: str = "streamyolo_s",
    loss_type: str = "nwd",
    nwd_c: float = 6.0,
    nwd_weight: float = 0.7,
    use_nwd_in_simota: bool = True,
    attention: str = "none",
    attention_locations: list[str] | None = None,
    pretrained: Path | None = None,
    img_size: int = 512,
    epochs: int = 50,
    batch_size: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    num_workers: int = 2,
    patience: int = 10,
    conf_thre: float = 0.1,
    use_amp: bool = True,
    resume: bool = True,
    augment: bool = True,
    overfit_samples: int | None = None,
    cache_ram: bool = False,
    save_every: int = 5,
    seed: int = 42,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Train StreamYOLO-IRSTD with automatic resume from ``last.pt`` and early stopping."""
    set_seed(seed)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = bool(use_amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    att_locs = list(attention_locations or [])

    output_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = output_dir / "last.pt"
    best_ckpt_path = output_dir / "best.pt"

    train_split = "train"
    val_split = "train" if overfit_samples is not None else "val"

    train_ds = StreamYOLOIRSTDDataset(
        manifest_path=manifest_path,
        split=train_split,
        image_root=image_root,
        mask_root=mask_root,
        img_size=(img_size, img_size),
        augment=(augment and overfit_samples is None),
        max_samples=overfit_samples,
        seed=seed,
        cache_ram=cache_ram,
    )
    val_ds = StreamYOLOIRSTDDataset(
        manifest_path=manifest_path,
        split=val_split,
        image_root=image_root,
        mask_root=mask_root,
        img_size=(img_size, img_size),
        augment=False,
        max_samples=overfit_samples,
        seed=seed,
        cache_ram=cache_ram,
    )

    loader_kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "collate_fn": streamyolo_collate_fn,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["worker_init_fn"] = streamyolo_worker_init_fn

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(1, len(train_ds))),
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, max(1, len(val_ds))),
        shuffle=False,
        **loader_kwargs,
    )

    model = build_streamyolo(
        backbone_name=backbone,
        num_classes=1,
        loss_type=loss_type,  # type: ignore[arg-type]
        nwd_c=nwd_c,
        nwd_weight=nwd_weight,
        use_nwd_in_simota=use_nwd_in_simota,
        attention=attention,
        attention_locations=att_locs,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    run_config: dict[str, Any] = {
        "run_name": run_name,
        "backbone": backbone,
        "loss": loss_type,
        "nwd_c": nwd_c,
        "nwd_weight": nwd_weight,
        "use_nwd_in_simota": use_nwd_in_simota,
        "attention": attention,
        "attention_locations": att_locs,
        "img_size": img_size,
        "seed": seed,
    }

    start_epoch = 0
    best_score = -1.0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(str(last_ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if amp_enabled and "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history = list(ckpt.get("history", []))
        print(f"Resumed '{run_name}' from epoch {start_epoch} (best_score={best_score:.4f})", flush=True)
    elif pretrained is not None:
        if pretrained.exists():
            report = load_pretrained_weights(model, pretrained, map_location=device)
            print(
                f"Loaded pretrained weights from {pretrained}: "
                f"{report['loaded']} tensors loaded, {len(report['skipped_shape'])} shape-skipped",
                flush=True,
            )
        else:
            print(f"WARNING: --pretrained path not found: {pretrained} (training from scratch)", flush=True)

    stopped_early = False
    for epoch in range(start_epoch, epochs):
        t_epoch_start = time.perf_counter()
        model.train()
        running_loss = torch.zeros((), device=device, dtype=torch.float32)
        running_reg = torch.zeros((), device=device, dtype=torch.float32)
        steps = 0

        train_iter = (
            tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{epochs} [train]",
                dynamic_ncols=True,
                leave=False,
                mininterval=0.5,
            )
            if tqdm is not None
            else train_loader
        )
        for batch in train_iter:
            inputs = batch["inputs"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                loss_dict = model(inputs, targets=targets, mode="off_pipe")
                loss = loss_dict["total_loss"]

            if not amp_enabled and not torch.isfinite(loss):
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += torch.nan_to_num(loss.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            running_reg += torch.nan_to_num(loss_dict["reg_loss"].detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            steps += 1
            if tqdm is not None and (steps % 20 == 0 or steps == len(train_loader)):
                train_iter.set_postfix(
                    loss=f"{float(running_loss.item()) / steps:.4f}",
                    refresh=False,
                )

        scheduler.step()
        avg_loss = float(running_loss.item()) / max(1, steps)
        avg_reg = float(running_reg.item()) / max(1, steps)
        t_train = time.perf_counter() - t_epoch_start

        t_val_start = time.perf_counter()
        val_records = collect_streamyolo_predictions(
            model,
            val_loader,
            device=device,
            conf_thre=conf_thre,
            progress_desc=f"Epoch {epoch + 1}/{epochs} [val]",
        )
        ev = BoxDetectionEvaluator(criterion="center_distance", threshold=3.0, nwd_c=nwd_c)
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
        t_val = time.perf_counter() - t_val_start
        # Use F1 as primary score; when early epochs have 0 detections, fall back to -avg_loss tie-breaker.
        val_score = float(val_metrics["f1"]) if val_metrics["f1"] > 0 else -avg_loss * 1e-4

        epoch_row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "train_reg_loss": round(avg_reg, 5),
            "val_Pd": round(val_metrics["Pd"], 4),
            "val_Fa_per_frame": round(val_metrics["Fa_per_frame"], 4),
            "val_f1": round(val_metrics["f1"], 4),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_sec": round(t_train, 2),
            "val_sec": round(t_val, 2),
        }
        history.append(epoch_row)
        print(
            f"Epoch {epoch + 1}/{epochs} | loss={avg_loss:.4f} | "
            f"val_Pd={val_metrics['Pd']:.4f} val_Fa={val_metrics['Fa_per_frame']:.4f} "
            f"val_F1={val_metrics['f1']:.4f} | train={t_train:.1f}s val={t_val:.1f}s",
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
            ckpt_payload = {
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
            torch.save(ckpt_payload, str(last_ckpt_path))

        if should_stop:
            stopped_early = True
            print(f"Early stopping triggered at epoch {epoch + 1} (patience={patience}).", flush=True)
            break

    history_path = output_dir / "train_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "run_name": run_name,
        "epochs_completed": len(history),
        "best_score": best_score,
        "stopped_early": stopped_early,
        "best_checkpoint": best_ckpt_path.as_posix(),
        "last_checkpoint": last_ckpt_path.as_posix(),
        "history": history,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train StreamYOLO-IRSTD.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--loss", type=str, default=None, choices=("iou", "nwd", "hybrid_nwd_iou"))
    parser.add_argument("--nwd-c", type=float, default=None)
    parser.add_argument("--nwd-weight", type=float, default=None)
    parser.add_argument("--use-nwd-in-simota", type=str, default=None, choices=("true", "false"))
    parser.add_argument("--attention", type=str, default=None, choices=("none", "cbam", "coordatt", "simam"))
    parser.add_argument("--attention-locations", type=str, default=None)
    parser.add_argument("--pretrained", type=Path, default=None)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--conf-thre", type=float, default=0.1)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--overfit-samples", type=int, default=None)
    parser.add_argument("--cache-ram", action="store_true", help="Preload uint8 images & GT boxes into RAM.")
    parser.add_argument(
        "--save-every",
        type=int,
        default=5,
        help="Save resume checkpoint last.pt every N epochs (best.pt always saves on improvement).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    preset = load_experiment_preset(args.config, args.experiment)

    backbone = args.backbone or preset.get("backbone", "streamyolo_s")
    loss_type = args.loss or preset.get("loss", "nwd")
    nwd_c = args.nwd_c if args.nwd_c is not None else float(preset.get("nwd_c", 6.0))
    nwd_weight = args.nwd_weight if args.nwd_weight is not None else float(preset.get("nwd_weight", 0.7))
    if args.use_nwd_in_simota is not None:
        use_nwd_in_simota = args.use_nwd_in_simota == "true"
    else:
        use_nwd_in_simota = bool(preset.get("use_nwd_in_simota", loss_type != "iou"))
    attention = args.attention or preset.get("attention", "none")
    if args.attention_locations is not None:
        att_locs = [s.strip() for s in args.attention_locations.split(",") if s.strip()]
    else:
        att_locs = list(preset.get("attention_locations", []))
    run_name = args.run_name or args.experiment or f"{backbone}_{loss_type}_{attention}"

    train_streamyolo(
        manifest_path=args.manifest,
        image_root=args.image_root,
        mask_root=args.mask_root,
        output_dir=args.output_dir,
        run_name=run_name,
        backbone=backbone,
        loss_type=loss_type,
        nwd_c=nwd_c,
        nwd_weight=nwd_weight,
        use_nwd_in_simota=use_nwd_in_simota,
        attention=attention,
        attention_locations=att_locs,
        pretrained=args.pretrained,
        img_size=args.img_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        patience=args.patience,
        conf_thre=args.conf_thre,
        use_amp=not args.no_amp,
        resume=not args.no_resume,
        augment=not args.no_augment,
        overfit_samples=args.overfit_samples,
        cache_ram=args.cache_ram,
        save_every=args.save_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

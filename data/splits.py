"""Deterministic sequence-wise dataset splitting and two-frame pair builders.

Uses only Python standard library modules so split manifests can be generated
and verified in any environment without heavy ML dependencies.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence

DEFAULT_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _natural_sort_key(text: str) -> list[int | str]:
    """Sort frame filenames naturally (e.g., 2.png before 10.png)."""
    parts = re.split(r"(\d+)", text)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def discover_sequences(
    root_dir: str | Path,
    image_exts: tuple[str, ...] = DEFAULT_IMAGE_EXTS,
) -> dict[str, list[str]]:
    """Discover sequence subdirectories and return sorted relative frame paths.

    Supports both flat sequence folders (``root/seq_01/*.png``) and nested
    frame folders (``root/seq_01/images/*.png`` or ``root/seq_01/img/*.png``).
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    ext_set = {ext.lower() for ext in image_exts}
    sequences: dict[str, list[str]] = {}

    for entry in sorted(root.iterdir(), key=lambda p: _natural_sort_key(p.name)):
        if not entry.is_dir() or entry.name.startswith("."):
            continue

        # Prefer an explicit image subfolder if present alongside masks.
        search_dir = entry
        for candidate in ("images", "img", "imgs", "frames"):
            sub = entry / candidate
            if sub.is_dir():
                search_dir = sub
                break

        frames = [
            str(p.relative_to(root))
            for p in search_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in ext_set and not p.name.startswith(".")
        ]
        frames.sort(key=lambda rel: _natural_sort_key(Path(rel).name))
        if frames:
            sequences[entry.name] = frames

    return sequences


def _validate_disjoint_splits(
    train: Sequence[str],
    val: Sequence[str],
    test: Sequence[str],
) -> None:
    """Ensure zero sequence overlap across train, val, and test splits."""
    train_set, val_set, test_set = set(train), set(val), set(test)
    if train_set & val_set:
        raise ValueError(f"Overlap between train and val: {sorted(train_set & val_set)}")
    if train_set & test_set:
        raise ValueError(f"Overlap between train and test: {sorted(train_set & test_set)}")
    if val_set & test_set:
        raise ValueError(f"Overlap between val and test: {sorted(val_set & test_set)}")


def create_mist_split(
    train_seq_names: Sequence[str],
    test_seq_names: Sequence[str],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Split official MIST training sequences into train/val while keeping test fixed.

    Args:
        train_seq_names: Official MIST training sequence IDs (78 sequences).
        test_seq_names: Official MIST testing sequence IDs (42 sequences).
        val_ratio: Fraction of training sequences reserved for validation.
        seed: Random seed for reproducible shuffling.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    train_unique = sorted(set(train_seq_names), key=_natural_sort_key)
    test_unique = sorted(set(test_seq_names), key=_natural_sort_key)
    if len(train_unique) != len(train_seq_names):
        raise ValueError("Duplicate sequence names found in train_seq_names")
    if len(test_unique) != len(test_seq_names):
        raise ValueError("Duplicate sequence names found in test_seq_names")

    overlap = set(train_unique) & set(test_unique)
    if overlap:
        raise ValueError(f"Official train/test overlap detected: {sorted(overlap)}")

    rng = random.Random(seed)
    shuffled = list(train_unique)
    rng.shuffle(shuffled)

    val_count = max(1, round(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0
    val_seqs = sorted(shuffled[:val_count], key=_natural_sort_key)
    train_seqs = sorted(shuffled[val_count:], key=_natural_sort_key)
    _validate_disjoint_splits(train_seqs, val_seqs, test_unique)

    return {
        "dataset": "MIST",
        "seed": seed,
        "val_ratio_from_train": val_ratio,
        "counts": {
            "train": len(train_seqs),
            "val": len(val_seqs),
            "test": len(test_unique),
        },
        "splits": {
            "train": train_seqs,
            "val": val_seqs,
            "test": test_unique,
        },
    }


def _allocate_counts(total: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """Allocate integer counts for (train, val, test) using largest remainder."""
    raw = [total * r for r in ratios]
    floors = [int(x) for x in raw]
    remainder = total - sum(floors)
    order = sorted(range(3), key=lambda i: raw[i] - floors[i], reverse=True)
    for idx in order[:remainder]:
        floors[idx] += 1
    return floors[0], floors[1], floors[2]


def create_sequence_split(
    seq_names: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    scene_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Create a leak-free sequence-wise train/val/test split (e.g., for IRDST-real).

    If ``scene_map`` is provided (mapping sequence ID -> scene ID), sequences are
    stratified per scene so scene distributions remain balanced without splitting
    any sequence across partitions.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    unique_seqs = sorted(set(seq_names), key=_natural_sort_key)
    if len(unique_seqs) != len(seq_names):
        raise ValueError("Duplicate sequence names found in seq_names")

    rng = random.Random(seed)
    train_seqs: list[str] = []
    val_seqs: list[str] = []
    test_seqs: list[str] = []

    if scene_map is None:
        shuffled = list(unique_seqs)
        rng.shuffle(shuffled)
        n_train, n_val, _ = _allocate_counts(len(shuffled), (train_ratio, val_ratio, test_ratio))
        train_seqs = shuffled[:n_train]
        val_seqs = shuffled[n_train : n_train + n_val]
        test_seqs = shuffled[n_train + n_val :]
    else:
        by_scene: dict[str, list[str]] = defaultdict(list)
        for seq in unique_seqs:
            if seq not in scene_map:
                raise KeyError(f"Sequence '{seq}' missing from scene_map")
            by_scene[scene_map[seq]].append(seq)

        # Split within each scene when large enough; pool tiny scenes so val/test stay proportional.
        # Use cumulative target quotas across scenes so rounding ties alternate and global ratios hold.
        small_pool: list[str] = []
        cum_total = 0
        cum_counts = [0, 0, 0]
        ratios = (train_ratio, val_ratio, test_ratio)
        for scene in sorted(by_scene.keys(), key=_natural_sort_key):
            group = list(by_scene[scene])
            rng.shuffle(group)
            if len(group) < 5:
                small_pool.extend(group)
                continue
            g = len(group)
            cum_total += g
            deficits = [max(0.0, cum_total * r - c) for r, c in zip(ratios, cum_counts)]
            deficit_sum = sum(deficits)
            group_ratios = (
                (deficits[0] / deficit_sum, deficits[1] / deficit_sum, deficits[2] / deficit_sum)
                if deficit_sum > 0
                else ratios
            )
            n_train, n_val, n_test = _allocate_counts(g, group_ratios)
            cum_counts[0] += n_train
            cum_counts[1] += n_val
            cum_counts[2] += n_test
            train_seqs.extend(group[:n_train])
            val_seqs.extend(group[n_train : n_train + n_val])
            test_seqs.extend(group[n_train + n_val :])

        if small_pool:
            rng.shuffle(small_pool)
            g = len(small_pool)
            cum_total += g
            deficits = [max(0.0, cum_total * r - c) for r, c in zip(ratios, cum_counts)]
            deficit_sum = sum(deficits)
            pool_ratios = (
                (deficits[0] / deficit_sum, deficits[1] / deficit_sum, deficits[2] / deficit_sum)
                if deficit_sum > 0
                else ratios
            )
            n_train, n_val, _ = _allocate_counts(g, pool_ratios)
            train_seqs.extend(small_pool[:n_train])
            val_seqs.extend(small_pool[n_train : n_train + n_val])
            test_seqs.extend(small_pool[n_train + n_val :])

    train_seqs.sort(key=_natural_sort_key)
    val_seqs.sort(key=_natural_sort_key)
    test_seqs.sort(key=_natural_sort_key)
    _validate_disjoint_splits(train_seqs, val_seqs, test_seqs)

    return {
        "dataset": "IRDST-real" if scene_map is not None else "sequence_dataset",
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "stratified_by_scene": scene_map is not None,
        "counts": {
            "train": len(train_seqs),
            "val": len(val_seqs),
            "test": len(test_seqs),
        },
        "splits": {
            "train": train_seqs,
            "val": val_seqs,
            "test": test_seqs,
        },
    }


def build_two_frame_pairs(sequence_frames: Sequence[str]) -> list[tuple[str, str, int]]:
    """Build ``(prev_frame, curr_frame, frame_idx)`` pairs for offline StreamYOLO detection.

    For frame index ``t = 0``, duplicates ``f_0`` as ``(f_0, f_0)``.
    For ``t > 0``, pairs ``(f_{t-1}, f_t)`` to predict targets on frame ``t``.
    """
    if not sequence_frames:
        return []
    pairs: list[tuple[str, str, int]] = []
    for idx, curr in enumerate(sequence_frames):
        prev = sequence_frames[0] if idx == 0 else sequence_frames[idx - 1]
        pairs.append((prev, curr, idx))
    return pairs


def save_split_manifest(manifest: Mapping[str, Any], output_path: str | Path) -> Path:
    """Write a split manifest to formatted JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=False)
    return out


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate a split manifest JSON file."""
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    splits = manifest.get("splits", {})
    _validate_disjoint_splits(
        splits.get("train", []),
        splits.get("val", []),
        splits.get("test", []),
    )
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic sequence splits.")
    parser.add_argument("--dataset", choices=("mist", "irdst"), required=True)
    parser.add_argument("--root", type=Path, required=True, help="Dataset root directory.")
    parser.add_argument(
        "--test-root",
        type=Path,
        default=None,
        help="Optional separate test directory (used when MIST train/test are split on disk).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output JSON manifest path.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.dataset == "mist":
        if args.test_root is None:
            raise SystemExit("For --dataset mist, provide --root (train) and --test-root (test).")
        train_seqs = discover_sequences(args.root)
        test_seqs = discover_sequences(args.test_root)
        manifest = create_mist_split(
            list(train_seqs.keys()),
            list(test_seqs.keys()),
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        manifest["frames"] = {**train_seqs, **test_seqs}
    else:
        seqs = discover_sequences(args.root)
        manifest = create_sequence_split(
            list(seqs.keys()),
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        manifest["frames"] = seqs

    out_path = save_split_manifest(manifest, args.output)
    print(f"Saved split manifest to {out_path} with counts={manifest['counts']}")


if __name__ == "__main__":
    main()

"""Deterministic sequence-wise dataset splitting and frame/mask pair builders.

Uses only Python standard library modules so split manifests can be generated
and verified in any environment without heavy ML dependencies.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence

DEFAULT_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
IMAGE_SUBDIR_CANDIDATES = ("images", "image", "img", "imgs", "frames")
MASK_SUBDIR_CANDIDATES = ("masks", "mask", "gt", "gts", "labels", "annotations")
NUDT_MIRSDT_LOW_SNR_IDS = frozenset({"47", "56", "59", "76", "92", "101", "105", "119"})


def _natural_sort_key(text: str) -> list[int | str]:
    """Sort frame filenames naturally (e.g., 2.png before 10.png)."""
    parts = re.split(r"(\d+)", text)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def _collect_files(
    search_dir: Path,
    root: Path,
    ext_set: set[str],
    exclude_dirs: set[str] | None = None,
) -> list[str]:
    excluded = {d.lower() for d in (exclude_dirs or set())}
    files: list[str] = []
    for p in search_dir.rglob("*"):
        if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in ext_set:
            continue
        rel_from_search = p.relative_to(search_dir)
        if excluded and any(part.lower() in excluded for part in rel_from_search.parts[:-1]):
            continue
        files.append(p.relative_to(root).as_posix())
    files.sort(key=lambda rel: _natural_sort_key(Path(rel).name))
    return files


def discover_sequences(
    root_dir: str | Path,
    image_exts: tuple[str, ...] = DEFAULT_IMAGE_EXTS,
    subdir_candidates: tuple[str, ...] = IMAGE_SUBDIR_CANDIDATES,
    exclude_subdirs: tuple[str, ...] = MASK_SUBDIR_CANDIDATES,
) -> dict[str, list[str]]:
    """Discover sequence subdirectories and return naturally sorted POSIX relative paths.

    Supports both flat sequence folders (``root/seq_01/*.png``) and nested
    frame folders (``root/seq_01/images/*.png`` or ``root/seq_01/img/*.png``).
    When ``root/seq_01`` contains both an image subfolder and a mask subfolder,
    mask subfolders are excluded from image discovery.
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    ext_set = {ext.lower() for ext in image_exts}
    sequences: dict[str, list[str]] = {}

    for entry in sorted(root.iterdir(), key=lambda p: _natural_sort_key(p.name)):
        if not entry.is_dir() or entry.name.startswith("."):
            continue

        search_dir = entry
        matched_explicit = False
        for candidate in subdir_candidates:
            sub = entry / candidate
            if sub.is_dir():
                search_dir = sub
                matched_explicit = True
                break

        files = _collect_files(
            search_dir,
            root=root,
            ext_set=ext_set,
            exclude_dirs=None if matched_explicit else set(exclude_subdirs),
        )
        if files:
            sequences[entry.name] = files

    return sequences


def discover_mask_sequences(
    root_dir: str | Path,
    image_exts: tuple[str, ...] = DEFAULT_IMAGE_EXTS,
    require_explicit_subdir: bool = False,
) -> dict[str, list[str]]:
    """Discover per-sequence mask files under ``root_dir``.

    When ``require_explicit_subdir=True`` (used when masks live alongside images
    inside the same dataset root), only sequence folders that contain a recognized
    mask subfolder (e.g. ``masks/``, ``mask/``, ``gt/``) are collected.
    When ``require_explicit_subdir=False`` (used with a dedicated ``--mask-root``),
    flat sequence folders (``mask_root/seq_01/*.png``) are also supported.
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Mask root does not exist: {root}")

    ext_set = {ext.lower() for ext in image_exts}
    sequences: dict[str, list[str]] = {}

    for entry in sorted(root.iterdir(), key=lambda p: _natural_sort_key(p.name)):
        if not entry.is_dir() or entry.name.startswith("."):
            continue

        search_dir: Path | None = None
        for candidate in MASK_SUBDIR_CANDIDATES:
            sub = entry / candidate
            if sub.is_dir():
                search_dir = sub
                break

        if search_dir is None:
            if require_explicit_subdir:
                continue
            search_dir = entry

        files = _collect_files(
            search_dir,
            root=root,
            ext_set=ext_set,
            exclude_dirs=set(IMAGE_SUBDIR_CANDIDATES) if search_dir == entry else None,
        )
        if files:
            sequences[entry.name] = files

    return sequences


def align_sequence_masks(
    frame_sequences: Mapping[str, Sequence[str]],
    mask_sequences: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    """Align per-sequence mask paths 1-to-1 with frame paths by filename stem.

    Allows images and masks to use different extensions (e.g. ``.jpg``/``.bmp`` vs ``.png``)
    while verifying every frame has a matching mask.
    """
    aligned: dict[str, list[str]] = {}
    for seq_name, frames in frame_sequences.items():
        if seq_name not in mask_sequences:
            raise KeyError(f"Mask sequence '{seq_name}' missing for frames sequence '{seq_name}'")
        masks = list(mask_sequences[seq_name])
        stem_to_mask: dict[str, str] = {}
        for m in masks:
            stem = Path(m).stem
            if stem in stem_to_mask:
                raise ValueError(f"Duplicate mask filename stem '{stem}' in sequence '{seq_name}'")
            stem_to_mask[stem] = m

        matched_masks: list[str] = []
        for f in frames:
            stem = Path(f).stem
            if stem not in stem_to_mask:
                raise KeyError(
                    f"No mask matching frame '{f}' (stem '{stem}') in sequence '{seq_name}'"
                )
            matched_masks.append(stem_to_mask[stem])
        aligned[seq_name] = matched_masks
    return aligned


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
    """Split official MIST training sequences into train/val while keeping test fixed."""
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
    """Create a leak-free sequence-wise train/val/test split (e.g., for IRDST-real)."""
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


def get_sequence_frames_and_masks(
    manifest: Mapping[str, Any],
    seq_name: str,
) -> tuple[list[str], list[str]]:
    """Return aligned ``(frames, masks)`` relative paths for one sequence.

    If ``manifest`` includes a ``"masks"`` mapping, returns those exact mask paths.
    Otherwise falls back to using the same relative paths as ``frames`` (backwards
    compatibility with frames-only manifests where ``mask_root / rel_path`` mirrors
    ``image_root / rel_path``).
    """
    frames = list(manifest["frames"][seq_name])
    masks_map = manifest.get("masks")
    if masks_map is not None and seq_name in masks_map:
        masks = list(masks_map[seq_name])
        if len(masks) != len(frames):
            raise ValueError(
                f"Frame/mask count mismatch for sequence '{seq_name}': "
                f"{len(frames)} frames vs {len(masks)} masks"
            )
        return frames, masks
    return frames, list(frames)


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
    frames_map = manifest.get("frames")
    masks_map = manifest.get("masks")
    if frames_map is not None and masks_map is not None:
        for seq_name, frames in frames_map.items():
            if seq_name in masks_map and len(masks_map[seq_name]) != len(frames):
                raise ValueError(
                    f"Manifest frame/mask count mismatch in sequence '{seq_name}': "
                    f"{len(frames)} vs {len(masks_map[seq_name])}"
                )
    return manifest


def _extract_trailing_int_id(seq_name: str) -> str | None:
    match = re.search(r"(\d+)$", seq_name.strip())
    return str(int(match.group(1))) if match else None


def create_nudt_mirsdt_split(
    all_seq_names: Sequence[str],
    test_seq_names: Sequence[str] | None = None,
    low_snr_seq_names: Sequence[str] | None = None,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Create a NUDT-MIRSDT split manifest for zero-shot testing (and optional finetuning).

    When ``test_seq_names`` is omitted, all discovered sequences are placed in ``test``
    (zero-shot cross-dataset evaluation). Sequences matching official ``SNR <= 3`` IDs
    (``[47, 56, 59, 76, 92, 101, 105, 119]``) are automatically grouped under
    ``splits["test_low_snr"]``.
    """
    unique_all = sorted(set(all_seq_names), key=_natural_sort_key)
    if len(unique_all) != len(all_seq_names):
        raise ValueError("Duplicate sequence names found in all_seq_names")

    if test_seq_names is None:
        train_seqs: list[str] = []
        val_seqs: list[str] = []
        test_seqs = list(unique_all)
    else:
        test_seqs = sorted(set(test_seq_names), key=_natural_sort_key)
        train_pool = [s for s in unique_all if s not in set(test_seqs)]
        if len(train_pool) > 1:
            rng = random.Random(seed)
            shuffled = list(train_pool)
            rng.shuffle(shuffled)
            val_count = max(1, round(len(shuffled) * val_ratio))
            val_seqs = sorted(shuffled[:val_count], key=_natural_sort_key)
            train_seqs = sorted(shuffled[val_count:], key=_natural_sort_key)
        else:
            train_seqs = train_pool
            val_seqs = []

    _validate_disjoint_splits(train_seqs, val_seqs, test_seqs)

    if low_snr_seq_names is not None:
        low_snr_set = set(low_snr_seq_names)
        test_low_snr = sorted([s for s in test_seqs if s in low_snr_set], key=_natural_sort_key)
    else:
        test_low_snr = sorted(
            [s for s in test_seqs if _extract_trailing_int_id(s) in NUDT_MIRSDT_LOW_SNR_IDS],
            key=_natural_sort_key,
        )

    counts = {"train": len(train_seqs), "val": len(val_seqs), "test": len(test_seqs)}
    splits_dict: dict[str, list[str]] = {"train": train_seqs, "val": val_seqs, "test": test_seqs}
    if test_low_snr:
        splits_dict["test_low_snr"] = test_low_snr
        counts["test_low_snr"] = len(test_low_snr)

    return {
        "dataset": "NUDT-MIRSDT",
        "seed": seed,
        "counts": counts,
        "splits": splits_dict,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic sequence splits.")
    parser.add_argument("--dataset", choices=("mist", "irdst", "nudt_mirsdt"), required=True)
    parser.add_argument("--root", type=Path, required=True, help="Dataset image root directory.")
    parser.add_argument(
        "--test-root",
        type=Path,
        default=None,
        help="Optional separate test image directory (used when MIST train/test are split on disk).",
    )
    parser.add_argument(
        "--mask-root",
        type=Path,
        default=None,
        help="Optional separate mask root directory (otherwise auto-detects masks/ subfolders under --root).",
    )
    parser.add_argument(
        "--test-mask-root",
        type=Path,
        default=None,
        help="Optional separate test mask root directory for MIST.",
    )
    parser.add_argument(
        "--train-list",
        type=Path,
        default=None,
        help="Optional text file listing official MIST training sequence IDs (defaults to <root>/train.txt).",
    )
    parser.add_argument(
        "--test-list",
        type=Path,
        default=None,
        help="Optional text file listing official MIST test sequence IDs (defaults to <root>/val_all.txt or test.txt).",
    )
    parser.add_argument(
        "--hard-list",
        type=Path,
        default=None,
        help="Optional text file listing official MIST-Hard sequence IDs (defaults to <root>/val_hard.txt if present).",
    )
    parser.add_argument(
        "--scene-map",
        type=Path,
        default=None,
        help="Optional JSON mapping sequence_id -> scene_id for scene-stratified splitting.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output JSON manifest path.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    return parser.parse_args()


def _prefix_relative_paths(
    seqs: Mapping[str, Sequence[str]],
    sub_root: Path,
    base_root: Path,
) -> dict[str, list[str]]:
    rel_prefix = sub_root.resolve().relative_to(base_root.resolve()).as_posix()
    if rel_prefix in ("", "."):
        return {k: list(v) for k, v in seqs.items()}
    return {k: [f"{rel_prefix}/{p}" for p in v] for k, v in seqs.items()}


def _read_sequence_list(path: Path) -> list[str]:
    """Read non-empty sequence IDs from a newline-delimited text file."""
    seen: set[str] = set()
    items: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        seq = raw.strip()
        if seq and seq not in seen:
            seen.add(seq)
            items.append(seq)
    return items


def _find_first_subdir(root: Path, candidates: Sequence[str]) -> Path | None:
    for name in candidates:
        sub = root / name
        if sub.is_dir():
            return sub
    return None


def main() -> None:
    args = _parse_args()
    if args.dataset == "mist":
        if args.test_root is None:
            train_list_path = args.train_list or (args.root / "train.txt")
            if args.test_list is not None:
                test_list_path = args.test_list
            elif (args.root / "val_all.txt").is_file():
                test_list_path = args.root / "val_all.txt"
            else:
                test_list_path = args.root / "test.txt"

            if not train_list_path.is_file() or not test_list_path.is_file():
                raise SystemExit(
                    "For --dataset mist, either provide --root <MIST> containing train.txt & val_all.txt "
                    "(or --train-list/--test-list), or provide both --root (train) and --test-root (test)."
                )

            img_dir = _find_first_subdir(args.root, IMAGE_SUBDIR_CANDIDATES) or args.root
            all_seqs = discover_sequences(img_dir)
            train_ids = _read_sequence_list(train_list_path)
            test_ids = _read_sequence_list(test_list_path)

            missing = [s for s in (*train_ids, *test_ids) if s not in all_seqs]
            if missing:
                raise SystemExit(
                    f"MIST sequence IDs listed in txt files were not found under {img_dir}: {missing[:10]}"
                )

            manifest = create_mist_split(
                train_ids,
                test_ids,
                val_ratio=args.val_ratio,
                seed=args.seed,
            )

            hard_list_path = args.hard_list or (args.root / "val_hard.txt")
            if hard_list_path.is_file():
                hard_ids = _read_sequence_list(hard_list_path)
                missing_hard = [s for s in hard_ids if s not in all_seqs]
                if missing_hard:
                    raise SystemExit(
                        f"MIST-Hard sequence IDs not found under {img_dir}: {missing_hard[:10]}"
                    )
                leak_hard = sorted(
                    set(hard_ids) & (set(manifest["splits"]["train"]) | set(manifest["splits"]["val"]))
                )
                if leak_hard:
                    raise SystemExit(
                        f"MIST-Hard sequence IDs overlap train/val split: {leak_hard[:10]}"
                    )
                manifest["splits"]["test_hard"] = hard_ids
                manifest["counts"]["test_hard"] = len(hard_ids)

            used_seqs = {s: all_seqs[s] for s in (*train_ids, *test_ids)}
            manifest["frames"] = _prefix_relative_paths(used_seqs, img_dir, args.root)

            mask_dir = (
                args.mask_root
                if args.mask_root is not None
                else _find_first_subdir(args.root, MASK_SUBDIR_CANDIDATES)
            )
            if mask_dir is not None:
                all_masks = discover_mask_sequences(mask_dir, require_explicit_subdir=False)
                if all_masks:
                    aligned_masks = align_sequence_masks(used_seqs, all_masks)
                    try:
                        manifest["masks"] = _prefix_relative_paths(aligned_masks, mask_dir, args.root)
                    except ValueError:
                        manifest["masks"] = aligned_masks
        else:
            train_seqs = discover_sequences(args.root)
            test_seqs = discover_sequences(args.test_root)
            manifest = create_mist_split(
                list(train_seqs.keys()),
                list(test_seqs.keys()),
                val_ratio=args.val_ratio,
                seed=args.seed,
            )
            img_base = Path(os.path.commonpath([args.root.resolve(), args.test_root.resolve()]))
            manifest["frames"] = {
                **_prefix_relative_paths(train_seqs, args.root, img_base),
                **_prefix_relative_paths(test_seqs, args.test_root, img_base),
            }

            train_mask_root = args.mask_root if args.mask_root is not None else args.root
            test_mask_root = args.test_mask_root if args.test_mask_root is not None else args.test_root
            train_masks = (
                discover_mask_sequences(args.mask_root, require_explicit_subdir=False)
                if args.mask_root is not None
                else discover_mask_sequences(args.root, require_explicit_subdir=True)
            )
            test_masks = (
                discover_mask_sequences(args.test_mask_root, require_explicit_subdir=False)
                if args.test_mask_root is not None
                else discover_mask_sequences(args.test_root, require_explicit_subdir=True)
            )
            if train_masks and test_masks:
                mask_base = Path(os.path.commonpath([train_mask_root.resolve(), test_mask_root.resolve()]))
                aligned_train = align_sequence_masks(train_seqs, train_masks)
                aligned_test = align_sequence_masks(test_seqs, test_masks)
                manifest["masks"] = {
                    **_prefix_relative_paths(aligned_train, train_mask_root, mask_base),
                    **_prefix_relative_paths(aligned_test, test_mask_root, mask_base),
                }
    elif args.dataset == "irdst":
        seqs = discover_sequences(args.root)
        scene_map = None
        if args.scene_map is not None:
            with args.scene_map.open("r", encoding="utf-8") as f:
                scene_map = json.load(f)
        manifest = create_sequence_split(
            list(seqs.keys()),
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            scene_map=scene_map,
        )
        manifest["frames"] = seqs

        mask_seqs = (
            discover_mask_sequences(args.mask_root, require_explicit_subdir=False)
            if args.mask_root is not None
            else discover_mask_sequences(args.root, require_explicit_subdir=True)
        )
        if mask_seqs:
            manifest["masks"] = align_sequence_masks(seqs, mask_seqs)
    elif args.dataset == "nudt_mirsdt":
        img_dir = _find_first_subdir(args.root, IMAGE_SUBDIR_CANDIDATES) or args.root
        seqs = discover_sequences(img_dir)

        mask_dir = (
            args.mask_root
            if args.mask_root is not None
            else _find_first_subdir(args.root, MASK_SUBDIR_CANDIDATES)
        )
        if mask_dir is not None:
            mask_seqs = discover_mask_sequences(mask_dir, require_explicit_subdir=False)
        else:
            mask_seqs = discover_mask_sequences(args.root, require_explicit_subdir=True)

        # Ignore non-sequence helper folders (e.g. 'trajectory/' visualizations) that lack masks.
        if mask_seqs:
            seqs = {k: v for k, v in seqs.items() if k in mask_seqs}

        test_ids: list[str] | None = None
        test_list_path = args.test_list or (args.root / "test.txt")
        if test_list_path.is_file():
            id_to_seq = {
                _extract_trailing_int_id(k): k
                for k in seqs.keys()
                if _extract_trailing_int_id(k) is not None
            }
            matched: list[str] = []
            seen_m: set[str] = set()
            for raw_entry in _read_sequence_list(test_list_path):
                first_part = raw_entry.replace("\\", "/").split("/")[0].strip()
                cand = first_part if first_part in seqs else id_to_seq.get(_extract_trailing_int_id(first_part) or "")
                if cand and cand not in seen_m:
                    seen_m.add(cand)
                    matched.append(cand)
            if matched:
                test_ids = matched

        low_snr_ids: list[str] | None = None
        if args.hard_list is not None and args.hard_list.is_file():
            low_snr_ids = _read_sequence_list(args.hard_list)

        manifest = create_nudt_mirsdt_split(
            list(seqs.keys()),
            test_seq_names=test_ids,
            low_snr_seq_names=low_snr_ids,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        manifest["frames"] = _prefix_relative_paths(seqs, img_dir, args.root)

        if mask_seqs:
            aligned = align_sequence_masks(seqs, mask_seqs)
            if mask_dir is not None:
                try:
                    manifest["masks"] = _prefix_relative_paths(aligned, mask_dir, args.root)
                except ValueError:
                    manifest["masks"] = aligned
            else:
                manifest["masks"] = aligned

    out_path = save_split_manifest(manifest, args.output)
    has_masks = "masks" in manifest
    print(f"Saved split manifest to {out_path} with counts={manifest['counts']} (masks={has_masks})")


if __name__ == "__main__":
    main()

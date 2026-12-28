"""Pure-stdlib unit tests for deterministic sequence splitting and pair building."""

from pathlib import Path
import tempfile
import unittest

from data.splits import (
    align_sequence_masks,
    build_two_frame_pairs,
    create_mist_split,
    create_sequence_split,
    discover_mask_sequences,
    discover_sequences,
    get_sequence_frames_and_masks,
    load_split_manifest,
    save_split_manifest,
)


class TestSplits(unittest.TestCase):
    def test_create_mist_split_counts_determinism_and_disjoint(self) -> None:
        train_seqs = [f"train_seq_{i:03d}" for i in range(78)]
        test_seqs = [f"test_seq_{i:03d}" for i in range(42)]

        m1 = create_mist_split(train_seqs, test_seqs, val_ratio=0.15, seed=42)
        m2 = create_mist_split(train_seqs, test_seqs, val_ratio=0.15, seed=42)

        self.assertEqual(m1, m2)
        self.assertEqual(m1["counts"]["val"], 12)
        self.assertEqual(m1["counts"]["train"], 66)
        self.assertEqual(m1["counts"]["test"], 42)

        s_train = set(m1["splits"]["train"])
        s_val = set(m1["splits"]["val"])
        s_test = set(m1["splits"]["test"])
        self.assertTrue(s_train.isdisjoint(s_val))
        self.assertTrue(s_train.isdisjoint(s_test))
        self.assertTrue(s_val.isdisjoint(s_test))
        self.assertEqual(s_train | s_val, set(train_seqs))
        self.assertEqual(s_test, set(test_seqs))

    def test_create_sequence_split_proportions_and_stratification(self) -> None:
        seqs = []
        scene_map = {}
        for scene_idx in range(10):
            for seq_idx in range(10):
                name = f"scene{scene_idx:02d}_seq{seq_idx:02d}"
                seqs.append(name)
                scene_map[name] = f"scene_{scene_idx:02d}"

        manifest = create_sequence_split(
            seqs,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
            scene_map=scene_map,
        )

        self.assertEqual(manifest["counts"]["train"], 70)
        self.assertEqual(manifest["counts"]["val"], 15)
        self.assertEqual(manifest["counts"]["test"], 15)

        s_train = set(manifest["splits"]["train"])
        s_val = set(manifest["splits"]["val"])
        s_test = set(manifest["splits"]["test"])
        self.assertTrue(s_train.isdisjoint(s_val))
        self.assertTrue(s_train.isdisjoint(s_test))
        self.assertTrue(s_val.isdisjoint(s_test))
        self.assertEqual(len(s_train | s_val | s_test), 100)

    def test_build_two_frame_pairs(self) -> None:
        frames = ["000.png", "001.png", "002.png"]
        pairs = build_two_frame_pairs(frames)
        self.assertEqual(
            pairs,
            [
                ("000.png", "000.png", 0),
                ("000.png", "001.png", 1),
                ("001.png", "002.png", 2),
            ],
        )
        self.assertEqual(build_two_frame_pairs([]), [])

    def test_discover_and_manifest_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for seq in ("seq_1", "seq_2"):
                img_dir = root / seq / "images"
                img_dir.mkdir(parents=True)
                for idx in (1, 2, 10):
                    (img_dir / f"{idx}.png").write_bytes(b"")

            discovered = discover_sequences(root)
            self.assertEqual(list(discovered.keys()), ["seq_1", "seq_2"])
            self.assertEqual(
                discovered["seq_1"],
                ["seq_1/images/1.png", "seq_1/images/2.png", "seq_1/images/10.png"],
            )

            manifest = create_sequence_split(
                [f"s{i}" for i in range(20)],
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                seed=7,
            )
            out_json = root / "splits" / "test_split.json"
            save_split_manifest(manifest, out_json)
            loaded = load_split_manifest(out_json)
            self.assertEqual(loaded, manifest)

    def test_discover_and_align_masks_in_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for seq in ("seq_1", "seq_2"):
                img_dir = root / seq / "images"
                mask_dir = root / seq / "masks"
                img_dir.mkdir(parents=True)
                mask_dir.mkdir(parents=True)
                for idx in (1, 2, 10):
                    (img_dir / f"{idx}.jpg").write_bytes(b"")
                    (mask_dir / f"{idx}.png").write_bytes(b"")

            frames = discover_sequences(root)
            masks = discover_mask_sequences(root, require_explicit_subdir=True)
            aligned = align_sequence_masks(frames, masks)

            self.assertEqual(
                frames["seq_1"],
                ["seq_1/images/1.jpg", "seq_1/images/2.jpg", "seq_1/images/10.jpg"],
            )
            self.assertEqual(
                aligned["seq_1"],
                ["seq_1/masks/1.png", "seq_1/masks/2.png", "seq_1/masks/10.png"],
            )

            manifest = {
                "splits": {"train": ["seq_1"], "val": ["seq_2"], "test": []},
                "frames": frames,
                "masks": aligned,
            }
            out_json = save_split_manifest(manifest, root / "split.json")
            loaded = load_split_manifest(out_json)
            f_list, m_list = get_sequence_frames_and_masks(loaded, "seq_1")
            self.assertEqual(f_list, frames["seq_1"])
            self.assertEqual(m_list, aligned["seq_1"])

            # Backwards compatibility when manifest has frames only
            frames_only = {"splits": {"train": ["seq_1"], "val": [], "test": []}, "frames": frames}
            f_fb, m_fb = get_sequence_frames_and_masks(frames_only, "seq_1")
            self.assertEqual(f_fb, m_fb)

    def test_mist_cli_prefixes_train_and_test_paths_under_common_root(self) -> None:
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmpdir:
            mist_root = Path(tmpdir) / "MIST"
            for part, seqs in (("train", ("seq_1", "seq_2", "seq_3")), ("test", ("seq_4",))):
                for seq in seqs:
                    (mist_root / part / seq / "images").mkdir(parents=True)
                    (mist_root / part / seq / "masks").mkdir(parents=True)
                    (mist_root / part / seq / "images" / "0001.png").write_bytes(b"")
                    (mist_root / part / seq / "masks" / "0001.png").write_bytes(b"")

            out_json = Path(tmpdir) / "mist_split.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "data.splits",
                    "--dataset",
                    "mist",
                    "--root",
                    str(mist_root / "train"),
                    "--test-root",
                    str(mist_root / "test"),
                    "--output",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            loaded = load_split_manifest(out_json)
            self.assertEqual(loaded["frames"]["seq_1"], ["train/seq_1/images/0001.png"])
            self.assertEqual(loaded["masks"]["seq_1"], ["train/seq_1/masks/0001.png"])
            self.assertEqual(loaded["frames"]["seq_4"], ["test/seq_4/images/0001.png"])
            self.assertEqual(loaded["masks"]["seq_4"], ["test/seq_4/masks/0001.png"])
            # Single --image-root / --mask-root resolves both train and test paths
            self.assertTrue((mist_root / loaded["frames"]["seq_1"][0]).exists())
            self.assertTrue((mist_root / loaded["frames"]["seq_4"][0]).exists())

    def test_mist_cli_official_flat_layout_with_txt_lists(self) -> None:
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmpdir:
            mist_root = Path(tmpdir) / "MIST"
            for seq in ("1", "2", "5", "6", "8", "10", "11"):
                (mist_root / "image" / seq).mkdir(parents=True)
                (mist_root / "mask" / seq).mkdir(parents=True)
                (mist_root / "image" / seq / "0001.png").write_bytes(b"")
                (mist_root / "mask" / seq / "0001.png").write_bytes(b"")

            # Omit trailing newline to mirror official MIST txt files
            (mist_root / "train.txt").write_text("1\n2\n5\n6\n8", encoding="utf-8")
            (mist_root / "val_all.txt").write_text("10\n11", encoding="utf-8")
            (mist_root / "val_hard.txt").write_text("11", encoding="utf-8")

            out_json = Path(tmpdir) / "mist_split.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "data.splits",
                    "--dataset",
                    "mist",
                    "--root",
                    str(mist_root),
                    "--output",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            loaded = load_split_manifest(out_json)
            self.assertEqual(loaded["counts"]["train"] + loaded["counts"]["val"], 5)
            self.assertEqual(loaded["counts"]["test"], 2)
            self.assertEqual(loaded["splits"]["test_hard"], ["11"])
            self.assertEqual(loaded["frames"]["1"], ["image/1/0001.png"])
            self.assertEqual(loaded["masks"]["1"], ["mask/1/0001.png"])
            self.assertTrue((mist_root / loaded["frames"]["1"][0]).exists())
            self.assertTrue((mist_root / loaded["masks"]["1"][0]).exists())


if __name__ == "__main__":
    unittest.main()

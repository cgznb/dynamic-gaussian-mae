"""CPU contracts for nested masks, fixed training masks and complete shard merges."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import importlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType
import unittest
from unittest import mock

import numpy as np
import torch

SUITE = Path(__file__).resolve().parents[1]
PACKAGE = "_gmae_extended_encoder_test"
package = ModuleType(PACKAGE)
package.__path__ = [str(SUITE)]
sys.modules[PACKAGE] = package
encoder = importlib.import_module(PACKAGE + ".encoder")
extract = importlib.import_module(PACKAGE + ".extract")
data = importlib.import_module(PACKAGE + ".data")


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MaskContracts(unittest.TestCase):
    def test_all_masks_nested_and_batch_order_independent(self):
        names = ["000001.jpg", "000002.jpg", "001000.jpg"]
        masks = {condition: encoder.make_visible_mask(names, condition, 1044, 572)
                 for condition in extract.CONDITIONS}
        ratios = (0, .25, .5, .75, .9)
        for condition, ratio in zip(extract.CONDITIONS, ratios):
            self.assertEqual(masks[condition].sum(1).tolist(), [572 - int(572 * ratio)] * 3)
            single = encoder.make_visible_mask([names[1]], condition, 1044, 572)
            reverse = encoder.make_visible_mask(names[::-1], condition, 1044, 572)
            self.assertTrue(torch.equal(single[0], masks[condition][1]))
            self.assertTrue(torch.equal(reverse.flip(0), masks[condition]))
        for less, more in zip(extract.CONDITIONS, extract.CONDITIONS[1:]):
            self.assertTrue(bool((~masks[more] | masks[less]).all()))

    def test_existing_conditions_match_previous_frozen_encoder_bytes(self):
        old_path = SUITE.parent / "downstream_celeba_20261112" / "encoder.py"
        if not old_path.exists():
            self.skipTest("Historical encoder source is unavailable in this portable checkout")
        old = load_file("_old_gmae_encoder_regression", old_path)
        names = ["000003.jpg", "123456.jpg"]
        for condition in ("clean", "mask50", "mask75"):
            self.assertTrue(torch.equal(encoder.make_visible_mask(names, condition, 1044, 572),
                                        old.make_visible_mask(names, condition, 1044, 572)))

    def test_shard_ranges_partition_uneven_official_split_exactly(self):
        ranges = [extract.shard_bounds(11, i, 3) for i in range(3)]
        self.assertEqual(ranges, [(0, 3), (3, 7), (7, 11)])
        self.assertEqual([j for start, stop in ranges for j in range(start, stop)], list(range(11)))
        for arguments in ((2, 0, 3), (0, 0, 1), (3, 3, 3), (3, -1, 3)):
            with self.assertRaises(ValueError):
                extract.shard_bounds(*arguments)


class CacheContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        cls.config = dict(image_size=(16, 24), patch_size=4, channels=3, encoder_dim=384,
                          encoder_depth=1, encoder_heads=4, encoder_dim_head=16,
                          pool="cls", dropout=.1, emb_dropout=0.)
        embedding = torch.nn.Sequential(torch.nn.LayerNorm(48), torch.nn.Linear(48, 384), torch.nn.LayerNorm(384))
        trunk = encoder.Transformer(384, 1, 4, 16, 1536, .1)
        cls.state = {"patch_to_emb." + key: value for key, value in embedding.state_dict().items()}
        cls.state.update({"encoder." + key: value for key, value in trunk.state_dict().items()})
        cls.state.update(pos_embedding=torch.randn(1, 25, 384), cls_token=torch.randn(1, 1, 384))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.checkpoint = self.root / "encoder.pt"
        torch.save(dict(model_config=self.config, state_dict=self.state), self.checkpoint)
        names = [f"{i:06d}.jpg" for i in range(1, 13)]
        self.metadata = dict(names=names, splits=np.array([0] * 8 + [1] * 2 + [2] * 2, dtype=np.int8),
                             attributes=np.zeros((12, 40), dtype=np.float32),
                             landmarks=np.ones((12, 5, 2), dtype=np.float32),
                             name_to_index={name: i for i, name in enumerate(names)},
                             hashes={"list_eval_partition.txt": {"sha256": "fixture-partition"}})

        class FakeImages(torch.utils.data.Dataset):
            def __init__(self, root, names):
                self.names = list(names)

            def __len__(self):
                return len(self.names)

            def __getitem__(self, index):
                name = self.names[index]
                return torch.full((3, 16, 24), int(name[:6]) / 20), name

        self.metadata_patch = mock.patch.object(extract, "load_metadata", return_value=self.metadata)
        self.dataset_patch = mock.patch.object(extract, "CelebADataset", FakeImages)
        self.metadata_patch.start(); self.dataset_patch.start()
        self.stdout = redirect_stdout(io.StringIO()); self.stdout.__enter__()

    def tearDown(self):
        self.stdout.__exit__(None, None, None)
        self.dataset_patch.stop(); self.metadata_patch.stop()
        self.temporary.cleanup()

    def args(self, name="cache", **changes):
        values = dict(checkpoint=self.checkpoint, data_root=self.root, split="train", condition="mask50",
                      outdir=self.root / name, batch_size=2, workers=0, device="cpu", mask_seed=1044,
                      model_id="fixture", limit=None, torch_threads=2, shard_index=None,
                      num_shards=None, merge_shards=None)
        values.update(changes)
        return argparse.Namespace(**values)

    def shards(self, condition="mask50"):
        directories = []
        for index, batch in enumerate((1, 2, 3)):
            args = self.args(f"shard{index}", shard_index=index, num_shards=3,
                             batch_size=batch, condition=condition)
            result = extract.extract(args)
            self.assertEqual(result["execution_kind"], "split_shard")
            directories.append(args.outdir)
        return directories

    def test_masked_training_is_explicitly_fixed_and_full_cache_recovery_is_cpu_only(self):
        for condition in ("clean", "mask50", "mask75"):
            args = self.args(condition, condition=condition)
            receipt = extract.extract(args)
            metadata = json.loads((args.outdir / "metadata.json").read_text())
            self.assertEqual(receipt["execution_kind"], "full_split")
            self.assertFalse(metadata["mask_resampled_each_epoch"])
            self.assertIn("fixed", metadata["mask_cache_policy"])
            with mock.patch.object(torch.cuda, "set_device", side_effect=AssertionError("No CUDA for recovery")), \
                    mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError("No CUDA for recovery")), \
                    mock.patch.object(extract.FrozenEncoder, "load", side_effect=AssertionError("No model construction for recovery")):
                self.assertEqual(extract.validate_completed_args(args), receipt)
            changed = self.args(condition, condition=condition, batch_size=3)
            with self.assertRaisesRegex(ValueError, "identity differs"):
                extract.validate_completed_args(changed)
        for condition in ("mask25", "mask90"):
            with self.assertRaisesRegex(ValueError, "Training caches support"):
                extract.extract(self.args(condition, condition=condition))

    def test_extended_evaluation_masks_extract_with_finite_features(self):
        for condition in ("mask25", "mask90"):
            args = self.args(condition, split="val", condition=condition)
            extract.extract(args)
            for feature in ("global", "cls", "mean_cls", "spatial"):
                self.assertTrue(np.isfinite(np.load(args.outdir / f"{feature}.npy")).all())

    def test_shards_merge_in_official_order_with_different_batches_and_readable_full_cache(self):
        shards = self.shards()
        args = self.args("merged", merge_shards=shards[::-1], batch_size=999, device="cuda:0")
        with mock.patch.object(extract, "CelebADataset", side_effect=AssertionError("Merge must not read images")), \
                mock.patch.object(extract.FrozenEncoder, "load", side_effect=AssertionError("Merge must not load an encoder")), \
                mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError("Merge must not initialize CUDA")):
            receipt = extract.merge_shards(args.merge_shards, args, chunk_rows=2)
            self.assertEqual(extract.validate_completed_args(args), receipt)
        self.assertEqual(receipt["execution_kind"], "full_split")
        self.assertEqual(receipt["merged_shards"], 3)
        metadata = json.loads((args.outdir / "metadata.json").read_text())
        self.assertEqual([item["batch_size"] for item in metadata["merge_sources"]], [1, 2, 3])
        self.assertEqual(json.loads((args.outdir / "names.json").read_text()), self.metadata["names"][:8])
        self.assertEqual(metadata["extraction_signature"], json.loads((shards[0] / "metadata.json").read_text())["extraction_signature"])
        for feature in ("global", "cls", "mean_cls", "spatial"):
            expected = np.concatenate([np.load(path / f"{feature}.npy") for path in shards])
            np.testing.assert_array_equal(np.load(args.outdir / f"{feature}.npy"), expected)
        old_root = SUITE.parent / "downstream_celeba_20261112"
        if old_root.exists():
            old_metrics = load_file("_old_metrics_for_cache", old_root / "metrics.py")
            with mock.patch.dict(sys.modules, {"data": data, "metrics": old_metrics}):
                old_probe = load_file("_old_probe_for_cache", old_root / "train_probe.py")
            cache = old_probe.FeatureCache(args.outdir, "attributes", self.metadata, expected_split="train")
            self.assertEqual(cache.features.shape, (8, 384))

    def test_merge_rejects_missing_duplicate_or_overlapping_shards(self):
        shards = self.shards()
        with self.assertRaisesRegex(ValueError, "missing shards"):
            extract.merge_shards(shards[:2], self.args("missing"))
        with self.assertRaisesRegex(ValueError, "distinct source"):
            extract.merge_shards([shards[0], shards[0], shards[2]], self.args("duplicate_path"))
        copied = self.root / "duplicate_index"
        shutil.copytree(shards[0], copied)
        with self.assertRaisesRegex(ValueError, "duplicate indices"):
            extract.merge_shards([shards[0], copied, shards[2]], self.args("duplicate_index_merge"))

    def test_merge_rejects_mixed_mask_signature_and_checkpoint(self):
        shards = self.shards()
        wrong = self.args("different_seed", shard_index=1, num_shards=3, mask_seed=1045)
        extract.extract(wrong)
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            extract.merge_shards([shards[0], wrong.outdir, shards[2]], self.args("mixed"))
        altered = dict(self.state)
        altered["cls_token"] = altered["cls_token"] + 1
        torch.save(dict(model_config=self.config, state_dict=altered), self.checkpoint)
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            extract.merge_shards(shards, self.args("changed_checkpoint"))

    def test_merge_rejects_incomplete_receipt_and_tampered_array(self):
        shards = self.shards()
        completion = shards[1] / "completion.json"
        original = completion.read_text()
        broken = json.loads(original); broken["completed"] = False
        completion.write_text(json.dumps(broken))
        with self.assertRaisesRegex(ValueError, "completion receipt"):
            extract.merge_shards(shards, self.args("incomplete"))
        completion.write_text(original)
        values = np.load(shards[1] / "global.npy", mmap_mode="r+")
        values[0, 0] = 99
        values.flush(); del values
        with self.assertRaisesRegex(ValueError, "file hash mismatch"):
            extract.merge_shards(shards, self.args("tampered"))

    def test_shard_and_bounded_identity_cannot_be_used_as_full_split(self):
        args = self.args("probe", limit=2)
        extract.extract(args)
        with self.assertRaisesRegex(ValueError, "identity differs"):
            extract.validate_completed_args(self.args("probe"))
        with self.assertRaisesRegex(ValueError, "cannot also"):
            extract.cache_expected_identity(self.args("bad", limit=2, shard_index=0, num_shards=3))
        with self.assertRaisesRegex(ValueError, "supplied together"):
            extract.cache_expected_identity(self.args("bad", shard_index=0))

    def test_cli_exposes_mask_conditions_shards_and_cpu_merge(self):
        parsed = extract.build_parser().parse_args([
            "--checkpoint", str(self.checkpoint), "--data-root", str(self.root), "--split", "val",
            "--condition", "mask90", "--outdir", str(self.root / "merged"),
            "--merge-shards", str(self.root / "s0"), str(self.root / "s1")])
        self.assertEqual(parsed.condition, "mask90")
        self.assertEqual(len(parsed.merge_shards), 2)


if __name__ == "__main__":
    unittest.main()

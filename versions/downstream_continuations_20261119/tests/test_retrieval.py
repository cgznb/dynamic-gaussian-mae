"""CPU contracts for gated same-image retrieval; no images or CUDA required."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
import retrieval as r


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.identity = {"model_id": "fixture", "checkpoint_sha256": "a" * 64,
                         "extraction_signature": "b" * 64}

    def write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def gate_fixture(self):
        out = self.root / "probes" / "fixture_head"
        out.mkdir(parents=True)
        for name in ("best.pt", "last.pt", "manifest.json", "validation_metrics.json", "history.json"):
            (out / name).write_text("fixture artifact: " + name)
        sha = r.file_hash(out / "best.pt")
        receipt = {"status": "completed", "completed": True, "test_used": False,
                   "best_checkpoint_sha256": sha,
                   "contract": {"train_cache": {"split": "train", "identity": self.identity},
                                "val_cache": {"split": "val", "identity": self.identity}},
                   "artifacts_sha256": {p.name: r.file_hash(p) for p in out.iterdir()}}
        self.write_json(out / "completion.json", receipt)
        self.write_json(self.root / "matrix.json", {"contract": {"suite_sha256": "c" * 64}, "jobs": {
            "fixture_head": {"status": "completed", "phase": "fit", "command": ["worker", "--outdir", str(out)],
                             "receipt": str(out / "completion.json"),
                             "receipt_sha256": r.file_hash(out / "completion.json")}}})
        gate = self.root / "validation_selection_complete.json"
        self.write_json(gate, {"completed": True, "test_used_for_selection": False,
                               "selected_heads": {"fixture_head": sha}, "expected_head_ids": ["fixture_head"],
                               "expected_head_count": 1, "suite_sha256": "c" * 64})
        return gate

    def cache_fixture(self, condition):
        out = self.root / ("test_" + condition)
        out.mkdir()
        names = ["000001.jpg", "000002.jpg", "000003.jpg"]
        features = np.zeros((3, 384), dtype=np.float16)
        features[:, :3] = np.eye(3)
        np.save(out / "global.npy", features)
        self.write_json(out / "names.json", names)
        from train_probe import names_hash
        meta = {**self.identity, "condition": condition, "names_sha256": names_hash(names),
                "execution_kind": "full_split", "split": "test", "annotation_hashes": {"fixture": "labels"},
                "mask_seed": 1044, "mask_protocol": "fixture", "feature_protocol": "fixture"}
        self.write_json(out / "metadata.json", meta)
        receipt = {"status": "completed", "completed": True, "names_sha256": names_hash(names),
                   "metadata_sha256": r.file_hash(out / "metadata.json"), "files": {
                       "names.json": {"sha256": r.file_hash(out / "names.json")},
                       "global.npy": {"sha256": r.file_hash(out / "global.npy"), "shape": [3, 384], "dtype": "float16"}}}
        self.write_json(out / "completion.json", receipt)
        metadata = {"names": names, "splits": np.full(3, 2), "hashes": {"fixture": "labels"},
                    "attributes": np.zeros((3, 40), dtype=np.float32)}
        return out, metadata

    def test_perfect_cosine_retrieval_and_chunking(self):
        gallery = np.eye(13, dtype=np.float32)
        for batch in (1, 4, 512):
            ranks = r.cosine_ranks(gallery, gallery * 5, batch_size=batch)
            np.testing.assert_array_equal(ranks, np.ones(13))
            self.assertEqual(r.rank_metrics(ranks)["mrr"], 1.0)

    def test_ties_have_stable_ranks_without_optimistic_recall(self):
        features = np.ones((12, 3), dtype=np.float32)
        ranks = r.cosine_ranks(features, features, batch_size=5)
        np.testing.assert_array_equal(ranks, np.arange(1, 13))
        metrics = r.rank_metrics(ranks)
        self.assertEqual(metrics["recall_at_1"], 1 / 12)
        self.assertEqual(metrics["recall_at_5"], 5 / 12)
        self.assertEqual(metrics["median_rank"], 6.5)

    def test_negative_rank_and_invalid_features_rejected(self):
        gallery = np.eye(2, dtype=np.float32)
        np.testing.assert_array_equal(r.cosine_ranks(gallery, gallery[::-1].copy()), [2, 2])
        for bad in (np.zeros((2, 2)), np.full((2, 2), np.nan)):
            with self.assertRaises(ValueError):
                r.cosine_ranks(gallery, bad)
        with self.assertRaises(ValueError):
            r.cosine_ranks(gallery, gallery, batch_size=513)

    def test_gate_requires_all_expected_heads_and_completed_fits(self):
        gate = self.gate_fixture()
        self.assertEqual(r.verify_selection_gate(gate)["selected_head_count"], 1)
        value = r.read_json(gate)
        value["expected_head_ids"].append("missing_head")
        self.write_json(gate, value)
        with self.assertRaisesRegex(ValueError, "expected head IDs"):
            r.verify_selection_gate(gate)
        value["expected_head_ids"].pop()
        self.write_json(gate, value)
        matrix = r.read_json(self.root / "matrix.json")
        matrix["jobs"]["fixture_head"]["status"] = "running"
        self.write_json(self.root / "matrix.json", matrix)
        with self.assertRaisesRegex(ValueError, "not completed"):
            r.verify_selection_gate(gate)

    def test_gate_rejects_changed_checkpoint_and_suite_namespace(self):
        gate = self.gate_fixture()
        value = r.read_json(gate)
        value["suite_sha256"] = "wrong"
        self.write_json(gate, value)
        with self.assertRaisesRegex(ValueError, "namespace"):
            r.verify_selection_gate(gate)
        value["suite_sha256"] = "c" * 64
        self.write_json(gate, value)
        (self.root / "probes" / "fixture_head" / "best.pt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            r.verify_selection_gate(gate)

    def test_gate_failure_precedes_any_test_or_annotation_read(self):
        args = argparse.Namespace(selection_gate=self.root / "missing_gate")
        with patch.object(r, "load_metadata") as load, patch.object(r, "FeatureCache") as cache:
            with self.assertRaises(FileNotFoundError):
                r.evaluate(args)
            load.assert_not_called()
            cache.assert_not_called()

    def test_feature_namespace_and_exact_filename_order_are_required(self):
        gate = r.verify_selection_gate(self.gate_fixture())
        gallery_dir, metadata = self.cache_fixture("clean")
        query_dir, _ = self.cache_fixture("mask50")
        gallery = r.FeatureCache(gallery_dir, "attributes", metadata, expected_split="test")
        query = r.FeatureCache(query_dir, "attributes", metadata, expected_split="test")
        r.verify_cache_pair(gallery, query, gate)
        query.names = list(reversed(query.names))
        with self.assertRaisesRegex(ValueError, "filenames/order"):
            r.verify_cache_pair(gallery, query, gate)
        query.names.reverse()
        query.identity = {**query.identity, "model_id": "another_model"}
        with self.assertRaisesRegex(ValueError, "namespaces"):
            r.verify_cache_pair(gallery, query, gate)

    def test_complete_evaluation_is_verified_and_reused_without_computing(self):
        gate = self.gate_fixture()
        gallery, metadata = self.cache_fixture("clean")
        query, _ = self.cache_fixture("mask75")
        args = argparse.Namespace(selection_gate=gate, data_root=self.root, gallery_cache=gallery,
                                  query_cache=query, outdir=self.root / "result", device="cpu", batch_size=2)
        with patch.object(r, "load_metadata", return_value=metadata):
            receipt = r.evaluate(args)
            self.assertEqual(receipt["metrics"]["recall_at_1"], 1.0)
            self.assertFalse(receipt["metrics"]["identity_recognition"])
            with patch.object(r, "cosine_ranks", side_effect=AssertionError("must reuse")):
                self.assertEqual(r.evaluate(args), receipt)
            (args.outdir / "metrics.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "artifact missing or changed"):
                r.evaluate(args)


if __name__ == "__main__":
    unittest.main()

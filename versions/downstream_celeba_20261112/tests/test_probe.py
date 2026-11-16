"""CPU-only contracts covering metrics, provenance, and interrupted fitting."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_probe as probe
from metrics import average_precision, roc_auc, attribute_metrics, landmark_metrics, validation_f1_thresholds


class MetricTests(unittest.TestCase):
    def test_ranking_ties(self):
        y = np.array([1, 0, 1, 0])
        scores = np.array([0.9, 0.9, 0.2, 0.1])
        self.assertAlmostEqual(average_precision(y, scores), 7 / 12)
        self.assertAlmostEqual(roc_auc(y, scores), 0.625)
        self.assertAlmostEqual(roc_auc(y, np.ones(4) * 0.5), 0.5)
        self.assertAlmostEqual(average_precision(y, np.ones(4) * 0.5), 0.5)

    def test_degenerate_and_nonfinite(self):
        y = np.array([[0, 1], [0, 1]])
        p = np.array([[0.3, 0.4], [0.8, 0.9]])
        thresholds = validation_f1_thresholds(y, p)
        metrics = attribute_metrics(y, p, thresholds)
        self.assertEqual(metrics["macro_ap_attributes"], 1)
        self.assertIsNone(metrics["macro_auroc"])
        self.assertEqual(metrics["macro_balanced_accuracy_attributes"], 0)
        self.assertEqual(metrics["per_attribute"][0]["fp"], 0)
        json.dumps(metrics, allow_nan=False)
        for invalid in (np.array([np.nan, 0.0]), np.array([1.1, 0.0])):
            with self.assertRaises(ValueError):
                average_precision([0, 1], invalid)
        with self.assertRaises(ValueError):
            average_precision([0, 2], [0.2, 0.5])

    def test_thresholds_from_validation_not_test(self):
        y = np.array([[0], [1], [1]])
        p = np.array([[0.2], [0.4], [0.8]])
        threshold = validation_f1_thresholds(y, p)
        self.assertEqual(threshold[0], 0.4)
        result = attribute_metrics([[1], [0]], [[0.3], [0.9]], threshold)
        self.assertEqual(result["per_attribute"][0]["threshold"], 0.4)
        self.assertEqual(result["per_attribute"][0]["f1"], 0)

    def test_landmark_crop_pixel_scaling(self):
        pixels = np.array([[[40, 70], [80, 70], [60, 100], [45, 130], [75, 130]]], dtype=float)
        target = pixels / [176, 208]
        pred = (pixels + [4, 0]) / [176, 208]
        metrics = landmark_metrics(target, pred)
        self.assertAlmostEqual(metrics["nme"], 0.1)
        self.assertAlmostEqual(metrics["mean_point_error_pixels"], 4.0)
        perfect = landmark_metrics(target, target)
        self.assertEqual(perfect["nme"], 0)
        self.assertEqual(perfect["ced_auc"], 1)
        pixels[:, 1] = pixels[:, 0]
        with self.assertRaises(ValueError):
            landmark_metrics(pixels, pixels)

    def test_train_only_standardization_and_order_independent_subset(self):
        features = np.array([[1, 0], [3, 0], [1000, 1000]], dtype=np.float16)
        mean, std = probe.fit_standardizer(features, np.array([0, 1]))
        np.testing.assert_array_equal(mean, [2, 0])
        np.testing.assert_array_equal(std, [1, 1])
        names = [f"{index:06}.jpg" for index in range(100)]
        left = {names[i] for i in probe.choose_subset(names, 0.1, 17)}
        reverse = names[::-1]
        right = {reverse[i] for i in probe.choose_subset(reverse, 0.1, 17)}
        self.assertEqual(left, right)
        self.assertEqual(len(left), 10)


class ProbeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(123)
        self.names = [f"{index:06}.jpg" for index in range(90)]
        self.metadata = {"names": self.names, "splits": np.repeat([0, 1, 2], [60, 20, 10]),
                         "attribute_names": [f"attr_{i}" for i in range(40)],
                         "hashes": {"annotations": "synthetic-only"}}
        self.targets = self.rng.integers(0, 2, (90, 40)).astype(np.float32)
        self.features = self.rng.normal(size=(90, 384)).astype(np.float16)
        for split, start, stop in (("train", 0, 60), ("val", 60, 80), ("test", 80, 90)):
            directory = self.root / split; directory.mkdir()
            names = self.names[start:stop]
            np.save(directory / "global.npy", self.features[start:stop])
            probe.atomic_json(directory / "names.json", names)
            meta = {"model_id": "synthetic", "checkpoint_sha256": "abc", "extraction_signature": "xyz",
                    "condition": "clean", "split": split, "execution_kind": "full_split",
                    "annotation_hashes": self.metadata["hashes"],
                    "names_sha256": probe.names_hash(names)}
            probe.atomic_json(directory / "metadata.json", meta)
            self.refresh_receipt(directory)
        self.load_patch = patch.object(probe, "load_metadata", return_value=self.metadata)
        self.target_patch = patch.object(probe, "task_targets", side_effect=lambda meta, names, task: self.targets[probe.metadata_indices(meta, names)])
        self.load_patch.start(); self.target_patch.start()
        torch.set_num_threads(1)

    def tearDown(self):
        self.load_patch.stop(); self.target_patch.stop(); self.tmp.cleanup()

    def refresh_receipt(self, directory):
        names = probe.read_json(directory / "names.json")
        files = {"names.json": {"sha256": probe.file_hash(directory / "names.json")}}
        for filename in ("global.npy", "spatial.npy"):
            if (directory / filename).exists():
                features = np.load(directory / filename, mmap_mode="r")
                files[filename] = {"sha256": probe.file_hash(directory / filename),
                                   "shape": list(features.shape), "dtype": str(features.dtype)}
        probe.atomic_json(directory / "completion.json", {"completed": True, "status": "complete",
                          "metadata_sha256": probe.file_hash(directory / "metadata.json"),
                          "names_sha256": probe.names_hash(names), "files": files})

    def args(self, output):
        return argparse.Namespace(command="train", task="attributes", train_cache=str(self.root / "train"),
                                  val_cache=str(self.root / "val"), data_root="synthetic", outdir=str(output),
                                  fraction=1.0, seed=17, device="cpu", epochs=3, patience=10,
                                  batch_size=16, lr=0.001, weight_decay=0.01)

    def test_train_evaluate_and_interrupted_resume(self):
        baseline = self.root / "baseline"
        receipt = probe.train_probe(self.args(baseline))
        self.assertTrue(receipt["completed"])
        resumed = self.root / "resumed"
        original_save = probe.atomic_checkpoint

        def interrupt(path, state):
            if Path(path).name == "last.pt" and state["next_epoch"] == 2:
                raise RuntimeError("simulated interruption before last checkpoint commit")
            original_save(path, state)

        with patch.object(probe, "atomic_checkpoint", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                probe.train_probe(self.args(resumed))
        probe.train_probe(self.args(resumed))
        for filename in ("last.pt", "best.pt"):
            left, right = probe.load_checkpoint(baseline / filename), probe.load_checkpoint(resumed / filename)
            self.assertEqual(left["best_epoch"], right["best_epoch"])
            for key in left["head"]:
                torch.testing.assert_close(left["head"][key], right["head"][key], rtol=0, atol=0)
            np.testing.assert_array_equal(left["thresholds"], right["thresholds"])
        evaluation = argparse.Namespace(checkpoint=str(resumed / "best.pt"), cache=str(self.root / "test"),
                                        data_root="synthetic", outdir=str(self.root / "evaluation"),
                                        device="cpu", batch_size=7)
        result = probe.evaluate_probe(evaluation)
        self.assertTrue(result["completed"])
        metrics = probe.read_json(self.root / "evaluation/metrics.json")
        self.assertEqual(metrics["samples"], 10)
        self.assertEqual(metrics["split"], "test")
        predictions = np.load(self.root / "evaluation/predictions.npz", allow_pickle=False)
        np.testing.assert_array_equal(predictions["names"], self.names[80:])
        self.assertFalse(metrics["selection_uses_test"])

    def test_train_val_provenance_guards(self):
        with self.assertRaisesRegex(ValueError, "split mismatch"):
            probe.FeatureCache(self.root / "test", "attributes", self.metadata, "val", True)
        directory = self.root / "val"
        meta = probe.read_json(directory / "metadata.json")
        meta["checkpoint_sha256"] = "different"
        probe.atomic_json(directory / "metadata.json", meta); self.refresh_receipt(directory)
        train = probe.FeatureCache(self.root / "train", "attributes", self.metadata, "train", True)
        val = probe.FeatureCache(directory, "attributes", self.metadata, "val", True)
        with self.assertRaisesRegex(ValueError, "provenance"):
            probe.validate_pair(train, val)
        meta["condition"] = "mask75"
        probe.atomic_json(directory / "metadata.json", meta); self.refresh_receipt(directory)
        with self.assertRaisesRegex(ValueError, "clean cache"):
            probe.FeatureCache(directory, "attributes", self.metadata, "val", True)

    def test_resume_rejects_different_fraction(self):
        output = self.root / "head"
        probe.train_probe(self.args(output))
        changed = self.args(output); changed.fraction = 0.1
        with self.assertRaisesRegex(ValueError, "contract differs"):
            probe.train_probe(changed)

    def test_landmark_fit_and_evaluation(self):
        points = np.array([[40, 70], [80, 70], [60, 100], [45, 130], [75, 130]], dtype=np.float32)
        self.targets = np.broadcast_to(points / [176, 208], (90, 5, 2)).reshape(90, 10).astype(np.float32).copy()
        for split, count in (("train", 60), ("val", 20), ("test", 10)):
            np.save(self.root / split / "spatial.npy", self.rng.normal(size=(count, 6144)).astype(np.float16))
            self.refresh_receipt(self.root / split)
        args = self.args(self.root / "landmarks"); args.task = "landmarks"; args.epochs = 2
        receipt = probe.train_probe(args)
        self.assertEqual(receipt["selection_metric"], "nme")
        evaluation = argparse.Namespace(checkpoint=receipt["best_checkpoint"], cache=str(self.root / "test"),
                                        data_root="synthetic", outdir=str(self.root / "landmark_evaluation"),
                                        device="cpu", batch_size=7)
        probe.evaluate_probe(evaluation)
        metrics = probe.read_json(self.root / "landmark_evaluation/metrics.json")
        self.assertEqual(metrics["samples"], 10)
        self.assertTrue(np.isfinite(metrics["nme"]))

    def test_feature_corruption_and_contradictory_completion(self):
        directory = self.root / "train"
        values = np.load(directory / "global.npy")
        values[0, 0] += 1
        np.save(directory / "global.npy", values)
        with self.assertRaisesRegex(ValueError, "file digest mismatch"):
            probe.FeatureCache(directory, "attributes", self.metadata, "train", True)
        self.refresh_receipt(directory)
        receipt = probe.read_json(directory / "completion.json")
        receipt["completed"] = False
        probe.atomic_json(directory / "completion.json", receipt)
        with self.assertRaisesRegex(ValueError, "consistent completion"):
            probe.FeatureCache(directory, "attributes", self.metadata, "train", True)

    def test_output_lock_rejects_duplicate_train_and_evaluate(self):
        output = self.root / "locked"
        with probe.output_lock(output):
            with self.assertRaisesRegex(RuntimeError, "another probe worker"):
                probe.train_probe(self.args(output))
            evaluation = argparse.Namespace(outdir=str(output))
            with self.assertRaisesRegex(RuntimeError, "another probe worker"):
                probe.evaluate_probe(evaluation)

    def test_completed_retries_stable_and_changed_evaluation_rejected(self):
        output = self.root / "head"
        receipt = probe.train_probe(self.args(output))
        original_receipt_bytes = (output / "completion.json").read_bytes()
        self.assertEqual(receipt, probe.train_probe(self.args(output)))
        self.assertEqual(original_receipt_bytes, (output / "completion.json").read_bytes())
        evaluation = argparse.Namespace(checkpoint=receipt["best_checkpoint"], cache=str(self.root / "test"),
                                        data_root="synthetic", outdir=str(self.root / "evaluation"),
                                        device="cpu", batch_size=7)
        eval_receipt = probe.evaluate_probe(evaluation)
        eval_receipt_bytes = (self.root / "evaluation/completion.json").read_bytes()
        self.assertEqual(eval_receipt, probe.evaluate_probe(evaluation))
        self.assertEqual(eval_receipt_bytes, (self.root / "evaluation/completion.json").read_bytes())
        changed = probe.load_checkpoint(receipt["best_checkpoint"])
        changed["saved_at_unix"] += 1
        probe.atomic_checkpoint(self.root / "changed.pt", changed)
        evaluation.checkpoint = str(self.root / "changed.pt")
        with self.assertRaisesRegex(ValueError, "evaluation contract differs"):
            probe.evaluate_probe(evaluation)
        self.assertEqual(eval_receipt_bytes, (self.root / "evaluation/completion.json").read_bytes())
        with (output / "validation_metrics.json").open("a") as handle:
            handle.write(" ")
        with self.assertRaisesRegex(ValueError, "artifact missing or changed"):
            probe.train_probe(self.args(output))


if __name__ == "__main__":
    unittest.main()

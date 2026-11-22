"""CPU tests for mask-aware probes and mean-initialized landmark learning."""
import argparse
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
SPEC = importlib.util.spec_from_file_location("extended_probe_for_test", SOURCE / "train_probe.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class HeadConstructionTests(unittest.TestCase):
    def test_defaults_and_task_specific_learning_rate(self):
        base = ["train", "--train-cache", "train", "--val-cache", "val", "--data-root", "data", "--outdir", "out"]
        args = probe.build_parser().parse_args(base + ["--task", "landmarks", "--fraction", ".01"])
        probe.normalize_training_arguments(args)
        self.assertEqual((args.epochs, args.patience, args.head, args.train_condition, args.lr),
                         (200, 30, "linear", "clean", 1e-4))
        attrs = probe.build_parser().parse_args(base + ["--task", "attributes", "--head", "mlp", "--train-condition", "mask75"])
        probe.normalize_training_arguments(attrs)
        self.assertEqual(attrs.lr, 1e-3)
        explicit = probe.build_parser().parse_args(base + ["--task", "landmarks", "--lr", ".0003"])
        probe.normalize_training_arguments(explicit)
        self.assertEqual(explicit.lr, 3e-4)

    def test_initial_landmarks_equal_only_selected_training_mean(self):
        torch.set_num_threads(2)
        targets = np.arange(60, dtype=np.float32).reshape(6, 10) / 100
        selected = np.array([1, 3])
        center = probe.fit_landmark_mean(targets, selected)
        np.testing.assert_allclose(center, targets[selected].mean(0))
        changed = targets.copy(); changed[[0, 2, 4, 5]] = 10000
        np.testing.assert_array_equal(probe.fit_landmark_mean(changed, selected), center)
        for name in ("linear", "mlp"):
            torch.manual_seed(17)
            head = probe.build_head("landmarks", name, center)
            output_layer = head if name == "linear" else head[-1]
            self.assertTrue(torch.equal(output_layer.weight, torch.zeros_like(output_layer.weight)))
            torch.testing.assert_close(output_layer.bias, torch.from_numpy(center), rtol=0, atol=0)
            # Even training-time MLP dropout cannot perturb its initial mean output.
            output = head(torch.randn(4, 6144))
            torch.testing.assert_close(output, torch.from_numpy(center).expand(4, -1), rtol=0, atol=0)
        torch.manual_seed(17); actual = probe.build_head("attributes", "linear")
        torch.manual_seed(17); expected = torch.nn.Linear(384, 40)
        torch.testing.assert_close(actual.weight, expected.weight, rtol=0, atol=0)

    def test_one_percent_subset_is_seeded_and_order_independent(self):
        names = [f"{i:06}.jpg" for i in range(1000)]
        selected = probe.choose_subset(names, .01, 44)
        reverse = names[::-1]
        other = probe.choose_subset(reverse, .01, 44)
        self.assertEqual(len(selected), 10)
        self.assertEqual({names[i] for i in selected}, {reverse[i] for i in other})


class ExtendedProbeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.names = [f"{i:06}.jpg" for i in range(256)]
        self.metadata = {"names": self.names, "splits": np.repeat([0, 1, 2], [128, 64, 64]),
                         "attribute_names": [f"attr{i}" for i in range(40)], "hashes": {"fixture": "train-only"}}
        rng = np.random.default_rng(109)
        self.attributes = rng.integers(0, 2, (256, 40)).astype(np.float32)
        z = np.r_[np.linspace(-1, 1, 128), np.linspace(-1, 1, 64), np.linspace(-1, 1, 64)].astype(np.float32)
        center = np.array([.35, .4, .65, .4, .5, .55, .4, .7, .6, .7], dtype=np.float32)
        self.landmarks = center + z[:, None] * np.tile([.02, .01], 5)
        self.landmarks = self.landmarks.astype(np.float32)
        for split, start, stop in (("train", 0, 128), ("val", 128, 192), ("test", 192, 256)):
            directory = self.root / split; directory.mkdir()
            spatial = np.zeros((stop - start, 6144), dtype=np.float16)
            spatial[:, 0] = z[start:stop]
            np.save(directory / "spatial.npy", spatial)
            mean_features = rng.normal(size=(stop - start, 384)).astype(np.float16)
            cls_features = np.zeros_like(mean_features)
            cls_features[:, 0] = z[start:stop]
            np.save(directory / "global.npy", mean_features)
            np.save(directory / "cls.npy", cls_features)
            np.save(directory / "mean_cls.npy", np.concatenate((mean_features, cls_features), axis=1))
            names = self.names[start:stop]
            probe.atomic_json(directory / "names.json", names)
            probe.atomic_json(directory / "metadata.json", {"model_id": "fixture", "checkpoint_sha256": "model",
                              "extraction_signature": "same", "condition": "clean", "split": split,
                              "execution_kind": "full_split", "names_sha256": probe.names_hash(names),
                              "annotation_hashes": self.metadata["hashes"]})
            self.refresh(directory)
        self.load_patch = patch.object(probe, "load_metadata", return_value=self.metadata)
        self.target_patch = patch.object(probe, "task_targets", side_effect=self.targets)
        self.load_patch.start(); self.target_patch.start()

    def tearDown(self):
        self.load_patch.stop(); self.target_patch.stop(); self.temp.cleanup()

    def targets(self, metadata, names, task):
        values = self.attributes if task == "attributes" else self.landmarks
        return values[probe.metadata_indices(metadata, names)]

    def refresh(self, directory):
        files = {}
        for name in ("spatial.npy", "global.npy", "cls.npy", "mean_cls.npy"):
            array = np.load(directory / name, mmap_mode="r")
            files[name] = {"sha256": probe.file_hash(directory / name), "shape": list(array.shape), "dtype": str(array.dtype)}
        files["names.json"] = {"sha256": probe.file_hash(directory / "names.json")}
        probe.atomic_json(directory / "completion.json", {"completed": True, "status": "complete", "files": files,
                          "metadata_sha256": probe.file_hash(directory / "metadata.json"),
                          "names_sha256": probe.names_hash(probe.read_json(directory / "names.json"))})

    def set_condition(self, split, condition):
        directory = self.root / split
        meta = probe.read_json(directory / "metadata.json"); meta["condition"] = condition
        probe.atomic_json(directory / "metadata.json", meta); self.refresh(directory)

    def args(self, name, task="landmarks", head="linear"):
        return argparse.Namespace(command="train", task=task, head=head, train_condition="clean",
                                  train_cache=str(self.root / "train"), val_cache=str(self.root / "val"),
                                  data_root="fixture", outdir=str(self.root / name), fraction=1.0, seed=17,
                                  device="cpu", epochs=8, patience=30, batch_size=16, lr=None, weight_decay=.01)

    def fit(self, args):
        with redirect_stdout(io.StringIO()):
            return probe.train_probe(args)

    def evaluation_args(self, checkpoint, name):
        return argparse.Namespace(checkpoint=checkpoint, cache=str(self.root / "test"), data_root="fixture",
                                  outdir=str(self.root / name), device="cpu", batch_size=16)

    def test_initialized_linear_truly_learns_lower_landmark_error(self):
        receipt = self.fit(self.args("linear"))
        self.assertEqual(receipt["contract"]["lr"], 1e-4)
        self.assertLess(receipt["selection_value"], receipt["val_mean_baseline_nme"] * .8)
        expected_mean = self.landmarks[:128].astype(np.float64).mean(0).astype(np.float32)
        np.testing.assert_array_equal(receipt["landmark_train_mean"], expected_mean)
        probe.evaluate_probe(self.evaluation_args(receipt["best_checkpoint"], "linear_eval"))
        result = probe.read_json(self.root / "linear_eval/metrics.json")
        self.assertEqual(result["head"], "linear")
        self.assertLess(result["nme"], result["mean_baseline_nme"] * .8)

    def test_cls_readout_recovers_signal_missing_from_mean_and_survives_reload(self):
        args = self.args("cls_signal"); args.readout = "cls"
        receipt = self.fit(args)
        self.assertEqual(receipt["head_config"]["input_dim"], 384)
        self.assertEqual(receipt["contract"]["readout"], "cls")
        self.assertLess(receipt["selection_value"], receipt["val_mean_baseline_nme"] * .8)
        probe.evaluate_probe(self.evaluation_args(receipt["best_checkpoint"], "cls_eval"))
        result = probe.read_json(self.root / "cls_eval/metrics.json")
        self.assertEqual(result["readout"], "cls")
        self.assertLess(result["nme"], result["mean_baseline_nme"] * .8)
        wrong = self.args("cls_signal"); wrong.readout = "mean"
        with self.assertRaisesRegex(ValueError, "contract differs"):
            self.fit(wrong)

    def test_concat_cache_retains_both_sources_and_rejects_cross_readout_pair(self):
        mean = probe.FeatureCache(self.root / "train", "attributes", self.metadata, readout="mean")
        cls = probe.FeatureCache(self.root / "train", "attributes", self.metadata, readout="cls")
        concat = probe.FeatureCache(self.root / "train", "attributes", self.metadata, readout="mean_cls")
        np.testing.assert_array_equal(concat.features[:, :384], mean.features)
        np.testing.assert_array_equal(concat.features[:, 384:], cls.features)
        val = probe.FeatureCache(self.root / "val", "attributes", self.metadata, readout="cls")
        with self.assertRaisesRegex(ValueError, "provenance differs"):
            probe.validate_pair(mean, val)
        args = self.args("concat_fit", task="attributes"); args.readout = "mean_cls"; args.epochs = 2
        receipt = self.fit(args)
        self.assertEqual(receipt["head_config"]["input_dim"], 768)
        probe.evaluate_probe(self.evaluation_args(receipt["best_checkpoint"], "concat_eval"))
        self.assertEqual(probe.read_json(self.root / "concat_eval/metrics.json")["readout"], "mean_cls")

    def test_masked_training_is_explicit_and_selection_remains_clean(self):
        self.set_condition("train", "mask50")
        args = self.args("masked"); args.train_condition = "mask50"; args.epochs = 2
        receipt = self.fit(args)
        self.assertEqual(receipt["contract"]["train_condition"], "mask50")
        self.assertEqual(receipt["contract"]["selection_condition"], "clean")
        wrong = self.args("wrong"); wrong.train_condition = "mask75"
        with self.assertRaisesRegex(ValueError, "condition mismatch"):
            self.fit(wrong)
        self.set_condition("val", "mask50")
        args.outdir = str(self.root / "wrong_val")
        with self.assertRaisesRegex(ValueError, "clean cache"):
            self.fit(args)

    def test_mlp_landmark_training_and_mean_baseline_evaluation(self):
        args = self.args("mlp", head="mlp"); args.lr = 3e-4; args.epochs = 12
        receipt = self.fit(args)
        self.assertEqual(receipt["head_config"]["hidden_dim"], 256)
        self.assertEqual(receipt["head_config"]["dropout"], .1)
        self.assertLess(receipt["selection_value"], receipt["val_mean_baseline_nme"] * .8)
        probe.evaluate_probe(self.evaluation_args(receipt["best_checkpoint"], "mlp_eval"))
        result = probe.read_json(self.root / "mlp_eval/metrics.json")
        self.assertEqual(result["head"], "mlp")
        self.assertLess(result["nme"], result["mean_baseline_nme"] * .8)

    def test_mlp_dropout_resume_restores_identical_optimizer_and_predictions(self):
        direct = self.args("direct", task="attributes", head="mlp"); direct.epochs = 3
        receipt = self.fit(direct)
        interrupted = self.args("resumed", task="attributes", head="mlp"); interrupted.epochs = 3
        original = probe.atomic_checkpoint

        def stop(path, state):
            if Path(path).name == "last.pt" and state["next_epoch"] == 2:
                raise RuntimeError("fixture interruption")
            original(path, state)

        with patch.object(probe, "atomic_checkpoint", side_effect=stop):
            with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
                self.fit(interrupted)
        resumed = self.fit(interrupted)
        left = probe.load_checkpoint(self.root / "direct/last.pt")
        right = probe.load_checkpoint(self.root / "resumed/last.pt")
        for name in left["head"]:
            torch.testing.assert_close(left["head"][name], right["head"][name], rtol=0, atol=0)
        for index, state in left["optimizer"]["state"].items():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, right["optimizer"]["state"][index][key], rtol=0, atol=0)
        probe.evaluate_probe(self.evaluation_args(receipt["best_checkpoint"], "direct_eval"))
        probe.evaluate_probe(self.evaluation_args(resumed["best_checkpoint"], "resumed_eval"))
        a = np.load(self.root / "direct_eval/predictions.npz")
        b = np.load(self.root / "resumed_eval/predictions.npz")
        np.testing.assert_array_equal(a["predictions"], b["predictions"])
        np.testing.assert_array_equal(a["thresholds"], b["thresholds"])

    def test_one_percent_mean_uses_only_selected_images(self):
        args = self.args("one_percent"); args.fraction = .01; args.epochs = 1
        receipt = self.fit(args)
        selected = probe.choose_subset(self.names[:128], .01, 17)
        self.assertEqual(len(selected), 1)
        np.testing.assert_array_equal(receipt["landmark_train_mean"], self.landmarks[selected].mean(0))
        self.assertNotEqual(receipt["landmark_train_mean"], self.landmarks[:128].mean(0).tolist())


if __name__ == "__main__":
    unittest.main()

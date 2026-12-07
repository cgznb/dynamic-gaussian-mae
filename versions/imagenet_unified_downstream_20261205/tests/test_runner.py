"""CPU-only orchestration contract tests; no CUDA, provider calls, or training."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("unified_runner_under_test", ROOT / "runner.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        runner.STOP.clear()
        runner.PROCESSES.clear()

    def tearDown(self):
        runner.STOP.clear()
        runner.PROCESSES.clear()
        self.tmp.cleanup()

    def fixture_manifest(self):
        entries = []
        for mid in sorted(runner.EXPECTED_IDS):
            src = self.root / "inputs" / mid / "source"
            src.mkdir(parents=True)
            (src / "model.py").write_text("fixture = True\n")
            cp = src.parent / "best.pt"
            cp.write_bytes(mid.encode())
            entries.append({"id": mid, "family": "count" if mid.startswith("count") else "symbreak",
                            "variant": "fixed" if "fixed" in mid else "camera_head",
                            "training_completed": False, "checkpoint": str(cp),
                            "source_root": str(src), "checkpoint_sha256": runner.sha256(cp),
                            "source_sha256": {"model.py": runner.sha256(src / "model.py")},
                            "checkpoint_epoch": 50, "run_dir": "/original/read-only"})
        manifest = self.root / "inputs" / "manifest.json"
        manifest.write_text(json.dumps({"models": entries}))
        return manifest, entries

    def check_inputs(self, manifest):
        fake_module = types.SimpleNamespace(__version__="fixture", __file__="fixture.py")
        with mock.patch.object(runner, "DATA_PATHS", {}), mock.patch.object(runner, "PACKAGE", self.root / "package"), \
                mock.patch.object(runner.importlib, "import_module", return_value=fake_module):
            return runner.check_inputs(self.root, manifest)

    def test_approved_input_manifest_passes_and_mutation_is_rejected(self):
        manifest, entries = self.fixture_manifest()
        result = self.check_inputs(manifest)
        self.assertEqual(set(result["model_ids"]), runner.EXPECTED_IDS)
        self.assertTrue(result["hashes_verified"])
        Path(entries[0]["source_root"], "model.py").write_text("changed = True\n")
        with self.assertRaisesRegex(ValueError, "Source hash changed"):
            self.check_inputs(manifest)

    def test_manifest_cannot_add_active_model(self):
        manifest, entries = self.fixture_manifest()
        entries[0]["id"] = "s13_head"
        manifest.write_text(json.dumps({"models": entries}))
        with self.assertRaisesRegex(ValueError, "approved seven"):
            self.check_inputs(manifest)

    def test_manifest_rejects_complete_pretraining_label(self):
        manifest, entries = self.fixture_manifest()
        entries[0]["training_completed"] = True
        manifest.write_text(json.dumps({"models": entries}))
        with self.assertRaisesRegex(ValueError, "partial training"):
            self.check_inputs(manifest)

    def test_four_allocated_gpu_uuids_preserved(self):
        cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 4,
            get_device_name=lambda i: "A100 fixture", get_device_properties=lambda i: types.SimpleNamespace(total_memory=80 * 1024**3))
        with mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=cuda)}), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b,GPU-c,GPU-d"}):
            slots, info = runner.gpu_slots()
        self.assertEqual(slots, ["GPU-a", "GPU-b", "GPU-c", "GPU-d"])
        self.assertEqual([i["logical_id"] for i in info], list(range(4)))

    def test_incorrect_gpu_allocation_is_rejected(self):
        cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 8)
        with mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=cuda)}):
            with self.assertRaisesRegex(RuntimeError, "exactly four"):
                runner.gpu_slots()

    def test_evaluation_assigns_each_model_once_to_fixed_worker_gpu(self):
        ids = sorted(runner.EXPECTED_IDS)
        slots = ["GPU-a", "GPU-b", "GPU-c", "GPU-d"]
        calls, guard = [], threading.Lock()
        def record(key, cmd, env, root):
            with guard:
                calls.append((key, cmd[cmd.index("--model-id") + 1], env["CUDA_VISIBLE_DEVICES"], cmd))
        with mock.patch.object(runner, "run_child", side_effect=record):
            runner.parallel_evaluation(ids, slots, self.root / "manifest.json", self.root, smoke=True)
        self.assertEqual(len(calls), 7)
        self.assertEqual({c[1] for c in calls}, set(ids))
        for _, mid, slot, cmd in calls:
            self.assertEqual(slot, slots[ids.index(mid) % 4])
            self.assertIn("--smoke-test", cmd)

    def test_child_failure_records_exit_and_clears_registry(self):
        process = mock.Mock(pid=12345)
        process.wait.return_value = 7
        with mock.patch.object(runner.subprocess, "Popen", return_value=process) as popen:
            with self.assertRaisesRegex(RuntimeError, "fixture exited 7"):
                runner.run_child("fixture", ["fake", "--arg"], {"CUDA_VISIBLE_DEVICES": "GPU-a"}, self.root)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        self.assertEqual(popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-a")
        self.assertEqual(runner.PROCESSES, {})
        receipt = json.loads((self.root / "process_receipts" / "fixture.json").read_text())
        self.assertEqual(receipt["exit_code"], 7)

    def test_stop_signals_child_process_groups(self):
        runner.PROCESSES.update({"a": types.SimpleNamespace(pid=101), "b": types.SimpleNamespace(pid=202)})
        with mock.patch.object(runner.os, "killpg") as kill:
            runner.stop_children()
        self.assertTrue(runner.STOP.is_set())
        self.assertEqual(kill.call_args_list, [mock.call(101, signal.SIGTERM), mock.call(202, signal.SIGTERM)])

    def test_collection_rejects_failed_evaluation_receipts(self):
        # Existence alone must not certify a scientific task as complete.
        mid = "count_head512"
        for stage in runner.STAGES:
            path = self.root / "results" / mid / "evaluation" / stage / "completion.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"status": "failed"}))
        path = self.root / "results" / mid / "online_linear_probe_90ep" / "completion.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"status": "completed", "epochs_completed": 90}))
        with self.assertRaises((ValueError, RuntimeError, KeyError)):
            runner.collect(self.root, [mid])


if __name__ == "__main__":
    unittest.main()

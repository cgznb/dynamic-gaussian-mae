"""CPU-only queue, provenance, test gating and spatial encoder contracts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest import mock

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE))
import runner


def manifest():
    return dict(models=[dict(id=f"model{i}", checkpoint=f"checkpoints/model{i}.pt", comparison_group="matched")
                        for i in range(4)], tasks=["attributes", "landmarks"], fractions=[.1, 1.],
                seeds=[17, 43, 203], conditions=["clean", "mask50", "mask75"],
                data_root="/fixture/data", scope="test fixture", source_sha256={}, data_hashes={})


def gpus(count=4):
    return [dict(index=str(i), uuid=f"GPU-{i}", total_mib=81920., free_mib=80000.) for i in range(count)]


def args():
    return argparse.Namespace(extract_batch_size=16, workers=4, epochs=50, patience=10, probe_batch_size=1024)


def option(command, name):
    return command[command.index(name) + 1]


class TaskSpecificationContracts(unittest.TestCase):
    def test_selected_inventory_3_11_10_has_exact_three_model_grid(self):
        selected = manifest()
        model_ids = ["baseline200", "spatial_s1_140", "spatial_s2_100"]
        selected["models"] = [dict(id=key, checkpoint=f"checkpoints/{key}.pt", comparison_group="exploratory")
                              for key in model_ids]
        selected["seeds"] = [17, 44, 203]
        selected["fractions"] = [1.0, .1]
        phases = runner.task_specs(selected, Path("/suite"), Path("/data"), Path("/output"), args())
        self.assertEqual({phase: len(jobs) for phase, jobs in phases.items()},
                         dict(features_train_val=6, fit=36, features_test=9, evaluate=108))
        self.assertEqual(list(dict.fromkeys(job["model"] for job in phases["evaluate"])), model_ids)
        self.assertEqual([option(job["command"], "--model-id") for job in phases["features_train_val"]],
                         [key for key in model_ids for _ in range(2)])
        all_ids = [job["id"] for jobs in phases.values() for job in jobs]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        for key in model_ids:
            expected = {(task, fraction, seed, condition) for task in selected["tasks"]
                        for fraction in selected["fractions"] for seed in selected["seeds"]
                        for condition in selected["conditions"]}
            actual = {(job["task"], job["fraction"], job["seed"], job["condition"])
                      for job in phases["evaluate"] if job["model"] == key}
            self.assertEqual(actual, expected)
        for job in phases["fit"]:
            self.assertTrue(option(job["command"], "--train-cache").endswith("train_clean"))
            self.assertTrue(option(job["command"], "--val-cache").endswith("val_clean"))

    def test_preparation_selects_exact_requested_inventory_paths_and_budgets(self):
        import prepare_suite
        self.assertEqual(prepare_suite.INVENTORY_IDS,
                         {"baseline200": 3, "spatial_s1_140": 11, "spatial_s2_100": 10})
        actual = [(key, epochs, relative) for key, label, group, epochs, relative in prepare_suite.RUNS]
        self.assertEqual(actual, [
            ("baseline200", 200, "experiments/paper_recipe_200ep_20261107/baseline_200ep_seed44_b32"),
            ("spatial_s1_140", 140,
             "experiments/spatial_2gpu_patience10_20261110_foreground_retry1/a_s1_continue_s2_s3/s1_continue"),
            ("spatial_s2_100", 100, "experiments/spatial_scratch_gpu0_20261109T092815/s2"),
        ])

    def test_exact_job_coverage_and_clean_selection(self):
        phases = runner.task_specs(manifest(), Path("/suite"), Path("/data"), Path("/output"), args())
        self.assertEqual({name: len(jobs) for name, jobs in phases.items()},
                         dict(features_train_val=8, fit=48, features_test=12, evaluate=144))
        ids = [job["id"] for jobs in phases.values() for job in jobs]
        self.assertEqual(len(ids), len(set(ids)))
        for job in phases["features_train_val"]:
            self.assertIn(option(job["command"], "--split"), {"train", "val"})
            self.assertEqual(option(job["command"], "--condition"), "clean")
        for job in phases["fit"]:
            command = job["command"]
            self.assertTrue(option(command, "--train-cache").endswith("train_clean"))
            self.assertTrue(option(command, "--val-cache").endswith("val_clean"))
            self.assertNotIn("test", " ".join(command))
        for job in phases["features_test"]:
            self.assertEqual(option(job["command"], "--split"), "test")
        for model in manifest()["models"]:
            evaluated = [job for job in phases["evaluate"] if job["model"] == model["id"]]
            expected = {(task, fraction, seed, condition) for task in manifest()["tasks"]
                        for fraction in manifest()["fractions"] for seed in manifest()["seeds"]
                        for condition in manifest()["conditions"]}
            observed = {(j["task"], j["fraction"], j["seed"], j["condition"]) for j in evaluated}
            self.assertEqual(observed, expected)

    def test_test_phase_requires_all_fits_and_persisted_selection_gate(self):
        self.check_main_gate(4)

    def test_eight_gpu_main_probes_every_device_and_preserves_scientific_grid(self):
        self.check_main_gate(8)

    def check_main_gate(self, num_gpus):
        with tempfile.TemporaryDirectory() as folder:
            suite = Path(folder) / "suite"
            suite.mkdir()
            output = Path(folder) / "out"
            runner.write(suite / "suite.json", manifest())
            order = []
            phase_counts = {}
            capacity_commands = []
            selected_devices = []

            class FakeQueue:
                def __init__(self, output, devices, contract, lock_fd=None, **kwargs):
                    self.output = output
                    selected_devices.extend(devices)

                def run(self, phase, jobs):
                    if phase in {"features_test", "evaluate"}:
                        self_gate = runner.read(self.output / "validation_selection_complete.json")
                        if not self_gate["completed"] or len(self_gate["selected_heads"]) != 48:
                            raise AssertionError("All validation-selected heads must be frozen before test")
                        if "fit" not in order:
                            raise AssertionError("Test scheduled before fitting")
                    order.append(phase)
                    phase_counts[phase] = len(jobs)
                    if phase == "capacity":
                        capacity_commands.extend(job["command"] for job in jobs)
                    for job in jobs:
                        receipt = Path(job["receipt"])
                        value = dict(completed=True, status="complete", peak_cuda_reserved_bytes=1024)
                        if phase == "fit":
                            receipt.parent.mkdir(parents=True, exist_ok=True)
                            best = receipt.parent / "best.pt"
                            best.write_bytes(job["id"].encode())
                            value.update(best_checkpoint=str(best), best_checkpoint_sha256=runner.digest(best))
                        runner.write(receipt, value)

            def fake_summary(manifest, output, jobs):
                runner.write(output / "results_summary.json", {"test_fixture": True})
                (output / "results_per_seed.csv").write_text("model,task\nfixture,attributes\n")

            selectors = ",".join(str(i) for i in range(num_gpus))
            argv = ["runner.py", "--suite-root", str(suite), "--outdir", str(output), "--gpus", selectors]
            if num_gpus != 4:
                argv.extend(["--num-gpus", str(num_gpus)])
            with mock.patch.object(sys, "argv", argv), mock.patch.object(runner, "preflight"), \
                    mock.patch.object(runner, "select_gpus", return_value=gpus(num_gpus)) as select, \
                    mock.patch.object(runner, "Queue", FakeQueue), mock.patch.object(runner, "summarize", fake_summary), \
                    mock.patch.object(runner.subprocess, "run") as cuda_check:
                runner.main()
            self.assertEqual(order, ["capacity", "features_train_val", "fit", "features_test", "evaluate"])
            self.assertEqual(phase_counts, dict(capacity=num_gpus, features_train_val=8, fit=48,
                                               features_test=12, evaluate=144))
            self.assertEqual(selected_devices, gpus(num_gpus))
            self.assertEqual(select.call_args.args[0], selectors)
            requested = (select.call_args.args[1] if len(select.call_args.args) > 1
                         else select.call_args.kwargs["expected_count"])
            self.assertEqual(requested, num_gpus)
            self.assertEqual(cuda_check.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"],
                             ",".join(f"GPU-{i}" for i in range(num_gpus)))
            capacity_destinations = {Path(option(command, "--outdir")).name for command in capacity_commands}
            self.assertEqual(capacity_destinations, {f"gpu{i}" for i in range(num_gpus)})
            for command in capacity_commands:
                self.assertEqual(option(command, "--split"), "val")
                self.assertEqual(option(command, "--condition"), "clean")
                self.assertEqual(option(command, "--device"), "cuda:0")
                self.assertGreaterEqual(int(option(command, "--limit")), 32)
            verification = runner.read(output / "launch_verification.json")
            self.assertEqual(len(verification["gpus"]), num_gpus)
            self.assertEqual(len(verification["capacity"]), num_gpus)
            self.assertTrue(runner.read(output / "completion.json")["completed"])

    def test_terminal_suite_revalidates_completed_job_receipts_before_cuda(self):
        with tempfile.TemporaryDirectory() as folder:
            suite, output = Path(folder) / "suite", Path(folder) / "out"
            suite.mkdir(); output.mkdir()
            spec = manifest()
            for key in ("models", "tasks", "fractions", "seeds", "conditions"):
                spec[key] = spec[key][:1]
            runner.write(suite / "suite.json", spec)
            data_root = Path(spec["data_root"]).resolve()
            phases = runner.task_specs(spec, suite, data_root, output, args())
            contract = dict(suite_sha256=runner.digest(suite / "suite.json"), data_root=str(data_root),
                            jobs_sha256=runner.identity(phases))
            rows = {}
            for jobs in phases.values():
                for job in jobs:
                    runner.write(job["receipt"], dict(status="complete", completed=True))
                    rows[job["id"]] = dict(status="completed", receipt_sha256=runner.digest(job["receipt"]))
            runner.write(output / "matrix.json", dict(contract=contract, jobs=rows))
            runner.write(output / "completion.json", dict(status="completed", completed=True,
                                                          contract=contract, results_sha256={}))
            runner.write(phases["fit"][0]["receipt"], dict(status="complete", completed=True, tampered=True))
            argv = ["runner.py", "--suite-root", str(suite), "--outdir", str(output)]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(runner, "preflight"), \
                    mock.patch.object(runner, "select_gpus") as select, \
                    mock.patch.object(runner.subprocess, "run") as launch:
                with self.assertRaisesRegex(ValueError, "receipt changed"):
                    runner.main()
                select.assert_not_called(); launch.assert_not_called()


class GPUSelectionContracts(unittest.TestCase):
    inventory = "\n".join(f"{i}, GPU-{i}, 81920, 80000" for i in range(5))

    def select(self, selection, processes="", inventory=None, expected_count=4):
        with mock.patch.object(runner.subprocess, "check_output", side_effect=[inventory or self.inventory, processes]):
            return runner.select_gpus(selection, expected_count=expected_count)

    def test_indices_and_uuid_map_to_four_unique_devices(self):
        selected = self.select("0,GPU-1,2,GPU-3")
        self.assertEqual([row["uuid"] for row in selected], [f"GPU-{i}" for i in range(4)])
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-1,GPU-2,GPU-3,GPU-4"}):
            self.assertEqual([row["index"] for row in self.select(None)], ["1", "2", "3", "4"])

    def test_rejects_alias_duplicates_bad_cardinality_and_existing_work(self):
        for selection in ("0,GPU-0,1,2", "0,1,2", "0,1,2,99", "0,0,1,2"):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                self.select(selection)
        with self.assertRaises(RuntimeError):
            self.select("0,1,2,3", processes="GPU-2, 12345")
        self.assertEqual(len(self.select("0,1,2,3", processes="GPU-4, 12345")), 4)
        with self.assertRaises(RuntimeError):
            self.select("0,1,2,3", inventory=self.inventory.replace("0, GPU-0, 81920, 80000", "0, GPU-0, 81920, 1000"))

    def test_eight_gpu_selection_requires_eight_distinct_physical_devices(self):
        inventory = "\n".join(f"{i}, GPU-{i}, 81920, 80000" for i in range(8))
        selection = "0,GPU-1,2,GPU-3,4,GPU-5,6,GPU-7"
        selected = self.select(selection, inventory=inventory, expected_count=8)
        self.assertEqual([row["uuid"] for row in selected], [f"GPU-{i}" for i in range(8)])
        for invalid in ("0,1,2,3", "0,GPU-0,1,2,3,4,5,6", "0,1,2,3,4,5,6,6"):
            with self.subTest(selection=invalid), self.assertRaises(ValueError):
                self.select(invalid, inventory=inventory, expected_count=8)
        with self.assertRaises(RuntimeError):
            self.select(selection, inventory=inventory, expected_count=8, processes="GPU-7, 12345")


class QueueContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.output = Path(self.temporary.name)
        self.queue = runner.Queue(self.output, gpus(), {"test_contract": 1})

    def tearDown(self):
        self.temporary.cleanup()

    def job(self, index=0):
        return dict(id=f"job{index}", command=["mock-worker", str(index)],
                    receipt=str(self.output / f"result{index}" / "completion.json"))

    def test_success_uses_one_uuid_per_worker_and_persists_receipt_hash(self):
        jobs = [self.job(i) for i in range(5)]
        environments = []

        def start(command, **kwargs):
            index = int(command[1])
            environments.append(kwargs["env"]["CUDA_VISIBLE_DEVICES"])
            runner.write(jobs[index]["receipt"], dict(completed=True, status="complete"))
            process = mock.Mock(pid=1000 + index)
            process.poll.return_value = 0
            return process

        with mock.patch.object(runner.subprocess, "Popen", side_effect=start), mock.patch.object(runner.time, "sleep"):
            self.queue.run("fit", jobs)
        self.assertEqual(environments[:4], [f"GPU-{i}" for i in range(4)])
        self.assertEqual(len(environments), 5)
        for job in jobs:
            record = self.queue.matrix["jobs"][job["id"]]
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["receipt_sha256"], runner.digest(job["receipt"]))
        with mock.patch.object(runner.subprocess, "Popen") as popen:
            self.queue.run("fit", jobs)
            popen.assert_not_called()

    def test_eight_gpu_queue_launches_eight_concurrent_workers_then_reuses_free_slot(self):
        queue = runner.Queue(self.output, gpus(8), {"test_contract": 1})
        jobs = [self.job(i) for i in range(9)]
        assignments = []

        def start(command, **kwargs):
            index = int(command[1])
            assignments.append((index, kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
            runner.write(jobs[index]["receipt"], dict(completed=True, status="complete"))
            process = mock.Mock(pid=2000 + index)

            def poll():
                if index == 0:
                    self.assertEqual(len(assignments), 8, "All eight slots must launch before first completion poll")
                return 0

            process.poll.side_effect = poll
            return process

        with mock.patch.object(runner.subprocess, "Popen", side_effect=start), mock.patch.object(runner.time, "sleep"):
            queue.run("fit", jobs)
        self.assertEqual(assignments[:8], [(i, f"GPU-{i}") for i in range(8)])
        self.assertEqual(assignments[8], (8, "GPU-0"))
        self.assertEqual(len(queue.matrix["jobs"]), 9)
        self.assertTrue(all(row["status"] == "completed" for row in queue.matrix["jobs"].values()))

    def test_completed_command_drift_and_receipt_mutation_are_rejected(self):
        job = self.job()
        runner.write(job["receipt"], dict(completed=True, status="complete"))
        self.queue.matrix["jobs"][job["id"]] = dict(status="completed", command_sha256=runner.identity(job["command"]),
                                                       receipt_sha256=runner.digest(job["receipt"]))
        changed = dict(job, command=["mock-worker", "new-config"])
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            self.queue.run("fit", [changed])
        runner.write(job["receipt"], dict(completed=True, status="complete", modified=True))
        with self.assertRaisesRegex(ValueError, "receipt changed"):
            self.queue.run("fit", [job])

    def test_completion_consistency_and_referenced_artifact_integrity(self):
        self.assertFalse(runner.completed(dict(completed=False, status="complete")))
        self.assertFalse(runner.completed(dict(completed=True, status="running")))
        self.assertTrue(runner.completed(dict(completed=True, status="complete")))
        job = self.job()
        directory = Path(job["receipt"]).parent
        directory.mkdir()
        checkpoint = directory / "best.pt"
        checkpoint.write_bytes(b"validated-head")
        runner.write(job["receipt"], dict(completed=True, status="complete", best_checkpoint=str(checkpoint),
                                           best_checkpoint_sha256=runner.digest(checkpoint)))
        runner.verify_job(job)
        checkpoint.write_bytes(b"changed-head")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            runner.verify_job(job)

    def test_nonzero_worker_aborts_only_owned_children_and_pending_stays_unlaunched(self):
        jobs = [self.job(i) for i in range(5)]
        started = []

        def start(command, **kwargs):
            index = int(command[1])
            process = mock.Mock(pid=1000 + index)
            process.poll.return_value = 1 if index == 0 else None
            process.wait.return_value = -signal.SIGTERM
            started.append(process)
            return process

        with mock.patch.object(runner.subprocess, "Popen", side_effect=start), \
                mock.patch.object(runner.time, "sleep"), mock.patch.object(runner.os, "killpg") as kill:
            with self.assertRaisesRegex(RuntimeError, "Job failed"):
                self.queue.run("fit", jobs)
        self.assertEqual(len(started), 4)
        self.assertEqual({call.args[0] for call in kill.call_args_list}, {1001, 1002, 1003})
        self.assertEqual(self.queue.matrix["jobs"]["job0"]["status"], "failed")
        self.assertEqual(self.queue.matrix["jobs"]["job4"]["status"], "pending")
        self.assertEqual(self.queue.children, {})
        for index in range(1, 4):
            self.assertEqual(self.queue.matrix["jobs"][f"job{index}"]["status"], "interrupted")


class SpatialEncoderFidelity(unittest.TestCase):
    def test_s1_s2_context_cls_and_patch_features_match_portable_encoder(self):
        import torch
        from encoder import FrozenEncoder, make_visible_mask
        sys.path.insert(0, str(SUITE.parents[1]))
        try:
            from src.spatial_gmae import SpatialIntensityGMAE
        except ModuleNotFoundError as exc:
            if exc.name in {"gsplat", "omegaconf"}:
                self.skipTest(f"Optional source-fidelity dependency unavailable: {exc.name}")
            raise
        torch.set_num_threads(2)
        config = dict(image_size=[16, 24], patch_size=4, encoder_dim=16, encoder_depth=2,
                      encoder_heads=2, encoder_dim_head=8, dropout=.1, emb_dropout=0.,
                      decoder_dim=16, decoder_depth=1, decoder_heads=2, decoder_dim_head=8,
                      channels=3, pool="cls", masking_ratio=.75)
        images = torch.rand(2, 3, 16, 24)
        for stage in ("intensity_ca", "dual_ca"):
            torch.manual_seed(101)
            source = SpatialIntensityGMAE(**config, model_stage=stage, reader_heads=2,
                                          intensity_grid=(2, 2), initial_expected_count=4,
                                          max_gaussians=16).eval()
            portable = FrozenEncoder(config, source.state_dict())
            self.assertIsInstance(source.enc_to_dec, torch.nn.Identity)
            for condition in ("clean", "mask50", "mask75"):
                mask = make_visible_mask(["000001.jpg", "000002.jpg"], condition, 1044, 24)
                indices = mask.nonzero()[:, 1].reshape(2, -1)
                with torch.no_grad():
                    context = source.encode_visible(images, visible_indices=indices)
                    output = portable(images, mask)
                torch.testing.assert_close(context.global_feature, output["cls_features"], rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(context.features.reshape(-1, 16), output["patch_features"][mask], rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(context.features.mean(1), output["global"], rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

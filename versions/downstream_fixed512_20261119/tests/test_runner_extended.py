"""CPU matrix, scheduling and test-access contracts for the extended suite."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock


SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
SPEC = importlib.util.spec_from_file_location("extended_runner_for_test", SOURCE / "runner.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
core, scheduling = runner.core, runner.scheduling


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class ExtendedRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.suite = self.root / "suite"
        self.output = self.suite / "run"
        self.output.mkdir(parents=True)
        self.manifest = dict(data_root=str(self.root / "data"),
            models=[dict(id=name, checkpoint=f"checkpoints/{name}.pt")
                    for name in ("baseline200", "joint_s12_b103", "countcost0_b_snapshot")],
            allowed_gpu_counts=[2, 4], retrieval_readouts=list(runner.READOUTS),
            tasks=["attributes", "landmarks"], recipes=copy.deepcopy(runner.RECIPES),
            conditions=list(runner.CONDITIONS), seeds=[17, 44, 203], train_shards=4,
            epochs=200, patience=30, learning_rates={"attributes": 1e-3, "landmarks": 1e-4},
            selected_inventory_ids=[], preferred_gpu_count=4, scope="fixture")
        write(self.suite / "suite.json", self.manifest)
        self.phases = runner.task_specs(self.manifest, self.suite, self.root / "data", self.output)
        self.contract = dict(suite_sha256=core.digest(self.suite / "suite.json"),
            data_root=str(self.root / "data"), jobs_sha256=core.identity(self.phases))
        scheduling.r = core

    def receipt(self, job, fit=False):
        path = Path(job["receipt"])
        receipt = dict(status="completed", completed=True)
        if fit:
            path.parent.mkdir(parents=True, exist_ok=True)
            best = path.parent / "best.pt"
            best.write_text("selected " + job["id"])
            receipt.update(best_checkpoint=str(best), best_checkpoint_sha256=core.digest(best),
                           artifacts_sha256={"best.pt": core.digest(best)}, test_used=False)
        write(path, receipt)
        return dict(status="completed", command=job["command"],
                    command_sha256=core.identity(job["command"]), receipt=job["receipt"],
                    receipt_sha256=core.digest(path))

    def selected_queue(self):
        rows = {job["id"]: dict(self.receipt(job, fit=True), phase="fit") for job in self.phases["fit"]}
        return types.SimpleNamespace(output=self.output, matrix={"contract": self.contract, "jobs": rows})

    def test_complete_matrix_counts_and_unique_artifact_namespaces(self):
        self.assertEqual({key: len(value) for key, value in self.phases.items()},
                         {"features_train_val": 15, "features_merge": 3, "fit": 126,
                          "features_test": 15, "evaluate": 630, "retrieval": 36})
        all_jobs = [job for jobs in self.phases.values() for job in jobs]
        self.assertEqual(len(all_jobs), 825)
        self.assertEqual(len({job["id"] for job in all_jobs}), 825)
        self.assertEqual(len({job["receipt"] for job in all_jobs}), 825)
        self.assertEqual(self.manifest["seeds"], [17, 44, 203])
        self.assertEqual(len(runner.RECIPES), 8)
        for job in self.phases["features_train_val"]:
            self.assertNotIn("test", [scheduling.value(job["command"], "--split")])
            if scheduling.value(job["command"], "--split") == "train":
                self.assertEqual(scheduling.value(job["command"], "--num-shards"), "4")
                self.assertIn(scheduling.value(job["command"], "--shard-index"), ("0", "1", "2", "3"))
        for job in self.phases["features_merge"]:
            shards = job["command"][job["command"].index("--merge-shards") + 1:]
            self.assertEqual(len(shards), 4)
            self.assertEqual(len(set(shards)), 4)

    def test_every_fit_command_matches_scientific_recipe(self):
        recipes = {recipe["id"]: recipe for recipe in self.manifest["recipes"]}
        for job in self.phases["fit"]:
            command = job["command"]
            task = scheduling.value(command, "--task")
            recipe_id = next(name for name in recipes if f"_{name}_seed" in job["id"])
            recipe = recipes[recipe_id]
            self.assertEqual(scheduling.value(command, "--head"), recipe["head"])
            self.assertEqual(scheduling.value(command, "--train-condition"), recipe["condition"])
            self.assertEqual(float(scheduling.value(command, "--fraction")), recipe["fraction"])
            self.assertEqual(float(scheduling.value(command, "--lr")), self.manifest["learning_rates"][task])
            self.assertEqual(scheduling.value(command, "--epochs"), "200")
            self.assertEqual(scheduling.value(command, "--patience"), "30")
            self.assertEqual(scheduling.value(command, "--batch-size"), "1024")
            self.assertEqual(Path(scheduling.value(command, "--train-cache")).name, "train_" + recipe["condition"])
            self.assertEqual(Path(scheduling.value(command, "--val-cache")).name, "val_clean")
        for job in self.phases["retrieval"]:
            self.assertEqual(scheduling.value(job["command"], "--selection-gate"),
                             str(self.output / "validation_selection_complete.json"))
            self.assertEqual(scheduling.value(job["command"], "--batch-size"), "512")

    def test_gate_requires_all_126_completed_selected_heads(self):
        queue = self.selected_queue()
        last = self.phases["fit"][-1]
        queue.matrix["jobs"][last["id"]]["status"] = "running"
        with self.assertRaisesRegex(ValueError, "All heads"):
            runner.open_selection_gate(queue, self.phases, self.suite)
        self.assertFalse((self.output / "validation_selection_complete.json").exists())
        queue.matrix["jobs"][last["id"]]["status"] = "completed"
        runner.open_selection_gate(queue, self.phases, self.suite)
        gate = core.read(self.output / "validation_selection_complete.json")
        self.assertEqual(gate["expected_head_count"], 126)
        self.assertEqual(set(gate["expected_head_ids"]), set(queue.matrix["jobs"]))
        self.assertEqual(gate["suite_sha256"], self.contract["suite_sha256"])
        self.assertFalse(gate["test_used_for_selection"])

    def test_existing_gate_rejects_protocol_corruption(self):
        queue = self.selected_queue()
        runner.open_selection_gate(queue, self.phases, self.suite)
        path = self.output / "validation_selection_complete.json"
        original = core.read(path)
        corruptions = {"completed": False, "test_used_for_selection": True,
                       "expected_head_count": 71, "expected_head_ids": original["expected_head_ids"][:-1],
                       "suite_sha256": "another suite"}
        for field, value in corruptions.items():
            with self.subTest(field=field):
                write(path, dict(original, **{field: value}))
                with self.assertRaises(ValueError):
                    runner.open_selection_gate(queue, self.phases, self.suite)
        write(path, original)
        last = self.phases["fit"][-1]
        (Path(last["receipt"]).parent / "best.pt").write_text("changed selected weights")
        with self.assertRaisesRegex(ValueError, "changed"):
            runner.open_selection_gate(queue, self.phases, self.suite)

    def test_completed_suite_verifies_without_cuda_or_benchmark(self):
        rows = {}
        for phase, jobs in self.phases.items():
            for job in jobs:
                rows[job["id"]] = dict(self.receipt(job, fit=phase == "fit"), phase=phase)
        write(self.output / "matrix.json", dict(contract=self.contract, jobs=rows))
        write(self.output / "results_summary.json", {})
        (self.output / "results_per_seed.csv").write_text("fixture\n")
        write(self.output / "completion.json", dict(status="completed", completed=True, contract=self.contract,
            results_sha256={name: core.digest(self.output / name) for name in ("results_summary.json", "results_per_seed.csv")}))
        with mock.patch.object(sys, "argv", ["runner.py", "--suite-root", str(self.suite)]), \
             mock.patch.object(core, "preflight"), mock.patch.object(runner.signal, "signal"), \
             mock.patch.object(core, "select_gpus", side_effect=AssertionError("no GPU access")), \
             mock.patch.object(scheduling, "benchmark", side_effect=AssertionError("no profiling")), \
             mock.patch.object(scheduling.subprocess, "Popen", side_effect=AssertionError("no worker")), \
             mock.patch.object(runner.subprocess, "run", side_effect=AssertionError("no CUDA check")), \
             contextlib.redirect_stdout(io.StringIO()):
            runner.main()

    def run_mock_main(self, incomplete_fit=False, gpu_count=4):
        owner = self
        calls, benchmarks = [], []
        gpus = [dict(uuid=f"GPU-{i}", index=i) for i in range(gpu_count)]

        class Queue:
            def __init__(self, output, _, contract, *args):
                self.output = output
                self.matrix = {"contract": contract, "jobs": {}}
                self.extract_profiles, self.probe_profiles = {}, {}
            def remaining(self, jobs):
                return [job for job in jobs if self.matrix["jobs"].get(job["id"], {}).get("status") != "completed"]
            def run(self, phase, jobs):
                if phase in ("features_test", "evaluate", "retrieval"):
                    gate = core.read(self.output / "validation_selection_complete.json")
                    owner.assertEqual(len(gate["selected_heads"]), len(owner.phases['fit']))
                    owner.assertTrue(all(self.matrix["jobs"][job["id"]]["status"] == "completed"
                                         for job in owner.phases["fit"]))
                calls.append((phase, list(jobs), copy.deepcopy(self.probe_profiles)))
                for job in jobs:
                    row = owner.receipt(job, fit=phase == "fit")
                    row["phase"] = phase
                    if incomplete_fit and job["id"] == owner.phases["fit"][-1]["id"]:
                        row["status"] = "failed"
                    self.matrix["jobs"][job["id"]] = row

        def benchmark(queue, mode, suite, data_root, checkpoint, train_cache=None, probe_head="linear"):
            benchmarks.append((mode, probe_head, train_cache))
            return {gpu["uuid"]: {"probe_slots_per_gpu": 3 if probe_head == "linear" else 1,
                                  "extract_batch_size": 32, "head": probe_head} for gpu in gpus}

        def summarize(*args):
            write(self.output / "results_summary.json", {})
            (self.output / "results_per_seed.csv").write_text("fixture\n")

        with mock.patch.object(sys, "argv", ["runner.py", "--suite-root", str(self.suite), "--gpu-count", str(gpu_count)]), \
             mock.patch.object(core, "preflight"), mock.patch.object(runner.signal, "signal"), \
             mock.patch.object(core, "select_gpus", return_value=gpus) as select_gpus, \
             mock.patch.object(runner.subprocess, "run") as cuda_check, mock.patch.object(runner, "ExtendedQueue", Queue), \
             mock.patch.object(scheduling, "benchmark", side_effect=benchmark), \
             mock.patch.object(runner, "summarize", side_effect=summarize), \
             contextlib.redirect_stdout(io.StringIO()):
            if incomplete_fit:
                with self.assertRaisesRegex(ValueError, "All heads"):
                    runner.main()
            else:
                runner.main()
        select_gpus.assert_called_once_with(None, expected_count=gpu_count)
        self.assertIn(f"torch.cuda.device_count()=={gpu_count}", cuda_check.call_args.args[0][2])
        return calls, benchmarks

    def test_main_opens_test_after_126_fits_and_uses_separate_head_profiles(self):
        calls, benchmarks = self.run_mock_main()
        self.assertEqual([(mode, head) for mode, head, _ in benchmarks],
                         [("extract", "linear"), ("probe", "linear"), ("probe", "mlp")])
        for mode, _, cache in benchmarks:
            if mode == "probe":
                self.assertEqual(Path(cache).name, "train_clean")
        fit_calls = [(jobs, profiles) for phase, jobs, profiles in calls if phase == "fit"]
        self.assertEqual([len(jobs) for jobs, _ in fit_calls], [63, 63])
        for jobs, profiles in fit_calls:
            head = scheduling.value(jobs[0]["command"], "--head")
            self.assertTrue(all(profile["head"] == head for profile in profiles.values()))
        evaluations = [(jobs, profiles) for phase, jobs, profiles in calls if phase == "evaluate" and jobs]
        self.assertEqual(sum(len(jobs) for jobs, _ in evaluations), 630)
        for jobs, profiles in evaluations:
            heads = {job["head"] for job in jobs}
            self.assertEqual(len(heads), 1, "different head capacities need separate evaluation scheduling")
            self.assertTrue(all(profile["head"] in heads for profile in profiles.values()))
        self.assertEqual([len(jobs) for phase, jobs, _ in calls if phase == "features_test"], [15])
        launch = core.read(self.output / "launch_verification.json")
        self.assertEqual(launch["requested_gpus"], 4)
        self.assertEqual(len(launch["gpus"]), 4)
        self.assertEqual([profiles for phase, _, profiles in calls if phase == "retrieval"], [{}])

    def test_two_gpu_execution_preserves_the_same_scientific_matrix(self):
        calls, _ = self.run_mock_main(gpu_count=2)
        self.assertEqual(sum(len(jobs) for phase, jobs, _ in calls if phase == "fit"), 126)
        self.assertEqual(sum(len(jobs) for phase, jobs, _ in calls if phase == "evaluate"), 630)
        launch = core.read(self.output / "launch_verification.json")
        self.assertEqual(launch["requested_gpus"], 2)
        self.assertEqual(len(launch["gpus"]), 2)

    def test_two_gpu_mlp_only_never_profiles_or_schedules_a_linear_head(self):
        import prepare_suite
        self.manifest.update(models=self.manifest['models'][:2], recipes=prepare_suite.recipes())
        write(self.suite / 'suite.json', self.manifest)
        self.phases = runner.task_specs(self.manifest, self.suite, self.root / 'data', self.output)
        calls, benchmarks = self.run_mock_main(gpu_count=2)
        self.assertEqual([h for mode, h, _ in benchmarks if mode == 'probe'], ['mlp'])
        self.assertEqual([(p, len(jobs)) for p, jobs, _ in calls if p in ('fit', 'evaluate', 'retrieval')],
                         [('fit', 42), ('evaluate', 210), ('retrieval', 24)])

    def test_failed_last_fit_never_reaches_test_extraction_or_evaluation(self):
        calls, _ = self.run_mock_main(incomplete_fit=True)
        self.assertFalse(any(phase in ("features_test", "evaluate", "retrieval") for phase, _, _ in calls))
        self.assertFalse((self.output / "validation_selection_complete.json").exists())

    def test_measured_linear_and_mlp_lane_limits_are_honored(self):
        for head, slots in (("linear", 3), ("mlp", 1)):
            with self.subTest(head=head):
                output = self.output / head
                output.mkdir()
                gpus = [dict(uuid=f"GPU-{i}", index=i) for i in range(2)]
                queue = runner.ExtendedQueue(output, gpus, self.contract, 123, "seal")
                queue.probe_profiles = {gpu["uuid"]: {"probe_slots_per_gpu": slots} for gpu in gpus}
                jobs = [dict(id=f"{head}_{i}", command=[sys.executable, "/fixture/train_probe.py", "train",
                    "--head", head, "--outdir", str(output / str(i)), "--batch-size", "1024"],
                    receipt=str(output / str(i) / "completion.json")) for i in range(9)]
                live = {gpu["uuid"]: 0 for gpu in gpus}
                maximum = dict(live)
                owner = self

                class Child:
                    def __init__(self, gpu): self.gpu, self.pid, self.done = gpu, 98765, False
                    def poll(self):
                        if not self.done:
                            live[self.gpu] -= 1
                            self.done = True
                        return 0
                    def wait(self, timeout=None): return self.poll()

                def spawn(command, **kwargs):
                    job = next(job for job in jobs if job["command"] == command)
                    gpu = kwargs["env"]["CUDA_VISIBLE_DEVICES"]
                    live[gpu] += 1
                    maximum[gpu] = max(maximum[gpu], live[gpu])
                    owner.assertEqual(kwargs["pass_fds"], (123,))
                    owner.receipt(job)
                    return Child(gpu)

                with mock.patch.object(scheduling.subprocess, "Popen", side_effect=spawn), \
                     mock.patch.object(scheduling.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
                    queue.run("fit", jobs)
                self.assertEqual(set(maximum.values()), {slots})
                self.assertTrue(all(row["status"] == "completed" for row in queue.matrix["jobs"].values()))


if __name__ == "__main__":
    unittest.main()

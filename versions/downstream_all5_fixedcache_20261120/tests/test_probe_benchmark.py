"""CPU contracts for probe concurrency selection and process ownership."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("probe_benchmark", Path(__file__).resolve().parents[1] / "source/performance8/probe_benchmark.py")
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


class ProbeBenchmarkTests(unittest.TestCase):
    def test_cpu_quota_and_concurrency_constraint(self):
        self.assertEqual(benchmark.effective_cpu_count(64, "400000 100000"), 4)
        self.assertEqual(benchmark.effective_cpu_count(6, "max 100000"), 6)
        self.assertEqual(benchmark.allowed_candidates(4), [1, 2])
        self.assertEqual(benchmark.allowed_candidates(1), [])

    def test_host_ram_limit_and_shared_gpu_admission(self):
        host = benchmark.effective_host_memory("MemAvailable: 67108864 kB\n", str(24 * benchmark.GIB), str(8 * benchmark.GIB))
        self.assertEqual(host["effective_available_bytes"], 16 * benchmark.GIB)
        self.assertEqual(host["limiting_sources"], ["cgroup_memory_limit_minus_current"])
        per_gpu = host["effective_available_bytes"] // 8
        self.assertEqual(benchmark.allowed_candidates(8, host_memory_per_gpu=per_gpu), [1])
        self.assertEqual(benchmark.allowed_candidates(8, host_memory_per_gpu=per_gpu - 1), [])
        unlimited = benchmark.effective_host_memory("MemAvailable: 4194304 kB\n", "max", "100")
        self.assertEqual(unlimited["effective_available_bytes"], 4 * benchmark.GIB)
        self.assertEqual(unlimited["limiting_sources"], ["/proc/meminfo:MemAvailable"])
        exhausted = benchmark.effective_host_memory("MemAvailable: 4194304 kB\n", "100", "101")
        self.assertEqual(exhausted["effective_available_bytes"], 0)

    def test_throughput_near_tie_prefers_fewer_workers(self):
        rows = [{"slots": 1, "status": "completed", "memory_admissible": True, "aggregate_samples_per_second": 100},
                {"slots": 2, "status": "completed", "memory_admissible": True, "aggregate_samples_per_second": 102},
                {"slots": 4, "status": "completed", "memory_admissible": False, "aggregate_samples_per_second": 150}]
        self.assertEqual(benchmark.select_candidate(rows)["slots"], 1)
        rows[1]["aggregate_samples_per_second"] = 120
        self.assertEqual(benchmark.select_candidate(rows)["slots"], 2)
        for row in rows:
            row["memory_admissible"] = False
        with self.assertRaisesRegex(RuntimeError, "no probe concurrency"):
            benchmark.select_candidate(rows)

    def test_aggregate_uses_shared_wall_interval_and_all_contexts(self):
        workers = [{"started_monotonic": 10., "finished_monotonic": 12., "samples": 1024,
                    "peak_reserved_bytes": 100, "peak_allocated_bytes": 80, "free_before_model_bytes": 10 * benchmark.GIB},
                   {"started_monotonic": 10.1, "finished_monotonic": 12.5, "samples": 1024,
                    "peak_reserved_bytes": 200, "peak_allocated_bytes": 160, "free_before_model_bytes": 10 * benchmark.GIB}]
        result = benchmark.aggregate_statistics(workers)
        self.assertEqual(result["aggregate_samples_per_second"], 2048 / 2.5)
        self.assertEqual(result["required_memory_bytes"], 300 + 4 * benchmark.GIB)
        self.assertTrue(result["memory_admissible"])

    def test_oom_classification_does_not_hide_other_errors(self):
        self.assertTrue(benchmark.is_cuda_oom(RuntimeError("CUDA out of memory")))
        self.assertFalse(benchmark.is_cuda_oom(RuntimeError("nonfinite loss")))
        self.assertFalse(benchmark.is_cuda_oom(MemoryError("CPU out of memory")))

    def test_cleanup_owns_only_created_process_groups(self):
        own = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        try:
            benchmark.cleanup_children([own], grace_seconds=.2)
            self.assertIsNotNone(own.poll())
            self.assertIsNone(other.poll())
        finally:
            benchmark.cleanup_children([own, other], grace_seconds=.2)

    def test_cache_guard_rejects_test_before_reading_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "metadata.json").write_text(json.dumps({"split": "test", "condition": "clean"}))
            (root / "completion.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "only fixed mask75 training"):
                benchmark.validate_training_cache(root)

    def test_inherited_lock_fd_is_open_in_child(self):
        with tempfile.TemporaryDirectory() as temporary:
            with (Path(temporary) / "suite.lock").open("a") as lock:
                result = subprocess.run([sys.executable, "-c", "import os,sys; os.fstat(int(sys.argv[1]))", str(lock.fileno())],
                                        pass_fds=(lock.fileno(),), capture_output=True)
                self.assertEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()

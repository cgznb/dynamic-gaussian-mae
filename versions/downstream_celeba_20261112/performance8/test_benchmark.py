"""CPU-only selection, memory-boundary and CUDA-OOM recovery contracts."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchmark


def candidate(batch, throughput, peak, status="measured"):
    return dict(batch_size=batch, images_per_second=throughput, peak_reserved_bytes=peak,
                measured_images=512, status=status,
                numerical_check=dict(passed=True, reference_batch_size=16))


class CandidateSelection(unittest.TestCase):
    def test_fastest_safe_candidate_wins_not_largest_batch(self):
        rows = [candidate(16, 90, 100), candidate(32, 120, 200), candidate(64, 110, 300),
                candidate(128, 200, 800), candidate(256, 1000, 950, "cuda_oom")]
        self.assertEqual(benchmark.select_extract_candidate(rows, 1000)["batch_size"], 32)

    def test_memory_boundary_is_strictly_below_75_percent(self):
        rows = [candidate(16, 10, 749), candidate(32, 100, 750)]
        self.assertEqual(benchmark.select_extract_candidate(rows, 1000)["batch_size"], 16)
        with self.assertRaises(RuntimeError):
            benchmark.select_extract_candidate(rows[1:], 1000)

    def test_invalid_measurements_and_missing_usable_candidates_are_rejected(self):
        rows = [candidate(16, float("nan"), 100), candidate(32, float("inf"), 100),
                candidate(64, 0, 100), candidate(128, 30, float("nan")),
                dict(candidate(256, 20, 100), measured_images=0)]
        with self.assertRaises(RuntimeError):
            benchmark.select_extract_candidate(rows, 1000)
        with self.assertRaises(ValueError):
            benchmark.select_extract_candidate([], 0)

    def test_equal_throughput_chooses_smaller_batch(self):
        rows = [candidate(16, 90, 100), candidate(64, 100, 300), candidate(32, 100, 200)]
        self.assertEqual(benchmark.select_extract_candidate(rows, 1000)["batch_size"], 32)

    def test_numerically_inconsistent_candidate_cannot_win(self):
        bad = candidate(128, 500, 400)
        bad["numerical_check"]["passed"] = False
        rows = [candidate(16, 90, 100), candidate(32, 120, 200), bad]
        self.assertEqual(benchmark.select_extract_candidate(rows, 1000)["batch_size"], 32)

    def test_batch16_must_have_successful_measured_numerical_reference(self):
        for rows in ([candidate(32, 100, 200)],
                     [candidate(16, 100, 200, "cuda_oom"), candidate(32, 110, 300)],
                     [dict(candidate(16, 100, 200), numerical_check={}), candidate(32, 110, 300)]):
            with self.subTest(rows=rows), self.assertRaisesRegex(RuntimeError, "batch16"):
                benchmark.select_extract_candidate(rows, 1000)


class NumericalEquivalence(unittest.TestCase):
    def test_small_fp32_differences_pass_and_report_both_error_scales(self):
        import numpy as np
        reference = {name: np.array([[0., 1e-7, 1., 1000.]], dtype=np.float32)
                     for name in ("global", "spatial")}
        observed = {name: np.array([[1e-6, 1e-6, 1.00001, 1000.05]], dtype=np.float32)
                    for name in ("global", "spatial")}
        result = benchmark.compare_feature_arrays(reference, observed)
        self.assertTrue(result["passed"])
        self.assertEqual(result["reference_batch_size"], 16)
        for feature in result["features"].values():
            self.assertTrue(feature["allclose"])
            self.assertGreater(feature["max_abs"], .04)
            self.assertGreater(feature["max_rel"], 1.)  # Near zero, atol governs acceptance.
            self.assertIn("float16_storage_max_abs", feature)

    def test_wrong_values_shapes_or_order_do_not_pass(self):
        import numpy as np
        reference = {name: np.array([[1., 2.], [3., 4.]], dtype=np.float32)
                     for name in ("global", "spatial")}
        observed = {name: value[::-1].copy() for name, value in reference.items()}
        self.assertFalse(benchmark.compare_feature_arrays(reference, observed)["passed"])
        observed["global"] = observed["global"][:1]
        with self.assertRaisesRegex(ValueError, "matching nonempty ordered"):
            benchmark.compare_feature_arrays(reference, observed)

    def test_nonfinite_reference_is_rejected(self):
        import numpy as np
        reference = {name: np.array([[np.nan, 2.]], dtype=np.float32) for name in ("global", "spatial")}
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            benchmark.compare_feature_arrays(reference, reference)

    def test_loader_filename_misalignment_is_rejected_before_cuda_transfer(self):
        import numpy as np
        import torch
        loader = [(torch.zeros(1, 3, 2, 2), ["wrong.jpg"])]
        with self.assertRaisesRegex(RuntimeError, "filename order differs"):
            benchmark._run_pass(torch, np, loader, None, None, 1044, ["expected.jpg"], capture=True)


class OOMRecovery(unittest.TestCase):
    def test_only_cuda_allocation_exhaustion_is_classified_as_recoverable(self):
        import torch
        self.assertTrue(benchmark.is_cuda_oom(torch.cuda.OutOfMemoryError("test exhausted")))
        self.assertTrue(benchmark.is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate")))
        self.assertFalse(benchmark.is_cuda_oom(RuntimeError("CUDA error: device-side assert triggered")))
        self.assertFalse(benchmark.is_cuda_oom(RuntimeError("CPU allocator out of memory")))
        self.assertFalse(benchmark.is_cuda_oom(ValueError("CUDA out of memory")))

    def test_attempt_records_oom_and_propagates_other_failures(self):
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(max_memory_reserved=lambda: 900,
                                                         max_memory_allocated=lambda: 800))
        call_args = (fake_torch, None, None, None, None, [], argparse.Namespace(), 128)
        oom = RuntimeError("CUDA out of memory")
        with mock.patch.object(benchmark, "_measure_candidate", side_effect=oom):
            result = benchmark._attempt_candidate(*call_args)
        self.assertEqual(result["status"], "cuda_oom")
        self.assertEqual(result["batch_size"], 128)
        self.assertIsNone(result["images_per_second"])
        self.assertEqual(result["peak_reserved_bytes"], 900)
        self.assertIsNone(oom.__traceback__, "Handled OOM must not retain failed forward tensor frames")
        with mock.patch.object(benchmark, "_measure_candidate", side_effect=RuntimeError("decoder bug")):
            with self.assertRaisesRegex(RuntimeError, "decoder bug"):
                benchmark._attempt_candidate(*call_args)


class ValidationOnlyInputs(unittest.TestCase):
    def test_official_partition_selects_only_same_validation_names(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "list_eval_partition.txt"
            rows = {"000001.jpg": 0, "000002.jpg": 0}
            rows.update({f"{i:06d}.jpg": 1 for i in range(3, 259)})
            rows["000259.jpg"] = 2
            path.write_text("".join(f"{name} {part}\n" for name, part in rows.items()))
            data = SimpleNamespace(
                file_hashes=lambda p: dict(md5=hashlib.md5(p.read_bytes()).hexdigest(), sha256=benchmark.sha256(p)),
                OFFICIAL_MD5={path.name: hashlib.md5(path.read_bytes()).hexdigest()},
                OFFICIAL_SPLIT_COUNTS={0: 2, 1: 256, 2: 1},
                _read_partitions=lambda p: {name: int(part) for name, part in
                                             (line.split() for line in p.read_text().splitlines())})
            names, hashes = benchmark.validation_names(data, root, 256)
            self.assertEqual(names, [f"{i:06d}.jpg" for i in range(3, 259)])
            self.assertNotIn("000001.jpg", names)
            self.assertNotIn("000259.jpg", names)
            self.assertEqual(hashes["sha256"], benchmark.sha256(path))
            data.OFFICIAL_MD5[path.name] = "wrong"
            with self.assertRaisesRegex(ValueError, "MD5 mismatch"):
                benchmark.validation_names(data, root, 256)

    def test_sample_size_must_exercise_largest_candidate(self):
        with self.assertRaisesRegex(ValueError, "At least 256"):
            benchmark.validation_names(None, "/unused", 128)


if __name__ == "__main__":
    unittest.main()

"""CPU-only subprocess checks against a fake torch.distributed.run module."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

PACKAGE = Path(__file__).resolve().parent
PRODUCTION_SUITE = "/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205"
SPEC = importlib.util.spec_from_file_location("gate_under_test", PACKAGE / "gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)

STUB = '''import json, os, sys, time
from pathlib import Path
p = Path(os.environ["GATE_TEST_MARKER"])
p.write_text(json.dumps({"start": time.monotonic(), "argv": sys.argv, "orig_argv": sys.orig_argv}))
time.sleep(float(os.environ.get("GATE_TEST_DELAY", "0")))
d = json.loads(p.read_text()); d["end"] = time.monotonic(); p.write_text(json.dumps(d))
'''


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gmae_gate_test_")
        self.root = Path(self.temp.name) / "suite"
        self.scope = self.root / "parallel_split_20261206"
        self.scope.mkdir(parents=True)
        self.deps = self.root / "runtime/python_deps"
        self.deps.mkdir(parents=True)
        (self.root / "inputs").mkdir()
        self.trainer = self.root / gate.TRAINER_REL
        self.trainer.parent.mkdir(parents=True)
        self.trainer.write_text(STUB)
        (self.root / "inputs/manifest.json").write_text(json.dumps({"models": [
            {"id": model, "training_completed": False} for model in gate.MODELS]}))
        (self.root / "runtime/parallel_gate.py").write_text((PACKAGE / "gate.py").read_text())
        hook = (PACKAGE / "sitecustomize.py").read_text().replace(PRODUCTION_SUITE, str(self.root))
        (self.deps / "sitecustomize.py").write_text(hook)
        (self.deps / "torch/distributed").mkdir(parents=True)
        (self.deps / "torch/__init__.py").write_text("")
        (self.deps / "torch/distributed/__init__.py").write_text("")
        (self.deps / "torch/distributed/run.py").write_text(STUB)
        self.plan = {
            "schema_version": 1, "enabled": True, "suite_root": str(self.root),
            "manifest": str(self.root / "inputs/manifest.json"),
            "output_root": str(self.root / "results"), "trainer": str(self.trainer),
            "models": list(gate.MODELS),
            "sha256": {rel: gate.sha256(self.root / rel) for rel in gate.REQUIRED_HASHES},
        }
        self.save_plan()
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        self.temp.cleanup()

    def save_plan(self):
        (self.scope / "gate_plan.json").write_text(json.dumps(self.plan))

    def args(self, model="s1_head"):
        return ["--standalone", "--nproc_per_node=4", str(self.trainer),
                "--manifest", str(self.root / "inputs/manifest.json"),
                "--model-id", model, "--output-root", str(self.root / "results"),
                "--batch-size", "512", "--feature-accumulation-steps", "2",
                "--epochs", "90", "--auto-resume"]

    def env(self, name, delay=0):
        env = os.environ.copy()
        env.update(PYTHONPATH=str(self.deps), PYTHONDONTWRITEBYTECODE="1",
                   CUDA_VISIBLE_DEVICES="", GATE_TEST_MARKER=str(self.root / (name + ".json")),
                   GATE_TEST_DELAY=str(delay), GMAE_SPLIT_ROLE="cpu_test")
        return env

    def spawn(self, name, model="s1_head", delay=0, args=None, env=None):
        command = [sys.executable, "-m", "torch.distributed.run", *(self.args(model) if args is None else args)]
        process = subprocess.Popen(command, env=self.env(name, delay) if env is None else env,
                                   text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.processes.append(process)
        return process

    def wait_marker(self, name):
        path = self.root / (name + ".json")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if path.exists():
                return json.loads(path.read_text())
            time.sleep(.01)
        self.fail(f"Missing marker: {name}")

    def finish(self, process, expected=0):
        stdout, stderr = process.communicate(timeout=10)
        self.assertEqual(process.returncode, expected, stderr)
        return stdout, stderr

    def events(self):
        return [json.loads(p.read_text()) for p in (self.scope / "gate_events").glob("*.json")]

    def test_real_module_parent_acquires_and_releases(self):
        self.finish(self.spawn("parent"))
        marker = self.wait_marker("parent")
        self.assertIn("-m", marker["orig_argv"])
        self.assertIn("torch.distributed.run", marker["orig_argv"])
        records = self.events()
        self.assertEqual(len(records), 1)
        self.assertEqual([x["status"] for x in records[0]["events"]],
                         ["waiting", "acquired", "releasing", "released"])

    def test_worker_rank_bypasses_gate(self):
        (self.scope / "gate_plan.json").unlink()
        env = self.env("worker"); env.update(RANK="0", LOCAL_RANK="0")
        command = [sys.executable, str(self.trainer), *self.args()[3:]]
        result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events(), [])

    def test_unrelated_python_and_count_model_bypass_missing_gate(self):
        (self.root / "runtime/parallel_gate.py").unlink()
        result = subprocess.run([sys.executable, "-c", "print('unrelated')"], env=self.env("unrelated"),
                                text=True, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.finish(self.spawn("count", model="count_head512"))
        self.assertEqual(self.events(), [])

    def test_smoke_with_separate_output_skips_gate(self):
        (self.scope / "gate_plan.json").unlink()
        args = self.args(); args[args.index("--output-root") + 1] = str(self.scope / "smoke_results")
        args += ["--smoke-test"]
        self.finish(self.spawn("smoke", args=args))
        self.assertEqual(self.events(), [])

    def test_wrong_output_fails_closed(self):
        args = self.args(); args[args.index("--output-root") + 1] = str(self.root / "wrong")
        _, error = self.finish(self.spawn("wrong", args=args), 79)
        self.assertIn("refused launch", error)
        self.assertFalse((self.root / "wrong.json").exists())

    def test_identity_mismatch_fails_closed(self):
        self.plan["sha256"]["inputs/manifest.json"] = "0" * 64; self.save_plan()
        _, error = self.finish(self.spawn("bad_identity"), 79)
        self.assertIn("identity mismatch", error)
        self.assertFalse((self.root / "bad_identity.json").exists())

    def test_same_model_serializes_and_lock_releases(self):
        first = self.spawn("first", delay=.5); self.wait_marker("first")
        second = self.spawn("second", delay=.05)
        time.sleep(.1)
        self.assertFalse((self.root / "second.json").exists())
        self.finish(first); self.finish(second)
        one, two = self.wait_marker("first"), self.wait_marker("second")
        self.assertGreaterEqual(two["start"], one["end"])
        self.assertEqual(len(self.events()), 2)

    def test_different_models_run_concurrently(self):
        first = self.spawn("first", model="s1_head", delay=.5); self.wait_marker("first")
        second = self.spawn("second", model="s3_head", delay=.5); self.wait_marker("second")
        self.finish(first); self.finish(second)
        one, two = self.wait_marker("first"), self.wait_marker("second")
        self.assertLess(two["start"], one["end"])

    def test_parent_identification_ignores_preexisting_rank_environment(self):
        env = self.env("rank_parent"); env.update(RANK="0", LOCAL_RANK="0")
        self.finish(self.spawn("rank_parent", env=env))
        self.assertEqual(len(self.events()), 1)

    def test_missing_gate_fails_closed_for_approved_model(self):
        (self.root / "runtime/parallel_gate.py").unlink()
        self.finish(self.spawn("missing_gate"), 79)
        self.assertFalse((self.root / "missing_gate.json").exists())

    def test_disabled_plan_and_unapproved_option_fail_closed(self):
        self.plan["enabled"] = False; self.save_plan()
        self.finish(self.spawn("disabled"), 79)
        self.plan["enabled"] = True; self.save_plan()
        self.finish(self.spawn("changed_protocol", args=self.args() + ["--workers", "1"]), 79)

    def test_fd_is_not_inherited_by_exec_child(self):
        original, argv = [sys.executable, "-m", "torch.distributed.run"], ["-m", *self.args()]
        lease = gate.maybe_acquire(self.root, argv=argv, orig_argv=original)
        try:
            self.assertFalse(os.get_inheritable(lease.fd))
        finally:
            lease.release()


if __name__ == "__main__":
    unittest.main(verbosity=2)

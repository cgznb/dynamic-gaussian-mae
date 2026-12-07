"""A suite-local, parent-torchrun scheduling gate; never imports torch."""
from __future__ import annotations

import atexit
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
import uuid
from datetime import datetime, timezone

MODELS = ("s1_head", "s3_head", "s3_fixed")
TRAINER_REL = "source/linprobe/train_imagenet_linear_probe_ddp.py"
REQUIRED_HASHES = (
    "inputs/manifest.json",
    TRAINER_REL,
    "runtime/parallel_gate.py",
    "runtime/python_deps/sitecustomize.py",
)
_HELD_GATES = []


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_plan(suite_root: Path, plan_path: Path | None = None) -> dict:
    """Validate the deployed gate and immutable input identity, without a lock."""
    suite_root = Path(suite_root).resolve()
    expected_plan = suite_root / "parallel_split_20261206/gate_plan.json"
    plan_path = Path(plan_path) if plan_path is not None else expected_plan
    if plan_path.resolve() != expected_plan:
        raise ValueError("Gate plan must be in the suite's parallel split directory")
    plan = json.loads(plan_path.read_text())
    if plan.get("schema_version") != 1 or plan.get("enabled") is not True:
        raise ValueError("Parallel gate plan is missing, disabled, or unsupported")
    expected_paths = {
        "suite_root": suite_root,
        "manifest": suite_root / "inputs/manifest.json",
        "output_root": suite_root / "results",
        "trainer": suite_root / TRAINER_REL,
    }
    for field, expected in expected_paths.items():
        value = plan.get(field)
        if not isinstance(value, str) or not Path(value).is_absolute() or Path(value).resolve() != expected:
            raise ValueError(f"Gate plan path mismatch: {field}")
    if plan.get("models") != list(MODELS):
        raise ValueError("Gate plan must name exactly the three approved tail models")
    hashes = plan.get("sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(REQUIRED_HASHES):
        raise ValueError("Gate plan must seal exactly the four required files")
    for rel in REQUIRED_HASHES:
        path = suite_root / rel
        if not path.is_file() or not isinstance(hashes[rel], str) or sha256(path) != hashes[rel]:
            raise ValueError(f"Gate identity mismatch: {rel}")
    manifest = json.loads((suite_root / "inputs/manifest.json").read_text())
    entries = {item["id"]: item for item in manifest["models"]}
    for model in MODELS:
        if model not in entries or entries[model].get("training_completed") is not False:
            raise ValueError(f"Gate input identity mismatch: {model}")
    return plan


def is_parent_torchrun(orig_argv) -> bool:
    """Workers execute a script, whereas the parent uses this exact -m module."""
    return any(
        arg == "-m" and index + 1 < len(orig_argv)
        and orig_argv[index + 1] == "torch.distributed.run"
        for index, arg in enumerate(orig_argv)
    )


def _value(args, names):
    found = []
    for index, arg in enumerate(args):
        for name in names:
            if arg == name:
                if index + 1 == len(args):
                    raise ValueError(f"Missing value for {name}")
                found.append(args[index + 1])
            elif arg.startswith(name + "="):
                found.append(arg[len(name) + 1:])
    if len(found) != 1:
        raise ValueError(f"Expected exactly one option: {names[0]}")
    return found[0]


def target_model(argv, orig_argv, suite_root: Path):
    """Return the guarded model; unrelated commands and worker ranks return None."""
    if not is_parent_torchrun(orig_argv):
        return None
    trainer = str(Path(suite_root).resolve() / TRAINER_REL)
    if trainer not in argv:
        return None
    if argv.count(trainer) != 1:
        raise ValueError("Repeated trainer path")
    start = argv.index(trainer)
    parent_args, trainer_args = argv[:start], argv[start + 1:]
    if "--smoke-test" in trainer_args or "--check-only" in trainer_args:
        return None
    model = _value(trainer_args, ("--model-id",))
    if model not in MODELS:
        return None
    # This gate applies only to the already-approved, exact launch protocol.
    if _value(parent_args, ("--nproc_per_node", "--nproc-per-node")) != "4":
        raise ValueError("Parallel gate requires exactly four ranks")
    if parent_args.count("--standalone") != 1:
        raise ValueError("Parallel gate requires the standalone torchrun launch")
    required = {
        "--manifest": str(Path(suite_root).resolve() / "inputs/manifest.json"),
        "--output-root": str(Path(suite_root).resolve() / "results"),
        "--epochs": "90",
        "--batch-size": "512",
        "--feature-accumulation-steps": "2",
    }
    for flag, expected in required.items():
        if _value(trainer_args, (flag,)) != expected:
            raise ValueError(f"Parallel gate launch mismatch: {flag}")
    if trainer_args.count("--auto-resume") != 1:
        raise ValueError("Parallel gate requires --auto-resume")
    allowed = set(required) | {"--model-id", "--auto-resume"}
    for arg in trainer_args:
        if arg.startswith("--") and arg.split("=", 1)[0] not in allowed:
            raise ValueError(f"Unapproved guarded trainer option: {arg}")
    return model


class GateLease:
    def __init__(self, suite_root: Path, model: str):
        self.scope = suite_root / "parallel_split_20261206"
        self.model = model
        self.fd = None
        self.lockdir = self.scope / "locks" / (model + ".lockdir")
        self.record = {
            "schema_version": 1,
            "attempt_id": uuid.uuid4().hex,
            "model_id": model,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "role": os.environ.get("GMAE_SPLIT_ROLE", "original"),
            "events": [],
        }
        self.record_path = self.scope / "gate_events" / (self.record["attempt_id"] + ".json")

    def event(self, status):
        self.record["status"] = status
        self.record["events"].append({"status": status, "time": utc_now()})
        temporary = self.record_path.with_suffix(f".tmp.{os.getpid()}")
        temporary.write_text(json.dumps(self.record, indent=2) + "\n")
        os.replace(temporary, self.record_path)
        print(json.dumps({"event": "parallel_gate_" + status,
                          "model_id": self.model, "pid": os.getpid(),
                          "role": self.record["role"], "time": utc_now()}),
              file=sys.stderr, flush=True)

    def acquire(self):
        (self.scope / "locks").mkdir(parents=True, exist_ok=True)
        (self.scope / "gate_events").mkdir(parents=True, exist_ok=True)
        self.event("waiting")
        # The project mount does not share POSIX flock state between compute
        # containers.  mkdir is an atomic metadata operation on this shared
        # filesystem, so it provides the cross-container ownership boundary.
        while True:
            try:
                self.lockdir.mkdir()
                break
            except FileExistsError:
                time.sleep(1.0)
        owner = self.lockdir / "owner.json"
        owner.write_text(json.dumps({**self.record, "acquired_at": utc_now()}, indent=2) + "\n")
        self.fd = os.open(self.scope / "locks" / (self.model + ".lock"),
                          os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o660)
        os.set_inheritable(self.fd, False)
        # Retain a local flock and CLOEXEC descriptor for same-host safety and
        # regression coverage; mkdir is the inter-container mechanism.
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        self.event("acquired")
        atexit.register(self.release)
        return self

    def release(self):
        if self.fd is None:
            return
        descriptor, self.fd = self.fd, None
        try:
            self.event("releasing")
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
            try:
                (self.lockdir / "owner.json").unlink()
                self.lockdir.rmdir()
            except FileNotFoundError:
                pass
        self.event("released")


def maybe_acquire(suite_root: Path, *, argv=None, orig_argv=None):
    suite_root = Path(suite_root).resolve()
    argv = sys.argv if argv is None else argv
    orig_argv = sys.orig_argv if orig_argv is None else orig_argv
    model = target_model(argv, orig_argv, suite_root)
    if model is None:
        return None
    validate_plan(suite_root)
    lease = GateLease(suite_root, model).acquire()
    _HELD_GATES.append(lease)
    return lease

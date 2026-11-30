#!/usr/bin/env python3
"""12-task orchestrator for Count-only + Camera (Fixed / Head / Token).

Grid (3 x 2 x 2 = 12 independent runs):
- variant: fixed, camera_head, camera_token
- max_gaussians: 512, 1024
- count_cost: 0.0, 0.001

Shared recipe:
- 300 epochs, true epoch-end early stopping patience=25
- AdamW(lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01)
- MultiStepLR(milestones=[100, 200], gamma=0.5) -> 1e-4 -> 5e-5 -> 2.5e-5
- batch_size=32, bf16, initial_expected_count=512, reference_budget=512, LOO baseline

--list and --check-only never create a CUDA context or output directory.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STORE = Path("/projects/xts0030/public/cxx/gaussian_mae/experiments")
DEFAULT_OUTDIR = STORE / "count_only_camera_12tasks_20261129"
DEFAULT_DATA = STORE.parent / "celeba"
DEFAULT_IMAGE_DIR = DEFAULT_DATA / "img_align_celeba"
DEFAULT_PARTITION = DEFAULT_DATA / "list_eval_partition.txt"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    variant: str
    max_gaussians: int
    count_cost: float


def build_task_catalog() -> tuple[TaskSpec, ...]:
    specs = []
    for variant in ("fixed", "camera_head", "camera_token"):
        for max_g in (512, 1024):
            for cc, cc_tag in ((0.0, "cc0"), (0.001, "cc0001")):
                specs.append(
                    TaskSpec(
                        name=f"{variant}_max{max_g}_{cc_tag}",
                        variant=variant,
                        max_gaussians=max_g,
                        count_cost=cc,
                    )
                )
    return tuple(specs)


TASKS: tuple[TaskSpec, ...] = build_task_catalog()
TASK_BY_NAME: dict[str, TaskSpec] = {spec.name: spec for spec in TASKS}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def gpu_inventory() -> list[dict]:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        processes = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    busy = {line.split(",")[0].strip() for line in processes.splitlines() if line.strip()}
    rows = []
    for line in output.splitlines():
        if not line.strip():
            continue
        index, uuid, name, total, free, util = [part.strip() for part in line.split(",")]
        row = dict(
            index=int(index),
            uuid=uuid,
            name=name,
            total_mib=float(total),
            free_mib=float(free),
            utilization=float(util),
            has_compute_process=uuid in busy,
        )
        row["idle"] = (
            not row["has_compute_process"]
            and row["utilization"] <= 5.0
            and row["free_mib"] >= 0.90 * row["total_mib"]
        )
        rows.append(row)
    return rows


def resolve_memory_fraction(args) -> float:
    if args.memory_fraction is not None:
        return args.memory_fraction
    if args.slots_per_gpu == 1:
        return 0.75
    return round(min(0.45, 0.85 / args.slots_per_gpu), 2)


def training_command(args, spec: TaskSpec, phase: str, resume_ckpt: Path | None = None) -> list[str]:
    run_dir = args.outdir / spec.name / ("probe" if phase == "probe" else "training")
    mem_frac = resolve_memory_fraction(args)
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "training/train_count_only_camera.py"),
        "--variant",
        spec.variant,
        "--image-dir",
        str(args.image_dir),
        "--partition-file",
        str(args.partition_file),
        "--outdir",
        str(run_dir),
        "--device",
        "cuda:0",
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--gradient-accumulation",
        "1",
        "--precision",
        "bf16",
        "--memory-fraction",
        str(mem_frac),
        "--workers",
        str(args.workers),
        "--threads",
        str(args.threads),
        "--lr",
        "1e-4",
        "--lr-milestones",
        "100",
        "200",
        "--lr-gamma",
        "0.5",
        "--optimizer-betas",
        "0.9",
        "0.999",
        "--weight-decay",
        "0.01",
        "--early-stop-patience",
        str(args.early_stop_patience),
        "--early-stop-min-delta",
        "0.0",
        "--intensity-grid",
        "8",
        "8",
        "--initial-expected-count",
        "512",
        "--max-gaussians",
        str(spec.max_gaussians),
        "--count-cost",
        str(spec.count_cost),
        "--reference-budget",
        "512",
        "--baseline-decay",
        "0.95",
        "--seed",
        str(args.seed),
        "--val-seed",
        str(args.val_seed),
        "--val-samples",
        "8" if phase == "probe" else str(args.val_samples),
        "--vis-samples",
        "4",
        "--save-every",
        "1000",
        "--log-every",
        "100",
    ]
    if phase == "probe":
        cmd += ["--train-limit", "64", "--max-steps", "2"]
    if resume_ckpt is not None:
        cmd += ["--resume", str(resume_ckpt)]
    return cmd


def cuda_check_command(args, spec: TaskSpec) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(ROOT / "scripts/check_cuda.py"),
        "--output",
        str(args.outdir / spec.name / "cuda_checks.json"),
        "--variant",
        spec.variant,
        "--max-gaussians",
        str(spec.max_gaussians),
        "--count-cost",
        str(spec.count_cost),
        "--capacity-batch-size",
        str(args.batch_size),
        "--gradient-accumulation",
        "1",
        "--memory-fraction",
        str(resolve_memory_fraction(args)),
    ]


def verify_source_seal() -> dict[str, str]:
    seal_path = ROOT / "source_seal.json"
    if not seal_path.exists():
        raise FileNotFoundError(f"Missing source seal: {seal_path}")
    seal = json.loads(seal_path.read_text())
    for name, expected in seal["sha256"].items():
        actual = digest(ROOT / name)
        if actual != expected:
            raise ValueError(f"Sealed source changed: {name} (expected {expected}, got {actual})")
    return seal["sha256"]


def verify_imports_and_cli(commands: list[list[str]], check_images: bool = True) -> dict:
    code = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import src.count_only_camera_gmae as model_mod
import training.train_count_only_camera as trainer_mod
root = Path(sys.argv[1]).resolve()
assert Path(model_mod.__file__).resolve() == root / "src/count_only_camera_gmae.py"
assert Path(trainer_mod.__file__).resolve() == root / "training/train_count_only_camera.py"
check_images = sys.argv[2] == "1"
settings = None
for command in json.load(sys.stdin):
    settings = trainer_mod.arguments(command[3:])
result = dict(
    model_file=model_mod.__file__,
    trainer_file=trainer_mod.__file__,
    source_files=list(trainer_mod.SOURCE_FILES),
    model_format_version=trainer_mod.MODEL_FORMAT_VERSION,
)
if check_images:
    partitions = trainer_mod.parse_partitions(settings.partition_file)
    selected = partitions[0][:64] + partitions[0][-1:] + partitions[1][:256]
    for name in selected:
        if not (settings.image_dir / name).is_file():
            raise FileNotFoundError(f"Missing selected CelebA image: {name}")
    result["official_counts"] = {str(k): len(v) for k, v in partitions.items()}
    result["validation_names_sha256"] = trainer_mod.names_hash(partitions[1][:256])
print(json.dumps(result))
"""
    output = subprocess.check_output(
        [sys.executable, "-c", code, str(ROOT), "1" if check_images else "0"],
        input=json.dumps(commands),
        text=True,
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
    )
    return json.loads(output)


def select_tasks(names: list[str] | None) -> list[TaskSpec]:
    if not names:
        return list(TASKS)
    selected = []
    seen = set()
    for name in names:
        if name not in TASK_BY_NAME:
            raise ValueError(f"Unknown task {name!r}; run --list to see valid task names")
        if name not in seen:
            selected.append(TASK_BY_NAME[name])
            seen.add(name)
    return selected


def select_gpus(args, devices: list[dict]) -> list[dict]:
    if not devices:
        return []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    selectors = (
        args.gpus
        if args.gpus is not None
        else ([item.strip() for item in visible.split(",") if item.strip()] if visible else [str(d["index"]) for d in devices])
    )
    selected = []
    seen_uuids = set()
    for selector in selectors:
        matches = [row for row in devices if selector in (str(row["index"]), row["uuid"])]
        if len(matches) != 1:
            raise ValueError(f"GPU selector does not uniquely match one device: {selector!r}")
        if matches[0]["uuid"] in seen_uuids:
            raise ValueError(f"Duplicate GPU selected: {selector!r}")
        seen_uuids.add(matches[0]["uuid"])
        selected.append(matches[0])
    return selected


def build_plan(args, *, require_data: bool = True) -> dict:
    sealed_hashes = verify_source_seal()
    selected_tasks = select_tasks(args.tasks)
    if require_data and (not args.image_dir.is_dir() or not args.partition_file.is_file()):
        raise ValueError("CelebA image directory or official partition file is missing")
    commands = [
        training_command(args, spec, phase)
        for spec in selected_tasks
        for phase in ("probe", "training")
    ]
    imports = verify_imports_and_cli(commands, check_images=require_data)
    training_hashes = {name: digest(ROOT / name) for name in imports.pop("source_files")}
    devices = gpu_inventory()
    selected_gpus = select_gpus(args, devices) if devices else []
    runs = []
    for spec in selected_tasks:
        runs.append(
            dict(
                **asdict(spec),
                training_source_sha256=training_hashes,
                cuda_command=cuda_check_command(args, spec),
                probe_command=training_command(args, spec, "probe"),
                training_command=training_command(args, spec, "training"),
            )
        )
    return dict(
        format_version=1,
        created_at=utc_now(),
        source_root=str(ROOT),
        python=sys.executable,
        imports=imports,
        source_sha256=sealed_hashes,
        output_root=str(args.outdir),
        image_dir=str(args.image_dir),
        partition_file=str(args.partition_file),
        partition_sha256=digest(args.partition_file) if args.partition_file.is_file() else None,
        task_count=len(runs),
        selected_gpus=selected_gpus,
        slots_per_gpu=args.slots_per_gpu,
        memory_fraction=resolve_memory_fraction(args),
        protocol=dict(
            independent_runs=True,
            ddp=False,
            epochs=args.epochs,
            early_stop_patience=args.early_stop_patience,
            batch_size=args.batch_size,
            gradient_accumulation=1,
            precision="bf16",
            optimizer="AdamW",
            lr=1e-4,
            lr_milestones=[100, 200],
            lr_gamma=0.5,
            lr_stages=[1e-4, 5e-5, 2.5e-5],
            optimizer_betas=[0.9, 0.999],
            weight_decay=0.01,
            initial_expected_count=512,
            reference_budget=512,
            reinforce_baseline="in_batch_leave_one_out_with_ema_fallback",
            validation_policy="epoch_end_only",
            seed=args.seed,
            val_seed=args.val_seed,
            val_samples=args.val_samples,
        ),
        runs=runs,
    )


def task_completed(run_dir: Path, *, allow_max_steps: bool = False) -> bool:
    comp = run_dir / "completion.json"
    if not comp.is_file():
        return False
    try:
        data = json.loads(comp.read_text())
    except json.JSONDecodeError:
        return False
    allowed = {"completed", "early_stopped", "max_steps_reached"} if allow_max_steps else {"completed", "early_stopped"}
    return data.get("status") in allowed


def print_status(outdir: Path, selected_tasks: list[TaskSpec]) -> None:
    rows = []
    for spec in selected_tasks:
        tdir = outdir / spec.name / "training"
        comp_path = tdir / "completion.json"
        fail_path = tdir / "failure.json"
        prog_path = tdir / "progress.json"
        status = "pending"
        epoch = "-"
        best_val = "-"
        lr = "-"
        if comp_path.is_file():
            data = json.loads(comp_path.read_text())
            status = data.get("status", "completed")
            epoch = str(data.get("epoch", "-"))
            best_val = f"{data['best_val']:.6f}" if data.get("best_val") is not None else "-"
            lr = str(data.get("final_learning_rate", "-"))
        elif fail_path.is_file():
            data = json.loads(fail_path.read_text())
            status = f"failed({data.get('error_type', 'err')})"
            epoch = str(data.get("epoch", "-"))
        elif prog_path.is_file():
            data = json.loads(prog_path.read_text())
            status = data.get("status", "running")
            epoch = str(data.get("epoch", "-"))
            best_val = f"{data['best_val']:.6f}" if data.get("best_val") is not None else "-"
            lr = str(data.get("learning_rate", "-"))
        rows.append((spec.name, status, epoch, best_val, lr))
    print(f"Suite outdir: {outdir}")
    print(f"{'Task':<28} {'Status':<18} {'Epoch':>6} {'BestMSE':>11} {'LR':>10}")
    print("-" * 78)
    for row in rows:
        print(f"{row[0]:<28} {row[1]:<18} {row[2]:>6} {row[3]:>11} {row[4]:>10}")


def run_worker_queue(args, plan: dict) -> int:
    selected_gpus = plan["selected_gpus"]
    if not selected_gpus:
        raise RuntimeError("No CUDA GPUs visible via nvidia-smi")
    if not args.allow_shared_gpu:
        busy = [g for g in selected_gpus if not g["idle"]]
        if busy:
            raise RuntimeError(
                "Selected GPUs are not idle (pass --allow-shared-gpu to override): "
                + ", ".join(f"GPU{g['index']}({g['uuid']})" for g in busy)
            )

    args.outdir.mkdir(parents=True, exist_ok=True)
    lock_path = args.outdir / ".suite.lock"
    with lock_path.open("w") as lock_handle:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Suite already locked: {lock_path}") from error

        atomic_json(args.outdir / "plan.json", plan)
        task_specs = select_tasks(args.tasks)
        pending: deque[TaskSpec] = deque()
        status_map: dict[str, dict] = {}
        for spec in task_specs:
            tdir = args.outdir / spec.name / "training"
            if args.resume and task_completed(tdir):
                status_map[spec.name] = dict(status="already_completed", updated_at=utc_now())
            else:
                pending.append(spec)
                status_map[spec.name] = dict(status="queued", updated_at=utc_now())

        # Each slot is (gpu_dict, slot_index)
        free_slots: deque[tuple[dict, int]] = deque(
            (gpu, slot) for gpu in selected_gpus for slot in range(args.slots_per_gpu)
        )
        active: dict[str, dict] = {}
        stop_requested = False

        def handle_signal(signum, _frame):
            nonlocal stop_requested
            stop_requested = True
            for info in active.values():
                proc = info["proc"]
                if proc.poll() is None:
                    proc.terminate()

        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)

        def write_suite_status(overall: str) -> None:
            atomic_json(
                args.outdir / "suite_status.json",
                dict(
                    status=overall,
                    updated_at=utc_now(),
                    controller_pid=os.getpid(),
                    task_count=len(task_specs),
                    slots_per_gpu=args.slots_per_gpu,
                    runs=status_map,
                ),
            )

        def launch_phase(spec: TaskSpec, phase: str, gpu: dict, slot: int) -> dict:
            task_root = args.outdir / spec.name
            task_root.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"])
            if phase == "cuda_check":
                cmd = cuda_check_command(args, spec)
                log_path = task_root / "cuda_check.log"
            elif phase == "probe":
                cmd = training_command(args, spec, "probe")
                log_path = task_root / "probe.log"
            else:
                last_ckpt = task_root / "training" / "last.pt"
                resume_ckpt = last_ckpt if (args.resume and last_ckpt.is_file()) else None
                cmd = training_command(args, spec, "training", resume_ckpt=resume_ckpt)
                log_path = task_root / "training.log"
            log_handle = log_path.open("a", buffering=1)
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            status_map[spec.name] = dict(
                status="running",
                phase=phase,
                pid=proc.pid,
                gpu=dict(index=gpu["index"], uuid=gpu["uuid"], slot=slot),
                log=str(log_path),
                updated_at=utc_now(),
            )
            return dict(
                spec=spec,
                phase=phase,
                gpu=gpu,
                slot=slot,
                proc=proc,
                log_handle=log_handle,
            )

        def next_phase_for(spec: TaskSpec, finished_phase: str | None) -> str | None:
            task_root = args.outdir / spec.name
            phases = []
            if not args.skip_cuda_check and not (task_root / "cuda_checks.json").is_file():
                phases.append("cuda_check")
            if not args.skip_probe and not task_completed(task_root / "probe", allow_max_steps=True):
                phases.append("probe")
            phases.append("training")
            if finished_phase is None:
                return phases[0]
            if finished_phase == "training":
                return None
            idx = phases.index(finished_phase) if finished_phase in phases else -1
            return phases[idx + 1] if idx + 1 < len(phases) else "training"

        write_suite_status("running")
        failures = []

        while pending or active:
            while pending and free_slots and not stop_requested:
                spec = pending.popleft()
                gpu, slot = free_slots.popleft()
                phase = next_phase_for(spec, None)
                active[spec.name] = launch_phase(spec, phase, gpu, slot)
                write_suite_status("running")

            time.sleep(2.0)
            finished_names = [name for name, info in active.items() if info["proc"].poll() is not None]
            for name in finished_names:
                info = active.pop(name)
                info["log_handle"].close()
                rc = info["proc"].returncode
                spec, phase, gpu, slot = info["spec"], info["phase"], info["gpu"], info["slot"]
                if rc != 0:
                    failures.append(dict(task=name, phase=phase, returncode=rc))
                    status_map[name] = dict(
                        status="failed",
                        phase=phase,
                        returncode=rc,
                        gpu=dict(index=gpu["index"], uuid=gpu["uuid"], slot=slot),
                        updated_at=utc_now(),
                    )
                    free_slots.append((gpu, slot))
                    write_suite_status("running")
                    continue

                nxt = None if stop_requested else next_phase_for(spec, phase)
                if nxt is not None:
                    active[name] = launch_phase(spec, nxt, gpu, slot)
                    write_suite_status("running")
                else:
                    status_map[name] = dict(
                        status="completed" if task_completed(args.outdir / name / "training") else "stopped",
                        phase=phase,
                        gpu=dict(index=gpu["index"], uuid=gpu["uuid"], slot=slot),
                        updated_at=utc_now(),
                    )
                    free_slots.append((gpu, slot))
                    write_suite_status("running")

        final_status = "failed" if failures else ("interrupted" if stop_requested else "completed")
        write_suite_status(final_status)
        if final_status == "completed":
            atomic_json(
                args.outdir / "completion.json",
                dict(
                    status="completed",
                    completed_at=utc_now(),
                    task_count=len(task_specs),
                    runs=status_map,
                    source_sha256=plan["source_sha256"],
                ),
            )
            return 0
        return 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List all 12 tasks and exit")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate source seal, imports, CLI parsing, data files, and GPU inventory without starting CUDA",
    )
    parser.add_argument("--status", action="store_true", help="Print status of tasks in --outdir")
    parser.add_argument("--tasks", nargs="+", help="Optional subset of task names to include")
    parser.add_argument("--gpus", nargs="+", help="GPU indices or UUIDs to schedule across")
    parser.add_argument(
        "--slots-per-gpu",
        type=int,
        default=1,
        help="Concurrent independent runs per GPU (e.g. 2 on A100 80GB with --memory-fraction 0.40)",
    )
    parser.add_argument("--memory-fraction", type=float, default=None)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--skip-cuda-check", action="store_true")
    parser.add_argument("--skip-probe", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--partition-file", type=Path, default=DEFAULT_PARTITION)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--early-stop-patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--val-seed", type=int, default=1044)
    parser.add_argument("--val-samples", type=int, default=256)
    args = parser.parse_args(argv)
    if args.slots_per_gpu < 1:
        parser.error("--slots-per-gpu must be positive")
    if args.memory_fraction is not None and not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must be in (0, 1]")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list:
        print(f"Total tasks: {len(TASKS)}")
        print(f"{'#':>2}  {'Name':<28} {'Variant':<14} {'MaxK':>5} {'CountCost':>10}")
        print("-" * 66)
        for idx, spec in enumerate(TASKS, 1):
            print(f"{idx:>2}  {spec.name:<28} {spec.variant:<14} {spec.max_gaussians:>5} {spec.count_cost:>10g}")
        return 0
    if args.status:
        print_status(args.outdir, select_tasks(args.tasks))
        return 0
    if args.check_only:
        plan = build_plan(args, require_data=True)
        print(json.dumps(dict(status="check_only_passed", plan=plan), indent=2))
        return 0
    plan = build_plan(args, require_data=True)
    return run_worker_queue(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())

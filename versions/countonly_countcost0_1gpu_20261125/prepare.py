"""Freeze the existing Count-only model/trainer and adapt its launcher to one GPU."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'count_only_prefix_20261120'
OUTPUT = '/projects/xts0030/public/cxx/gaussian_mae/experiments/countonly_countcost0_1gpu_zenith_20261125'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Unexpected parent source for {old!r}')
    return text.replace(old, new, 1)


def main():
    if (ROOT / 'source_seal.json').exists() or (ROOT / 'src').exists():
        raise RuntimeError('Refuse to replace an existing preparation')
    for directory in ['src', 'training', 'repro']:
        shutil.copytree(PARENT / directory, ROOT / directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (ROOT / 'scripts').mkdir()
    (ROOT / 'tests').mkdir()
    shutil.copy2(PARENT / 'tests/model_checks.py', ROOT / 'tests/model_checks.py')
    text = (PARENT / 'scripts/run_2gpu.py').read_text()
    edits = [
        ('Two independent count-only runs: learned query banks of 1024 and 512.',
         'Two independent count-cost-zero runs sharing one GPU: query capacities 1024 and 512.'),
        ('Foreground execution; both GPUs must pass CUDA and real-data probes before',
         'Foreground execution; both arms must pass concurrent CUDA and real-data probes before'),
        ("DEFAULT_OUTDIR = STORE / 'count_only_prefix_2gpu_20261120'", f'DEFAULT_OUTDIR = Path({OUTPUT!r})'),
        ("'--precision', 'bf16', '--memory-fraction', '0.75'", "'--precision', 'bf16', '--memory-fraction', '0.40'"),
        ("'--max-gaussians', str(maximum), '--count-cost', '0.001'", "'--max-gaussians', str(maximum), '--count-cost', '0'"),
        ("'--early-stop-patience', '10'", "'--early-stop-patience', '0'"),
        ("protocol=dict(independent_runs=True, ddp=False, epochs=200, early_stop_patience=10,",
         "protocol=dict(independent_runs=True, ddp=False, epochs=200, early_stop_patience=0,"),
        ("precision='bf16', epochs=200, early_stop_patience=10,", "precision='bf16', epochs=200, early_stop_patience=0,"),
        ("if phase == 'training' and receipt.get('termination_reason') not in {'max_epochs', 'early_stopping'}:",
         "if phase == 'training' and (receipt.get('termination_reason') != 'max_epochs'\n            or receipt.get('full_epochs_completed') != 200 or receipt.get('early_stopped') is not False):"),
        ("for (name, maximum), gpu in zip(EXPERIMENTS, selected):", "for name, maximum in EXPERIMENTS:\n        gpu = selected[0]"),
        ("runs.append(dict(name=name, maximum=maximum, count_cost=.001,", "runs.append(dict(name=name, maximum=maximum, count_cost=0.,"),
        ("protocol=dict(independent_runs=True, ddp=False, epochs=200", "protocol=dict(independent_runs=True, ddp=False, gpu_count=1, parallel_on_one_gpu=True, epochs=200"),
        ("raw_initial_poisson_rate=512, count_cost=.001, query_selection", "raw_initial_poisson_rate=512, count_cost=0., policy_loss_enabled=True, query_selection"),
        ("expected = dict(model_stage='count_only', fixed_gaussians=None, seed=44, count_cost=.001,",
         "expected = dict(model_stage='count_only', fixed_gaussians=None, seed=44, count_cost=0.,"),
        ('def execute(args, plan):', 'def execute(args, plan, suite_lock_fd):'),
        ("return (receipt.get('status') == 'passed_real_cuda_checks'",
         "return (receipt.get('status') == 'passed_real_cuda_checks'\n            and receipt.get('count_cost') == 0.\n            and receipt.get('policy_loss_enabled') is True\n            and receipt.get('memory_fraction') == .40"),
        ("for row in sorted(plan['runs'], key=lambda value: value['gpu']['uuid']):",
         "for row in {item['gpu']['uuid']: item for item in plan['runs']}.values():"),
        ("GPU UUID bindings.", "GPU UUID bindings."),
        ("both_gpus_idle=all(row['idle'] for row in devices)", "gpu_allocation_deferred=True"),
        ("Both selected GPUs must be idle. Existing jobs were left running; use --gpus to select two idle devices.",
         "The allocated training GPU must be idle before starting the two new arms."),
        ('execute(args, plan)', 'execute(args, plan, lock.fileno())'),
    ]
    for old, new in edits:
        text = replace_once(text, old, new)
    text = replace_once(text,
        "and x['gradient_accumulation'] == 1\n                    for x in checks",
        "and x['gradient_accumulation'] == 1\n                    and len(x['gradients']) == 2\n                    for x in checks")
    start = text.index('    devices = inventory()\n', text.index('def build_plan'))
    stop = text.index('    runs = []\n', start)
    text = text[:start] + '''    if args.check_only:
        # CPU preparation is independent of whichever GPU Zenith later assigns.
        devices = []
        selected = [dict(index=0, uuid='BIND_AT_JOB_START', idle=False)]
    else:
        devices = inventory()
        if len(devices) != 1:
            raise ValueError('This task requires exactly one GPU exposed by the job allocation')
        selected = devices
''' + text[stop:]
    text = replace_once(text,
        "    parser.add_argument('--gpus', nargs=2, help='Physical indices or full GPU UUIDs; defaults to two CUDA_VISIBLE_DEVICES or 0 1')\n", '')
    text = replace_once(text,
        "                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=row['gpu']['uuid'],\n                               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')",
        """                    cache = base / 'cache'
                    for directory in ('torch_extensions', 'matplotlib', 'tmp'):
                        (cache / directory).mkdir(parents=True, exist_ok=True)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=row['gpu']['uuid'],
                               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                               PYTHONDONTWRITEBYTECODE='1', MAX_JOBS='2', TORCH_CUDA_ARCH_LIST='8.0',
                               TORCH_EXTENSIONS_DIR=str(cache / 'torch_extensions'),
                               MPLCONFIGDIR=str(cache / 'matplotlib'), TMPDIR=str(cache / 'tmp'))""")
    text = replace_once(text,
        'stderr=subprocess.STDOUT, start_new_session=True)',
        'stderr=subprocess.STDOUT, start_new_session=True,\n                                             pass_fds=(suite_lock_fd, *(handle.fileno() for handle in locks)))')
    text = replace_once(text,
        "                while any(child.poll() is None for child in children):",
        "                heartbeat = time.monotonic()\n                while any(child.poll() is None for child in children):")
    text = replace_once(text,
        '                    time.sleep(1)\n',
        """                    if time.monotonic() - heartbeat >= 10:
                        state['updated_at'] = now()
                        atomic_json(args.outdir / 'suite_status.json', state)
                        heartbeat = time.monotonic()
                    time.sleep(1)
""")
    (ROOT / 'scripts/run_1gpu.py').write_text(text)
    cuda = (PARENT / 'scripts/check_cuda.py').read_text()
    cuda = replace_once(cuda, 'range(1 if capacity else 3)', 'range(2 if capacity else 3)')
    cuda = replace_once(cuda, 'from run_2gpu import atomic_json, digest, now', 'from run_1gpu import atomic_json, digest, now')
    cuda = replace_once(cuda, 'Use launch_2gpu.sh with one UUID-bound GPU per worker', 'Use launch_1gpu.sh with both workers bound to the allocated GPU UUID')
    cuda = replace_once(cuda, 'torch.cuda.set_per_process_memory_fraction(.75, device)', 'torch.cuda.set_per_process_memory_fraction(.40, device)')
    cuda = replace_once(cuda, 'argparse.Namespace(count_cost=.001, reference_budget=512.)', 'argparse.Namespace(count_cost=0., reference_budget=512.)')
    cuda = replace_once(cuda, "query_bank_capacity=args.max_gaussians, source_root=str(ROOT),",
                        "query_bank_capacity=args.max_gaussians, source_root=str(ROOT), count_cost=0., policy_loss_enabled=True, memory_fraction=.40,")
    (ROOT / 'scripts/check_cuda.py').write_text(cuda)
    scientific = json.loads((PARENT / 'source_seal.json').read_text())['sha256']
    same = {}
    for directory in ['src', 'training', 'repro']:
        for file in (ROOT / directory).rglob('*.py'):
            relative = str(file.relative_to(ROOT))
            assert sha(file) == sha(PARENT / relative)
            if relative in scientific:
                assert sha(file) == scientific[relative]
            same[relative] = sha(file)
    lineage = dict(prepared_at=datetime.now(timezone.utc).isoformat(), parent=str(PARENT),
        parent_source_seal_sha256=sha(PARENT / 'source_seal.json'),
        scientific_source_identical=same, scientific_change=dict(count_cost=dict(before=.001, after=0.),
            early_stop_patience=dict(before=10, after=0)),
        initialization='fresh random seed44 for both arms; no old checkpoint inherited',
        execution_change=dict(gpus=1, arms=2, parallel=True, per_process_cuda_memory_fraction=.40),
        output_root=OUTPUT)
    (ROOT / 'preparation.json').write_text(json.dumps(lineage, indent=2) + '\n')
    files = [p for p in ROOT.rglob('*') if p.is_file() and p.suffix in ['.py', '.sh']]
    seal = dict(created_at=lineage['prepared_at'], sha256={str(p.relative_to(ROOT)): sha(p) for p in sorted(files)})
    (ROOT / 'source_seal.json').write_text(json.dumps(seal, indent=2) + '\n')
    print(json.dumps(dict(prepared=True, source_root=str(ROOT), output_root=OUTPUT,
        scientific_files_identical=len(same), count_cost=0., parallel_arms=2, gpus=1)))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Run CPU-only continuation checks and write source-bound validation receipts."""
from __future__ import annotations

import argparse
import ast
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TASK = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_legacy_b_batch32_halflr_20261120')
ENVIRONMENT = dict(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
    OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
ENTRYPOINTS = ('launch_1gpu.sh', 'launch_2gpu.sh', 'README_ZH.md', 'source_origin.json')
TESTS = ('tests/epoch_validation_checks.py', 'tests/halflr_b32_suite_checks.py',
    'tests/real_parent_checks.py', 'tests/runner_checks.py',
    'tests/earlystop_dynamic_checks.py', 'tests/fixed_count_checks.py',
    'tests/profile_suite_checks.py', 'tests/stage_controller_checks.py')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix=f'.{path.name}.', delete=False) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write('\n')
        temporary = Path(handle.name)
    os.replace(temporary, path)


def source_hashes():
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(ROOT.rglob('*.py'))
        if '__pycache__' not in path.parts}


def file_inventory(root):
    if not root.exists():
        return None
    return {str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(root.rglob('*')) if path.is_file()}


def cpu_checks():
    started = now()
    sources_before = source_hashes()
    entries_before = {name: sha(ROOT / name) for name in ENTRYPOINTS}
    for name in sources_before:
        ast.parse((ROOT / name).read_text(), filename=name)
    for name in ENTRYPOINTS[:2]:
        subprocess.run(['bash', '-n', str(ROOT / name)], check=True)
    validation_dir = ROOT / 'validation/cpu_epoch_only'
    validation_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, **ENVIRONMENT)
    checks = []
    for name in TESTS:
        command = [sys.executable, name]
        if name == 'tests/real_parent_checks.py':
            command += ['--output', str(ROOT / 'real_parent_validation.json')]
        start = time.monotonic()
        result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
            text=True, timeout=180)
        output = result.stdout + result.stderr
        log = validation_dir / (Path(name).stem + '.log')
        log.write_text(output)
        match = re.search(r'Ran (\d+) tests?', output)
        checks.append(dict(command=command, exit_code=result.returncode,
            status='passed' if result.returncode == 0 else 'failed',
            unit_tests=int(match.group(1)) if match else None,
            elapsed_seconds=round(time.monotonic() - start, 3),
            log=str(log), log_sha256=sha(log), output=output))
        print(f"{name}: {checks[-1]['status']} ({checks[-1]['elapsed_seconds']}s)", flush=True)
    unchanged = (sources_before == source_hashes()
        and entries_before == {name: sha(ROOT / name) for name in ENTRYPOINTS})
    passed = unchanged and all(check['exit_code'] == 0 for check in checks)
    receipt = dict(status='passed' if passed else 'failed', started_at=started, checked_at=now(),
        source_sha256=sources_before, entrypoint_sha256=entries_before,
        source_unchanged_during_checks=unchanged, checks=checks, environment=ENVIRONMENT,
        python=sys.executable, python_syntax=f'passed ({len(sources_before)} files)',
        shell_syntax='passed (both launchers)', gpu_training_started=False, gpu_capacity_profiled=False,
        validation_frequency='once_per_completed_epoch', validation_interval_steps=0,
        test_suites=len(checks), counted_unit_tests=sum(check['unit_tests'] or 0 for check in checks),
        boundary='CPU only; real parent metadata/tensors, tiny mocked-renderer training, synthetic controller/GPU fixtures. Real capacity checks run only at launch.')
    atomic_json(ROOT / 'cpu_validation.json', receipt)
    return 0 if passed else 1


def deployment_checks():
    """Check actual sealed sources/parents; do not prepare or launch any run."""
    from importlib.machinery import SourceFileLoader
    sys.path[:0] = [str(TASK / 'source_snapshot'), str(TASK / 'source_snapshot/scripts')]
    loader = SourceFileLoader('deployed_halflr_suite',
        str(TASK / 'source_snapshot/scripts/legacy_b_batch32_halflr_suite.py'))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    suite = importlib.util.module_from_spec(spec)
    loader.exec_module(suite)
    from training import train_dynamic as trainer
    roots = list(suite.DEFAULT_OUTDIRS.values())
    before = {str(root): file_inventory(root) for root in roots}
    package_before = file_inventory(TASK)
    for root in roots:
        if suite.runtime_artifacts(root, suite.GROUPS['fixed'] + suite.GROUPS['dynamic']):
            raise ValueError(f'Unexpected execution evidence in new task: {root}')
    seal = suite.verify_seal()
    actual_inventory = suite.gpu_inventory()
    checks = []
    for group in ('fixed', 'dynamic'):
        expected = len(suite.GROUPS[group])
        inventory_is_real = len(actual_inventory) == expected
        inventory = actual_inventory if inventory_is_real else [dict(index=index,
            uuid=f'GPU-CPU-VALIDATION-{index}', memory_total_mib=81920,
            memory_used_mib=0, utilization_gpu=0, compute_processes=[])
            for index in range(expected)]
        output = io.StringIO()
        with patch.object(suite, 'gpu_inventory', return_value=inventory), contextlib.redirect_stdout(output):
            code = suite.main(['--group', group, '--check-only'])
        if code != 0:
            raise ValueError(f'{group} read-only check did not return success')
        result = json.loads(output.getvalue())
        if result['status'] != 'preflight_passed_no_training_started':
            raise ValueError(f'{group} invalid check-only status')
        for chain, stages in result['stages'].items():
            parsed = trainer.arguments(stages[0]['command'][2:])
            if (parsed.val_every, parsed.lr, parsed.min_lr, parsed.batch_size,
                    parsed.gradient_accumulation, parsed.epochs) != (0, 5e-5, 5e-5, 32, 1, 200):
                raise ValueError(f'{chain}: wrong deployed training policy')
        checks.append(dict(group=group, gpu_inventory_kind='actual_read_only' if inventory_is_real
            else 'synthetic_cpu_fixture_for_resource_allocation_not_present_here', result=result))
    after = {str(root): file_inventory(root) for root in roots}
    if before != after or file_inventory(TASK) != package_before:
        raise ValueError('Read-only preflight changed package or run outputs')
    receipt = dict(status='passed', checked_at=now(), task_root=str(TASK),
        seal_sha256=sha(TASK / 'seal.json'), read_only_checks=checks,
        actual_visible_gpu_count=len(actual_inventory), output_inventory_before=before,
        output_inventory_after=after, sealed_package_unchanged=True,
        source_sha256=seal['source_sha256'], parent_sha256=seal['parent_sha256'],
        gpu_training_started=False, gpu_capacity_profiled=False,
        boundary='Sealed source/parent validation and read-only check-only paths. A resource-count fixture is explicit when the local GPU count differs; real capacity remains untested.')
    atomic_json(ROOT / 'deployment_validation.json', receipt)
    print(json.dumps(dict(status='passed', task_root=str(TASK),
        report=str(ROOT / 'deployment_validation.json'),
        actual_visible_gpu_count=len(actual_inventory), gpu_training_started=False), indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployment-check', action='store_true')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error("Set CUDA_VISIBLE_DEVICES='' for this CPU-only validation")
    sys.dont_write_bytecode = True
    os.environ.update(ENVIRONMENT)
    return deployment_checks() if args.deployment_check else cpu_checks()


if __name__ == '__main__':
    raise SystemExit(main())

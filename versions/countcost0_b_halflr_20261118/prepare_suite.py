#!/usr/bin/env python3
"""Seal the CPU-validated half-LR task around its already frozen parent."""
from datetime import datetime, timezone
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
TASK = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_countcost0_b_halflr_1gpu_20261118')
PARTITION = Path('/projects/xts0030/public/cxx/gaussian_mae/celeba/list_eval_partition.txt')
PARTITION_SHA = 'fc955bcb3ef8fbdf7d5640d9a8693a8431b5f2ee291a5c1449a1549e7e073fe7'
PACKAGE_FILES = ('launch_1gpu.sh', 'README_ZH.md', 'source_origin.json',
    'cpu_validation.json', 'real_parent_validation.json')


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    if set(path.name for path in TASK.iterdir()) != {'parents', 'parent_capture.json', 'parent_metadata.json'}:
        raise ValueError('Deployment requires only the captured parent; preserve an existing deployment')
    capture = json.loads((TASK / 'parent_capture.json').read_text())
    metadata = json.loads((TASK / 'parent_metadata.json').read_text())
    origin = json.loads((ROOT / 'source_origin.json').read_text())
    if capture != origin or sha(TASK / 'parents/parent_best.pt') != capture['sha256']:
        raise ValueError('Frozen parent capture differs from source provenance')
    if sha(PARTITION) != PARTITION_SHA:
        raise ValueError('Official CelebA partition changed')
    validation = json.loads((ROOT / 'cpu_validation.json').read_text())
    real = json.loads((ROOT / 'real_parent_validation.json').read_text())
    if (validation['status'] != 'passed' or validation['gpu_training_started']
            or real['status'] != 'passed' or real['gpu_training_started']
            or real['parent_sha256'] != capture['sha256']):
        raise ValueError('Successful CPU and real-parent compatibility checks are required')
    if (metadata['step'] != real['parent_step'] or metadata['epoch'] != real['parent_epoch']
            or metadata['next_batch'] != real['parent_next_batch'] or metadata['best_val'] != real['parent_best_mse']
            or metadata['epoch_fraction'] != metadata['step'] / 5087):
        raise ValueError('Parent metadata differs from the validated real checkpoint')
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in sorted(ROOT.rglob('*.py'))
        if '__pycache__' not in path.parts}
    if hashes != validation['source_sha256']:
        raise ValueError('Source changed after CPU validation')
    for name, expected in validation['package_input_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f'Package input changed after validation: {name}')
    changed = [name for name, expected in origin['source_sha256'].items() if hashes[name] != expected]
    if set(changed) != {'training/train_dynamic.py', 'scripts/run_spatial_stages.py'}:
        raise ValueError(f'Unexpected changes to legacy scientific source: {changed}')
    for name in hashes:
        ast.parse((ROOT / name).read_text(), filename=name)
    subprocess.run(['bash', '-n', str(ROOT / 'launch_1gpu.sh')], check=True)
    for name, expected in hashes.items():
        target = TASK / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        if sha(target) != expected:
            raise ValueError(f'Source copy mismatch: {name}')
        target.chmod(0o444)
    for name in PACKAGE_FILES:
        target = TASK / name
        shutil.copyfile(ROOT / name, target)
        target.chmod(0o755 if name.endswith('.sh') else 0o444)
    all_package = (*PACKAGE_FILES, 'parent_capture.json', 'parent_metadata.json')
    seal = dict(schema_version=1, prepared_at=datetime.now(timezone.utc).isoformat(),
        prepared_only=True, gpu_training_started=False, gpu_capacity_profiled=False,
        expected_gpu_count=1, source_sha256=hashes,
        parent_sha256={'parents/parent_best.pt': capture['sha256']},
        package_sha256={name: sha(TASK / name) for name in all_package},
        partition_sha256=PARTITION_SHA, parent_step=metadata['step'],
        parent_epoch_fraction=metadata['epoch_fraction'], parent_best_validation_mse=metadata['best_val'],
        physical_microbatch_size=4, gradient_accumulation=8, effective_batch_size=32,
        parent_learning_rate=1e-4, learning_rate=5e-5, minimum_learning_rate=5e-5,
        count_cost=0., cumulative_epoch_limit=200, early_stop_patience=10, early_stop_reset=True,
        remaining_optimizer_updates=200 * 5087 - metadata['step'], downstream_included=False)
    (TASK / 'seal.json').write_text(json.dumps(seal, indent=2, sort_keys=True) + '\n')
    for name in ('seal.json', 'parent_capture.json', 'parent_metadata.json'):
        (TASK / name).chmod(0o444)
    print(json.dumps(dict(status='prepared_not_started', task=str(TASK),
        launch=str(TASK / 'launch_1gpu.sh'), parent_step=metadata['step'], learning_rate=5e-5), indent=2))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Deploy the CPU-validated legacy batch32 half-LR package without starting GPU work."""
from datetime import datetime, timezone
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
TASK = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_legacy_b_batch32_halflr_20261120')
PARTITION = Path('/projects/xts0030/public/cxx/gaussian_mae/celeba/list_eval_partition.txt')
PARTITION_SHA = 'fc955bcb3ef8fbdf7d5640d9a8693a8431b5f2ee291a5c1449a1549e7e073fe7'
CHAINS = ('b_fixed512', 'b_fixed1024', 'b_countcost0')
FIXED = {'b_fixed512': 512, 'b_fixed1024': 1024, 'b_countcost0': None}
PACKAGE_FILES = ('launch_2gpu.sh', 'launch_1gpu.sh', 'README_ZH.md', 'source_origin.json',
    'cpu_validation.json', 'real_parent_validation.json')


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    expected_parent_files = {f'parents/{chain}_best.pt' for chain in CHAINS} | {
        f'parents/{chain}_metadata.json' for chain in CHAINS} | {'parents/capture.json'}
    if set(str(path.relative_to(TASK)) for path in TASK.rglob('*') if path.is_file()) != expected_parent_files:
        raise ValueError('Deployment requires exactly the captured parents; preserve an existing deployment')
    capture = json.loads((TASK / 'parents/capture.json').read_text())
    parents = {chain: json.loads((TASK / f'parents/{chain}_metadata.json').read_text()) for chain in CHAINS}
    if set(capture.get('chains', {})) != set(CHAINS):
        raise ValueError('Parent capture does not cover all three chains')
    for chain in CHAINS:
        if capture['chains'][chain]['sha256'] != sha(TASK / f'parents/{chain}_best.pt'):
            raise ValueError(f'Frozen parent changed after capture: {chain}')
        if parents[chain]['best_val'] != capture['chains'][chain]['live_receipt_best']:
            raise ValueError(f'Parent metadata disagrees with capture receipt: {chain}')
    if sha(PARTITION) != PARTITION_SHA:
        raise ValueError('Official CelebA partition changed')
    validation = json.loads((ROOT / 'cpu_validation.json').read_text())
    real = json.loads((ROOT / 'real_parent_validation.json').read_text())
    if validation['status'] != 'passed' or validation['gpu_training_started']:
        raise ValueError('Successful CPU validation is required')
    if real['status'] != 'passed' or real['gpu_training_started']:
        raise ValueError('Successful real-parent validation is required')
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in sorted(ROOT.rglob('*.py'))
        if '__pycache__' not in path.parts}
    if hashes != validation['source_sha256']:
        raise ValueError('Source changed after CPU validation')
    for name, expected in validation['entrypoint_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f'Package input changed after validation: {name}')
    origin = json.loads((ROOT / 'source_origin.json').read_text())
    changed = [name for name, expected in origin['source_sha256'].items() if hashes[name] != expected]
    allowed = {'training/train_dynamic.py', 'scripts/run_spatial_stages.py',
        'scripts/profile_spatial_training.py'}
    if set(changed) - allowed:
        raise ValueError(f'Unexpected changes to legacy scientific source: {sorted(set(changed) - allowed)}')
    for name in hashes:
        ast.parse((ROOT / name).read_text(), filename=name)
    subprocess.run(['bash', '-n', str(ROOT / 'launch_1gpu.sh')], check=True)
    subprocess.run(['bash', '-n', str(ROOT / 'launch_2gpu.sh')], check=True)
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
    for chain in CHAINS:
        (TASK / f'parents/{chain}_metadata.json').chmod(0o444)
    (TASK / 'parents/capture.json').chmod(0o444)
    for chain in CHAINS:
        (TASK / f'parents/{chain}_best.pt').chmod(0o444)
    all_package = (*PACKAGE_FILES, 'parents/capture.json',
        *[f'parents/{chain}_metadata.json' for chain in CHAINS])
    seal = dict(schema_version=1, prepared_at=datetime.now(timezone.utc).isoformat(),
        prepared_only=True, gpu_training_started=False, gpu_capacity_profiled=False,
        expected_gpu_counts=dict(fixed=2, dynamic=1), source_sha256=hashes,
        parent_sha256={f'parents/{chain}_best.pt': capture['chains'][chain]['sha256'] for chain in CHAINS},
        package_sha256={name: sha(TASK / name) for name in all_package},
        partition_sha256=PARTITION_SHA,
        parents={chain: dict(step=parents[chain]['step'], epoch=parents[chain]['epoch'],
            next_batch=parents[chain]['next_batch'], best_val=parents[chain]['best_val'],
            fixed_gaussians=FIXED[chain]) for chain in CHAINS},
        physical_microbatch_size=32, gradient_accumulation=1, effective_batch_size=32,
        parent_learning_rate=1e-4, learning_rate=5e-5, minimum_learning_rate=5e-5,
        validation_frequency='once_per_completed_epoch', val_every=0,
        count_cost=0., cumulative_epoch_limit=200, early_stop_patience=10, early_stop_reset=True,
        remaining_optimizer_updates={chain: 200 * 5087 - parents[chain]['step'] for chain in CHAINS},
        downstream_included=False)
    (TASK / 'seal.json').write_text(json.dumps(seal, indent=2, sort_keys=True) + '\n')
    (TASK / 'seal.json').chmod(0o444)
    print(json.dumps(dict(status='prepared_not_started', task=str(TASK),
        launchers=dict(two_gpu=str(TASK / 'launch_2gpu.sh'), one_gpu=str(TASK / 'launch_1gpu.sh')),
        parents={chain: capture['chains'][chain]['sha256'] for chain in CHAINS},
        learning_rate=5e-5), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

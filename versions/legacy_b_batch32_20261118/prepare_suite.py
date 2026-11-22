#!/usr/bin/env python3
"""Deploy the CPU-validated legacy batch32 package without starting GPU work."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
TASK = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_legacy_b_batch32_20261118')
PARTITION = Path('/projects/xts0030/public/cxx/gaussian_mae/celeba/list_eval_partition.txt')
PARTITION_SHA = 'fc955bcb3ef8fbdf7d5640d9a8693a8431b5f2ee291a5c1449a1549e7e073fe7'
PACKAGE_FILES = ('launch_2gpu.sh', 'launch_1gpu.sh', 'README_ZH.md', 'source_origin.json', 'cpu_validation.json')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if TASK.exists():
        raise FileExistsError(f'Preserve existing task: {TASK}')
    if sha(PARTITION) != PARTITION_SHA:
        raise ValueError('Official partition changed')
    validation = json.loads((ROOT / 'cpu_validation.json').read_text())
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in sorted(ROOT.rglob('*.py'))
        if '__pycache__' not in path.parts}
    if validation['status'] != 'passed' or validation['gpu_training_started']:
        raise ValueError('Successful CPU validation is required')
    if validation['source_sha256'] != hashes:
        raise ValueError('Source changed after CPU validation')
    for name, expected in validation['entrypoint_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f'Entrypoint changed after validation: {name}')
    origin = json.loads((ROOT / 'source_origin.json').read_text())
    for name, expected in origin['source_sha256'].items():
        if name.startswith(('src/', 'training/')) or name in (
                'scripts/profile_spatial_training.py', 'scripts/run_spatial_stages.py'):
            if hashes[name] != expected:
                raise ValueError(f'Legacy training and controller sources must stay unchanged: {name}')
    TASK.mkdir(parents=True)
    for name, expected in hashes.items():
        target = TASK / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        if sha(target) != expected:
            raise ValueError(f'Copy mismatch: {name}')
        target.chmod(0o444)
    for name in PACKAGE_FILES:
        shutil.copyfile(ROOT / name, TASK / name)
        (TASK / name).chmod(0o755 if name.endswith('.sh') else 0o444)
    seal = dict(schema_version=1, prepared_at=datetime.now(timezone.utc).isoformat(),
        prepared_only=True, gpu_training_started=False, expected_gpu_counts=dict(fixed=2, dynamic=1),
        source_sha256=hashes, parent_sha256={}, partition_sha256=PARTITION_SHA,
        package_sha256={name: sha(TASK / name) for name in PACKAGE_FILES},
        experiments=dict(b_fixed512=512, b_fixed1024=1024, b_countcost0=None),
        physical_microbatch_size=32, gradient_accumulation=1, effective_batch_size=32,
        count_cost=0., initialization='seed44 random epoch0; no parent checkpoint',
        gpu_capacity_profiled=False, downstream_included=False)
    (TASK / 'seal.json').write_text(json.dumps(seal, indent=2, sort_keys=True) + '\n')
    (TASK / 'seal.json').chmod(0o444)
    print(json.dumps(dict(status='prepared_not_started', task=str(TASK),
        source_files=len(hashes), launchers=[str(TASK / name) for name in PACKAGE_FILES if name.endswith('.sh')]), indent=2))


if __name__ == '__main__':
    main()

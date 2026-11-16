#!/usr/bin/env python3
"""Freeze the fixed-count B experiment package without launching CUDA work."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
TASK = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_fixed_count_b_2gpu_20261115')
REFERENCE = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments/spatial_countcost0_gpu1_20261111/b_joint_s12/joint_s12')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if TASK.exists():
        raise FileExistsError(f'Preserve the existing sealed task: {TASK}')
    manifest = json.loads((REFERENCE / 'manifest.json').read_text())
    partition = Path(manifest['partition_file'])
    if sha(partition) != manifest['partition_sha256']:
        raise ValueError('Reference data partition changed')
    validation = json.loads((ROOT / 'cpu_validation.json').read_text())
    if validation['status'] != 'passed' or validation['gpu_training_started']:
        raise ValueError('A successful CPU-only validation receipt is required')
    names = sorted(str(path.relative_to(ROOT)) for path in ROOT.rglob('*.py')
        if '__pycache__' not in path.parts)
    hashes = {name: sha(ROOT / name) for name in names}
    if validation['source_sha256'] != hashes:
        raise ValueError('Source changed after CPU validation')
    TASK.mkdir(parents=True)
    source = TASK / 'source_snapshot'
    for name in names:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        if sha(target) != hashes[name]:
            raise ValueError('Copy verification failed: ' + name)
        target.chmod(0o444)
    for name in ('launch_2gpu.sh', 'README_ZH.md', 'cpu_validation.json', 'source_origin.json'):
        shutil.copyfile(ROOT / name, TASK / name)
    (TASK / 'launch_2gpu.sh').chmod(0o755)
    origin = json.loads((ROOT / 'source_origin.json').read_text())
    changes = {name: dict(before=original, after=hashes[name])
        for name, original in origin['source_sha256'].items() if hashes[name] != original}
    seal = dict(schema_version=1, prepared_at=datetime.now(timezone.utc).isoformat(),
        prepared_only=True, gpu_training_started=False, expected_gpu_count=2,
        source_sha256=hashes, parent_sha256={}, partition_sha256=sha(partition),
        reference_config_sha256=sha(REFERENCE / 'config.json'),
        package_sha256={name: sha(TASK / name) for name in ('launch_2gpu.sh', 'README_ZH.md')},
        changes_from_dynamic_b=changes,
        experiments=dict(b_fixed512=512, b_fixed1024=1024), count_cost=0,
        initialization='seed44 random root for both; no parent checkpoint',
        downstream_included=False)
    (TASK / 'seal.json').write_text(json.dumps(seal, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(status='prepared_not_started', task=str(TASK), source_files=len(hashes),
        modified_files=sorted(changes), launch=str(TASK / 'launch_2gpu.sh')), indent=2))


if __name__ == '__main__':
    main()

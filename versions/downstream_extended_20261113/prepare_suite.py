#!/usr/bin/env python3
"""Prepare an isolated extended suite from the three previously selected encoders."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile

from runner import RECIPES, CONDITIONS
from runner_core import digest

HERE = Path(__file__).resolve().parent
PARENT = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_celeba_20261112')
DEFAULT = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_extended_20261113')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-suite', type=Path, default=PARENT)
    parser.add_argument('--outdir', type=Path, default=DEFAULT)
    args = parser.parse_args()
    parent = args.parent_suite.resolve()
    destination = args.outdir.resolve()
    if destination.exists():
        raise FileExistsError(f'Preserve existing prepared suite: {destination}')
    original = json.loads((parent / 'suite.json').read_text())
    if original['selected_inventory_ids'] != [3, 11, 10]:
        raise ValueError('Expected user-selected inventory models 3,11,10')
    for name, expected in original['source_sha256'].items():
        if digest(parent / 'source' / name) != expected:
            raise ValueError(f'Parent source changed: {name}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.preparing-', dir=destination.parent))
    shutil.copytree(HERE, out / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('launch_8gpu.sh', 'README_ZH.md'):
        shutil.copy2(HERE / name, out / name)
    (out / 'checkpoints').mkdir()
    for model in original['models']:
        source = parent / model['checkpoint']
        if digest(source) != model['checkpoint_sha256']:
            raise ValueError(f'Parent exported checkpoint changed: {model["id"]}')
        shutil.copy2(source, out / model['checkpoint'])
        if digest(out / model['checkpoint']) != model['checkpoint_sha256']:
            raise ValueError('Copied checkpoint differs')
    manifest = dict(format_version=2, prepared_only=True, gpu_training_started=False,
        prepared_at=datetime.now(timezone.utc).isoformat(), parent_suite=str(parent),
        parent_suite_sha256=digest(parent / 'suite.json'),
        data_root=original['data_root'], data_hashes=original['data_hashes'], models=original['models'],
        selected_inventory_ids=[3, 11, 10], tasks=['attributes', 'landmarks'], recipes=RECIPES,
        conditions=CONDITIONS, seeds=[17, 44, 203], epochs=200, patience=30, train_shards=3,
        learning_rates=dict(attributes=.001, landmarks=.0001), probe_batch_size=1024,
        preferred_gpu_count=8, preferred_launcher='launch_8gpu.sh', encoder_frozen=True,
        reconstruction_loss_ablation=False,
        landmark_initialization='zero final weights plus selected-train mean coordinates; validation diagnostic baseline',
        train_mask_protocol='fixed filename+seed1044 mask, cached; not resampled each epoch',
        test_policy='All 108 heads selected using clean validation before test extraction, evaluation or retrieval',
        scope='Available pretrained encoder comparison, unequal pretraining budgets; 40 attributes, 5 landmarks, same-image occlusion retrieval. No identity recognition, segmentation, full fine-tuning or reconstruction loss ablation.',
        source_sha256={str(path.relative_to(out / 'source')): digest(path)
                       for path in sorted((out / 'source').rglob('*')) if path.is_file()},
        entrypoint_sha256={name: digest(out / name) for name in ('launch_8gpu.sh',)})
    (out / 'suite.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    os.rename(out, destination)
    print(f'Prepared only: bash {destination}/launch_8gpu.sh', flush=True)


if __name__ == '__main__':
    main()

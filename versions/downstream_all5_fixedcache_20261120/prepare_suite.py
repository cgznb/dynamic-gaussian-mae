#!/usr/bin/env python3
"""Export an isolated suite; never modify the source online run or its caches."""
import argparse
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'source'))
import runner_core as core
from run_fixed import EXPECTED_JOBS, validate_protocol

ORIGINAL = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_all5_mask75_online_20261119')
DESTINATION = ORIGINAL.parent / 'gmae_downstream_all5_fixedcache_20261120'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=DESTINATION)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite an existing suite: {destination}')
    original = core.read(ORIGINAL / 'suite.json')
    for name in ('data.py', 'encoder.py', 'extract.py'):
        if core.digest(HERE / 'source' / name) != original['source_sha256'][name]:
            raise ValueError(f'Cache extraction source namespace changed: {name}')
    keys = ('data_root', 'data_hashes', 'models', 'tasks', 'readouts_by_task', 'retrieval_readouts',
            'seeds', 'epochs', 'patience', 'head', 'hidden_dim', 'dropout', 'probe_batch_size',
            'encoder_batch_size', 'workers', 'weight_decay', 'learning_rates', 'encoder_frozen',
            'mask_ratio', 'conditions', 'validation_mask_seed', 'test_query_mask_seed',
            'test_gallery_mask_seed', 'selection_condition')
    manifest = {key: original[key] for key in keys}
    manifest.update(format_version=1, prepared_at=core.now(), allowed_gpu_counts=[4], execution_gpu_count=4,
        tasks=['attributes', 'landmarks'],
        preferred_launcher='launch_4gpu.sh', expected_jobs=EXPECTED_JOBS,
        train_mask_seed=1044, train_mask_resampled_each_epoch=False, train_feature_policy='fixed_mask75_cache_v1',
        train_mask_protocol='one fixed filename-addressed seed1044 mask per image; reused for every head epoch',
        head_initialization='fresh head and optimizer on first launch; same-suite resume only',
        parent_suite=str(ORIGINAL), parent_suite_sha256=core.digest(ORIGINAL / 'suite.json'),
        fixed_caches={},
        scope='Five existing seed44 pretrained encoder snapshots, frozen. Fixed mask75 train/validation/test MLP readouts; independent mask75 query/gallery same-image retrieval. Unequal pretraining budgets, reused official test set; SD across downstream head seeds only. New fixed-view experiment; online-random-mask results are a separate protocol.')
    for model in manifest['models']:
        references = {}
        for split in ('train', 'val'):
            directory = ORIGINAL / 'run' / 'features' / model['id'] / f'{split}_mask75'
            metadata = core.read(directory / 'metadata.json')
            receipt = core.read(directory / 'completion.json')
            if (not core.completed(receipt) or metadata.get('checkpoint_sha256') != model['checkpoint_sha256']
                    or metadata.get('split') != split or metadata.get('condition') != 'mask75'
                    or metadata.get('mask_seed') != 1044 or metadata.get('mask_resampled_each_epoch') is not False):
                raise ValueError(f'Unexpected existing fixed cache: {directory}')
            references[split] = dict(directory=str(directory), read_only=True,
                **{name + '_sha256': core.digest(directory / name) for name in ('metadata.json', 'completion.json')})
        manifest['fixed_caches'][model['id']] = references
    validate_protocol(manifest)
    destination.mkdir(parents=True)
    shutil.copytree(HERE / 'source', destination / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(HERE / 'suite_launch_4gpu.sh', destination / 'launch_4gpu.sh')
    shutil.copyfile(HERE / 'README.md', destination / 'README.md')
    (destination / 'checkpoints').mkdir()
    for model in manifest['models']:
        shutil.copyfile(ORIGINAL / model['checkpoint'], destination / model['checkpoint'])
        if core.digest(destination / model['checkpoint']) != model['checkpoint_sha256']:
            raise ValueError(f'Checkpoint copy failed: {model["id"]}')
    shutil.copytree(ORIGINAL / 'provenance', destination / 'provenance')
    shutil.copyfile(ORIGINAL / 'suite.json', destination / 'provenance' / 'online_parent_suite.json')
    manifest['provenance_sha256'] = {str(path.relative_to(destination / 'provenance')): core.digest(path)
        for path in sorted((destination / 'provenance').rglob('*')) if path.is_file()}
    manifest['source_sha256'] = {str(path.relative_to(destination / 'source')): core.digest(path)
        for path in sorted((destination / 'source').rglob('*.py'))}
    manifest['entrypoint_sha256'] = {'launch_4gpu.sh': core.digest(destination / 'launch_4gpu.sh')}
    core.write(destination / 'suite.json', manifest)
    core.write(destination / 'preparation.json', dict(completed=True, prepared_at=core.now(),
        suite_sha256=core.digest(destination / 'suite.json'), training_launched=False,
        cache_references=10, frozen_checkpoints=5, old_head_checkpoints_imported=False,
        next_step='launch_4gpu.sh --check-only; then launch manually on four idle GPUs'))
    print(f'Prepared only, no training launched: {destination}', flush=True)


if __name__ == '__main__':
    main()

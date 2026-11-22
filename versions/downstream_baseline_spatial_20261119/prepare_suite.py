"""Prepare the missing spatial attribute probes for the historical baseline."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import tempfile

import runner_core as core

HERE = Path(__file__).resolve().parent
REFERENCE = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_readouts_20261115')
DEFAULT = REFERENCE.parent/'gmae_downstream_baseline_spatial_20261119'
WORKERS = ['data.py', 'encoder.py', 'extract.py', 'metrics.py', 'train_probe.py', 'runner_core.py']
CONDITIONS = ['clean', 'mask25', 'mask50', 'mask75', 'mask90']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=DEFAULT)
    destination = parser.parse_args().outdir.resolve()
    if destination.exists():
        raise FileExistsError(f'Preserve existing suite: {destination}')
    reference = core.read(REFERENCE/'suite.json')
    completion = core.read(REFERENCE/'run/completion.json')
    if not completion.get('completed') or completion.get('test_used_for_selection') is not False:
        raise ValueError('Historical baseline suite is not formally complete')
    if core.digest(REFERENCE/'suite.json') != completion['contract']['suite_sha256']:
        raise ValueError('Historical suite contract changed')
    for name, expected in completion['results_sha256'].items():
        if core.digest(REFERENCE/'run'/name) != expected:
            raise ValueError(f'Historical result changed: {name}')
    for name in WORKERS:
        if core.digest(HERE/name) != reference['source_sha256'][name]:
            raise ValueError(f'Scientific worker differs from historical reference: {name}')
    model = copy.deepcopy(next(m for m in reference['models'] if m['id']=='baseline200'))
    checkpoint = REFERENCE/model['checkpoint']
    if core.digest(checkpoint) != model['checkpoint_sha256']:
        raise ValueError('Historical baseline encoder changed')
    feature_root = REFERENCE/'run/features/baseline200'
    caches = {}
    for key in ['train_clean', 'val_clean'] + ['test_'+c for c in CONDITIONS]:
        root = feature_root/key
        meta, done = core.read(root/'metadata.json'), core.read(root/'completion.json')
        if not core.completed(done) or meta['checkpoint_sha256'] != model['checkpoint_sha256']:
            raise ValueError(f'Incomplete cache or wrong baseline: {key}')
        if core.digest(root/'metadata.json') != done['metadata_sha256']:
            raise ValueError(f'Historical cache metadata changed: {key}')
        caches[key] = dict(path=str(root), metadata_sha256=core.digest(root/'metadata.json'),
            receipt_sha256=core.digest(root/'completion.json'), spatial_sha256=done['files']['spatial.npy']['sha256'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.'+destination.name+'-', dir=destination.parent))
    shutil.copytree(HERE, temporary/'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (temporary/'checkpoints').mkdir()
    shutil.copy2(checkpoint, temporary/model['checkpoint'])
    for name in ['launch_1gpu.sh', 'README_ZH.md']:
        shutil.copy2(HERE/name, temporary/name)
    manifest = dict(prepared_at=core.now(), models=[model], data_root=reference['data_root'],
        data_hashes=reference['data_hashes'], tasks=['attributes'], readouts=['spatial'],
        heads=['linear','mlp'], seeds=[17,44,203], conditions=CONDITIONS,
        fraction=1., train_condition='clean', epochs=200, patience=30,
        batch_size=1024, learning_rate=.001, weight_decay=.01, encoder_frozen=True,
        selected_original_step=model['original_step'], expected_jobs=dict(fit=6, evaluate=30),
        reference_suite=str(REFERENCE), reference_suite_sha256=core.digest(REFERENCE/'suite.json'),
        reference_completion_sha256=core.digest(REFERENCE/'run/completion.json'),
        reference_results_sha256=completion['results_sha256'], feature_caches=caches,
        cache_policy='Read-only reuse of exact historical baseline features; no new encoder inference',
        test_policy='All six heads selected on clean validation before test feature access; F1 thresholds from validation',
        user_authorized_gpu_sharing=True, max_concurrent_gpu_workers=1, pytorch_allocator_limit_gib=8,
        minimum_free_memory_gib=12, preferred_gpu_uuid='GPU-7ae1393c-5e61-02c5-5a1f-8bc0e3762198',
        scope='Only baseline200 missing full-label spatial attribute linear/MLP probes. No fixed512 model jobs.',
        scientific_workers_match_reference={name:core.digest(HERE/name) for name in WORKERS},
        source_sha256={str(p.relative_to(temporary/'source')):core.digest(p)
            for p in sorted((temporary/'source').rglob('*')) if p.is_file()},
        entrypoint_sha256={'launch_1gpu.sh':core.digest(temporary/'launch_1gpu.sh')})
    core.write(temporary/'suite.json', manifest)
    os.rename(temporary, destination)
    print(f'Prepared baseline-only supplement: bash {destination}/launch_1gpu.sh', flush=True)


if __name__ == '__main__':
    main()

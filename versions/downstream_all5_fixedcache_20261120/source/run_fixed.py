#!/usr/bin/env python3
"""Five frozen encoders, fixed mask75 caches, and 105 independent fresh MLP heads."""
import argparse
from contextlib import ExitStack
import csv
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import runner_core as core
from performance8 import optimized_runner as scheduling

scheduling.r = core
MODEL_IDS = ['countcost0_b_halflr_snapshot', 'original_75to200_snapshot',
             'legacy_fixed512_b137', 'density_score_fixed512_e98', 'baseline200']
READOUTS = dict(attributes=['mean', 'cls', 'mean_cls'],
                landmarks=['mean', 'cls', 'mean_cls', 'spatial'])
EXPECTED_JOBS = dict(fit=105, features_test=10, evaluate=105, retrieval=15)


def task_specs(manifest, suite, data_root, output):
    phases = {key: [] for key in EXPECTED_JOBS}
    source, py = suite / 'source', sys.executable
    for model in manifest['models']:
        key = model['id']
        refs = manifest['fixed_caches'][key]
        cache = output / 'features' / key
        for view, seed in [('query', manifest['test_query_mask_seed']),
                           ('gallery', manifest['test_gallery_mask_seed'])]:
            destination = cache / ('test_mask75' if view == 'query' else 'test_mask75_gallery')
            command = [py, str(source / 'extract_fixed.py'), '--checkpoint', str(suite / model['checkpoint']),
                '--data-root', str(data_root), '--split', 'test', '--condition', 'mask75',
                '--model-id', key, '--mask-seed', str(seed), '--batch-size', '16',
                '--workers', '4', '--device', 'cuda:0', '--outdir', str(destination)]
            phases['features_test'].append(dict(id=f'extract_{key}_test_{view}', command=command,
                receipt=str(destination / 'completion.json')))
        for task in manifest['tasks']:
            for readout in manifest['readouts_by_task'][task]:
                for seed in manifest['seeds']:
                    recipe = f'mlp_{readout}_fixedmask75_100'
                    probe_id = f'{key}_{task}_{recipe}_seed{seed}'
                    destination = output / 'probes' / probe_id
                    command = [py, str(source / 'train_probe.py'), 'train', '--task', task,
                        '--head', 'mlp', '--readout', readout, '--train-condition', 'mask75',
                        '--train-cache', refs['train']['directory'], '--val-cache', refs['val']['directory'],
                        '--data-root', str(data_root), '--outdir', str(destination), '--fraction', '1.0',
                        '--seed', str(seed), '--device', 'cuda:0', '--epochs', str(manifest['epochs']),
                        '--patience', str(manifest['patience']), '--batch-size', str(manifest['probe_batch_size']),
                        '--lr', str(manifest['learning_rates'][task]), '--weight-decay', str(manifest['weight_decay'])]
                    phases['fit'].append(dict(id=probe_id, command=command,
                        receipt=str(destination / 'completion.json')))
                    target = output / 'evaluations' / probe_id / 'mask75'
                    command = [py, str(source / 'train_probe.py'), 'evaluate', '--checkpoint',
                        str(destination / 'best.pt'), '--cache', str(cache / 'test_mask75'),
                        '--data-root', str(data_root), '--outdir', str(target), '--device', 'cuda:0',
                        '--batch-size', str(manifest['probe_batch_size'])]
                    phases['evaluate'].append(dict(id=f'eval_{probe_id}', command=command,
                        receipt=str(target / 'completion.json'), metrics=str(target / 'metrics.json'),
                        model=key, task=task, recipe=recipe, head='mlp', readout=readout,
                        train_condition='mask75', fraction=1.0, seed=seed, condition='mask75'))
        for readout in manifest['retrieval_readouts']:
            target = output / 'retrieval' / key / readout / 'mask75'
            command = [py, str(source / 'retrieval.py'), '--gallery-cache', str(cache / 'test_mask75_gallery'),
                '--query-cache', str(cache / 'test_mask75'), '--selection-gate',
                str(output / 'validation_selection_complete.json'), '--data-root', str(data_root),
                '--readout', readout, '--outdir', str(target), '--device', 'cuda:0', '--batch-size', '512']
            phases['retrieval'].append(dict(id=f'retrieval_{key}_{readout}', command=command,
                receipt=str(target / 'completion.json'), metrics=str(target / 'metrics.json'),
                model=key, readout=readout, condition='mask75'))
    # Interleave models so all five can progress even when their head durations differ.
    phases['fit'] = [phases['fit'][model * 21 + head] for head in range(21) for model in range(5)]
    return phases


def validate_protocol(manifest):
    expected = dict(tasks=['attributes', 'landmarks'], readouts_by_task=READOUTS,
        retrieval_readouts=['mean', 'cls', 'mean_cls'], seeds=[17, 44, 203], epochs=200,
        patience=30, head='mlp', hidden_dim=256, dropout=0.1, probe_batch_size=1024,
        encoder_batch_size=16, workers=4, weight_decay=0.01,
        learning_rates=dict(attributes=0.001, landmarks=0.0001), encoder_frozen=True,
        mask_ratio=0.75, conditions=['mask75'], train_mask_seed=1044, validation_mask_seed=1044,
        test_query_mask_seed=1044, test_gallery_mask_seed=2044, selection_condition='mask75',
        train_mask_resampled_each_epoch=False, train_feature_policy='fixed_mask75_cache_v1',
        allowed_gpu_counts=[4], expected_jobs=EXPECTED_JOBS)
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f'Sealed fixed-cache protocol mismatch: {key}')
    if [m['id'] for m in manifest['models']] != MODEL_IDS or set(manifest['fixed_caches']) != set(MODEL_IDS):
        raise ValueError('Expected the same five frozen encoder snapshots')


def verify_cache_reference(ref, model, split, suite, data_root):
    import extract
    import extract_fixed
    directory = Path(ref['directory'])
    for name in ('metadata.json', 'completion.json'):
        if core.digest(directory / name) != ref[name + '_sha256']:
            raise ValueError(f'Sealed cache reference changed: {directory}/{name}')
    metadata = core.read(directory / 'metadata.json')
    if (metadata.get('mask_resampled_each_epoch') is not False or metadata.get('mask_seed') != 1044
            or metadata.get('checkpoint_sha256') != model['checkpoint_sha256']):
        raise ValueError('Cache masking or checkpoint identity differs')
    args = extract.build_parser().parse_args([
        '--checkpoint', str(suite / model['checkpoint']), '--data-root', str(data_root),
        '--split', split, '--condition', 'mask75', '--model-id', model['id'],
        '--outdir', str(directory), '--mask-seed', '1044',
        '--batch-size', str(metadata['batch_size']), '--device', metadata['device'],
        '--torch-threads', str(metadata['torch_threads'])])
    result = extract_fixed.validate_completed_args(args)
    if result is None:
        raise ValueError(f'Cache not complete: {directory}')
    return dict(model=model['id'], split=split, directory=str(directory), count=metadata['count'],
                checkpoint_sha256=model['checkpoint_sha256'], arrays_sha256_verified=True,
                names_and_official_split_verified=True, mask_seed=1044)


def preflight(suite, manifest, output, phases):
    validate_protocol(manifest)
    if {key: len(jobs) for key, jobs in phases.items()} != EXPECTED_JOBS:
        raise ValueError('Fixed-cache job grid differs')
    ids = [job['id'] for jobs in phases.values() for job in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate job IDs')
    for relative, expected in manifest['provenance_sha256'].items():
        if core.digest(suite / 'provenance' / relative) != expected:
            raise ValueError(f'Provenance changed: {relative}')
    data_root = Path(manifest['data_root'])
    core.preflight(suite, manifest, data_root, output)
    caches = []
    for model in manifest['models']:
        for split in ('train', 'val'):
            caches.append(verify_cache_reference(manifest['fixed_caches'][model['id']][split],
                                                model, split, suite, data_root))
            print(f'Cache verified: {model["id"]}/{split}', flush=True)
    receipt = dict(completed=True, checked_at=core.now(), suite_sha256=core.digest(suite / 'suite.json'),
        jobs=EXPECTED_JOBS, caches=caches, cache_mode='read_only', encoder_frozen=True,
        train_feature_policy=manifest['train_feature_policy'], fresh_heads_on_first_launch=True,
        online_head_checkpoints_imported=False, gpu_training_started=False,
        target_gpu_capacity_verified=False)
    core.write(output / 'fixed_cache_preflight.json', receipt)
    return receipt


def select_idle_gpus(selector=None):
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.free',
                                   '--format=csv,noheader,nounits'], text=True)
    inventory = []
    for line in raw.strip().splitlines():
        index, uuid, total, free = [part.strip() for part in line.split(',')]
        inventory.append(dict(index=index, uuid=uuid, total_mib=float(total), free_mib=float(free)))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        tokens = [token.strip() for token in visible.split(',') if token.strip()]
        inventory = [row for token in tokens for row in inventory if token in (row['index'], row['uuid'])]
    if selector is not None:
        tokens = [token.strip() for token in selector.split(',') if token.strip()]
        chosen = [row for token in tokens for row in inventory if token in (row['index'], row['uuid'])]
        if len(tokens) != 4 or len(chosen) != 4 or len({row['uuid'] for row in chosen}) != 4:
            raise ValueError('--gpus must select four distinct visible GPU indices or UUIDs')
        inventory = chosen
    raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader,nounits'], text=True)
    occupied = {line.split(',')[0].strip() for line in raw.splitlines() if ',' in line}
    available = [row for row in inventory if row['uuid'] not in occupied and row['free_mib'] >= 4096]
    if len({row['uuid'] for row in available}) < 4:
        raise RuntimeError(f'Need four idle visible GPUs; found {len(available)}. Stop the old suite first.')
    return available[:4]


class FixedQueue(scheduling.MeasuredQueue):
    def remaining(self, jobs):
        pending = []
        for job in jobs:
            row = self.matrix['jobs'].get(job['id'])
            receipt = Path(job['receipt'])
            if row is None:
                if receipt.exists() or (receipt.parent / 'last.pt').exists() or (receipt.parent / 'best.pt').exists():
                    raise ValueError(f'Unrecorded outputs cannot be adopted: {job["id"]}')
                pending.append(job)
                continue
            if row['command_sha256'] != core.identity(job['command']) or row['command'] != job['command']:
                raise ValueError(f'Job command changed: {job["id"]}')
            if row['status'] == 'completed':
                core.verify_job(job, row['receipt_sha256'])
                continue
            if receipt.exists():
                actual = row.get('actual_command', job['command'])
                scheduling.validate_actual(job['command'], actual)
                if row.get('actual_command_sha256') != core.identity(actual):
                    raise ValueError('Actual command hash differs')
                core.verify_job(job)
                script = Path(actual[1]).name
                if script == 'extract_fixed.py':
                    import extract
                    import extract_fixed
                    extract_fixed.validate_completed_args(extract.build_parser().parse_args(actual[2:]))
                elif script == 'train_probe.py':
                    import train_probe
                    train_probe.main(actual[2:])
                elif script == 'retrieval.py':
                    import retrieval
                    retrieval.main(actual[2:])
                else:
                    raise ValueError('Unknown completed job type')
                row.update(status='completed', recovered_at=core.now(), receipt_sha256=core.digest(receipt))
                continue
            pending.append(job)
        return pending


def open_selection_gate(queue, phases, suite):
    selected = {}
    for job in phases['fit']:
        row = queue.matrix['jobs'][job['id']]
        if row.get('status') != 'completed' or row.get('phase') != 'fit':
            raise ValueError('All 105 heads must complete validation selection before test access')
        selected[job['id']] = core.verify_job(job, row['receipt_sha256'])['best_checkpoint_sha256']
    expected = dict(completed=True, selected_heads=selected, expected_head_count=105,
        expected_head_ids=sorted(selected), suite_sha256=core.digest(suite / 'suite.json'),
        selection='fixed mask75 official validation only', test_used_for_selection=False,
        train_feature_policy='fixed_mask75_cache_v1')
    gate = queue.output / 'validation_selection_complete.json'
    if gate.exists():
        prior = core.read(gate)
        if any(prior.get(key) != value for key, value in expected.items()):
            raise ValueError('Validation selection gate differs')
    else:
        core.write(gate, dict(expected, selected_at=core.now()))
    from retrieval import verify_selection_gate
    result = verify_selection_gate(gate)
    if result['selected_head_count'] != 105 or len(result['model_identities']) != 5:
        raise ValueError('Incomplete fixed-cache validation selection')


def summarize(manifest, output, phases):
    import numpy as np
    rows = []
    keys = ('model', 'task', 'recipe', 'head', 'readout', 'train_condition', 'fraction', 'seed', 'condition')
    for job in phases['evaluate']:
        metrics = core.read(job['metrics'])
        row = {key: job[key] for key in keys}
        row.update({key: value for key, value in metrics.items()
                    if key not in keys and (isinstance(value, (float, int)) or value is None)})
        row['metrics_file'] = job['metrics']
        rows.append(row)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / 'results_per_seed.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: 'NA' if v is None else v for k, v in row.items()} for row in rows)
    groups, summaries = {}, []
    group_keys = tuple(key for key in keys if key != 'seed')
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    for group, records in groups.items():
        entry = dict(zip(group_keys, group), seeds=[row['seed'] for row in records], metrics={})
        metric_keys = sorted(set().union(*(set(row) for row in records)) - set(keys) - {'metrics_file'})
        for key in metric_keys:
            values = [row.get(key) for row in records]
            valid = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)]
            all_defined = len(valid) == len(records)
            entry['metrics'][key] = dict(values=values, n_defined=len(valid), n_seeds=len(records),
                mean=float(np.mean(valid)) if all_defined else None,
                sd=float(np.std(valid, ddof=1)) if all_defined and len(valid) > 1 else None)
        summaries.append(entry)
    retrieval = [dict(model=job['model'], readout=job['readout'], condition=job['condition'],
                      metrics=core.read(job['metrics'])) for job in phases['retrieval']]
    core.write(output / 'results_summary.json', dict(groups=summaries, retrieval=retrieval,
        aggregation='mean and sample SD of per-seed metrics; predictions are never averaged across seeds',
        undefined_policy='retain null/NA; no reduced-denominator aggregate when any seed is undefined',
        encoder_frozen=True, train_mask_resampled_each_epoch=False, test_used_for_selection=False,
        comparison_scope=manifest['scope']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root', type=Path, required=True)
    parser.add_argument('--gpus', help='Four physical indices or UUIDs; defaults to four idle visible cards')
    parser.add_argument('--gpu-count', type=int, choices=(4,), default=4)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--no-wait', action='store_true')
    args = parser.parse_args()
    suite = args.suite_root.resolve()
    manifest = core.read(suite / 'suite.json')
    validate_protocol(manifest)
    data_root, output = Path(manifest['data_root']), suite / 'run'
    phases = task_specs(manifest, suite, data_root, output)
    contract = dict(suite_sha256=core.digest(suite / 'suite.json'), data_root=str(data_root),
                    jobs_sha256=core.identity(phases))
    if args.check_only:
        checkdir = suite / 'checks' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        preflight(suite, manifest, checkdir, phases)
        print(f'CPU preflight passed; no GPU jobs started: {checkdir}', flush=True)
        return
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Controller interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((output / '.controller.lock').open('a'))
        scheduling.acquire_lock(lock, wait=not args.no_wait)
        preflight(suite, manifest, output / 'preflight', phases)
        if (output / 'completion.json').exists():
            scheduling.verify_terminal(output, contract, phases)
            print(f'Already completed and verified: {output / "results_summary.json"}', flush=True)
            return
        if (output / 'matrix.json').exists() and core.read(output / 'matrix.json')['contract'] != contract:
            raise ValueError('Existing output has a different contract')
        gpus = select_idle_gpus(args.gpus)
        lockdir = suite.parent / '.gmae_mask75_gpu_locks'
        lockdir.mkdir(exist_ok=True)
        gpu_locks = []
        for gpu in sorted(gpus, key=lambda row: row['uuid']):
            handle = stack.enter_context((lockdir / f'{gpu["uuid"]}.lock').open('a'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu_locks.append(handle)
        selected = ','.join(row['uuid'] for row in gpus)
        time.sleep(1)
        if [row['uuid'] for row in select_idle_gpus(selected)] != [row['uuid'] for row in gpus]:
            raise RuntimeError('GPU availability changed before launch')
        subprocess.run([sys.executable, '-c',
            'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==4'],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=selected), check=True)
        queue = FixedQueue(output, gpus, contract, lock.fileno(), contract['suite_sha256'])
        queue.lock_fds = (lock.fileno(), *(handle.fileno() for handle in gpu_locks))
        try:
            core.write(output / 'launch_receipt.json', dict(launched_at=core.now(), gpus=gpus,
                controller_pid=os.getpid(), gpu_count=4, contract=contract,
                train_feature_policy='fixed_mask75_cache_v1', online_heads_imported=False))
            need_profiles = bool(queue.remaining(phases['fit'])) or any(
                queue.matrix['jobs'].get(job['id'], {}).get('status') != 'completed' for job in phases['evaluate'])
            if need_profiles:
                first = manifest['models'][0]
                queue.probe_profiles = scheduling.benchmark(queue, 'probe', suite, data_root,
                    suite / first['checkpoint'], Path(manifest['fixed_caches'][first['id']]['train']['directory']),
                    probe_head='mlp')
            core.write(output / 'launch_verification.json', dict(verified_at=core.now(), gpus=gpus,
                requested_gpus=4, target_gpu_capacity_verified=bool(queue.probe_profiles),
                probe_profiles=queue.probe_profiles, fit_concurrency_candidates=[1, 2, 4],
                profile_scope='6144-D MLP training steps with mmap/standardization/H2D/AdamW; excludes startup and validation',
                encoder_frozen=True, epochs=200, patience=30, batch_size=1024,
                scheduling='independent process per head; interleaved models; evaluate capped at 2 per GPU'))
            queue.run('fit', phases['fit'])
            open_selection_gate(queue, phases, suite)
            queue.run('features_test', phases['features_test'])
            queue.run('evaluate', phases['evaluate'])
            queue.probe_profiles = {}
            queue.run('retrieval', phases['retrieval'])
            summarize(manifest, output, phases)
            names = ('results_summary.json', 'results_per_seed.csv', 'validation_selection_complete.json')
            core.write(output / 'completion.json', dict(status='completed', completed=True,
                finished_at=core.now(), contract=contract, trained_heads=105, evaluations=105, retrievals=15,
                encoder_frozen=True, train_mask_resampled_each_epoch=False, test_used_for_selection=False,
                results_sha256={name: core.digest(output / name) for name in names}))
            scheduling.verify_terminal(output, contract, phases)
            print(f'Completed: {output / "results_summary.json"}', flush=True)
        except BaseException as exc:
            core.write(output / 'failure.json', dict(failed_at=core.now(), error=repr(exc), controller_pid=os.getpid()))
            raise


if __name__ == '__main__':
    main()

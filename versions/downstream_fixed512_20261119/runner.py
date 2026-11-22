#!/usr/bin/env python3
"""Frozen fixed-512 checkpoints: readouts, label efficiency and occlusion."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import runner_core as core
from performance8 import optimized_runner as scheduling

scheduling.r = core

READOUTS = ['mean', 'cls', 'mean_cls']
RECIPES = [dict(id=f'{head}_{readout}_clean100', head=head, readout=readout,
                condition='clean', fraction=1.0)
           for head in ('linear', 'mlp') for readout in (*READOUTS, 'spatial')]

CONDITIONS = ['clean', 'mask25', 'mask50', 'mask75', 'mask90']


def task_specs(manifest, suite, data_root, output):
    phases = {key: [] for key in ('features_train_val', 'features_merge', 'fit',
                                  'features_test', 'evaluate', 'retrieval')}
    source = suite / 'source'
    py = sys.executable
    for model in manifest['models']:
        key = model['id']
        checkpoint = suite / model['checkpoint']
        cache = output / 'features' / key
        train_conditions = sorted({recipe['condition'] for recipe in manifest['recipes']})
        for split, conditions in [('train', train_conditions),
                                  ('val', ['clean']), ('test', manifest['conditions'])]:
            for condition in conditions:
                destination = cache / f'{split}_{condition}'
                base = [py, str(source / 'extract.py'), '--checkpoint', str(checkpoint),
                    '--data-root', str(data_root), '--split', split, '--condition', condition,
                    '--model-id', key, '--batch-size', '16', '--workers', '4', '--device', 'cuda:0']
                if split == 'train':
                    directories = []
                    for index in range(manifest['train_shards']):
                        directory = output / 'feature_shards' / key / f'{split}_{condition}' / f'shard{index}'
                        directories.append(str(directory))
                        command = base + ['--outdir', str(directory), '--shard-index', str(index),
                                          '--num-shards', str(manifest['train_shards'])]
                        phases['features_train_val'].append(dict(id=f'extract_{key}_{split}_{condition}_{index}',
                            command=command, receipt=str(directory / 'completion.json')))
                    command = base + ['--outdir', str(destination), '--merge-shards', *directories]
                    phases['features_merge'].append(dict(id=f'merge_{key}_{split}_{condition}',
                        command=command, receipt=str(destination / 'completion.json')))
                else:
                    phase = 'features_test' if split == 'test' else 'features_train_val'
                    phases[phase].append(dict(id=f'extract_{key}_{split}_{condition}',
                        command=base + ['--outdir', str(destination)], receipt=str(destination / 'completion.json')))
        for task in manifest['tasks']:
            lr = manifest['learning_rates'][task]
            for recipe in manifest['recipes']:
                if task not in recipe.get('tasks', manifest['tasks']):
                    continue
                if recipe['readout'] == 'spatial' and task != 'landmarks':
                    continue
                for seed in manifest['seeds']:
                    probe_id = f'{key}_{task}_{recipe["id"]}_seed{seed}'
                    destination = output / 'probes' / probe_id
                    command = [py, str(source / 'train_probe.py'), 'train', '--task', task,
                        '--head', recipe['head'], '--readout', recipe['readout'], '--train-condition', recipe['condition'],
                        '--train-cache', str(cache / f'train_{recipe["condition"]}'),
                        '--val-cache', str(cache / 'val_clean'), '--data-root', str(data_root),
                        '--outdir', str(destination), '--fraction', str(recipe['fraction']), '--seed', str(seed),
                        '--device', 'cuda:0', '--epochs', str(manifest['epochs']),
                        '--patience', str(manifest['patience']), '--batch-size', '1024', '--lr', str(lr)]
                    phases['fit'].append(dict(id=probe_id, command=command,
                        receipt=str(destination / 'completion.json')))
                    for condition in manifest['conditions']:
                        target = output / 'evaluations' / probe_id / condition
                        command = [py, str(source / 'train_probe.py'), 'evaluate', '--checkpoint',
                            str(destination / 'best.pt'), '--cache', str(cache / f'test_{condition}'),
                            '--data-root', str(data_root), '--outdir', str(target),
                            '--device', 'cuda:0', '--batch-size', '1024']
                        phases['evaluate'].append(dict(id=f'eval_{probe_id}_{condition}', command=command,
                            receipt=str(target / 'completion.json'), metrics=str(target / 'metrics.json'),
                            model=key, task=task, recipe=recipe['id'], head=recipe['head'], readout=recipe['readout'],
                            train_condition=recipe['condition'], fraction=recipe['fraction'], seed=seed,
                            condition=condition))
        for readout in manifest['retrieval_readouts']:
            for condition in manifest['conditions']:
                if condition == 'clean':
                    continue
                target = output / 'retrieval' / key / readout / condition
                command = [py, str(source / 'retrieval.py'), '--gallery-cache', str(cache / 'test_clean'),
                    '--query-cache', str(cache / f'test_{condition}'), '--selection-gate',
                    str(output / 'validation_selection_complete.json'), '--data-root', str(data_root),
                    '--readout', readout, '--outdir', str(target), '--device', 'cuda:0', '--batch-size', '512']
                phases['retrieval'].append(dict(id=f'retrieval_{key}_{readout}_{condition}', command=command,
                    receipt=str(target / 'completion.json'), metrics=str(target / 'metrics.json'),
                    model=key, readout=readout, condition=condition))
    return phases


class ExtendedQueue(scheduling.MeasuredQueue):
    def remaining(self, jobs):
        pending = []
        for job in jobs:
            row = self.matrix['jobs'].get(job['id'])
            if row:
                if row['command_sha256'] != core.identity(job['command']):
                    raise ValueError(f'Job command changed: {job["id"]}')
                if row['status'] == 'completed':
                    core.verify_job(job, row['receipt_sha256'])
                    continue
                if Path(job['receipt']).exists():
                    actual = row.get('actual_command', job['command'])
                    scheduling.validate_actual(job['command'], actual)
                    if row.get('actual_command_sha256', core.identity(actual)) != core.identity(actual):
                        raise ValueError('Actual execution command hash differs')
                    core.verify_job(job)
                    script = Path(actual[1]).name
                    if script == 'extract.py':
                        import extract
                        extract.validate_completed_args(extract.build_parser().parse_args(actual[2:]))
                    elif script == 'train_probe.py':
                        import train_probe
                        train_probe.main(actual[2:])
                    else:
                        import retrieval
                        retrieval.main(actual[2:])
                    row.update(status='completed', recovered_at=core.now(), receipt_sha256=core.digest(job['receipt']))
                    continue
            pending.append(job)
        return pending


def summarize(manifest, output, phases):
    import numpy as np
    rows = []
    for job in phases['evaluate']:
        metrics = core.read(job['metrics'])
        row = {key: job[key] for key in ('model', 'task', 'recipe', 'head', 'readout', 'train_condition',
                                         'fraction', 'seed', 'condition')}
        row.update({key: value for key, value in metrics.items()
                    if isinstance(value, (float, int)) or value is None})
        row['metrics_file'] = job['metrics']
        rows.append(row)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / 'results_per_seed.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    group_keys = ('model', 'task', 'recipe', 'head', 'readout', 'train_condition', 'fraction', 'condition')
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    summaries = []
    for group, records in groups.items():
        entry = dict(zip(group_keys, group)); entry['seeds'] = [row['seed'] for row in records]
        entry['metrics'] = {}
        for key in columns:
            if key in group_keys or key in ('seed', 'metrics_file'):
                continue
            values = [row.get(key) for row in records]
            if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
                entry['metrics'][key] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
        summaries.append(entry)
    retrieval = [dict(model=job['model'], readout=job['readout'], condition=job['condition'], metrics=core.read(job['metrics']))
                 for job in phases['retrieval']]
    core.write(output / 'results_summary.json', dict(groups=summaries, retrieval=retrieval,
        sd_interpretation='SD across downstream seeds/subsamples, not pretraining seeds',
        encoder_frozen=True, reconstruction_loss_ablation=False, test_used_for_selection=False,
        comparison_scope=manifest['scope']))


def open_selection_gate(queue, phases, suite):
    selected = {}
    for job in phases['fit']:
        row = queue.matrix['jobs'][job['id']]
        if row['status'] != 'completed':
            raise ValueError('All heads must complete before test access')
        selected[job['id']] = core.verify_job(job, row['receipt_sha256'])['best_checkpoint_sha256']
    gate = queue.output / 'validation_selection_complete.json'
    if gate.exists():
        prior = core.read(gate)
        if (prior.get('completed') is not True or prior.get('test_used_for_selection') is not False
                or prior.get('selected_heads') != selected or prior.get('expected_head_count') != len(selected)
                or prior.get('expected_head_ids') != sorted(selected)
                or prior.get('suite_sha256') != core.digest(suite / 'suite.json')
                or prior.get('selection') != 'clean official validation only'):
            raise ValueError('Validation selection gate differs from the complete sealed head set')
    else:
        core.write(gate, dict(completed=True, selected_at=core.now(), selected_heads=selected,
            expected_head_count=len(selected), expected_head_ids=sorted(selected),
            suite_sha256=core.digest(suite / 'suite.json'), selection='clean official validation only',
            test_used_for_selection=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root', type=Path, required=True)
    parser.add_argument('--outdir', type=Path)
    parser.add_argument('--gpus')
    parser.add_argument('--gpu-count', type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--no-wait', action='store_true')
    args = parser.parse_args()
    suite = args.suite_root.resolve()
    manifest = core.read(suite / 'suite.json')
    gpu_count = args.gpu_count
    if gpu_count not in manifest.get('allowed_gpu_counts', [4]):
        raise ValueError('GPU count is outside the sealed execution choices')
    data_root = Path(manifest['data_root']).resolve()
    output = (args.outdir or suite / 'run').resolve()
    phases = task_specs(manifest, suite, data_root, output)
    contract = dict(suite_sha256=core.digest(suite / 'suite.json'), data_root=str(data_root),
                    jobs_sha256=core.identity(phases))
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Controller interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    if args.check_only:
        checkdir = suite / 'checks' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        core.preflight(suite, manifest, data_root, checkdir)
        core.write(checkdir / 'experiment_grid.json', dict(completed=True, GPU_training_started=False,
            selected_model_ids=[model['id'] for model in manifest['models']], requested_gpus=gpu_count,
            selected_inventory_ids=manifest['selected_inventory_ids'], epochs=manifest['epochs'],
            patience=manifest['patience'], jobs={key: len(jobs) for key, jobs in phases.items()}))
        print(f'CPU preflight passed; no GPU jobs started. {checkdir}', flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.controller.lock').open('a') as lock:
        scheduling.acquire_lock(lock, wait=not args.no_wait)
        core.preflight(suite, manifest, data_root, output)
        if (output / 'completion.json').exists():
            scheduling.verify_terminal(output, contract, phases)
            print(f'Already completed and verified: {output / "results_summary.json"}', flush=True)
            return
        if (output / 'matrix.json').exists() and core.read(output / 'matrix.json')['contract'] != contract:
            raise ValueError('Existing output has a different protocol; use another --outdir')
        gpus = core.select_gpus(args.gpus, expected_count=gpu_count)
        subprocess.run([sys.executable, '-c',
            f'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()=={gpu_count}'],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(gpu['uuid'] for gpu in gpus)), check=True)
        queue = ExtendedQueue(output, gpus, contract, lock.fileno(), core.digest(suite / 'suite.json'))
        checkpoint = suite / manifest['models'][0]['checkpoint']
        try:
            need_extract = bool(queue.remaining(phases['features_train_val'])) or any(
                queue.matrix['jobs'].get(job['id'], {}).get('status') != 'completed' for job in phases['features_test'])
            if need_extract:
                queue.extract_profiles = scheduling.benchmark(queue, 'extract', suite, data_root, checkpoint)
            queue.run('features_train_val', phases['features_train_val'])
            extract_profiles = queue.extract_profiles
            queue.extract_profiles = {}  # CPU merge keeps canonical batch provenance.
            queue.run('features_merge', phases['features_merge'])
            queue.extract_profiles = extract_profiles
            fit_by_head = {}
            for job in phases['fit']:
                head = scheduling.value(job['command'], '--head')
                fit_by_head.setdefault(head, []).append(job)
            train_cache = output / 'features' / manifest['models'][0]['id'] / 'train_clean'
            profiles = {}
            for head, jobs in fit_by_head.items():
                need_profile = bool(queue.remaining(jobs)) or any(
                    queue.matrix['jobs'].get(job['id'], {}).get('status') != 'completed'
                    for job in phases['evaluate'] if job['head'] == head)
                profiles[head] = scheduling.benchmark(queue, 'probe', suite, data_root, checkpoint,
                    train_cache, probe_head=head) if need_profile else {}
            core.write(output / 'launch_verification.json', dict(verified_at=core.now(), gpus=gpus,
                requested_gpus=gpu_count, target_gpu_capacity_verified=True, encoder_frozen=True,
                extract_profiles=queue.extract_profiles, probe_profiles=profiles.get('linear', {}),
                mlp_probe_profiles=profiles.get('mlp', {}),
                train_shards=manifest['train_shards'], epochs=manifest['epochs'], patience=manifest['patience'],
                probe_profile_scope='Requested heads measured on 6144-D spatial controls; covers smaller 384/768-D readouts; CPU/RAM/VRAM constrained',
                scheduling='independent GPU jobs; train extraction sharded; fit concurrency measured; eval capped at 2'))
            for head, jobs in fit_by_head.items():
                queue.probe_profiles = profiles[head]
                queue.run('fit', jobs)
            open_selection_gate(queue, phases, suite)
            queue.run('features_test', phases['features_test'])
            for head in fit_by_head:
                queue.probe_profiles = profiles[head]
                queue.run('evaluate', [job for job in phases['evaluate'] if job['head'] == head])
            queue.probe_profiles = {}  # One query/GPU; no unfounded retrieval concurrency estimate.
            queue.run('retrieval', phases['retrieval'])
            summarize(manifest, output, phases)
            if manifest.get('reference_suites'):
                from compare_reference import build_comparison
                build_comparison(manifest, output)
            core.write(output / 'completion.json', dict(status='completed', completed=True, finished_at=core.now(),
                contract=contract, trained_heads=len(phases['fit']), evaluations=len(phases['evaluate']),
                retrievals=len(phases['retrieval']), encoder_frozen=True, reconstruction_loss_ablation=False,
                results=str(output / 'results_summary.json'), test_used_for_selection=False,
                results_sha256={name: core.digest(output / name) for name in
                    ('results_summary.json', 'results_per_seed.csv', 'comparison_summary.json')
                    if (output / name).exists()}))
            print(f'Completed: {output / "results_summary.json"}', flush=True)
        except BaseException as exc:
            core.write(output / 'failure.json', dict(failed_at=core.now(), error=repr(exc), controller_pid=os.getpid()))
            raise


if __name__ == '__main__':
    main()

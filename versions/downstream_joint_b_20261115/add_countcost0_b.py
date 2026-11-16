#!/usr/bin/env python3
"""Add a frozen current-best countcost0 B snapshot to an unstarted four-GPU suite."""
import argparse
import copy
import fcntl
import math
import os
from pathlib import Path
import shutil
import tempfile

import torch

from encoder import FrozenEncoder
from runner import task_specs
from runner_core import digest, now, read, write

HERE = Path(__file__).resolve().parent
DEFAULT_SUITE = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_joint_b_20261115')
DEFAULT_RUN = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments/'
                   'spatial_countcost0_gpu1_20261111/b_joint_s12/joint_s12')
MODEL_ID = 'countcost0_b_snapshot'


def stable_copy(source, destination):
    """Copy one published checkpoint inode, retrying if the trainer publishes a new best."""
    for _ in range(3):
        with source.open('rb') as incoming, destination.open('wb') as outgoing:
            before = os.fstat(incoming.fileno())
            shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
            outgoing.flush()
            os.fsync(outgoing.fileno())
            after = os.fstat(incoming.fileno())
        current = source.stat()
        identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        copied_sha256 = digest(destination)
        if identity(before) == identity(after) == identity(current) and digest(source) == copied_sha256:
            return copied_sha256
    raise RuntimeError('Training best checkpoint changed repeatedly while copying; retry preparation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root', type=Path, default=DEFAULT_SUITE)
    parser.add_argument('--run-root', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    suite, run = args.suite_root.resolve(), args.run_root.resolve()
    output = suite / 'run'
    output.mkdir(exist_ok=True)
    with (output / '.controller.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(p.name != '.controller.lock' for p in output.iterdir()):
            raise ValueError('The downstream run already has execution state; preserve it and use a new suite')
        manifest = read(suite / 'suite.json')
        previous_sha256 = digest(suite / 'suite.json')
        if [model['id'] for model in manifest['models']] != ['joint_s12_b103']:
            raise ValueError('Expected the unstarted main B single-model suite')
        if manifest['preferred_gpu_count'] != 4:
            raise ValueError('Expected a four-GPU suite')
        for relative, expected in manifest['source_sha256'].items():
            if digest(suite / 'source' / relative) != expected:
                raise ValueError(f'Prepared source changed: {relative}')
        for relative, expected in manifest['entrypoint_sha256'].items():
            if digest(suite / relative) != expected:
                raise ValueError(f'Prepared launcher changed: {relative}')
        for model in manifest['models']:
            if digest(suite / model['checkpoint']) != model['checkpoint_sha256']:
                raise ValueError('Existing main B exported checkpoint changed')
        staging = Path(tempfile.mkdtemp(prefix='.countcost0-b-snapshot-', dir=suite))
        raw = staging / 'best.pt'
        raw_sha256 = stable_copy(run / 'best.pt', raw)
        captured_at = now()
        torch.set_num_threads(2)
        payload = torch.load(raw, map_location='cpu', weights_only=False)
        config, validation = payload['config'], payload['last_validation']
        lineage, progress = read(run / 'lineage.json'), read(run / 'progress.json')
        if (config.get('count_cost') != 0 or config.get('seed') != 44
                or config.get('model_stage') != 'dual_ca' or lineage.get('initialization') != 'random_joint_s12'):
            raise ValueError('Expected the random-root countcost0 B dual-reader model')
        if not math.isclose(payload['best_val'], validation['full_image_mse'], rel_tol=0, abs_tol=1e-12):
            raise ValueError('Snapshot is not its recorded validation-best checkpoint')
        if validation['step'] != payload['step']:
            raise ValueError('Snapshot validation and optimizer step differ')
        state = {k: v.detach().cpu().clone() for k, v in payload['model'].items()
                 if k in ('pos_embedding', 'cls_token') or k.startswith(('patch_to_emb.', 'encoder.'))}
        encoder = FrozenEncoder(config['model'], state)
        exported = staging / f'{MODEL_ID}.pt'
        torch.save(dict(model_config=config['model'], state_dict=state,
                        original_checkpoint_sha256=raw_sha256, model_id=MODEL_ID), exported)
        restored = FrozenEncoder.load(exported)
        if any(not torch.equal(value, restored.state_dict()[name]) for name, value in encoder.state_dict().items()):
            raise ValueError('Exported encoder tensors differ from the frozen snapshot')
        raw_target = suite / 'snapshots' / f'countcost0_b_step{payload["step"]}_{raw_sha256[:12]}' / 'best.pt'
        export_target = suite / 'checkpoints' / f'{MODEL_ID}.pt'
        if raw_target.exists() or export_target.exists():
            raise FileExistsError('Snapshot/export already exists; preserve it')
        completed = (run / 'completion.json').exists()
        completion = read(run / 'completion.json') if completed else None
        completed = bool(completion and completion.get('status') == 'completed')
        model = dict(id=MODEL_ID, inventory_id=None, label='countcost0 B：当前最优检查点快照',
            comparison_group='available_checkpoints', cumulative_pretraining_budget_epochs=None,
            checkpoint=str(export_target.relative_to(suite)), checkpoint_sha256=digest(exported),
            original_checkpoint=str(run / 'best.pt'), original_checkpoint_sha256=raw_sha256,
            frozen_original_checkpoint=str(raw_target.relative_to(suite)), original_step=payload['step'],
            original_epoch=payload['epoch'], original_next_batch=payload['next_batch'],
            selected_reconstruction_mse=payload['best_val'], selected_validation=validation,
            snapshot_captured_at=captured_at, pretraining_completed_at_snapshot=completed,
            completion=completion, pretraining_progress_at_snapshot=progress, pretraining_seed=44,
            initialization_lineage=lineage, parent_stage_completion=None,
            checkpoint_selection='reconstruction validation best available at snapshot capture; frozen thereafter')
        updated = copy.deepcopy(manifest)
        updated['models'].append(model)
        updated['selected_model_ids'] = [m['id'] for m in updated['models']]
        updated['updated_at'] = now()
        updated['test_policy'] = 'All 72 heads selected using clean validation before test extraction, evaluation or retrieval'
        updated['scope'] = ('Completed main B and countcost0 B interim best frozen encoders; same downstream protocol '
                            'as the completed extended suite. Unequal pretraining budgets, seed44 only. '
                            '40 attributes, 5 landmarks, same-image occlusion retrieval.')
        phases = task_specs(updated, suite, Path(updated['data_root']), output)
        counts = {key: len(jobs) for key, jobs in phases.items()}
        expected = dict(features_train_val=26, features_merge=6, fit=72, features_test=10, evaluate=360, retrieval=8)
        if counts != expected:
            raise ValueError(f'Unexpected two-model experiment grid: {counts}')
        updated['expected_jobs'] = counts
        source_changes = ['README_ZH.md', 'tests/test_runner_extended.py', 'add_countcost0_b.py']
        for name in source_changes:
            updated['source_sha256'][name] = digest(HERE / name)
        changed = {name for name in updated['source_sha256']
                   if updated['source_sha256'][name] != manifest['source_sha256'].get(name)}
        if changed != set(source_changes):
            raise ValueError(f'Unexpected source seal differences: {changed}')
        archive = suite / 'revisions' / f'one_model_{previous_sha256[:12]}'
        archive.mkdir(parents=True, exist_ok=False)
        for name in ['suite.json', 'README_ZH.md', 'export_verification.json', 'preparation_verification.json']:
            if (suite / name).exists():
                shutil.copy2(suite / name, archive / name)
        for name in source_changes:
            source = suite / 'source' / name
            if source.exists():
                target = archive / 'source' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        raw_target.parent.mkdir(parents=True)
        os.replace(raw, raw_target)
        os.replace(exported, export_target)
        for name in source_changes:
            shutil.copy2(HERE / name, suite / 'source' / name)
        shutil.copy2(HERE / 'README_ZH.md', suite / 'README_ZH.md')
        write(suite / 'suite.json', updated)
        addition = dict(status='added_frozen_snapshot', verified_at=now(), gpu_training_started=False,
            model_id=MODEL_ID, source_checkpoint=str(run / 'best.pt'), snapshot_checkpoint=str(raw_target),
            source_checkpoint_sha256=raw_sha256, snapshot_captured_at=captured_at,
            selected_step=payload['step'], selected_epoch_zero_based=payload['epoch'],
            selected_reconstruction_mse=payload['best_val'], selected_validation=validation,
            pretraining_completed_at_snapshot=completed, exact_encoder_tensor_match=True,
            encoder_tensor_count=len(state), exported_checkpoint=str(export_target),
            exported_sha256=digest(export_target), previous_suite_sha256=previous_sha256,
            suite_sha256=digest(suite / 'suite.json'), previous_revision=str(archive),
            authorized_source_seal_differences=source_changes, jobs=counts,
            existing_model_unchanged=(updated['models'][0] == manifest['models'][0]),
            launcher_unchanged=(updated['entrypoint_sha256'] == manifest['entrypoint_sha256']))
        write(suite / 'countcost0_b_snapshot_verification.json', addition)
        write(suite / 'preparation_verification.json', dict(status='expanded_pending_cpu_preflight',
            completed=False, preparation_only=True, gpu_training_started=False,
            requested_gpus=4, models=updated['selected_model_ids'], expected_jobs=counts,
            suite_sha256=addition['suite_sha256'], previous_revision=str(archive)))
        staging.rmdir()
        print(f'Added {MODEL_ID}: step={payload["step"]}, MSE={payload["best_val"]:.12f}', flush=True)
        print(f'Prepared only; CPU preflight required: bash {suite}/launch_4gpu.sh --check-only', flush=True)


if __name__ == '__main__':
    main()

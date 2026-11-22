#!/usr/bin/env python3
"""Freeze current validation-best checkpoints from two active continuations."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import torch
from data import CelebADataset
from encoder import FrozenEncoder, encoder_state, make_visible_mask
from runner import RECIPES, CONDITIONS, READOUTS, task_specs
from runner_core import digest

HERE = Path(__file__).resolve().parent
TASKS = Path('/projects/xts0030/public/cxx/planned_tasks')
PRETRAINING = Path('/projects/xts0030/public/cxx/gaussian_mae')
DEFAULT = TASKS / 'gmae_downstream_continuations_mlp_20261119'
PROTOCOL = TASKS / 'gmae_downstream_fixed512_mlp_20261119'
REFERENCES = ['gmae_downstream_extended_20261113',
              'gmae_downstream_joint_b_20261115', 'gmae_downstream_readouts_20261115']
PARENTS = [
    dict(id='countcost0_b_halflr_snapshot', label='动态 B：学习率减半续训快照',
         run='experiments/spatial_countcost0_b_halflr_1gpu_20261118/b_halflr/joint_s12',
         lr=5e-5, lineage_key='initialization', lineage_value='best_checkpoint_half_lr_branch'),
    dict(id='original_75to200_snapshot', label='原版 GMAE：75→200轮续训快照',
         run='runs/celeba_200ep_from75_seed44_b32_v1',
         lr=1e-4, lineage_key='kind', lineage_value='strict_resume_75_to_200_epochs'),
]
EXPECTED = dict(features_train_val=10, features_merge=2, fit=42,
                features_test=10, evaluate=210, retrieval=24)
WORKERS = ('data.py', 'encoder.py', 'extract.py', 'metrics.py', 'retrieval.py', 'train_probe.py',
           'runner_core.py', 'performance8/benchmark.py', 'performance8/probe_benchmark.py',
           'performance8/optimized_runner.py')
LAUNCHERS = [f'launch_{n}gpu.sh' for n in (1, 2, 4, 8)]


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def recipes():
    return [copy.deepcopy(r) for r in RECIPES
            if r['head'] == 'mlp' and r['condition'] == 'clean' and r['fraction'] == 1.0]


def signature(stat):
    # Atomic replacement can change the open inode's ctime/link count, not its contents.
    return dict(device=stat.st_dev, inode=stat.st_ino, bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns)


def snapshot_file(source, destination):
    """Read one open inode; tolerate a trainer atomically replacing its pathname."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    opened_at = now()
    sha = hashlib.sha256()
    with source.open('rb') as incoming, destination.open('xb') as outgoing:
        before = signature(os.fstat(incoming.fileno()))
        for block in iter(lambda: incoming.read(8 * 1024 * 1024), b''):
            sha.update(block)
            outgoing.write(block)
        after = signature(os.fstat(incoming.fileno()))
        outgoing.flush()
        os.fsync(outgoing.fileno())
    if after != before or destination.stat().st_size != before['bytes']:
        raise RuntimeError(f'Checkpoint inode changed during copy: {source}')
    if digest(destination) != sha.hexdigest():
        raise RuntimeError(f'Snapshot bytes differ: {destination}')
    path_after = signature(source.stat())
    return dict(source=str(source), opened_at=opened_at, captured_at=now(),
                source_inode_before=before, source_inode_after=after,
                source_path_after=path_after, source_path_replaced=path_after != before,
                sha256=sha.hexdigest(), stable_open_inode=True)


def event_prefix(source, destination):
    """Capture complete JSONL records from a bounded prefix of an append-only log."""
    with Path(source).open('rb') as stream:
        data = stream.read(os.fstat(stream.fileno()).st_size)
    end = data.rfind(b'\n') + 1
    data = data[:end]
    Path(destination).write_bytes(data)
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def validate_best(payload, events):
    val = payload['last_validation']
    if (payload['config']['seed'] != 44 or val['step'] != payload['step']
            or not math.isfinite(payload['best_val'])
            or not math.isclose(val['full_image_mse'], payload['best_val'], rel_tol=0, abs_tol=1e-12)
            or payload['manifest'].get('test_used') is not False
            or val['samples'] != payload['manifest']['val_count']):
        raise ValueError('Selected best checkpoint has inconsistent validation identity')
    matches = [event for event in events if event.get('event') == 'validation'
               and event.get('step') == payload['step']
               and event.get('samples') == val['samples']
               and math.isclose(event['full_image_mse'], val['full_image_mse'], rel_tol=0, abs_tol=1e-12)]
    if not matches:
        raise ValueError('Selected best checkpoint has no matching parent validation event')
    earlier = [event['full_image_mse'] for event in events
               if event.get('event') == 'validation' and event.get('step', math.inf) <= payload['step']]
    if min(earlier) < payload['best_val'] - 1e-12:
        raise ValueError('Parent event history has a better validation result before selected best')
    return matches[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=DEFAULT)
    destination = parser.parse_args().outdir.resolve()
    if destination.exists():
        raise FileExistsError(f'Preserve existing prepared suite: {destination}')
    torch.set_num_threads(2)
    references, reference_specs = [], {}
    for name in REFERENCES:
        root = TASKS / name
        spec, done = read(root / 'suite.json'), read(root / 'run/completion.json')
        if done.get('completed') is not True or done.get('test_used_for_selection') is not False:
            raise ValueError(f'Reference downstream suite is not formally complete: {root}')
        for relative, expected in spec['source_sha256'].items():
            if digest(root / 'source' / relative) != expected:
                raise ValueError(f'Reference source changed: {root}/{relative}')
        for name_, expected in done['results_sha256'].items():
            if digest(root / 'run' / name_) != expected:
                raise ValueError(f'Reference result changed: {root}/{name_}')
        reference_specs[name] = spec
        references.append(dict(path=str(root), suite_sha256=digest(root / 'suite.json'),
            completion_sha256=digest(root / 'run/completion.json'), results_sha256=done['results_sha256']))
    reference = reference_specs[REFERENCES[-1]]
    protocol = read(PROTOCOL / 'suite.json')
    for relative, expected in protocol['source_sha256'].items():
        if digest(PROTOCOL / 'source' / relative) != expected:
            raise ValueError(f'Today\'s MLP source changed: {relative}')
    if protocol['recipes'] != recipes() or protocol['expected_jobs'] != EXPECTED:
        raise ValueError('Task grid differs from today\'s MLP-only clean-training protocol')
    if any(spec['data_hashes'] != reference['data_hashes']
           for spec in [protocol, *reference_specs.values()]):
        raise ValueError('Dataset/annotation identities differ')
    for name in WORKERS:
        if digest(HERE / name) != reference['source_sha256'][name]:
            raise ValueError(f'Scientific worker differs from completed readout suite: {name}')
    expected_encoder_source = next(m for m in reference['models'] if m['id'] == 'baseline200')[
        'completion']['source_sha256']['src/gmae.py']
    destination.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.preparing-', dir=destination.parent))
    shutil.copytree(HERE, out / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in LAUNCHERS + ['README_ZH.md']:
        shutil.copy2(HERE / name, out / name)
    (out / 'checkpoints').mkdir()
    models, checks, protected = [], [], {}
    image, filename = CelebADataset(reference['data_root'], ['000001.jpg'])[0]
    for parent in PARENTS:
        run = PRETRAINING / parent['run']
        snapshot = out / 'snapshots' / parent['id']
        frozen = snapshot / 'best.pt'
        capture = snapshot_file(run / 'best.pt', frozen)
        for name in ('config.json', 'lineage.json', 'manifest.json',
                     'train_filenames.json', 'validation_filenames.json'):
            metadata_capture = snapshot_file(run / name, snapshot / name)
            protected[str(run / name)] = metadata_capture['sha256']
        snapshot_file(run / 'progress.json', snapshot / 'progress_at_capture.json')
        events = event_prefix(run / 'events.jsonl', snapshot / 'events_prefix.jsonl')
        lineage, progress = read(snapshot / 'lineage.json'), read(snapshot / 'progress_at_capture.json')
        if lineage.get(parent['lineage_key']) != parent['lineage_value']:
            raise ValueError(f'Unexpected continuation lineage: {run}')
        if progress['status'] != 'running' or (run / 'completion.json').exists():
            raise ValueError(f'Parent is no longer an active continuation; audit its new state: {run}')
        payload = torch.load(frozen, map_location='cpu', weights_only=False)
        config, pretraining_data = payload['config'], payload['manifest']
        validation_event = validate_best(payload, events)
        if (Path(config['outdir']).resolve() != run.resolve() or config['lr'] != parent['lr']
                or config['epochs'] != 200 or config['model']['masking_ratio'] != 0.75
                or config['source_sha256']['src/gmae.py'] != expected_encoder_source
                or json.loads(json.dumps(config['model'])) != read(snapshot / 'config.json')['model']
                or pretraining_data['partition_sha256'] != digest(Path(reference['data_root']) / 'list_eval_partition.txt')):
            raise ValueError(f'Unexpected checkpoint configuration: {run}')
        batches = math.ceil(pretraining_data['train_count'] / config['batch_size'])
        steps_per_epoch = config.get('steps_per_epoch', batches)
        selected_epochs = payload['epoch'] + payload['next_batch'] / batches
        observed_step = max(payload['step'], progress['step'],
                            max(event.get('step', 0) for event in events))
        observed_epochs = observed_step / steps_per_epoch
        state = {k: v.detach().cpu().clone() for k, v in encoder_state(payload['model']).items()}
        original = FrozenEncoder(config['model'], state)
        exported = out / 'checkpoints' / f'{parent["id"]}.pt'
        torch.save(dict(model_config=config['model'], state_dict=state,
                        original_checkpoint_sha256=capture['sha256'], model_id=parent['id']), exported)
        restored = FrozenEncoder.load(exported)
        if any(not torch.equal(value, restored.state_dict()[key]) for key, value in original.state_dict().items()):
            raise ValueError('Exported encoder tensors differ')
        condition_checks = {}
        with torch.inference_mode():
            for condition in ('clean', 'mask75', 'mask90'):
                mask = make_visible_mask([filename], condition, 1044, restored.num_patches)
                left, right = original(image[None], mask), restored(image[None], mask)
                for key in ('global', 'cls', 'mean_cls', 'spatial'):
                    if not torch.equal(left[key], right[key]) or not torch.isfinite(right[key]).all():
                        raise ValueError(f'Exported features differ or are nonfinite: {condition}/{key}')
                condition_checks[condition] = dict(exact_feature_match=True, finite=True)
        evidence = {str(p.relative_to(snapshot)): digest(p) for p in sorted(snapshot.iterdir()) if p.is_file()}
        write(snapshot / 'capture.json', dict(capture=capture, selected_validation_event=validation_event,
            parent_running_at_capture=True, evidence_sha256=evidence,
            live_best_may_advance=True, snapshot_will_not_follow_live_best=True))
        val = payload['last_validation']
        models.append(dict(id=parent['id'], inventory_id=None, label=parent['label'],
            comparison_group='available_checkpoints', cumulative_pretraining_budget_epochs=observed_epochs,
            selected_checkpoint_cumulative_epochs=selected_epochs,
            observed_pretraining_step=observed_step, pretraining_target_epochs=200,
            pretraining_state_at_capture='running', pretraining_completed=False,
            checkpoint=str(exported.relative_to(out)), checkpoint_sha256=digest(exported),
            original_checkpoint=str(run / 'best.pt'), original_checkpoint_sha256=capture['sha256'],
            frozen_original_checkpoint=str(frozen.relative_to(out)), original_step=payload['step'],
            original_epoch=payload['epoch'], original_next_batch=payload['next_batch'],
            checkpoint_saved_at=payload['saved_at'], checkpoint_captured_at=capture['captured_at'],
            selected_reconstruction_mse=val['full_image_mse'], selected_validation=val,
            pretraining_validation_samples=val['samples'], pretraining_validation_is_subset=True,
            completion=None, pretraining_seed=44, initialization_lineage=lineage,
            checkpoint_selection='reconstruction validation-selected best available at snapshot time',
            parent_stage_completion=None,
            capture_receipt=str((snapshot / 'capture.json').relative_to(out)),
            capture_receipt_sha256=digest(snapshot / 'capture.json')))
        checks.append(dict(model=parent['id'], selected_step=payload['step'],
            source_checkpoint_sha256=capture['sha256'], encoder_tensor_count=len(state),
            exported_checkpoint_sha256=digest(exported), exact_encoder_tensor_match=True,
            matching_parent_validation_event=True, stable_open_inode=capture['stable_open_inode'],
            conditions=condition_checks))
        print(f'Frozen {parent["id"]}: step={payload["step"]}, MSE={val["full_image_mse"]:.9f}', flush=True)
        del payload, state, original, restored
    manifest = dict(format_version=4, prepared_only=True, gpu_training_started=False,
        prepared_at=now(), models=models,
        selected_inventory_ids=[], selected_model_ids=[m['id'] for m in models],
        reference_suites=references,
        protocol_reference=dict(path=str(PROTOCOL), suite_sha256=digest(PROTOCOL / 'suite.json'),
                                revision='MLP only; full-label clean training; default two GPUs'),
        data_root=reference['data_root'], data_hashes=reference['data_hashes'],
        tasks=['attributes', 'landmarks'], recipes=recipes(), conditions=CONDITIONS,
        readouts_by_task=dict(attributes=READOUTS, landmarks=READOUTS + ['spatial']),
        readout_dimensions=dict(mean=384, cls=384, mean_cls=768, spatial=6144),
        concatenation_order=['patch_mean', 'cls'], retrieval_readouts=READOUTS,
        seeds=[17, 44, 203], epochs=200, patience=30, train_shards=4,
        learning_rates=reference['learning_rates'], probe_batch_size=1024,
        preferred_gpu_count=2, allowed_gpu_counts=[1, 2, 4, 8], preferred_launcher='launch_2gpu.sh',
        encoder_frozen=True, reconstruction_loss_ablation=False,
        landmark_initialization=reference['landmark_initialization'],
        train_mask_protocol='clean inputs only; no masked-input head training',
        pretraining_masking_ratio=0.75,
        test_mask_protocol='fixed filename+seed1044 nested masks, identical across models',
        feature_protocol=reference['feature_protocol'],
        test_policy='All 42 MLP heads selected on clean official validation before any test feature extraction or retrieval.',
        readout_selection_policy='Report every prespecified readout; no test-based choice of checkpoint or readout.',
        scope='Two ongoing seed44 continuation snapshots, frozen at preparation. '
              'Half-LR countcost0 B and original 75-to-200 are distinct from historical baseline200. '
              'Full-label clean MLP heads; frozen encoders; masked testing and retrieval. '
              'Compare identical recipes against sealed historical results. '
              'Not completed 200-epoch pretraining; unequal budgets and reused official test set. '
              'Downstream seed SD is not pretraining uncertainty.',
        scientific_workers_match_reference={name: digest(HERE / name) for name in WORKERS},
        source_sha256={str(p.relative_to(out / 'source')): digest(p)
                       for p in sorted((out / 'source').rglob('*')) if p.is_file()},
        entrypoint_sha256={name: digest(out / name) for name in LAUNCHERS})
    phases = task_specs(manifest, destination, Path(manifest['data_root']), destination / 'run')
    counts = {key: len(jobs) for key, jobs in phases.items()}
    if counts != EXPECTED:
        raise ValueError(f'Unexpected experiment grid: {counts}')
    all_jobs = [job for jobs in phases.values() for job in jobs]
    if len({job['id'] for job in all_jobs}) != len(all_jobs) or len({job['receipt'] for job in all_jobs}) != len(all_jobs):
        raise ValueError('Duplicate jobs or output paths')
    for filename_, expected in protected.items():
        if digest(filename_) != expected:
            raise RuntimeError(f'Immutable parent metadata changed during preparation: {filename_}')
    manifest['expected_jobs'] = counts
    write(out / 'suite.json', manifest)
    write(out / 'export_verification.json', dict(verified_at=now(), gpu_training_started=False,
        parent_write_operations_performed=False, models=checks,
        immutable_parent_metadata_sha256=protected, immutable_parent_metadata_unchanged=True,
        live_checkpoints_and_logs_expected_to_advance=True,
        cpu_comparison_training_image='000001.jpg', scientific_workers_match_completed_reference=True,
        expected_jobs=counts))
    os.rename(out, destination)
    print(f'Prepared only: bash {destination}/{manifest["preferred_launcher"]} --gpus 0,1', flush=True)


if __name__ == '__main__':
    main()

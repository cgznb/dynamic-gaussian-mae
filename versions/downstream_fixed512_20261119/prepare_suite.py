#!/usr/bin/env python3
"""Prepare immutable downstream tests for two completed fixed-512 models."""
import argparse
import copy
from datetime import datetime, timezone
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
EXPERIMENTS = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments')
DEFAULT = TASKS / 'gmae_downstream_fixed512_mlp_20261119'
REFERENCES = ['gmae_downstream_extended_20261113',
              'gmae_downstream_joint_b_20261115', 'gmae_downstream_readouts_20261115']
PARENTS = [
    dict(id='legacy_fixed512_b137', label='旧固定512 B，137轮早停',
         run='spatial_fixed_count_b_2gpu_20261115/b_fixed512/joint_s12', epochs=137, step=641000),
    dict(id='density_score_fixed512_e98', label='连续密度 REINFORCE 固定512，98轮早停',
         run='s12_poisson_ablation_4gpu_20261117/density_score_fixed512/joint_s12', epochs=98, step=444000),
]
EXPECTED = dict(features_train_val=10, features_merge=2, fit=42,
                features_test=10, evaluate=210, retrieval=24)
WORKERS = ('data.py', 'encoder.py', 'extract.py', 'metrics.py', 'retrieval.py', 'train_probe.py',
           'runner_core.py', 'performance8/benchmark.py', 'performance8/probe_benchmark.py',
           'performance8/optimized_runner.py')
LAUNCHERS = [f'launch_{n}gpu.sh' for n in (1, 2, 4, 8)]


def read(path):
    return json.loads(path.read_text())


def recipes():
    """Keep the existing full-label, clean MLP settings only."""
    return [copy.deepcopy(r) for r in RECIPES
            if r['head'] == 'mlp' and r['condition'] == 'clean' and r['fraction'] == 1.0]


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
    if any(spec['data_hashes'] != reference['data_hashes'] for spec in reference_specs.values()):
        raise ValueError('Reference dataset/annotation identities differ')
    for name in WORKERS:
        if digest(HERE / name) != reference['source_sha256'][name]:
            raise ValueError(f'Scientific worker differs from completed readout suite: {name}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.preparing-', dir=destination.parent))
    shutil.copytree(HERE, out / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in LAUNCHERS + ['README_ZH.md']:
        shutil.copy2(HERE / name, out / name)
    (out / 'checkpoints').mkdir()
    models, checks, protected = [], [], {}
    image, filename = CelebADataset(reference['data_root'], ['000001.jpg'])[0]
    for parent in PARENTS:
        run = EXPERIMENTS / parent['run']
        receipt, lineage = read(run / 'completion.json'), read(run / 'lineage.json')
        if (receipt.get('status') != 'completed' or receipt.get('next_batch') != 0
                or receipt.get('full_epochs_completed') != parent['epochs']
                or receipt.get('early_stopped') is not True or receipt.get('test_used') is not False):
            raise ValueError(f'Unexpected pretraining terminal state: {run}')
        expected_encoder_source = next(m for m in reference['models'] if m['id'] == 'baseline200')[
            'completion']['source_sha256']['src/gmae.py']
        if receipt['source_sha256']['src/gmae.py'] != expected_encoder_source:
            raise ValueError('Pretraining encoder implementation differs from validated original encoder')
        for name in ('best.pt', 'last.pt', 'completion.json', 'config.json', 'lineage.json',
                     'progress.json', 'events.jsonl'):
            protected[str(run / name)] = digest(run / name)
        if protected[str(run / 'last.pt')] != receipt['checkpoint_sha256']:
            raise ValueError(f'Terminal last checkpoint does not match receipt: {run}')
        checkpoint = run / 'best.pt'
        before = protected[str(checkpoint)]
        frozen = out / 'snapshots' / parent['id'] / 'best.pt'
        frozen.parent.mkdir(parents=True)
        shutil.copy2(checkpoint, frozen)
        if digest(frozen) != before or digest(checkpoint) != before:
            raise RuntimeError('Selected checkpoint changed while snapshotting')
        payload = torch.load(frozen, map_location='cpu', weights_only=False)
        val = payload['last_validation']
        if (payload['config']['seed'] != 44 or payload['step'] != parent['step']
                or val['step'] != payload['step']
                or not math.isclose(payload['best_val'], receipt['best_val_mse'], rel_tol=0, abs_tol=1e-12)
                or not math.isclose(val['full_image_mse'], receipt['best_val_mse'], rel_tol=0, abs_tol=1e-12)):
            raise ValueError('Selected best checkpoint identity/validation differs from terminal receipt')
        state = {k: v.detach().cpu().clone() for k, v in encoder_state(payload['model']).items()}
        original = FrozenEncoder(payload['config']['model'], state)
        exported = out / 'checkpoints' / f'{parent["id"]}.pt'
        torch.save(dict(model_config=payload['config']['model'], state_dict=state,
                        original_checkpoint_sha256=before, model_id=parent['id']), exported)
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
        model = dict(id=parent['id'], inventory_id=None, label=parent['label'],
            comparison_group='available_checkpoints', cumulative_pretraining_budget_epochs=parent['epochs'],
            checkpoint=str(exported.relative_to(out)), checkpoint_sha256=digest(exported),
            original_checkpoint=str(checkpoint), original_checkpoint_sha256=before,
            frozen_original_checkpoint=str(frozen.relative_to(out)), original_step=payload['step'],
            original_epoch=payload['epoch'], selected_reconstruction_mse=val['full_image_mse'],
            selected_validation=val, completion=receipt, pretraining_seed=44,
            initialization_lineage=lineage, checkpoint_selection='reconstruction validation-selected best',
            parent_stage_completion=None)
        models.append(model)
        checks.append(dict(model=parent['id'], selected_step=payload['step'],
            source_checkpoint_sha256=before, encoder_tensor_count=len(state),
            exported_checkpoint_sha256=digest(exported), exact_encoder_tensor_match=True,
            conditions=condition_checks))
        del payload, state, original, restored
    manifest = dict(format_version=4, prepared_only=True, gpu_training_started=False,
        prepared_at=datetime.now(timezone.utc).isoformat(), models=models,
        selected_inventory_ids=[], selected_model_ids=[m['id'] for m in models],
        reference_suites=references, data_root=reference['data_root'], data_hashes=reference['data_hashes'],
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
        test_mask_protocol='fixed filename+seed1044 nested masks, identical across models',
        feature_protocol=reference['feature_protocol'],
        test_policy='All 42 MLP heads selected on clean official validation before any test feature extraction or retrieval.',
        readout_selection_policy='Report every prespecified readout; no test-based choice of checkpoint or readout.',
        scope='Two completed fixed-512 seed44 checkpoints. Full-label, clean MLP readout controls only, '
              'with masked testing and retrieval. '
              'Frozen encoders, trainable probe heads only. '
              'Compare matching recipes against sealed historical baseline200/main-B/countcost0-B results. '
              'Unequal pretraining budgets and reused official test set; downstream seed SD is not pretraining uncertainty.',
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
            raise RuntimeError(f'Parent artifact changed during preparation: {filename_}')
    manifest['expected_jobs'] = counts
    (out / 'suite.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    (out / 'export_verification.json').write_text(json.dumps(dict(
        verified_at=datetime.now(timezone.utc).isoformat(), gpu_training_started=False,
        original_runs_modified=False, models=checks, protected_parent_artifacts=protected,
        original_artifacts_unchanged=True, cpu_comparison_training_image='000001.jpg',
        scientific_workers_match_completed_reference=True, expected_jobs=counts), ensure_ascii=False, indent=2) + '\n')
    os.rename(out, destination)
    print(f'Prepared only: bash {destination}/{manifest["preferred_launcher"]}', flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Export the completed main-suite B encoder into an isolated four-GPU suite."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import torch

from encoder import FrozenEncoder
from runner import RECIPES, CONDITIONS, task_specs
from runner_core import digest

HERE = Path(__file__).resolve().parent
PARENT = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_extended_20261113')
RUN = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments/'
           'spatial_2gpu_patience10_20261110_foreground_retry1/b_joint_s12_s3/joint_s12')
DEFAULT = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_joint_b_20261115')
MODEL_ID = 'joint_s12_b103'
EXPECTED_B_CHECKPOINT_SHA256 = '10f0056102d10007a552e049f50b7c3e38a5fe8915b7d8ab296e3b582fc31413'
WORKERS = ('data.py', 'encoder.py', 'extract.py', 'metrics.py', 'retrieval.py', 'train_probe.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-suite', type=Path, default=PARENT)
    parser.add_argument('--run-root', type=Path, default=RUN)
    parser.add_argument('--outdir', type=Path, default=DEFAULT)
    args = parser.parse_args()
    parent, run, destination = (p.resolve() for p in (args.parent_suite, args.run_root, args.outdir))
    if destination.exists():
        raise FileExistsError(f'Preserve existing prepared suite: {destination}')
    original = json.loads((parent / 'suite.json').read_text())
    parent_done = json.loads((parent / 'run/completion.json').read_text())
    if parent_done.get('completed') is not True:
        raise ValueError('Reference downstream suite has not completed')
    for relative, expected in original['source_sha256'].items():
        if digest(parent / 'source' / relative) != expected:
            raise ValueError(f'Reference source changed: {relative}')
    for name in WORKERS:
        if digest(HERE / name) != original['source_sha256'][name]:
            raise ValueError(f'Scientific worker differs from the completed reference: {name}')
    for name, expected in parent_done['results_sha256'].items():
        if digest(parent / 'run' / name) != expected:
            raise ValueError(f'Reference result changed: {name}')
    receipt = json.loads((run / 'completion.json').read_text())
    lineage = json.loads((run / 'lineage.json').read_text())
    if (receipt.get('status') != 'completed' or receipt.get('next_batch') != 0
            or receipt.get('full_epochs_completed') != 103 or receipt.get('model_stage') != 'dual_ca'
            or lineage.get('initialization') != 'random_joint_s12'):
        raise ValueError('Expected the completed 103-epoch random-root main B joint S1+S2 run')
    checkpoint = run / 'best.pt'
    before = digest(checkpoint)
    if before != EXPECTED_B_CHECKPOINT_SHA256:
        raise ValueError('Main B best checkpoint differs from its frozen S3 teacher receipt')
    torch.set_num_threads(2)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if digest(checkpoint) != before:
        raise RuntimeError('Source checkpoint changed during export')
    if payload['config']['seed'] != 44 or not math.isclose(
            payload['best_val'], receipt['best_val_mse'], rel_tol=0, abs_tol=1e-12):
        raise ValueError('Selected checkpoint does not match the pretraining validation best')
    state = {k: v.detach().cpu().clone() for k, v in payload['model'].items()
             if k in ('pos_embedding', 'cls_token') or k.startswith(('patch_to_emb.', 'encoder.'))}
    encoder = FrozenEncoder(payload['config']['model'], state)
    if any(not torch.isfinite(value).all() for value in encoder.state_dict().values()):
        raise ValueError('Encoder contains non-finite parameters')
    destination.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.preparing-', dir=destination.parent))
    shutil.copytree(HERE, out / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('launch_4gpu.sh', 'README_ZH.md'):
        shutil.copy2(HERE / name, out / name)
    (out / 'checkpoints').mkdir()
    exported = out / 'checkpoints' / f'{MODEL_ID}.pt'
    torch.save(dict(model_config=payload['config']['model'], state_dict=state,
                    original_checkpoint_sha256=before, model_id=MODEL_ID), exported)
    restored = FrozenEncoder.load(exported)
    if any(not torch.equal(value, restored.state_dict()[name]) for name, value in encoder.state_dict().items()):
        raise ValueError('Exported encoder tensors differ from main B')
    model = dict(id=MODEL_ID, inventory_id=None, label='主套件 B：S1+S2 联合，103轮早停',
        comparison_group='available_checkpoints', cumulative_pretraining_budget_epochs=103,
        checkpoint=str(exported.relative_to(out)), checkpoint_sha256=digest(exported),
        original_checkpoint=str(checkpoint), original_checkpoint_sha256=before,
        original_step=payload['step'], original_epoch=payload['epoch'], completion=receipt,
        pretraining_seed=44, initialization_lineage=lineage, parent_stage_completion=None,
        checkpoint_selection='original reconstruction validation-selected best')
    manifest = dict(format_version=2, prepared_only=True, gpu_training_started=False,
        prepared_at=datetime.now(timezone.utc).isoformat(), parent_suite=str(parent),
        parent_suite_sha256=digest(parent / 'suite.json'),
        reference_results=str(parent / 'run/results_summary.json'),
        reference_results_sha256=digest(parent / 'run/results_summary.json'),
        reference_completion_sha256=digest(parent / 'run/completion.json'),
        data_root=original['data_root'], data_hashes=original['data_hashes'], models=[model],
        selected_inventory_ids=[], selected_model_ids=[MODEL_ID], tasks=original['tasks'],
        recipes=original['recipes'], conditions=original['conditions'], seeds=original['seeds'],
        epochs=original['epochs'], patience=original['patience'], train_shards=4,
        learning_rates=original['learning_rates'], probe_batch_size=original['probe_batch_size'],
        preferred_gpu_count=4, preferred_launcher='launch_4gpu.sh', encoder_frozen=True,
        reconstruction_loss_ablation=False,
        landmark_initialization=original['landmark_initialization'],
        train_mask_protocol=original['train_mask_protocol'],
        feature_protocol='frozen encoder, mean patch features for attributes; 4x4 spatial pooled patches for landmarks',
        test_policy='All 36 heads selected using clean validation before test extraction, evaluation or retrieval',
        scope='Main B joint S1+S2 frozen encoder; same downstream protocol as the completed extended suite. '
              'Available checkpoint comparison with unequal pretraining budgets. '
              '40 attributes, 5 landmarks, same-image occlusion retrieval. Pretraining seed44 only.',
        scientific_workers_match_parent={name: digest(HERE / name) for name in WORKERS},
        source_sha256={str(p.relative_to(out / 'source')): digest(p)
                       for p in sorted((out / 'source').rglob('*')) if p.is_file()},
        entrypoint_sha256={'launch_4gpu.sh': digest(out / 'launch_4gpu.sh')})
    if manifest['recipes'] != RECIPES or manifest['conditions'] != CONDITIONS:
        raise ValueError('Reference experiment protocol differs from the runtime')
    phases = task_specs(manifest, destination, Path(manifest['data_root']), destination / 'run')
    counts = {key: len(jobs) for key, jobs in phases.items()}
    expected = dict(features_train_val=13, features_merge=3, fit=36, features_test=5, evaluate=180, retrieval=4)
    if counts != expected:
        raise ValueError(f'Unexpected single-model experiment grid: {counts}')
    manifest['expected_jobs'] = counts
    (out / 'suite.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    (out / 'export_verification.json').write_text(json.dumps(dict(
        verified_at=datetime.now(timezone.utc).isoformat(), model_id=MODEL_ID,
        source_checkpoint=str(checkpoint), source_checkpoint_sha256=before,
        selected_step=payload['step'], selected_epoch_zero_based=payload['epoch'],
        selected_reconstruction_mse=receipt['best_val_mse'],
        exported_checkpoint=str(destination / exported.relative_to(out)), exported_sha256=digest(exported),
        encoder_tensor_count=len(state), exact_encoder_tensor_match=True, gpu_training_started=False,
        requested_gpus=4, expected_jobs=counts,
        parent_scientific_workers_unchanged=True), indent=2, ensure_ascii=False) + '\n')
    os.rename(out, destination)
    print(f'Prepared only: bash {destination}/launch_4gpu.sh', flush=True)


if __name__ == '__main__':
    main()

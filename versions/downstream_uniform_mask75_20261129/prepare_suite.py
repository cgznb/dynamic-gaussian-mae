#!/usr/bin/env python3
"""Prepare three Uniform frozen-encoder probes without launching GPU work."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import hashlib
import json
import shutil
import sys

HERE = Path(__file__).resolve().parent
REFERENCE = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_camera_six_downstream_20261125/probes_mask75_v1')
EXPERIMENTS = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments')
DESTINATION = REFERENCE.parent.parent / 'gmae_uniform_three_mask75_downstream_20261129'
MODELS = [
    ('uniform_dynamic_countcost0_best89', 'Uniform Dynamic (count_cost=0)',
     'uniform_allocation_b_20261121_retry3_local_1gpu_resume_20261125/dynamic_uniform_countcost0/joint_s12', 89, 99, None),
    ('uniform_fixed512_best112', 'Uniform Fixed512',
     'uniform_allocation_b_20261121_retry3_local_1gpu_resume_20261125/fixed512_uniform/joint_s12', 112, 122, 512),
    ('uniform_fixed1024_best75', 'Uniform Fixed1024',
     'uniform_allocation_b_20261121_2gpu_3tasks_retry3/fixed1024_uniform/joint_s12', 75, 85, 1024),
]
SCIENTIFIC = ('data.py', 'encoder.py', 'extract.py', 'extract_fixed.py', 'train_probe.py', 'metrics.py', 'retrieval.py')


def now():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=DESTINATION)
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists():
        raise FileExistsError(f'Refusing to overwrite an existing suite: {dest}')
    import torch
    torch.set_num_threads(2)
    reference = read(REFERENCE / 'suite.json')
    assert read(REFERENCE / 'run/completion.json')['completed'] is True
    for name in SCIENTIFIC:
        assert sha(REFERENCE / 'source' / name) == reference['source_sha256'][name]
    keys = ('data_root', 'data_hashes', 'tasks', 'readouts_by_task', 'retrieval_readouts',
            'seeds', 'epochs', 'patience', 'head', 'hidden_dim', 'dropout', 'probe_batch_size',
            'encoder_batch_size', 'workers', 'weight_decay', 'learning_rates', 'encoder_frozen',
            'mask_ratio', 'conditions', 'validation_mask_seed', 'test_query_mask_seed',
            'test_gallery_mask_seed', 'selection_condition', 'train_mask_seed',
            'train_mask_resampled_each_epoch', 'train_feature_policy', 'train_mask_protocol',
            'head_initialization', 'readout_dimensions')
    manifest = {key: copy.deepcopy(reference[key]) for key in keys}
    manifest.update(format_version=1, prepared_at=now(), allowed_gpu_counts=[1], execution_gpu_count=1,
        preferred_launcher='launch_1gpu.sh', expected_jobs=dict(features_train_val=6, fit=63, features_test=6, evaluate=63, retrieval=9),
        models=[], fixed_caches={},
        scope='Three completed Uniform allocation seed44 checkpoints, validation-best epochs 89/112/75. Frozen common encoder, fixed mask75 train/validation/test, fresh MLP heads and full training labels. Same-image independent-mask retrieval. Unequal pretraining durations and reused official test set; SD describes downstream head seeds only.',
        protocol_reference=dict(path=str(REFERENCE), suite_sha256=sha(REFERENCE/'suite.json'), completion_sha256=sha(REFERENCE/'run/completion.json')),
        test_policy='All 63 MLP heads selected on mask75 official validation before test extraction and retrieval.',
        change_authorization='User requested downstream evaluation of the three completed Uniform runs on 2026-11-29.',
        scientific_workers_match_reference={name: sha(REFERENCE/'source'/name) for name in SCIENTIFIC})
    dest.mkdir(parents=True)
    shutil.copytree(REFERENCE / 'source', dest / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    source = dest / 'source/run_fixed.py'
    code = source.read_text()
    replacements = [
        ('Six frozen camera encoders, fixed mask75 caches, and 126 fresh MLP heads.', 'Three frozen Uniform encoders, fixed mask75 caches, and 63 fresh MLP heads.'),
        ("MODEL_IDS = ['fixed_200', 'camera_head_200', 'camera_token_200', 'fixed_300', 'camera_head_300', 'camera_token_300']", 'MODEL_IDS = ' + repr([m[0] for m in MODELS])),
        ('features_train_val=12, fit=126, features_test=12, evaluate=126, retrieval=18', 'features_train_val=6, fit=63, features_test=6, evaluate=63, retrieval=9'),
        ('all six can progress', 'all three can progress'),
        ('for model in range(6)', 'for model in range(len(MODEL_IDS))'),
        ('Expected the same six frozen camera encoder snapshots', 'Expected the same three frozen Uniform encoder snapshots'),
        ('All 126 heads', 'All 63 heads'), ('expected_head_count=126', 'expected_head_count=63'),
        ("result['selected_head_count'] != 126 or len(result['model_identities']) != 6", "result['selected_head_count'] != 63 or len(result['model_identities']) != 3"),
        ('trained_heads=126, evaluations=126, retrievals=18', 'trained_heads=63, evaluations=63, retrievals=9'),
    ]
    for old, new in replacements:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    source.write_text(code)
    (dest/'checkpoints').mkdir()
    for model_id, label, rel, epoch, final_epoch, fixed in MODELS:
        root = EXPERIMENTS / rel
        cp = root / 'best.pt'
        original_sha = sha(cp)
        payload = torch.load(cp, map_location='cpu', weights_only=False)
        config, completion = payload['config'], read(root/'completion.json')
        assert payload['epoch'] == epoch and payload['next_batch'] == 0
        assert completion['status'] == 'completed' and completion['full_epochs_completed'] == final_epoch
        assert completion['early_stopping']['best_epoch'] == epoch and completion['test_used'] is False
        assert config['allocation_mode'] == 'uniform' and config['fixed_gaussians'] == fixed
        assert config['count_cost'] == 0 and config['seed'] == 44
        assert abs(payload['best_val'] - completion['best_val_mse']) < 1e-12
        target = dest/'checkpoints'/f'{model_id}.pt'
        shutil.copyfile(cp, target)
        assert sha(target) == original_sha == sha(cp)
        provenance = dest/'provenance'/model_id
        provenance.mkdir(parents=True)
        for name in ('config.json', 'lineage.json', 'completion.json', 'manifest.json', 'validation_filenames.json'):
            shutil.copyfile(root/name, provenance/name)
        write(provenance/'selected_checkpoint.json', dict(original_checkpoint=str(cp), original_checkpoint_sha256=original_sha,
            copied_checkpoint_sha256=sha(target), epoch=payload['epoch'], step=payload['step'], best_val=payload['best_val'],
            last_validation=payload['last_validation'], selection='completed training validation-best full_image_mse',
            source_sha256=config['source_sha256'], encoder_endpoint='common encoder transformer output, before enc_to_dec',
            checkpoint_format='original full spatial checkpoint copied byte-for-byte; no Camera conversion'))
        manifest['models'].append(dict(id=model_id, label=label, checkpoint=str(target.relative_to(dest)),
            checkpoint_sha256=original_sha, original_checkpoint=str(cp), original_checkpoint_sha256=original_sha,
            original_epoch=epoch, original_step=payload['step'], selected_checkpoint_cumulative_epochs=epoch,
            cumulative_pretraining_budget_epochs=200, full_epochs_completed=final_epoch,
            pretraining_completed=True, pretraining_seed=44, pretraining_state_at_capture='completed',
            selected_reconstruction_mse=payload['best_val'], allocation_mode='uniform', fixed_gaussians=fixed,
            max_gaussians=config['max_gaussians'], count_cost=config['count_cost'], model_stage=config['model_stage'],
            variant=payload['variant'], initialization_lineage=read(root/'lineage.json'),
            checkpoint_selection='Completed training validation-best full_image_mse; downstream test unused for selection'))
        manifest['fixed_caches'][model_id] = {split:dict(directory=str(dest/'run/features'/model_id/f'{split}_mask75'),read_only_after_extraction=True)
                                             for split in ('train','val')}
        del payload
    for name in ('suite.json', 'run/completion.json'):
        shutil.copyfile(REFERENCE/name, dest/'provenance'/('reference_'+Path(name).name))
    for name in ('launch_1gpu.sh', 'entrypoint.py', 'verify_preparation.py', 'README_ZH.md'):
        shutil.copyfile(HERE/name, dest/name)
    (dest/'launch_1gpu.sh').chmod(0o755)
    manifest['selected_model_ids'] = [m[0] for m in MODELS]
    manifest['provenance_sha256'] = {str(p.relative_to(dest/'provenance')):sha(p) for p in sorted((dest/'provenance').rglob('*')) if p.is_file()}
    manifest['source_sha256'] = {str(p.relative_to(dest/'source')):sha(p) for p in sorted((dest/'source').rglob('*.py'))}
    manifest['entrypoint_sha256'] = {name:sha(dest/name) for name in ('launch_1gpu.sh','entrypoint.py','verify_preparation.py')}
    write(dest/'suite.json', manifest)
    write(dest/'preparation.json', dict(completed=True, prepared_at=now(), suite_sha256=sha(dest/'suite.json'),
        training_launched=False, original_checkpoints_copied_exactly=True, scientific_workers_unchanged=True,
        modified_orchestration=['run_fixed.py: model identities, 3-model interleaving, job counts, validation gate, completion counts'],
        models=3, expected_jobs=manifest['expected_jobs']))
    print(json.dumps(dict(prepared=str(dest), models=manifest['selected_model_ids'], launched=False), ensure_ascii=False))


if __name__ == '__main__':
    main()

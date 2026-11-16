#!/usr/bin/env python3
"""Export completed encoders into an isolated, portable downstream suite."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import torch

HERE = Path(__file__).resolve().parent
STORAGE = Path('/projects/xts0030/public/cxx/gaussian_mae')
DEFAULT_SUITE = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_celeba_20261112')
RUNS = [
    ('baseline200', '编号3：原版 GMAE 200轮', 'available_checkpoints', 200,
     'experiments/paper_recipe_200ep_20261107/baseline_200ep_seed44_b32'),
    ('spatial_s1_140', '编号11：空间 S1 累计140轮（正式早停）', 'available_checkpoints', 140,
     'experiments/spatial_2gpu_patience10_20261110_foreground_retry1/a_s1_continue_s2_s3/s1_continue'),
    ('spatial_s2_100', '编号10：空间 S2（S1 50＋S2 50轮预算）', 'available_checkpoints', 100,
     'experiments/spatial_scratch_gpu0_20261109T092815/s2'),
]
INVENTORY_IDS = {'baseline200': 3, 'spatial_s1_140': 11, 'spatial_s2_100': 10}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=DEFAULT_SUITE)
    parser.add_argument('--data-root', type=Path, default=STORAGE / 'celeba')
    args = parser.parse_args()
    destination = args.outdir.resolve()
    if destination.exists():
        raise FileExistsError(f'Preserve existing suite: {destination}')
    from data import load_metadata
    metadata = load_metadata(args.data_root)
    torch.set_num_threads(2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.preparing-', dir=destination.parent))
    source = out / 'source'
    shutil.copytree(HERE, source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('launch_4gpu.sh', 'launch_8gpu.sh', 'setup_env.sh', 'README_ZH.md'):
        shutil.copy2(HERE / name, out / name)
    (out / 'checkpoints').mkdir()
    models = []
    from encoder import FrozenEncoder
    for key, label, group, epochs, relative in RUNS:
        run = STORAGE / relative
        receipt = json.loads((run / 'completion.json').read_text())
        if receipt['status'] != 'completed' or receipt.get('next_batch', 0) != 0:
            raise ValueError(f'Run is not complete: {run}')
        checkpoint = run / 'best.pt'
        before = sha256(checkpoint)
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if sha256(checkpoint) != before:
            raise RuntimeError(f'Checkpoint changed during export: {checkpoint}')
        model_config = payload['config']['model']
        if payload['config']['seed'] != 44:
            raise ValueError(f'Unexpected pretraining seed: {key}')
        lineage = json.loads((run / 'lineage.json').read_text()) if (run / 'lineage.json').exists() else None
        parent_receipt = None
        expected_epochs = epochs
        if key == 'spatial_s2_100':
            parent_receipt = json.loads((run.parent / 's1/completion.json').read_text())
            if parent_receipt['status'] != 'completed' or parent_receipt['full_epochs_completed'] != 50:
                raise ValueError('S2 parent S1 did not complete its 50-round budget')
            if not lineage or sha256(Path(lineage['parent_checkpoint'])) != lineage['parent_checkpoint_sha256']:
                raise ValueError('S2 transfer parent hash differs from lineage')
            expected_epochs -= parent_receipt['full_epochs_completed']
        elif key == 'spatial_s1_140':
            parent = STORAGE / 'experiments/spatial_s1_fixedlr1e4_20261109T121013114775955Z'
            parent_receipt = json.loads((parent / 'completion.json').read_text())
            if parent_receipt['status'] != 'completed' or parent_receipt['full_epochs_completed'] != 50:
                raise ValueError('S1 continuation parent did not complete its 50-round budget')
            if (not lineage or lineage.get('initialization') != 'completed_fixed_lr_continuation'
                    or lineage.get('starting_epoch') != 50 or lineage.get('previous_epochs') != 50):
                raise ValueError('S1 continuation lineage does not match the selected 50+90-round model')
            if sha256(Path(lineage['parent_checkpoint'])) != lineage['parent_checkpoint_sha256']:
                raise ValueError('S1 continuation parent hash differs from lineage')
            if not receipt.get('early_stopped') or receipt.get('termination_reason') != 'early_stopping':
                raise ValueError('Selected S1 must have a formal early-stopping completion receipt')
        if receipt['full_epochs_completed'] != expected_epochs:
            raise ValueError(f'Unexpected completed stage budget: {key}')
        state = {k: v.detach().cpu().clone() for k, v in payload['model'].items()
                 if k in ('pos_embedding', 'cls_token') or k.startswith(('patch_to_emb.', 'encoder.'))}
        model = FrozenEncoder(model_config, state)
        del model
        target = out / 'checkpoints' / f'{key}.pt'
        torch.save(dict(model_config=model_config, state_dict=state,
                        original_checkpoint_sha256=before, model_id=key), target)
        models.append(dict(id=key, inventory_id=INVENTORY_IDS[key], label=label, comparison_group=group,
            cumulative_pretraining_budget_epochs=epochs, checkpoint=str(target.relative_to(out)),
            checkpoint_sha256=sha256(target), original_checkpoint=str(checkpoint),
            original_checkpoint_sha256=before, original_step=payload.get('step'),
            completion=receipt, pretraining_seed=payload['config']['seed'],
            initialization_lineage=lineage, parent_stage_completion=parent_receipt,
            checkpoint_selection='original reconstruction validation-selected best'))
        print(f'Exported {key}: {target.stat().st_size:,} bytes', flush=True)
        del payload, state
    manifest = dict(format_version=1, prepared_only=True, gpu_training_started=False,
        data_root=str(args.data_root.resolve()), data_hashes=metadata['hashes'],
        tasks=['attributes', 'landmarks'], fractions=[1.0, 0.1], seeds=[17, 44, 203],
        conditions=['clean', 'mask50', 'mask75'], models=models,
        feature_protocol='frozen encoder, mean patch features for attributes; 4x4 spatial pooled patches for landmarks',
        scope='CelebA encoder representation comparison; no decoder/controller performance claim',
        selected_inventory_ids=[INVENTORY_IDS[entry[0]] for entry in RUNS],
        preferred_launcher='launch_8gpu.sh', preferred_gpu_count=8,
        test_policy=f'All {len(models) * 2 * 2 * 3} heads selected using clean validation before any test extraction/evaluation',
        entrypoint_sha256={name: sha256(out / name) for name in ('launch_4gpu.sh', 'launch_8gpu.sh', 'setup_env.sh')},
        source_sha256={str(p.relative_to(source)): sha256(p) for p in sorted(source.rglob('*'))
                       if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'})
    (out / 'suite.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    os.rename(out, destination)
    print(f'Prepared, not launched: bash {destination}/launch_8gpu.sh', flush=True)


if __name__ == '__main__':
    main()

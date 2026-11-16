#!/usr/bin/env python3
"""Seal readout controls using completed suites' immutable encoder exports."""
import argparse
import copy
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch
from data import CelebADataset
from encoder import FrozenEncoder, make_visible_mask
from runner import RECIPES, CONDITIONS, READOUTS, task_specs
from runner_core import digest

HERE = Path(__file__).resolve().parent
TASKS = Path('/projects/xts0030/public/cxx/planned_tasks')
DEFAULT = TASKS / 'gmae_downstream_readouts_20261115'
PARENTS = {'baseline200': TASKS / 'gmae_downstream_extended_20261113',
           'joint_s12_b103': TASKS / 'gmae_downstream_joint_b_20261115',
           'countcost0_b_snapshot': TASKS / 'gmae_downstream_joint_b_20261115'}
STEPS = {'baseline200': 977000, 'joint_s12_b103': 469000, 'countcost0_b_snapshot': 280000}
EXPECTED = dict(features_train_val=15, features_merge=3, fit=126,
                features_test=15, evaluate=630, retrieval=36)


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=DEFAULT)
    destination = parser.parse_args().outdir.resolve()
    if destination.exists():
        raise FileExistsError(f'Preserve existing prepared suite: {destination}')
    torch.set_num_threads(2)
    parents = {}
    for parent in sorted(set(PARENTS.values())):
        spec, done = read(parent / 'suite.json'), read(parent / 'run/completion.json')
        if done.get('completed') is not True or done.get('test_used_for_selection') is not False:
            raise ValueError(f'Reference suite is not completed: {parent}')
        for relative, expected in spec['source_sha256'].items():
            if digest(parent / 'source' / relative) != expected:
                raise ValueError(f'Reference source changed: {parent}/{relative}')
        for name, expected in done['results_sha256'].items():
            if digest(parent / 'run' / name) != expected:
                raise ValueError(f'Reference result changed: {parent}/{name}')
        parents[parent] = spec
    reference = parents[PARENTS['baseline200']]
    if any(spec['data_hashes'] != reference['data_hashes'] for spec in parents.values()):
        raise ValueError('Reference dataset/annotation hashes differ')
    destination.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.preparing-', dir=destination.parent))
    shutil.copytree(HERE, out / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('launch_4gpu.sh', 'launch_2gpu.sh', 'README_ZH.md'):
        shutil.copy2(HERE / name, out / name)
    (out / 'checkpoints').mkdir()
    models, checks = [], []
    for model_id, parent in PARENTS.items():
        original = next(m for m in parents[parent]['models'] if m['id'] == model_id)
        if original['original_step'] != STEPS[model_id]:
            raise ValueError(f'Unexpected frozen checkpoint step: {model_id}')
        source = parent / original['checkpoint']
        if digest(source) != original['checkpoint_sha256']:
            raise ValueError(f'Frozen encoder changed: {source}')
        copied = out / 'checkpoints' / f'{model_id}.pt'
        shutil.copy2(source, copied)
        if digest(copied) != original['checkpoint_sha256']:
            raise ValueError('Copied encoder differs')
        encoder = FrozenEncoder.load(copied)
        module_spec = importlib.util.spec_from_file_location('parent_encoder_' + model_id,
                                                            parent / 'source/encoder.py')
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        old = module.FrozenEncoder.load(source)
        if set(old.state_dict()) != set(encoder.state_dict()):
            raise ValueError('Encoder tensor set differs')
        for key, value in old.state_dict().items():
            if not torch.equal(value, encoder.state_dict()[key]):
                raise ValueError(f'Encoder tensor changed: {key}')
        image, filename = CelebADataset(reference['data_root'], ['000001.jpg'])[0]
        conditions = {}
        with torch.inference_mode():
            for condition in ('clean', 'mask75', 'mask90'):
                mask = make_visible_mask([filename], condition, 1044, encoder.num_patches)
                previous, current = old(image[None], mask), encoder(image[None], mask)
                for feature in ('global', 'spatial', 'cls_features'):
                    if not torch.equal(previous[feature], current[feature]):
                        raise ValueError(f'Parent feature changed: {model_id}/{condition}/{feature}')
                if not torch.equal(current['mean_cls'], torch.cat((current['global'], current['cls']), 1)):
                    raise ValueError('Concatenation order is incorrect')
                conditions[condition] = dict(parent_mean_spatial_cls_exact=True, concat_exact=True)
        model = copy.deepcopy(original)
        model.update(checkpoint=str(copied.relative_to(out)), checkpoint_sha256=digest(copied),
                     reference_suite=str(parent), reference_suite_sha256=digest(parent / 'suite.json'),
                     reference_encoder=str(source), reference_encoder_sha256=digest(source))
        models.append(model)
        checks.append(dict(model=model_id, selected_step=original['original_step'],
                           encoder_tensor_count=len(encoder.state_dict()), exact_tensor_match=True,
                           conditions=conditions, checkpoint_sha256=digest(copied)))
        del old, encoder
    manifest = dict(format_version=3, prepared_only=True, gpu_training_started=False,
        prepared_at=datetime.now(timezone.utc).isoformat(), models=models,
        selected_inventory_ids=[], selected_model_ids=list(PARENTS),
        reference_suites=[dict(path=str(parent), suite_sha256=digest(parent / 'suite.json'),
                              results_sha256=digest(parent / 'run/results_summary.json'))
                          for parent in sorted(parents)],
        data_root=reference['data_root'], data_hashes=reference['data_hashes'],
        tasks=['attributes', 'landmarks'], recipes=RECIPES, conditions=CONDITIONS,
        readouts_by_task=dict(attributes=READOUTS, landmarks=READOUTS + ['spatial']),
        readout_dimensions=dict(mean=384, cls=384, mean_cls=768, spatial=6144),
        concatenation_order=['patch_mean', 'cls'], retrieval_readouts=READOUTS,
        seeds=[17, 44, 203], epochs=200, patience=30, train_shards=4,
        learning_rates=reference['learning_rates'], probe_batch_size=1024,
        preferred_gpu_count=4, allowed_gpu_counts=[2, 4], preferred_launcher='launch_4gpu.sh',
        encoder_frozen=True, reconstruction_loss_ablation=False,
        landmark_initialization=reference['landmark_initialization'],
        train_mask_protocol=reference['train_mask_protocol'],
        feature_protocol='One encoder forward yields mean, CLS, mean-then-CLS, spatial4x4; all saved FP16 from FP32 inference.',
        test_policy='All 126 heads selected on clean official validation before test extraction; report all readouts.',
        readout_selection_policy='No test-based readout selection; per-head early stopping uses clean validation only.',
        scope='Fixed weights: original step977000, B step469000, countcost0 B step280000. '
              'Full-label clean training; mean/CLS/concat attributes and landmarks plus spatial4x4 landmark controls. '
              'Five test masking conditions and same-image retrieval. Only probe heads train. '
              'Unequal pretraining budgets; seed44 only. Concatenation doubles input width and changes head capacity.',
        source_sha256={str(p.relative_to(out / 'source')): digest(p)
                       for p in sorted((out / 'source').rglob('*')) if p.is_file()},
        entrypoint_sha256={name: digest(out / name) for name in ('launch_4gpu.sh', 'launch_2gpu.sh')})
    phases = task_specs(manifest, destination, Path(manifest['data_root']), destination / 'run')
    counts = {key: len(jobs) for key, jobs in phases.items()}
    if counts != EXPECTED:
        raise ValueError(f'Unexpected matrix: {counts}')
    all_jobs = [job for jobs in phases.values() for job in jobs]
    if len({job['id'] for job in all_jobs}) != len(all_jobs) or len({job['receipt'] for job in all_jobs}) != len(all_jobs):
        raise ValueError('Overlapping job/artifact namespaces')
    manifest['expected_jobs'] = counts
    (out / 'suite.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    (out / 'export_verification.json').write_text(json.dumps(dict(
        verified_at=datetime.now(timezone.utc).isoformat(), gpu_training_started=False,
        original_runs_modified=False, frozen_checkpoints_reused=True, models=checks,
        cpu_comparison_training_image="000001.jpg",
        allowed_gpu_counts=[2, 4], expected_jobs=counts), indent=2, ensure_ascii=False) + '\n')
    os.rename(out, destination)
    print(f'Prepared only: bash {destination}/launch_4gpu.sh', flush=True)


if __name__ == '__main__':
    main()

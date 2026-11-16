#!/usr/bin/env python3
"""Read completed results and cached validation features; never train a model."""
import os

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'gap_analysis'
BASE = OUT.parent
TASKS = Path('/projects/xts0030/public/cxx/planned_tasks')
MODELS = ['baseline200', 'joint_s12_b103', 'countcost0_b_snapshot']
ROOTS = dict(zip(MODELS, [TASKS / 'gmae_downstream_extended_20261113',
                         TASKS / 'gmae_downstream_joint_b_20261115',
                         TASKS / 'gmae_downstream_joint_b_20261115']))
LABELS = ['Original GMAE', 'Main B', 'Count cost = 0 B']
COLORS = ['#334155', '#2879b9', '#d27631']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    provenance, pretraining, spectra, curves, head_checks, groups = {}, [], [], {}, [], {}
    names_reference = None
    for model in MODELS:
        root = ROOTS[model]
        suite = read(root / 'suite.json')
        completion = read(root / 'run/completion.json')
        assert completion['completed'] and completion['test_used_for_selection'] is False
        for rel, expected in completion['results_sha256'].items():
            assert sha(root / 'run' / rel) == expected
        spec = next(m for m in suite['models'] if m['id'] == model)
        summary = read(root / 'run/results_summary.json')
        for g in summary['groups']:
            if g['model'] == model:
                groups[model, g['task'], g['recipe'], g['condition']] = g['metrics']
        source_run = Path(spec['original_checkpoint']).parent
        config = read(source_run / 'config.json')
        manifest = read(source_run / 'manifest.json')
        with (source_run / 'metrics.csv').open() as stream:
            validation_rows = [r for r in csv.DictReader(stream) if r.get('val_mse')]
        selected = next(r for r in validation_rows if int(r['step']) == spec['original_step'])
        selected_mse = (spec.get('selected_reconstruction_mse') or spec['completion']['best_val_mse'])
        assert abs(float(selected['val_mse']) - selected_mse) < 1e-12
        pretraining.append(dict(model=model, selected_step=spec['original_step'],
            selected_epoch_index=int(selected['epoch']),
            data_passes=spec['original_step'] / config['steps_per_epoch'],
            selected_reconstruction_mse=selected_mse,
            lr_at_selection=float(selected['learning_rate']),
            peak_lr=config['lr'], minimum_lr=config['min_lr'], warmup_epochs=config['warmup_epochs'],
            gaussian_count=float(selected.get('val_generated_count_mean') or 512),
            count_cost=config.get('count_cost'),
            pretraining_validation_images=manifest['val_count'],
            pretraining_validation_names_hash=manifest['val_names_sha256']))
        # The ongoing countcost0 run may have newer rows. Freeze this analysis at
        # the exact checkpoint already used by the completed downstream suite.
        curves[model] = [(int(r['step']), float(r['val_mse'])) for r in validation_rows
                         if int(r['step']) <= spec['original_step']]
        for path in [root / 'suite.json', root / 'run/results_summary.json',
                     source_run / 'config.json', source_run / 'manifest.json']:
            provenance[str(path)] = sha(path)
        cache = root / 'run/features' / model / 'val_clean'
        receipt = read(cache / 'completion.json')
        assert receipt['completed'] and receipt['count'] == 19867
        for name in ['global.npy', 'names.json']:
            assert sha(cache / name) == receipt['files'][name]['sha256']
            provenance[str(cache / name)] = receipt['files'][name]['sha256']
        names = read(cache / 'names.json')
        if names_reference is None:
            names_reference = names
        assert names == names_reference
        values = np.asarray(np.load(cache / 'global.npy', mmap_mode='r'), dtype=np.float64)
        assert values.shape == (19867, 384) and np.isfinite(values).all()
        centered = values - values.mean(0)
        cov = centered.T @ centered / (len(values) - 1)
        variances = np.diag(cov)
        eigenvalues = np.maximum(np.linalg.eigvalsh(cov), 0)
        fractions = eigenvalues / eigenvalues.sum()
        positive = fractions[fractions > 0]
        corr = cov / np.sqrt(np.outer(variances, variances)).clip(1e-30)
        corr_eigen = np.maximum(np.linalg.eigvalsh(corr), 0)
        corr_p = corr_eigen / corr_eigen.sum()
        corr_positive = corr_p[corr_p > 0]
        spectra.append(dict(model=model, samples=len(values), dimensions=384,
            centered_variance_sum=float(np.trace(cov)),
            minimum_channel_std=float(np.sqrt(variances).min()),
            near_constant_channels=int((np.sqrt(variances) < 1e-6).sum()),
            covariance_entropy_effective_rank=float(np.exp(-np.sum(positive * np.log(positive)))),
            covariance_participation_ratio=float(1 / np.sum(fractions ** 2)),
            covariance_top1_fraction=float(fractions[-1]),
            correlation_entropy_effective_rank=float(np.exp(-np.sum(corr_positive * np.log(corr_positive)))),
            note='Descriptive full-validation patch-mean spectrum; not a semantic-quality or causal test.'))
        for task in ['attributes', 'landmarks']:
            for recipe in ['linear_clean100', 'mlp_clean100']:
                for seed in [17, 44, 203]:
                    p = root / 'run/probes' / f'{model}_{task}_{recipe}_seed{seed}'
                    history = read(p / 'history.json')
                    higher = task == 'attributes'
                    best = max if higher else min
                    final_best = best(float(r['selection_value']) for r in history)
                    early = [r for r in history if int(r['epoch']) <= 149]
                    early_best = best(float(r['selection_value']) for r in early)
                    head_checks.append(dict(model=model, task=task, recipe=recipe, seed=seed,
                        epochs_run=len(history), selected_epoch_index=next(
                            int(r['epoch']) for r in history if float(r['selection_value']) == final_best),
                        validation_best=final_best,
                        validation_improvement_after_epoch150_pp=100 * (final_best-early_best) * (1 if higher else -1),
                        last_train_loss=history[-1]['train_loss']))

    attribute_rows = list(csv.DictReader((BASE / 'per_attribute_clean.csv').open()))
    metric_file = ROOTS[MODELS[0]] / 'run/evaluations/baseline200_attributes_linear_clean100_seed44/clean/metrics.json'
    prevalence = {r['attribute']: r['prevalence'] for r in read(metric_file)['per_attribute']}
    for row in attribute_rows:
        row['test_prevalence_pct'] = 100 * prevalence[row['attribute']]
    write_csv('per_attribute_with_prevalence.csv', attribute_rows)
    write_csv('pretraining_comparison.csv', pretraining)
    write_csv('validation_feature_spectrum.csv', spectra)
    write_csv('head_convergence.csv', head_checks)
    matched_pretraining = []
    for steps in [280000, 469000, 977000]:
        for model in MODELS:
            available = [(step, mse) for step, mse in curves[model] if step <= steps]
            if not available or steps > pretraining[MODELS.index(model)]['selected_step']:
                continue
            best_step, best_mse = min(available, key=lambda x: x[1])
            matched_pretraining.append(dict(model=model, through_step=steps,
                best_available_step=best_step, best_available_mse=best_mse))
    write_csv('reconstruction_at_step_budgets.csv', matched_pretraining)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    linear = [r for r in attribute_rows if r['recipe'] == 'linear_clean100']
    worst = sorted(linear, key=lambda r: float(r['joint_s12_b103_minus_baseline_pp']))[:10]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={'width_ratios': [1.15, 1]})
    y = np.arange(len(worst))
    for i, model in enumerate(MODELS):
        axes[0].barh(y + (i - 1) * .24, [float(r[f'{model}_ap_pct']) for r in worst],
                     height=.23, color=COLORS[i], label=LABELS[i])
    axes[0].set_yticks(y, [r['attribute'].replace('_', ' ') for r in worst])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel('Attribute AP (%) — higher is better')
    axes[0].set_title('Largest Main B deficits on clean test inputs\nLinear probe, full labels, mean of 3 seeds')
    axes[0].legend(loc='lower right', fontsize=9)
    for model, label, color in zip(MODELS, LABELS, COLORS):
        histories = [read(ROOTS[model] / 'run/probes' /
                         f'{model}_attributes_linear_clean100_seed{seed}' / 'history.json')
                     for seed in [17, 44, 203]]
        length = min(len(h) for h in histories)
        val = np.array([[100*r['selection_value'] for r in h[:length]] for h in histories])
        mean, sd = val.mean(0), val.std(0, ddof=1)
        epochs = np.arange(1, length+1)
        axes[1].plot(epochs, mean, label=label, color=color, lw=2)
        axes[1].fill_between(epochs, mean-sd, mean+sd, color=color, alpha=.15)
    axes[1].set_xlabel('Downstream head training epoch')
    axes[1].set_ylabel('Clean validation macro AP (%)')
    axes[1].set_title('Gap persists as the linear heads train\nFrozen encoders; shading: downstream-seed SD')
    axes[1].legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(OUT / f'attribute_gap_and_convergence.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    audit = dict(created_at=datetime.now(timezone.utc).isoformat(),
        scope='Post-hoc analysis of completed downstream results; no new model training or test selection.',
        countcost0_checkpoint_step=280000,
        full_validation_feature_spectra=True, validation_cache_rows=19867,
        matched_validation_names=True, result_and_validation_feature_hashes_verified=True,
        sources=provenance, pretraining=pretraining, feature_spectra=spectra,
        caveats=['Different pretraining budgets and learning-rate schedules.',
                 'Spectral statistics do not measure semantic information or establish causation.',
                 'Only selected patch-pooling readouts were evaluated; CLS and reader features were not.',
                 'No new pretraining, feature extraction, probe fitting, or GPU work.'])
    (OUT / 'analysis.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(pretraining=pretraining, spectra=spectra,
        reconstruction_at_budgets=matched_pretraining, output=str(OUT)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

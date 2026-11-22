"""Compare identical probe settings against verified historical summaries."""
import json
from pathlib import Path


def setting(row):
    task = row['task']
    return (task, row.get('readout', 'mean' if task == 'attributes' else 'spatial'),
            row['head'], row['fraction'], row['train_condition'], row['condition'])


def build_comparison(manifest, output):
    from runner_core import digest, read, write
    output = Path(output)
    reference_rows = {}
    sources = []
    for reference in manifest['reference_suites']:
        root = Path(reference['path'])
        if digest(root / 'suite.json') != reference['suite_sha256']:
            raise ValueError(f'Historical suite changed: {root}')
        if digest(root / 'run/completion.json') != reference['completion_sha256']:
            raise ValueError(f'Historical completion changed: {root}')
        for filename, expected in reference['results_sha256'].items():
            if digest(root / 'run' / filename) != expected:
                raise ValueError(f'Historical result changed: {root}/{filename}')
        summary = read(root / 'run/results_summary.json')
        if summary.get('test_used_for_selection') is not False:
            raise ValueError('Historical result does not confirm validation-only selection')
        sources.append(reference)
        for row in summary['groups']:
            # The later readout suite has prespecified precedence for overlaps.
            reference_rows[(row['model'], setting(row))] = dict(row=row, source=str(root))
    comparisons = []
    for current in read(output / 'results_summary.json')['groups']:
        for (model, key), reference in reference_rows.items():
            if key != setting(current):
                continue
            previous = reference['row']
            if sorted(previous['seeds']) != sorted(current['seeds']):
                raise ValueError('Matched historical comparison has different downstream seeds')
            metrics = {}
            for name, value in current['metrics'].items():
                old = previous['metrics'].get(name)
                if old is not None:
                    metrics[name] = dict(current=value, reference=old,
                                         mean_difference=value['mean'] - old['mean'])
            comparisons.append(dict(model=current['model'], reference_model=model,
                reference_suite=reference['source'], task=key[0], readout=key[1], head=key[2],
                fraction=key[3], train_condition=key[4], condition=key[5],
                seeds=current['seeds'], metrics=metrics))
    write(output / 'comparison_summary.json', dict(comparisons=comparisons, reference_suites=sources,
        units='Native metric units; mean_difference is current minus reference. No significance claim.',
        overlap_policy='Prespecified reference order: readout suite takes precedence over overlapping older settings.',
        scope=manifest['scope'], test_used_for_selection=False))

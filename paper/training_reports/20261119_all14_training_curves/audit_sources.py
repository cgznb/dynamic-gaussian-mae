#!/usr/bin/env python3
"""Independently trace every plotted metric to the byte-preserved source logs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def events(path):
    return [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]


def key(row):
    return row['event'], row['step'], row['logged_at']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    report = args.report
    audit = json.loads((report/'snapshot.json').read_bytes())
    sources = {}
    expected_ids = {r['id'] for r in audit['runs']}
    assert len(expected_ids) == 14
    validation_names = []
    for run in audit['runs']:
        dest = report/'data'/run['id']
        if run['id'] == 'original75to200':
            parts = [(p['label'], dest/'segments'/p['label']) for p in run['segments']]
        else:
            parts = [(run['id'], dest)]
        for label, directory in parts:
            raw = events(directory/'events.jsonl.gz')
            metrics = [r for r in raw if r['event'] in ('train', 'validation')]
            indexed = {key(r): r for r in metrics}
            assert len(indexed) == len(metrics), (label, 'duplicate source event identity')
            sources[label] = indexed
            validation_names.append(json.loads((directory/'validation_filenames.json').read_bytes()))
    assert all(v == validation_names[0] for v in validation_names)
    checked = 0
    details = []
    for run in audit['runs']:
        dest = report/'data'/run['id']
        plotted = events(dest/'plotted_events.jsonl.gz')
        own_keys = set()
        for point in plotted:
            source = sources[point['source_segment']][key(point)]
            original = {k: v for k, v in point.items() if k not in ('source_segment', 'resume_segment')}
            assert original == source, (run['id'], key(point))
            if point['source_segment'] == run['id']:
                own_keys.add(key(point))
            checked += 1
        if run['id'] != 'original75to200':
            discarded = events(dest/'superseded_events.jsonl.gz')
            discarded_keys = {key(r) for r in discarded}
            assert not (own_keys & discarded_keys)
            assert own_keys | discarded_keys == set(sources[run['id']]), (run['id'], 'missing raw metric')
            for row in discarded:
                assert {k:v for k,v in row.items() if k != 'resume_segment'} == sources[run['id']][key(row)]
        if run['id'] == 'halflr':
            inherited = [r for r in plotted if r['source_segment'] == 'cost0_b']
            new = [r for r in plotted if r['source_segment'] == 'halflr']
            assert max(r['step'] for r in inherited) == 516000
            assert min(r['step'] for r in new) > 516000
            expected = {k for k,r in sources['cost0_b'].items() if r['step'] <= 516000}
            assert {key(r) for r in inherited} == expected
        if run['id'] == 'original75to200':
            for segment in run['segments']:
                lower, upper = segment['start_step_exclusive'], segment['end_step_inclusive']
                expected = {k for k,r in sources[segment['label']].items()
                            if r['step'] > lower and (upper is None or r['step'] <= upper)}
                assert {key(r) for r in plotted if r['source_segment'] == segment['label']} == expected
        for event in ('train', 'validation'):
            rows = [r for r in plotted if r['event'] == event]
            assert all(b['step'] > a['step'] for a,b in zip(rows, rows[1:]))
        val = [r for r in plotted if r['event'] == 'validation']
        assert min(val, key=lambda r:r['full_image_mse']) == run['lowest_validation_mse']
        assert min(val, key=lambda r:r[run['selection_criterion']]) == run['selected_best_validation']
        details.append(dict(run=run['id'], plotted_points=len(plotted), source_verified=True))
    result = dict(status='passed', runs_checked=14, plotted_points_compared_to_original_events=checked,
                  all_original_event_fields_match=True, all_raw_metrics_accounted_for=True,
                  shared_validation_filenames_verified=True, branch_boundaries_verified=True,
                  discarded_replay_metrics_preserved=True, details=details,
                  snapshot_sha256=hashlib.sha256((report/'snapshot.json').read_bytes()).hexdigest())
    (report/'source_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'details'}, ensure_ascii=False))


if __name__ == '__main__':
    main()

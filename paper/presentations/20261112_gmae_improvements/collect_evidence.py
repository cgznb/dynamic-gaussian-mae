"""Read-only experiment snapshot for the GMAE method presentation."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

OUT = Path(__file__).resolve().parent
ROOT = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments')
SRC = Path('/personal_fast_storage/GMAE')
RUNS = {
    'main_A': ('主 A：分阶段', 'spatial_2gpu_patience10_20261110_foreground_retry1/a_s1_continue_s2_s3'),
    'main_B': ('主 B：S1+S2 联训', 'spatial_2gpu_patience10_20261110_foreground_retry1/b_joint_s12_s3'),
    'count0_A': ('零成本 A：全新 S1', 'spatial_countcost0_gpu1_20261111/a_s1_scratch'),
    'count0_B': ('零成本 B：S1+S2 联训', 'spatial_countcost0_gpu1_20261111/b_joint_s12'),
    'old_staged': ('旧分阶段链', 'spatial_scratch_gpu0_20261109T092815'),
    'joint_S123': ('S1/S2/S3 联合版', 'joint_s123_gpu0_200ep_seed44_20261110_retry1'),
}


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def tail_events(path, size=800_000):
    if not path.exists():
        return []
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - size))
        lines = stream.read().splitlines()
    events = []
    for line in lines:
        try:
            events.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            pass
    return events


def metrics(path):
    if not path.exists():
        return []
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def numeric(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def snapshot_phase(path):
    config = read_json(path / 'config.json')
    progress = read_json(path / 'progress.json')
    completion = read_json(path / 'completion.json')
    events = tail_events(path / 'events.jsonl')
    rows = metrics(path / 'metrics.csv')
    columns = ('full_image_mse', 'val_full_image_mse', 'val_final_mse', 'val_mse', 'validation_mse')
    mse_col = next((key for key in columns if rows and key in rows[0]), None)
    values = [numeric(row.get(mse_col)) for row in rows] if mse_col else []
    values = [v for v in values if v is not None and v > 0]
    last = progress.get('last_validation', completion.get('last_validation', {}))
    latest_train = next((event for event in reversed(events)
                         if event.get('event', event.get('type')) in ('train', 'training', 'train_step')), {})
    if not latest_train:
        latest_train = next((event for event in reversed(events)
                             if 'epoch' in event and 'step' in event), {})
    best = min(values) if values else progress.get('best_val_mse', progress.get('best_val'))
    current_epoch0 = latest_train.get('epoch', progress.get('epoch'))
    step = max(progress.get('step', 0), latest_train.get('step', 0))
    source_checks = {}
    for rel, expected in config.get('source_sha256', {}).items():
        candidates = [SRC / rel]
        candidates.extend(parent / 'source_snapshot' / rel for parent in (path, path.parent))
        match = []
        for candidate in candidates:
            if candidate.is_file():
                actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
                if actual == expected:
                    match.append(str(candidate))
        source_checks[rel] = {'expected_sha256': expected, 'matching_paths': match}
    return {
        'path': str(path), 'config': config, 'progress': progress,
        'completion': completion, 'last_validation': last, 'best_pure_mse': best,
        'mse_column': mse_col, 'current_epoch0': current_epoch0, 'step': step,
        'last_train_event': latest_train, 'events_tail': events[-8:],
        'metrics_columns': list(rows[0]) if rows else [], 'metrics_rows': rows,
        'source_checks': source_checks,
    }


def main():
    now = datetime.now(ZoneInfo('Asia/Shanghai'))
    report = {'snapshot_beijing': now.isoformat(), 'runs': {}, 'historical': {}}
    for key, (label, rel) in RUNS.items():
        path = ROOT / rel
        status = read_json(path / 'status.json')
        stages = {}
        for stage in ('s1', 's1_continue', 's2', 's3', 'joint_s12', 'training'):
            stage_path = path / stage
            if (stage_path / 'config.json').exists() or (stage_path / 'progress.json').exists():
                stages[stage] = snapshot_phase(stage_path)
        report['runs'][key] = {'label': label, 'path': str(path),
                               'status': status, 'plan': read_json(path / 'plan.json'),
                               'stages': stages}
    for key in ('baseline', 'dynamic'):
        path = ROOT / 'paper_recipe_200ep_20261107' / f'{key}_200ep_seed44_b32'
        report['historical'][key] = snapshot_phase(path)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'evidence_snapshot.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    compact = {'snapshot': report['snapshot_beijing'], 'runs': {}}
    for key, run in report['runs'].items():
        stage = run['status'].get('stage', 'training')
        phase = run['stages'].get(stage, {})
        compact['runs'][key] = {
            'stage': stage, 'epoch0': phase.get('current_epoch0'), 'step': phase.get('step'),
            'epochs_cap': phase.get('config', {}).get('epochs'),
            'best_pure_mse': phase.get('best_pure_mse'), 'mse_column': phase.get('mse_column'),
            'last_validation': phase.get('last_validation'),
            'metrics_columns': phase.get('metrics_columns'),
            'progress_keys': list(phase.get('progress', {})),
            'heartbeat': run['status'].get('heartbeat_at', run['status'].get('updated_at')),
        }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

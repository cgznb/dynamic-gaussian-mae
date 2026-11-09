#!/usr/bin/env python3
"""Real CUDA smoke checks for the prepared fresh 200-epoch paired plan."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.paper_schedule import WarmupCosineSchedule
from repro.run_both_paper200 import SESSION, now, sha, write_json


def main():
    plan = json.loads((SESSION/'plan.json').read_text())
    for filename in ('schedule_checks.json', 'runner_checks.json'):
        assert json.loads((SESSION/filename).read_text())['status'] == 'passed', filename
    for relative, digest in plan['source_sha256'].items():
        assert sha(ROOT/relative) == digest, relative
    processes = []
    for job in plan['jobs']:
        directory = SESSION/f"probe_{job['label']}"
        if directory.exists():
            raise FileExistsError(f'Preserve previous probe artifacts: {directory}')
        directory.mkdir()
        command = job['command'] + ['--outdir', str(directory), '--train-limit', '96',
            '--max-steps', '3', '--val-samples', '8', '--vis-samples', '2',
            '--log-every', '1', '--val-every', '2', '--save-every', '2', '--workers', '2']
        environment = os.environ.copy()
        environment.update(job['environment'])
        handle = (directory/'train.log').open('w')
        child = subprocess.Popen(command, cwd=ROOT, env=environment,
            stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)
        processes.append((job, directory, command, child, handle))
    results = {}
    for job, directory, command, child, handle in processes:
        code = child.wait()
        handle.close()
        if code != 0:
            raise RuntimeError(f"Probe failed: {job['label']} code={code}, see {directory/'train.log'}")
        receipt = json.loads((directory/'completion.json').read_text())
        config = json.loads((directory/'config.json').read_text())
        assert receipt['status'] == 'completed' and receipt['step'] == 3
        assert receipt['execution_kind'] == 'bounded_training_probe'
        assert receipt['max_steps'] == 3 and receipt['train_limit'] == 96
        assert config['precision'] == 'bf16' and config['gpu'].startswith('NVIDIA A100')
        assert config['optimizer_betas'] == [.9, .95] and config['weight_decay'] == .05
        assert config['init_from'] == plan['shared_initialization']['snapshot']
        assert sha(directory/'last.pt') == receipt['checkpoint_sha256']
        events = [json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
        training = [event for event in events if event['event'] == 'train']
        assert [event['step'] for event in training] == [1, 2, 3]
        schedule = WarmupCosineSchedule(1e-4, 0, 20, 200, 3)
        for event in training:
            assert math.isfinite(event['train_mse'])
            assert math.isclose(event['learning_rate'], schedule.lr_for_step(event['step']-1), rel_tol=1e-12)
        if job['label'] == 'dynamic':
            assert all(math.isfinite(event['intensity_gradient_norm']) for event in training)
            assert any(event['intensity_gradient_norm'] > 0 for event in training)
        # This CPU read also checks that actual parameters, optimizer and schedule
        # moved beyond the fresh snapshot; a launch event alone is insufficient.
        import torch
        checkpoint = torch.load(directory/'last.pt', map_location='cpu', weights_only=False)
        original = torch.load(plan['shared_initialization']['snapshot'], map_location='cpu', weights_only=False)
        schedule.validate_state(checkpoint['lr_schedule'], 3)
        changed = [key for key, value in checkpoint['model'].items()
                   if key in original['model'] and value.shape == original['model'][key].shape
                   and not torch.equal(value, original['model'][key])]
        assert changed, 'No shared model parameters changed'
        assert checkpoint['optimizer']['state']
        if job['label'] == 'dynamic':
            assert checkpoint['count_baseline_state']['updates'] == 3
        results[job['label']] = dict(status='passed', run=str(directory), command=command,
            physical_gpu_uuid=job['gpu']['uuid'], steps=3, changed_shared_tensors=len(changed),
            learning_rates=[event['learning_rate'] for event in training],
            finite_losses=True, optimizer_and_schedule_verified=True,
            peak_allocated_mib=max(event['cuda_peak_allocated_mib'] for event in training),
            checkpoint_sha256=receipt['checkpoint_sha256'],
            last_training_event=training[-1])
        del checkpoint, original
    historical = {path: sha(path) == wanted for path, wanted in plan['protected_historical_artifacts'].items()}
    assert all(historical.values())
    result = dict(status='passed', checked_at=now(), real_gpu_training_verified=True,
        cpu_schedule_checks_sha256=sha(SESSION/'schedule_checks.json'),
        cpu_runner_checks_sha256=sha(SESSION/'runner_checks.json'),
        initialization_sha256=sha(plan['shared_initialization']['snapshot']),
        jobs=results, historical_artifacts_unchanged=True, historical_artifact_checks=historical,
        boundary='Three-update real CUDA smoke tests only; final jobs use all training images with no step limit.')
    write_json(SESSION/'preflight.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

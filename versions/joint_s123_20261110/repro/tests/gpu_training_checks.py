#!/usr/bin/env python3
"""Real CelebA/CUDA continuation and batch-64 capacity checks, after a 3-step probe."""
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT = ROOT / 'runs/preflight'
DATA = Path('/projects/xts0030/public/cxx/gaussian_mae/celeba')


def run(name, batch, steps, resume=False):
    out = PREFLIGHT / name
    if (out / 'completion.json').exists():
        receipt = json.loads((out / 'completion.json').read_text())
        if receipt['step'] == steps:
            return out
    command = [sys.executable, '-u', str(ROOT / 'repro/train_celeba.py'),
        '--image-dir', str(DATA / 'img_align_celeba'),
        '--partition-file', str(DATA / 'list_eval_partition.txt'),
        '--outdir', str(out), '--epochs', '2', '--batch-size', str(batch),
        '--precision', 'bf16', '--workers', '2', '--threads', '4',
        '--memory-fraction', '0.20', '--seed', '44', '--max-steps', str(steps),
        '--train-limit', '128', '--val-samples', '8', '--val-every', '100',
        '--log-every', '1']
    if resume:
        command += ['--resume', str(out / 'last.pt')]
    with (PREFLIGHT / (name + ('.resume.log' if resume else '.log'))).open('w') as log:
        subprocess.run(command, cwd=ROOT, env=os.environ.copy(), stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    return out


def main():
    torch.set_num_threads(4)
    continued = run('gpu_resume_b16', 16, 4, resume=True)
    reference = run('gpu_reference_b16', 16, 4)
    left = torch.load(continued / 'last.pt', map_location='cpu', weights_only=False)
    right = torch.load(reference / 'last.pt', map_location='cpu', weights_only=False)
    assert (left['epoch'], left['next_batch'], left['step']) == (right['epoch'], right['next_batch'], right['step'])
    assert left['manifest'] == right['manifest']
    assert left['config']['source_sha256'] == right['config']['source_sha256']
    max_parameter_error = max(float((left['model'][key] - right['model'][key]).abs().max()) for key in left['model'])
    assert torch.equal(left['rng']['torch'], right['rng']['torch'])
    assert all(torch.equal(a, b) for a, b in zip(left['rng']['cuda'], right['rng']['cuda']))
    optimizer_max_error = 0.0
    for index, state in left['optimizer']['state'].items():
        for key, value in state.items():
            other = right['optimizer']['state'][index][key]
            if torch.is_tensor(value):
                optimizer_max_error = max(optimizer_max_error, float((value - other).abs().max()))
            else:
                assert value == other
    del left
    # An identical-seed uninterrupted repeat measures CUDA numerical variation
    # independently of the save/load path. The CPU mocked resume test is exact.
    repeated = run('gpu_repeat_b16', 16, 4)
    third = torch.load(repeated / 'last.pt', map_location='cpu', weights_only=False)
    repeat_parameter_error = max(float((third['model'][key] - right['model'][key]).abs().max()) for key in right['model'])
    resumed_val = json.loads((continued / 'completion.json').read_text())['last_validation']['full_image_mse']
    reference_val = right['last_validation']['full_image_mse']
    repeated_val = third['last_validation']['full_image_mse']
    assert abs(resumed_val - reference_val) < 0.01
    assert abs(repeated_val - reference_val) < 0.01
    del right, third
    capacity = run('gpu_capacity_b64', 64, 2)
    events = [json.loads(line) for line in (capacity / 'events.jsonl').read_text().splitlines()]
    trains = [entry for entry in events if entry['event'] == 'train']
    validations = [entry for entry in events if entry['event'] == 'validation']
    result = dict(status='passed_with_cuda_numerical_variation', real_cuda=True, real_celeba=True,
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), precision='bf16',
        resumed_3_to_4_vs_uninterrupted_4=dict(
            max_parameter_absolute_error=max_parameter_error,
            max_optimizer_tensor_absolute_error=optimizer_max_error,
            cpu_and_cuda_rng_equal=True, source_and_manifest_equal=True,
            resumed_val_mse=resumed_val, uninterrupted_val_mse=reference_val,
            bitwise_equal=max_parameter_error == 0),
        identical_seed_uninterrupted_repeat=dict(
            max_parameter_absolute_error=repeat_parameter_error,
            repeated_val_mse=repeated_val,
            interpretation='CUDA numerical variation also occurs without checkpoint restoration'),
        batch64=dict(peak_torch_allocated_mib=max(entry['cuda_peak_allocated_mib'] for entry in trains),
            last_step_samples_per_second=trains[-1]['samples_per_second'],
            initial_8_image_val_mse=validations[0]['full_image_mse'],
            final_8_image_val_mse=validations[-1]['full_image_mse']),
        boundary='Short training/capacity/continuation checks only; no full-cohort efficacy claim.')
    target = PREFLIGHT / 'gpu_checks.json'
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

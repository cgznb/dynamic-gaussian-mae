"""Bound CUDA allocator memory around unchanged historical scientific workers."""
import argparse
from pathlib import Path
import time

import runner_core as core


def verify_selection_gate(path, checkpoint):
    if path is None:
        raise ValueError('Test evaluation requires the completed selection gate')
    gate = core.read(path)
    selected = gate.get('selected_heads', {})
    if (gate.get('completed') is not True or gate.get('test_used_for_selection') is not False
            or gate.get('expected_head_count') != 6 or len(selected) != 6):
        raise ValueError('All six heads must be selected before test access')
    if core.digest(checkpoint) not in selected.values():
        raise ValueError('Evaluation checkpoint is outside the selected head set')


def capacity_check(args):
    import numpy as np
    import torch
    import train_probe
    features = np.load(Path(args.train_cache)/'spatial.npy', mmap_mode='r', allow_pickle=False)
    if features.shape[1] != 6144 or features.dtype != np.float16:
        raise ValueError('Unexpected spatial training feature layout')
    values = np.array(features[:1024], dtype=np.float32)
    values = (values-values.mean(0))/np.maximum(values.std(0), 1e-6)
    x = torch.from_numpy(values).to('cuda:0')
    target = (torch.arange(1024*40, device='cuda:0').reshape(1024,40)%2).float()
    records = []
    for kind in ['linear','mlp']:
        torch.manual_seed(1744)
        head = train_probe.build_head('attributes', kind, readout='spatial').to('cuda:0')
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(x), target)
            if not bool(torch.isfinite(loss)):
                raise ValueError('Nonfinite capacity-check loss')
            loss.backward(); optimizer.step()
        torch.cuda.synchronize()
        records.append(dict(head=kind, batch_size=1024, input_dim=6144, output_dim=40,
            finite_loss=float(loss.detach()), steps=8, seconds=time.monotonic()-started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        del head, optimizer, loss
        torch.cuda.empty_cache()
    core.write(args.receipt, dict(completed=True, checked_at=core.now(),
        formal_training=False, train_features_only=True, synthetic_targets=True,
        validation_or_test_features_read=False, models_discarded=True,
        allocator_limit_gib=args.memory_limit_gib, workers=1, measurements=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory-limit-gib', type=float, required=True)
    parser.add_argument('--train-cache', type=Path)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--selection-gate', type=Path)
    parser.add_argument('mode', choices=['capacity','probe'])
    parser.add_argument('worker_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == 'probe' and args.worker_args[0] == 'evaluate':
        checkpoint = args.worker_args[args.worker_args.index('--checkpoint')+1]
        verify_selection_gate(args.selection_gate, checkpoint)
    import torch
    import train_probe
    train_probe.configure_numerics()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one visible CUDA GPU is required')
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = args.memory_limit_gib*1024**3/total
    if not 0 < fraction <= 1:
        raise ValueError('Invalid CUDA allocator limit')
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    if args.mode == 'capacity':
        capacity_check(args)
    else:
        train_probe.main(args.worker_args)


if __name__ == '__main__':
    main()

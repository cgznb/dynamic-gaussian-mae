#!/usr/bin/env python3
"""CPU checks for feature batching, DDP gradients and exact epoch resume."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_imagenet_linear_probe_ddp import (
    GlobalBatchNorm1d, MultiHeadLinearProbe, build_head_specs,
    build_head_optimizers, concatenate_feature_batches, import_sealed_modules,
    load_frozen_backbone, load_manifest_model, sha256_file, verify_completion,
)

ROOT = Path(__file__).resolve().parent
FROZEN_MANIFEST = Path('/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/inputs/manifest.json')


def test_bn_matches_torch():
    torch.set_num_threads(1)
    torch.manual_seed(41)
    custom = GlobalBatchNorm1d(8)
    reference = nn.BatchNorm1d(8, eps=1e-6, affine=False)
    for _ in range(3):
        features = torch.randn(32, 8) * 4 + 2
        torch.testing.assert_close(custom(features), reference(features), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(custom.running_mean, reference.running_mean)
    torch.testing.assert_close(custom.running_var, reference.running_var)


def distributed_batch_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=4, init_method='file://' + rendezvous)
    try:
        torch.manual_seed(42)
        specs = build_head_specs(8)
        probe = MultiHeadLinearProbe(specs, 7)
        reference = copy.deepcopy(probe)
        for head in reference.heads.values():
            head.bn = nn.BatchNorm1d(head.fc.in_features, eps=1e-6, affine=False)
        full_mean, full_cls = torch.randn(32, 8), torch.randn(32, 8)
        full_features = {'mean': full_mean, 'cls': full_cls, 'mean_cls': torch.cat([full_mean, full_cls], 1)}
        targets = torch.arange(32) % 7
        sl = slice(rank * 8, (rank + 1) * 8)
        local = {key: value[sl] for key, value in full_features.items()}
        batches = [{key: value[:4] for key, value in local.items()}, {key: value[4:] for key, value in local.items()}]
        combined, local_targets = concatenate_feature_batches(batches, [targets[sl][:4], targets[sl][4:]])
        distributed_probe = DDP(probe)
        opts, _ = build_head_optimizers(probe, effective_batch_size=32)
        ref_opts, _ = build_head_optimizers(reference, effective_batch_size=32)
        loss, _, logits = distributed_probe(combined, local_targets)
        ref_loss, _, ref_logits = reference(full_features, targets)
        loss.backward(); ref_loss.backward()
        for name in logits:
            torch.testing.assert_close(logits[name], ref_logits[name][sl], atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(probe.heads[name].fc.weight.grad,
                                       reference.heads[name].fc.weight.grad, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(probe.heads[name].bn.running_mean,
                                       reference.heads[name].bn.running_mean, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(probe.heads[name].bn.running_var,
                                       reference.heads[name].bn.running_var, atol=2e-6, rtol=2e-6)
            assert probe.heads[name].bn.num_batches_tracked.item() == 1
            opts[name].step(); ref_opts[name].step()
            torch.testing.assert_close(probe.heads[name].fc.weight,
                                       reference.heads[name].fc.weight, atol=2e-6, rtol=2e-6)
    finally:
        dist.destroy_process_group()


def test_four_rank_full_batch_equivalence():
    with tempfile.TemporaryDirectory(prefix='gmae_bn4_') as td:
        mp.spawn(distributed_batch_worker, args=(str(Path(td) / 'rendezvous'),), nprocs=4, join=True)


def tiny_config(family):
    cfg = {'image_size': 32, 'patch_size': 16, 'encoder_dim': 32, 'encoder_depth': 1,
           'encoder_heads': 4, 'encoder_dim_head': 8, 'decoder_dim': 32,
           'decoder_depth': 1, 'decoder_heads': 4, 'decoder_dim_head': 8, 'pool': 'cls'}
    if family == 'count':
        cfg.update(max_gaussians=16, initial_expected_count=8, intensity_grid=(2, 2), reader_heads=4)
    else:
        cfg.update(num_gaussians=16, canonical_mode='hard')
    return cfg


def make_fixture(base):
    entries = json.loads(FROZEN_MANIFEST.read_text())['models']
    fixture_entries = []
    for family, reference_id in [('count', 'count_fixed1024'), ('symbreak', 's3_fixed')]:
        entry = dict(next(x for x in entries if x['id'] == reference_id))
        builder, _ = import_sealed_modules(entry)
        cfg = tiny_config(family)
        model = builder('fixed', cfg, {})
        checkpoint = base / f'{family}.pt'
        torch.save({'epoch': 3, 'step': 12, 'model': model.state_dict(),
                    'config': {'variant': 'fixed', 'model_config': cfg, 'camera_config': {}}}, checkpoint)
        entry.update(id=f'tiny_{family}', variant='fixed', checkpoint=str(checkpoint),
                     checkpoint_sha256=sha256_file(checkpoint), checkpoint_epoch=3)
        fixture_entries.append(entry)
        loaded, metadata, _ = load_frozen_backbone(entry, torch.device('cpu'))
        assert not any(p.requires_grad for p in loaded.parameters())
        assert metadata['checkpoint_epoch'] == 3
        encoded = loaded.encode_visible(torch.rand(2, 3, 32, 32), masking_ratio=0.)[0]
        assert tuple(encoded.shape) == (2, 5, 32)
    manifest = base / 'manifest.json'
    manifest.write_text(json.dumps({'models': fixture_entries}))
    assert load_manifest_model(manifest, 'tiny_count')['family'] == 'count'
    bad = dict(fixture_entries[0]); bad['checkpoint_epoch'] = 4
    try:
        load_frozen_backbone(bad, torch.device('cpu'))
    except RuntimeError as exc:
        assert 'epoch' in str(exc)
    else:
        raise AssertionError('Epoch mismatch was accepted')
    bad = dict(fixture_entries[0]); bad['checkpoint_sha256'] = '0' * 64
    try:
        load_frozen_backbone(bad, torch.device('cpu'))
    except RuntimeError as exc:
        assert 'SHA256' in str(exc)
    else:
        raise AssertionError('Hash mismatch was accepted')
    data = base / 'data'
    for split, n in [('train', 10), ('val', 3)]:
        for cls in range(7):
            folder = data / split / f'cls{cls:03d}'; folder.mkdir(parents=True)
            for i in range(n):
                rng = np.random.default_rng(cls * 1000 + i)
                Image.fromarray(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)).save(folder / f'{i:03d}.png')
    return manifest, data


def test_two_rank_training_resume_and_predictions():
    with tempfile.TemporaryDirectory(prefix='gmae_lp_cpu_') as td:
        base = Path(td)
        manifest, data = make_fixture(base)
        command = [str(Path(sys.executable).parent / 'torchrun'), '--standalone', '--nnodes=1', '--nproc_per_node=2',
                   str(ROOT / 'train_imagenet_linear_probe_ddp.py'), '--manifest', str(manifest),
                   '--model-id', 'tiny_count', '--data-root', str(data), '--index-cache', str(base / 'index.json.gz'),
                   '--epochs', '2', '--warmup-epochs', '1', '--batch-size', '4',
                   '--feature-accumulation-steps', '2', '--val-batch-size', '4',
                   '--expected-world-size', '2', '--expected-effective-batch-size', '16',
                   '--num-classes', '7', '--precision', 'fp32', '--workers', '0', '--threads', '1',
                   '--no-strict-imagenet1k', '--backend', 'gloo', '--auto-resume']
        env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = ''
        def run(extra):
            result = subprocess.run(command + extra, env=env, text=True, capture_output=True, timeout=180)
            if result.returncode:
                print(result.stdout); print(result.stderr)
                raise AssertionError(f'Trainer failed: {result.returncode}')
            return result
        full_root, resumed_root = base / 'full', base / 'resumed'
        run(['--output-root', str(full_root)])
        run(['--output-root', str(resumed_root), '--stop-after-epoch', '1'])
        out = resumed_root / 'tiny_count' / 'online_linear_probe_90ep'
        assert not (out / 'completion.json').exists()
        result = run(['--output-root', str(resumed_root), '--stop-after-epoch', '2'])
        assert 'Resumed epoch=1' in result.stdout
        assert not (out / 'completion.json').exists()
        result = run(['--output-root', str(resumed_root)])
        assert 'Resumed epoch=2' in result.stdout
        full = torch.load(full_root / 'tiny_count' / 'online_linear_probe_90ep' / 'last.pt', weights_only=False)
        resumed = torch.load(out / 'last.pt', weights_only=False)
        for name in full['probe_state_dict']:
            assert torch.equal(full['probe_state_dict'][name], resumed['probe_state_dict'][name]), name
        assert resumed['global_step'] == 8
        assert len(resumed['history']) == 2
        completion = json.loads((out / 'completion.json').read_text())
        assert all(x['val_samples'] == 21 for x in completion['final_val'].values())
        assert completion['protocol']['global_bn_batch'] == 16
        entry = load_manifest_model(manifest, 'tiny_count')
        verify_completion(entry, out, expected_epochs=2, expected_steps_per_epoch=4, expected_val_samples=21)
        with np.load(out / 'final_predictions.npz') as preds:
            assert np.array_equal(preds['sample_index'], np.arange(21))
            assert preds['lars_mean_top5'].shape == (21, 5)
        skipped = run(['--output-root', str(resumed_root)])
        assert 'Already completed' in skipped.stdout
        bad_completion = dict(completion); bad_completion['status'] = 'running'
        (out / 'completion.json').write_text(json.dumps(bad_completion))
        try:
            verify_completion(entry, out, expected_epochs=2, expected_steps_per_epoch=4, expected_val_samples=21)
        except RuntimeError as exc:
            assert 'status' in str(exc)
        else:
            raise AssertionError('Incomplete completion status accepted')
        (out / 'completion.json').write_text(json.dumps(completion))
        bad = dict(resumed); bad['protocol_sha256'] = 'wrong'
        torch.save(bad, out / 'last.pt')
        (out / 'completion.json').unlink()
        rejected = subprocess.run(command + ['--output-root', str(resumed_root)], env=env, text=True, capture_output=True, timeout=60)
        assert rejected.returncode != 0 and 'protocol or checkpoint identity mismatch' in rejected.stderr


if __name__ == '__main__':
    for test in (test_bn_matches_torch, test_four_rank_full_batch_equivalence,
                 test_two_rank_training_resume_and_predictions):
        test(); print(f'PASS {test.__name__}', flush=True)
    print('ALL CPU TESTS PASSED', flush=True)

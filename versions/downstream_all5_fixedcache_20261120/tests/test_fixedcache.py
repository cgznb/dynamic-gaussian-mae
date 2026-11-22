"""CPU regression tests for the fixed-cache restart and held-out test gate."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'source'))
import runner_core as core
import run_fixed as runner
import train_probe as probe
import retrieval


class ProtocolTests(unittest.TestCase):
    def test_legacy_cache_signatures_and_extraction_resume(self):
        import extract
        import extract_fixed
        original = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_all5_mask75_online_20261119')
        manifest = core.read(original / 'suite.json')
        model = manifest['models'][0]
        with tempfile.TemporaryDirectory() as temp:
            args = ['--checkpoint', str(original / model['checkpoint']), '--data-root', manifest['data_root'],
                    '--model-id', model['id'], '--split', 'train', '--condition', 'mask75', '--mask-seed', '1044',
                    '--limit', '2', '--batch-size', '1', '--workers', '0', '--device', 'cpu', '--outdir', temp]
            with redirect_stdout(io.StringIO()):
                first = extract_fixed.main(args)
                second = extract_fixed.main(args)
            self.assertEqual(first, second)
            with self.assertRaisesRegex(ValueError, 'extraction signature is invalid'):
                extract._verified_cache(temp)
            # A different view cannot silently reuse this complete cache.
            changed = list(args)
            changed[changed.index('--mask-seed') + 1] = '2044'
            with self.assertRaisesRegex(ValueError, 'identity differs'):
                extract_fixed.main(changed)
            # The corrected verifier still checks every array's byte digest.
            with (Path(temp) / 'cls.npy').open('ab') as stream:
                stream.write(b'tampered')
            with self.assertRaisesRegex(ValueError, 'file hash mismatch'):
                extract_fixed.main(args)

    def test_full_grid_and_all_commands_parse(self):
        import extract
        original = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_downstream_all5_mask75_online_20261119')
        manifest = core.read(original / 'suite.json')
        manifest['fixed_caches'] = {m['id']: {s: dict(directory=str(original / 'run/features' / m['id'] / f'{s}_mask75'))
                                            for s in ('train', 'val')} for m in manifest['models']}
        manifest.update(tasks=['attributes', 'landmarks'], train_mask_seed=1044, train_mask_resampled_each_epoch=False,
            train_feature_policy='fixed_mask75_cache_v1', allowed_gpu_counts=[4], expected_jobs=runner.EXPECTED_JOBS)
        runner.validate_protocol(manifest)
        output = ROOT / 'fixture_run'
        phases = runner.task_specs(manifest, ROOT, Path(manifest['data_root']), output)
        self.assertEqual({k: len(v) for k, v in phases.items()}, runner.EXPECTED_JOBS)
        fit = [probe.build_parser().parse_args(j['command'][2:]) for j in phases['fit']]
        self.assertEqual(sum(a.task == 'attributes' for a in fit), 45)
        self.assertEqual(sum(a.task == 'landmarks' for a in fit), 60)
        self.assertEqual(len({a.outdir for a in fit}), 105)
        self.assertEqual(len({Path(a.train_cache).parent.name for a in fit[:5]}), 5)
        for args in fit:
            self.assertEqual((args.epochs, args.patience, args.batch_size, args.head, args.train_condition),
                             (200, 30, 1024, 'mlp', 'mask75'))
            self.assertTrue(Path(args.outdir).is_relative_to(output))
            self.assertFalse(Path(args.train_cache).is_relative_to(output))
        extraction = [extract.build_parser().parse_args(j['command'][2:]) for j in phases['features_test']]
        self.assertEqual({a.split for a in extraction}, {'test'})
        self.assertEqual([a.mask_seed for a in extraction], [1044, 2044] * 5)
        for job in phases['evaluate']:
            probe.build_parser().parse_args(job['command'][2:])
        changed = dict(manifest, train_mask_resampled_each_epoch=True)
        with self.assertRaisesRegex(ValueError, 'protocol mismatch'):
            runner.validate_protocol(changed)

    def test_gpu_selector_respects_busy_visible_and_explicit_cards(self):
        inventory = '\n'.join(f'{i}, GPU-{i}, 40000, 39000' for i in range(6))
        def query(command, **kwargs):
            return 'GPU-1, 1234\n' if '--query-compute-apps=gpu_uuid,pid' in command else inventory
        with patch.object(runner.subprocess, 'check_output', side_effect=query), patch.dict('os.environ', {}, clear=True):
            self.assertEqual([g['index'] for g in runner.select_idle_gpus()], ['0', '2', '3', '4'])
            with self.assertRaisesRegex(RuntimeError, 'four idle'):
                runner.select_idle_gpus('0,1,2,3')
            with self.assertRaisesRegex(ValueError, 'four distinct'):
                runner.select_idle_gpus('0,0,2,3')
            with patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '2,3,4,5'}):
                self.assertEqual([g['index'] for g in runner.select_idle_gpus()], ['2', '3', '4', '5'])

    def test_retrieval_rejects_online_or_unspecified_contracts_and_identical_views(self):
        fixed = dict(train_mask_resampled_each_epoch=False, train_feature_policy='fixed_mask75_cache_v1', train_mask_seed=1044)
        retrieval.verify_fixed_contract(fixed)
        for changes in ({'train_mask_resampled_each_epoch': True}, {'train_mask_seed': 3044}, {'train_feature_policy': None}):
            with self.assertRaisesRegex(ValueError, 'fixed mask75'):
                retrieval.verify_fixed_contract(dict(fixed, **changes))
        identity = dict(model_id='m', checkpoint_sha256='c', extraction_signature='e')
        def cache(seed, path):
            return SimpleNamespace(split='test', names=['a'], identity=identity, directory=Path(path),
                metadata=dict(condition='mask75', mask_seed=seed))
        retrieval.verify_cache_pair(cache(2044, 'g'), cache(1044, 'q'), dict(model_identities=[identity]))
        with self.assertRaisesRegex(ValueError, 'independent'):
            retrieval.verify_cache_pair(cache(1044, 'g'), cache(1044, 'q'), dict(model_identities=[identity]))

    def test_queue_rejects_unrecorded_head_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'probe').mkdir()
            (root / 'probe/last.pt').write_bytes(b'old')
            queue = runner.FixedQueue(root, [], {}, -1, 'fixture')
            with self.assertRaisesRegex(ValueError, 'Unrecorded'):
                queue.remaining([dict(id='head', receipt=str(root / 'probe/completion.json'), command=['python', 'train_probe.py'])])


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.names = [f'{i:06}.jpg' for i in range(64)]
        self.metadata = dict(names=self.names, splits=np.repeat([0, 1, 2], [32, 16, 16]),
            attribute_names=[f'attr{i}' for i in range(40)], hashes={'fixture': 'v1'})
        rng = np.random.default_rng(9)
        self.targets = rng.integers(0, 2, (64, 40)).astype(np.float32)
        for split, start, stop in [('train', 0, 32), ('val', 32, 48), ('test', 48, 64)]:
            directory = self.root / split
            directory.mkdir()
            np.save(directory / 'global.npy', rng.normal(size=(stop - start, 384)).astype(np.float16))
            probe.atomic_json(directory / 'names.json', self.names[start:stop])
            meta = dict(model_id='fixture', checkpoint_sha256='checkpoint', extraction_signature='extract',
                condition='mask75', split=split, execution_kind='full_split',
                names_sha256=probe.names_hash(self.names[start:stop]), annotation_hashes=self.metadata['hashes'],
                mask_seed=1044, mask_resampled_each_epoch=False)
            probe.atomic_json(directory / 'metadata.json', meta)
            self.refresh(directory)
        self.stack = []
        for context in [patch.object(probe, 'load_metadata', return_value=self.metadata),
                        patch.object(probe, 'task_targets', side_effect=lambda m, n, t: self.targets[probe.metadata_indices(m, n)])]:
            context.start()
            self.addCleanup(context.stop)

    def refresh(self, directory):
        probe.atomic_json(directory / 'completion.json', dict(completed=True, status='complete',
            metadata_sha256=probe.file_hash(directory / 'metadata.json'),
            names_sha256=probe.names_hash(probe.read_json(directory / 'names.json')),
            files={'names.json': {'sha256': probe.file_hash(directory / 'names.json')},
                   'global.npy': dict(sha256=probe.file_hash(directory / 'global.npy'), dtype='float16',
                                      shape=list(np.load(directory / 'global.npy').shape))}))

    def args(self, name):
        return argparse.Namespace(command='train', task='attributes', head='mlp', readout='mean',
            train_condition='mask75', train_cache=str(self.root / 'train'), val_cache=str(self.root / 'val'),
            data_root='fixture', outdir=str(self.root / name), fraction=1., seed=17, device='cpu',
            epochs=3, patience=30, batch_size=8, lr=.001, weight_decay=.01)

    def fit(self, args):
        with redirect_stdout(io.StringIO()):
            return probe.train_probe(args)

    def test_fresh_train_interrupted_resume_terminal_verify_and_test_gate(self):
        direct = self.fit(self.args('direct'))
        original = probe.atomic_json
        def stop_after_checkpoint(path, value):
            if Path(path).name == 'history.json' and len(value) == 2:
                raise RuntimeError('fixture interruption after checkpoint')
            original(path, value)
        with patch.object(probe, 'atomic_json', side_effect=stop_after_checkpoint):
            with self.assertRaisesRegex(RuntimeError, 'fixture interruption'):
                self.fit(self.args('resumed'))
        resumed = self.fit(self.args('resumed'))
        left, right = [probe.load_checkpoint(self.root / name / 'last.pt') for name in ('direct', 'resumed')]
        for name in left['head']:
            torch.testing.assert_close(left['head'][name], right['head'][name], rtol=0, atol=0)
        self.assertEqual(probe.read_json(self.root / 'direct/history.json'), probe.read_json(self.root / 'resumed/history.json'))
        self.assertEqual(len(right['history_rows']), 3)
        def stop_at_final_history(path, value):
            if Path(path).name == 'history.json' and len(value) == 3:
                raise RuntimeError('fixture final interruption')
            original(path, value)
        with patch.object(probe, 'atomic_json', side_effect=stop_at_final_history):
            with self.assertRaisesRegex(RuntimeError, 'fixture final interruption'):
                self.fit(self.args('final_interruption'))
        terminal = self.fit(self.args('final_interruption'))
        self.assertEqual(terminal['epochs_completed'], 3)
        self.assertEqual(probe.read_json(self.root / 'direct/history.json'),
                         probe.read_json(self.root / 'final_interruption/history.json'))
        self.assertFalse(resumed['contract']['train_mask_resampled_each_epoch'])
        self.assertEqual(self.fit(self.args('resumed')), resumed)
        changed = self.args('resumed'); changed.epochs = 4
        with self.assertRaisesRegex(ValueError, 'contract differs'):
            self.fit(changed)
        receipt_path = self.root / 'direct/completion.json'
        matrix = dict(contract=dict(suite_sha256='suite'), jobs=dict(head=dict(phase='fit', status='completed',
            receipt=str(receipt_path), receipt_sha256=probe.file_hash(receipt_path),
            command=['python', 'train_probe.py', 'train', '--outdir', str(receipt_path.parent)])))
        core.write(self.root / 'matrix.json', matrix)
        gate = dict(completed=True, test_used_for_selection=False, selected_heads=dict(head=direct['best_checkpoint_sha256']),
                    expected_head_count=1, expected_head_ids=['head'], suite_sha256='suite')
        core.write(self.root / 'gate.json', gate)
        self.assertEqual(retrieval.verify_selection_gate(self.root / 'gate.json')['selected_head_count'], 1)
        matrix['jobs']['head']['status'] = 'running'
        core.write(self.root / 'matrix.json', matrix)
        with self.assertRaisesRegex(ValueError, 'not completed'):
            retrieval.verify_selection_gate(self.root / 'gate.json')
        args = argparse.Namespace(checkpoint=direct['best_checkpoint'], cache=str(self.root / 'test'),
                                  data_root='fixture', outdir=str(self.root / 'evaluate'), device='cpu', batch_size=8)
        probe.evaluate_probe(args)
        core.verify_job(dict(id='eval', receipt=str(self.root / 'evaluate/completion.json')))

    def test_cache_tampering_and_wrong_checkpoint_rejected(self):
        with (self.root / 'train/global.npy').open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'file digest mismatch'):
            self.fit(self.args('bad_bytes'))
        self.refresh(self.root / 'train')
        path = self.root / 'val/metadata.json'
        metadata = probe.read_json(path)
        metadata['checkpoint_sha256'] = 'other_checkpoint'
        probe.atomic_json(path, metadata)
        self.refresh(path.parent)
        with self.assertRaisesRegex(ValueError, 'provenance differs'):
            self.fit(self.args('bad_identity'))


if __name__ == '__main__':
    unittest.main()

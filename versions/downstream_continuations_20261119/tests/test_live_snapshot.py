"""Capture active checkpoints without following a later atomic replacement."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_suite as prepare


class LiveSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_atomic_replacement_preserves_open_checkpoint_identity(self):
        source, replacement, target = [self.root / n for n in ('best.pt', 'new.pt', 'frozen.pt')]
        source.write_bytes(b'old complete checkpoint')
        replacement.write_bytes(b'later complete checkpoint')
        real_fstat, calls = os.fstat, []

        def fstat(fd):
            calls.append(fd)
            if len(calls) == 2:
                replacement.replace(source)
            return real_fstat(fd)

        with mock.patch.object(prepare.os, 'fstat', side_effect=fstat):
            receipt = prepare.snapshot_file(source, target)
        self.assertEqual(target.read_bytes(), b'old complete checkpoint')
        self.assertEqual(source.read_bytes(), b'later complete checkpoint')
        self.assertTrue(receipt['source_path_replaced'])
        self.assertTrue(receipt['stable_open_inode'])
        self.assertEqual(receipt['sha256'], prepare.digest(target))

    def test_in_place_write_is_rejected(self):
        source, target = self.root / 'best.pt', self.root / 'frozen.pt'
        source.write_bytes(b'old complete checkpoint')
        real_fstat, calls = os.fstat, []

        def fstat(fd):
            calls.append(fd)
            if len(calls) == 2:
                source.write_bytes(b'in-place mutation with different size')
            return real_fstat(fd)

        with mock.patch.object(prepare.os, 'fstat', side_effect=fstat):
            with self.assertRaisesRegex(RuntimeError, 'inode changed'):
                prepare.snapshot_file(source, target)

    def test_existing_snapshot_cannot_be_overwritten(self):
        source, target = self.root / 'best.pt', self.root / 'frozen.pt'
        source.write_bytes(b'new'); target.write_bytes(b'protected')
        with self.assertRaises(FileExistsError):
            prepare.snapshot_file(source, target)
        self.assertEqual(target.read_bytes(), b'protected')

    def test_event_prefix_ignores_only_incomplete_last_record(self):
        source, target = self.root / 'events.jsonl', self.root / 'prefix.jsonl'
        event = dict(event='validation', step=100, full_image_mse=.01)
        complete = json.dumps(event).encode() + b'\n'
        source.write_bytes(complete + b'{"event":"train"')
        self.assertEqual(prepare.event_prefix(source, target), [event])
        self.assertEqual(target.read_bytes(), complete)

    def test_best_requires_matching_event_and_best_metric(self):
        payload = dict(config=dict(seed=44), step=100, best_val=.01,
            last_validation=dict(step=100, samples=256, full_image_mse=.01),
            manifest=dict(test_used=False, val_count=256))
        event = dict(event='validation', **payload['last_validation'])
        self.assertEqual(prepare.validate_best(payload, [event]), event)
        with self.assertRaisesRegex(ValueError, 'no matching'):
            prepare.validate_best(payload, [dict(event, step=99)])
        wrong = copy.deepcopy(payload)
        wrong['best_val'] = .009
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            prepare.validate_best(wrong, [event])
        with self.assertRaisesRegex(ValueError, 'better validation'):
            prepare.validate_best(payload, [dict(event, step=90, full_image_mse=.009), event])


if __name__ == '__main__':
    unittest.main()

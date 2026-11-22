#!/usr/bin/env python3
"""CPU regression tests for launching a pristine suite on another GPU allocation."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import legacy_b_batch32_suite as suite


class FixedBatch32BindingChecks(unittest.TestCase):
    group = "fixed"
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.source = self.base / 'source'
        self.source.mkdir()
        (self.source / 'dummy.py').write_text('# Sealed CPU fixture; never executed.\n')
        for name, value in [('ROOT', self.source), ('STORE', self.base / 'store')]:
            replacement = patch.object(suite, name, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.args = suite.arguments(['--group', self.group, '--outdir', str(self.base / 'run'), '--check-only'])
        self.spec = dict(train_images=162770, image_dir='/images', partition_file='/partition', count_cost=0., experiment_names=list(self.args.chains))
        self.seal = dict(source_sha256={'dummy.py': suite.digest_file(self.source / 'dummy.py')})
        self.preparation_gpus = [dict(index=i, uuid=f'GPU-PREPARE-{i}') for i in range(self.args.gpu_count)]
        self.execution_gpus = [dict(index=i, uuid=f'GPU-EXECUTE-{i}') for i in range(self.args.gpu_count)]
        suite.prepare(self.args, self.spec, self.seal, self.preparation_gpus)

    def files(self):
        return {str(p.relative_to(self.args.outdir)): p.read_bytes()
            for p in self.args.outdir.rglob('*') if p.is_file()}

    def test_preflight_is_read_only_and_identifies_exact_binding_changes(self):
        before = self.files()
        plans, differences = suite.inspect_preparation(self.args, self.spec, self.seal, self.execution_gpus)
        self.assertEqual(set(differences), set(self.args.chains))
        for rows in differences.values():
            self.assertEqual({row['field'] for row in rows}, {'gpu.uuid', 'gpu_lock_path'})
        self.assertEqual([plan['gpu'] for plan in plans], self.execution_gpus)
        self.assertEqual(self.files(), before)

    def test_prepare_only_does_not_bind_execution_node(self):
        before = self.files()
        suite.prepare(self.args, self.spec, self.seal, self.execution_gpus)
        self.assertEqual(self.files(), before)
        self.assertFalse((self.args.outdir / 'execution_binding.json').exists())

    def test_first_execution_rebinds_only_gpu_fields_and_preserves_original_plans(self):
        before = [suite.read_json(self.args.outdir / name / 'plan.json') for name in self.args.chains]
        plans = suite.prepare(self.args, self.spec, self.seal, self.execution_gpus, start_run=True)
        self.assertEqual([plan['gpu'] for plan in plans], self.execution_gpus)
        for old, new in zip(before, plans):
            self.assertTrue(all(row['field'] in {'gpu.index', 'gpu.uuid', 'gpu_lock_path'}
                for row in suite.field_differences(old, new)))
        histories = list((self.args.outdir / 'gpu_binding_history').iterdir())
        self.assertEqual(len(histories), 1)
        for name, original in zip(self.args.chains, before):
            self.assertEqual(suite.read_json(histories[0] / f'{name}.before.json'), original)
        self.assertEqual(suite.read_json(histories[0] / 'receipt.json')['previous_execution_artifacts'], [])
        binding = suite.read_json(self.args.outdir / 'execution_binding.json')
        self.assertEqual(binding['gpu_bindings'], dict(zip(self.args.chains, self.execution_gpus)))
        stable = self.files()
        suite.prepare(self.args, self.spec, self.seal, self.execution_gpus, start_run=True)
        self.assertEqual(self.files(), stable)

    def test_claim_before_plan_write_can_recover_on_same_execution_gpus(self):
        plans, _ = suite.inspect_preparation(self.args, self.spec, self.seal, self.execution_gpus)
        suite.claim_execution(self.args.outdir, self.spec, plans)
        recovered = suite.prepare(self.args, self.spec, self.seal, self.execution_gpus, start_run=True)
        self.assertEqual(recovered, plans)

    def test_execution_claim_rejects_another_allocation_without_writes(self):
        plans, _ = suite.inspect_preparation(self.args, self.spec, self.seal, self.execution_gpus)
        suite.claim_execution(self.args.outdir, self.spec, plans)
        before = self.files()
        with self.assertRaisesRegex(ValueError, 'already bound'):
            suite.prepare(self.args, self.spec, self.seal, self.preparation_gpus, start_run=True)
        self.assertEqual(self.files(), before)

    def test_existing_runtime_or_checkpoint_blocks_rebinding(self):
        for name in ('suite_status.json', f'{self.args.chains[0]}/status.json',
                     f'{self.args.chains[-1]}/joint_s12/last.pt', f'{self.args.chains[0]}/profiles/joint_s12.json'):
            with self.subTest(artifact=name):
                artifact = self.args.outdir / name
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_text('{}\n')
                before = self.files()
                with self.assertRaisesRegex(ValueError, 'execution artifacts exist'):
                    suite.prepare(self.args, self.spec, self.seal, self.execution_gpus, start_run=True)
                self.assertEqual(self.files(), before)
                artifact.unlink()

    def test_non_gpu_change_in_last_plan_rejects_before_any_plan_is_mutated(self):
        path = self.args.outdir / self.args.chains[-1] / 'plan.json'
        saved = suite.read_json(path)
        saved['stages'][0]['fixed_gaussians'] = 512
        suite.write_json(path, saved)
        before = self.files()
        with self.assertRaisesRegex(ValueError, r'stages\[0\].fixed_gaussians'):
            suite.prepare(self.args, self.spec, self.seal, self.execution_gpus, start_run=True)
        self.assertEqual(self.files(), before)

    def test_protocol_change_reports_field_and_preserves_everything(self):
        before = self.files()
        changed = dict(self.spec, count_cost=.001)
        with self.assertRaisesRegex(ValueError, 'count_cost'):
            suite.inspect_preparation(self.args, changed, self.seal, self.execution_gpus)
        self.assertEqual(self.files(), before)

    def test_check_only_entrypoint_checks_saved_plans(self):
        changed = self.args.outdir / self.args.chains[0] / 'plan.json'
        saved = suite.read_json(changed)
        saved['stages'][0]['expected_epochs'] = 99
        suite.write_json(changed, saved)
        with patch.object(suite, 'verify_seal', return_value=self.seal), \
             patch.object(suite, 'protocol', return_value=self.spec), \
             patch.object(suite, 'inventory_for_group', return_value=self.preparation_gpus):
            with self.assertRaisesRegex(ValueError, 'expected_epochs'):
                suite.main(['--group', self.group, '--check-only', '--outdir', str(self.args.outdir)])


class DynamicBatch32BindingChecks(FixedBatch32BindingChecks):
    group = 'dynamic'


if __name__ == '__main__':
    unittest.main(verbosity=2)

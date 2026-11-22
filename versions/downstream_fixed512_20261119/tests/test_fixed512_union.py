"""Cover historical clean-training settings once and retain masked testing."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
import prepare_suite
import runner
from compare_reference import build_comparison
from runner_core import digest


class Fixed512UnionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = dict(models=[dict(id=p['id'], checkpoint=p['id']+'.pt') for p in prepare_suite.PARENTS],
            tasks=['attributes', 'landmarks'], recipes=prepare_suite.recipes(), conditions=runner.CONDITIONS,
            retrieval_readouts=runner.READOUTS, train_shards=4, seeds=[17,44,203], epochs=200, patience=30,
            learning_rates=dict(attributes=1e-3, landmarks=1e-4))
        self.phases = runner.task_specs(self.manifest, self.root, self.root/'data', self.root/'run')

    def test_union_matches_historical_scientific_settings_without_duplicates(self):
        expected = set()
        for suite in ['gmae_downstream_joint_b_20261115', 'gmae_downstream_readouts_20261115']:
            spec = json.loads((prepare_suite.TASKS/suite/'suite.json').read_text())
            for task in spec['tasks']:
                for recipe in spec['recipes']:
                    if recipe['condition'] != 'clean' or recipe['head'] != 'mlp':
                        continue
                    readout = recipe.get('readout', 'mean' if task=='attributes' else 'spatial')
                    if readout=='spatial' and task!='landmarks':
                        continue
                    expected.add((task, recipe['head'], readout, recipe['condition'], recipe['fraction']))
        actual = []
        for task in self.manifest['tasks']:
            for recipe in self.manifest['recipes']:
                if task not in recipe.get('tasks', self.manifest['tasks']):
                    continue
                if recipe['readout']=='spatial' and task!='landmarks':
                    continue
                actual.append((task, recipe['head'], recipe['readout'], recipe['condition'], recipe['fraction']))
        self.assertEqual(set(actual), expected)
        self.assertEqual(len(actual), len(expected))
        self.assertEqual(len(expected), 7)

    def test_full_grid_and_every_training_cache_has_a_producer(self):
        self.assertEqual({k:len(v) for k,v in self.phases.items()}, prepare_suite.EXPECTED)
        jobs = [job for phase in self.phases.values() for job in phase]
        self.assertEqual(len(jobs), 298)
        self.assertEqual(len({j['id'] for j in jobs}), 298)
        self.assertEqual(len({j['receipt'] for j in jobs}), 298)
        produced = {str(Path(j['receipt']).parent) for phase in ['features_train_val','features_merge']
                    for j in self.phases[phase]}
        for job in self.phases['fit']:
            cmd = job['command']
            self.assertEqual(cmd[cmd.index('--train-condition')+1], 'clean')
            for flag in ['--train-cache','--val-cache']:
                self.assertIn(cmd[cmd.index(flag)+1], produced)
            self.assertEqual(Path(cmd[cmd.index('--val-cache')+1]).name, 'val_clean')
        for job in self.phases['features_train_val']+self.phases['features_merge']:
            cmd = job['command']
            self.assertNotEqual(cmd[cmd.index('--split')+1], 'test')
            self.assertEqual(cmd[cmd.index('--condition')+1], 'clean')
        self.assertEqual({j['condition'] for j in self.phases['evaluate']},
                         {'clean', 'mask25', 'mask50', 'mask75', 'mask90'})
        self.assertEqual({j['condition'] for j in self.phases['retrieval']},
                         {'mask25', 'mask50', 'mask75', 'mask90'})

    def test_reference_comparison_preserves_settings_and_metrics(self):
        refs = []
        for name in prepare_suite.REFERENCES:
            root = prepare_suite.TASKS/name
            done = json.loads((root/'run/completion.json').read_text())
            refs.append(dict(path=str(root), suite_sha256=digest(root/'suite.json'),
                completion_sha256=digest(root/'run/completion.json'), results_sha256=done['results_sha256']))
        prior = json.loads((prepare_suite.TASKS/prepare_suite.REFERENCES[-1]/'run/results_summary.json').read_text())
        original = next(g for g in prior['groups'] if g['model']=='baseline200' and g['task']=='attributes'
                        and g['readout']=='mean_cls' and g['head']=='mlp' and g['condition']=='clean')
        fixture = copy.deepcopy(original)
        fixture['model'] = 'synthetic_identity_fixture'
        output = self.root/'comparison_test'
        output.mkdir()
        (output/'results_summary.json').write_text(json.dumps(dict(groups=[fixture])))
        manifest = dict(reference_suites=refs, scope='synthetic unit test only')
        build_comparison(manifest, output)
        comparison = json.loads((output/'comparison_summary.json').read_text())
        baseline = next(c for c in comparison['comparisons'] if c['reference_model']=='baseline200')
        self.assertEqual(baseline['readout'], 'mean_cls')
        self.assertEqual(baseline['reference_suite'], refs[-1]['path'])
        self.assertTrue(all(v['mean_difference']==0 for v in baseline['metrics'].values()))
        fixture['seeds'] = [17]
        (output/'results_summary.json').write_text(json.dumps(dict(groups=[fixture])))
        with self.assertRaisesRegex(ValueError, 'different downstream seeds'):
            build_comparison(manifest, output)


if __name__ == '__main__':
    unittest.main()

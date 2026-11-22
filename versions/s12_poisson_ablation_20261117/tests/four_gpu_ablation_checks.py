#!/usr/bin/env python3
"""Four-GPU recipes and phase barriers; fixtures never start GPU work."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT))
import run_4gpu as suite
from training import train_dynamic as trainer


class FourGPUChecks(unittest.TestCase):
    def test_matched_recipe_and_real_probe(self):
        args=argparse.Namespace(outdir=Path('/tmp/s12_fixture'),image_dir=Path('/images'),partition_file=Path('/partition'))
        commands=[suite.training_command(args,name,cost,'training') for name,cost in suite.EXPERIMENTS]
        normalized=[]
        for command in commands:
            values=list(command)
            for flag in ('--outdir','--count-cost','--poisson-mode','--fixed-gaussians'):
                if flag not in values: continue
                index=values.index(flag);del values[index:index+2]
            normalized.append(values)
            self.assertNotIn('--resume',command)
            self.assertEqual(command[command.index('--batch-size')+1],'16')
            self.assertEqual(command[command.index('--gradient-accumulation')+1],'2')
            self.assertEqual(command[command.index('--early-stop-patience')+1],'10')
        self.assertTrue(all(x == normalized[0] for x in normalized))
        probe=suite.training_command(args,*suite.EXPERIMENTS[0],'probe')
        self.assertEqual(probe[probe.index('--max-steps')+1],'2')
        self.assertEqual(probe[probe.index('--train-limit')+1],'64')
        resumed=suite.training_command(args,*suite.EXPERIMENTS[0],'training',resume=True)
        self.assertIn('--resume',resumed)

    def fixture_plan(self, root, devices):
        images = root/'images'; images.mkdir(exist_ok=True)
        partition = root/'partition.txt'; partition.write_text('fixture\n')
        args = argparse.Namespace(outdir=root/'output', image_dir=images, partition_file=partition,
                                  gpus=['0','1','2','3'])
        imports = dict(model_file=str(ROOT/'src/spatial_gmae.py'),
                       trainer_file=str(ROOT/'training/train_dynamic.py'), source_files=trainer.SOURCE_FILES)
        with patch.object(suite, 'import_receipt', return_value=imports), patch.object(suite, 'inventory', return_value=devices):
            plan, _ = suite.build_plan(args)
        return args, plan

    def devices(self, count=4):
        return [dict(index=i, uuid=f'GPU-{i}', idle=True) for i in range(count)]

    def test_all_eight_commands_parse_with_actual_trainer(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, plan = self.fixture_plan(Path(tmp), self.devices())
            self.assertFalse(args.outdir.exists())
            self.assertEqual(len(plan['runs']), 4)
            for row in plan['runs']:
                cuda_command = row['cuda_command']
                self.assertEqual(cuda_command[cuda_command.index('--capacity-batch-size')+1], '16')
                for phase in ('probe', 'training'):
                    parsed = trainer.arguments(row[phase+'_command'][3:])
                    self.assertEqual(parsed.poisson_mode, row['poisson_mode'])
                    self.assertEqual(parsed.fixed_gaussians, row['fixed_gaussians'])
                    self.assertEqual(parsed.count_cost, row['count_cost'])
                    self.assertEqual(trainer.model_variant(parsed.model_stage, parsed.fixed_gaussians, parsed.poisson_mode), suite.variant(row))
                    self.assertEqual(parsed.max_steps, 2 if phase == 'probe' else None)
                    self.assertEqual((parsed.batch_size, parsed.gradient_accumulation), (16, 2))
                    self.assertEqual(parsed.batch_size*parsed.gradient_accumulation, 32)

    def test_two_gpu_host_starts_nothing_and_creates_no_output(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite.subprocess, 'Popen') as child:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'Four distinct GPUs'):
                self.fixture_plan(root, self.devices(2))
            child.assert_not_called()
            self.assertFalse((root/'output').exists())

    def test_cuda_receipts_bind_estimator_count_gpu_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, plan = self.fixture_plan(Path(tmp), self.devices())
            row = plan['runs'][3]
            base = args.outdir/row['name']; base.mkdir(parents=True)
            receipt = dict(status='passed_real_cuda_checks', gpu_uuid=row['gpu']['uuid'], source_root=str(ROOT),
                poisson_mode=row['poisson_mode'], fixed_gaussians=512, count_cost=0.,
                source_sha256=row['training_source_sha256'], checks=[
                    dict(precision=p, kind=k, batch=16 if k=='fixed_K_capacity' else 2,
                         maximum=1024 if k=='fixed_K_capacity' else 16,
                         counts=[512]*16 if k=='fixed_K_capacity' else [16]*2)
                    for p in ('fp32','bf16') for k in ('three_update_smoke','fixed_K_capacity')])
            path = base/'cuda_checks.json'
            path.write_text(json.dumps(receipt))
            self.assertTrue(suite.phase_verified(args.outdir, row, 'cuda'))
            for key, value in (('poisson_mode','transport_score'),('fixed_gaussians',1024),
                               ('gpu_uuid','GPU-wrong'),('source_sha256',{})):
                path.write_text(json.dumps(dict(receipt, **{key:value})))
                self.assertFalse(suite.phase_verified(args.outdir, row, 'cuda'))
            for check in receipt['checks']:
                if check['kind']=='fixed_K_capacity':
                    check.update(batch=4, counts=[512]*4)
            path.write_text(json.dumps(receipt))
            self.assertFalse(suite.phase_verified(args.outdir, row, 'cuda'))

    def run_simulation(self, failure_phase=None, busy=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=argparse.Namespace(outdir=root/'output');args.outdir.mkdir()
            rows=[dict(name=name,count_cost=float(cost),poisson_mode=suite.SETTINGS[name][0],
                fixed_gaussians=suite.SETTINGS[name][1],gpu=dict(index=i,uuid=f'GPU-{i}'),
                cuda_command=['fixture','cuda',name],probe_command=['fixture','probe',name],
                training_command=['fixture','training',name]) for i,(name,cost) in enumerate(suite.EXPERIMENTS)]
            plan=dict(runs=rows,source_sha256={})
            verified=set();calls=[]
            class Child:
                pid=12345
                def __init__(self,command,**kwargs):
                    _,phase,name=command;calls.append((phase,name))
                    self.returncode=1 if phase==failure_phase and name==rows[0]['name'] else 0
                    if self.returncode==0:verified.add((phase,name))
                def poll(self):return self.returncode
                def wait(self):return self.returncode
                def terminate(self):self.returncode=-15
                def send_signal(self,_):self.returncode=-15
            previous={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
            try:
                with patch.object(suite,'STORE',root/'locks'),\
                        patch.object(suite,'inventory',return_value=[dict(uuid=f'GPU-{i}',idle=not busy) for i in range(4)]),\
                        patch.object(suite,'phase_verified',side_effect=lambda _,row,phase:(phase,row['name']) in verified),\
                        patch.object(suite.subprocess,'Popen',side_effect=Child),contextlib.redirect_stdout(io.StringIO()):
                    if failure_phase or busy:
                        with self.assertRaises(RuntimeError):suite.execute(args,plan)
                    else:suite.execute(args,plan)
            finally:
                for signum,handler in previous.items():signal.signal(signum,handler)
            status=json.loads((args.outdir/'suite_status.json').read_text())
            return calls,status

    def test_cuda_failure_blocks_formal_training(self):
        calls,state=self.run_simulation('cuda')
        self.assertEqual([x[0] for x in calls],['cuda']*4)
        self.assertFalse(state['formal_training_started'])

    def test_data_probe_failure_blocks_formal_training(self):
        calls,state=self.run_simulation('probe')
        self.assertEqual([x[0] for x in calls],['cuda']*4+['probe']*4)
        self.assertFalse(state['formal_training_started'])

    def test_all_checks_precede_all_formal_runs(self):
        calls,state=self.run_simulation()
        self.assertEqual([x[0] for x in calls],['cuda']*4+['probe']*4+['training']*4)
        self.assertEqual(state['status'],'completed')

    def test_busy_device_starts_nothing(self):
        calls,state=self.run_simulation(busy=True)
        self.assertEqual(calls,[])
        self.assertFalse(state['formal_training_started'])


if __name__=='__main__':unittest.main(verbosity=2)

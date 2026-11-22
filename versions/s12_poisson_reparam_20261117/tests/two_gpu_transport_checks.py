#!/usr/bin/env python3
"""Two-GPU recipes and phase barriers; fixtures never start GPU work."""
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
import run_2gpu as suite


class TwoGPUChecks(unittest.TestCase):
    def test_matched_recipe_and_real_probe(self):
        args=argparse.Namespace(outdir=Path('/tmp/s12_fixture'),image_dir=Path('/images'),partition_file=Path('/partition'))
        commands=[suite.training_command(args,name,cost,'training') for name,cost in suite.EXPERIMENTS]
        normalized=[]
        for command in commands:
            values=list(command)
            for flag in ('--outdir','--count-cost'):
                index=values.index(flag);del values[index:index+2]
            normalized.append(values)
            self.assertNotIn('--resume',command)
            self.assertNotIn('--fixed-gaussians',command)
            self.assertEqual(command[command.index('--batch-size')+1],'4')
            self.assertEqual(command[command.index('--gradient-accumulation')+1],'8')
            self.assertEqual(command[command.index('--early-stop-patience')+1],'10')
        self.assertEqual(*normalized)
        probe=suite.training_command(args,*suite.EXPERIMENTS[0],'probe')
        self.assertEqual(probe[probe.index('--max-steps')+1],'2')
        self.assertEqual(probe[probe.index('--train-limit')+1],'64')
        resumed=suite.training_command(args,*suite.EXPERIMENTS[0],'training',resume=True)
        self.assertIn('--resume',resumed)

    def run_simulation(self, failure_phase=None, busy=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=argparse.Namespace(outdir=root/'output');args.outdir.mkdir()
            rows=[dict(name=name,count_cost=float(cost),gpu=dict(index=i,uuid=f'GPU-{i}'),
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
                        patch.object(suite,'inventory',return_value=[dict(uuid=f'GPU-{i}',idle=not busy) for i in range(2)]),\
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
        self.assertEqual([x[0] for x in calls],['cuda','cuda'])
        self.assertFalse(state['formal_training_started'])

    def test_data_probe_failure_blocks_formal_training(self):
        calls,state=self.run_simulation('probe')
        self.assertEqual([x[0] for x in calls],['cuda','cuda','probe','probe'])
        self.assertFalse(state['formal_training_started'])

    def test_both_checks_precede_both_formal_runs(self):
        calls,state=self.run_simulation()
        self.assertEqual([x[0] for x in calls],['cuda','cuda','probe','probe','training','training'])
        self.assertEqual(state['status'],'completed')

    def test_busy_device_starts_nothing(self):
        calls,state=self.run_simulation(busy=True)
        self.assertEqual(calls,[])
        self.assertFalse(state['formal_training_started'])


if __name__=='__main__':unittest.main(verbosity=2)

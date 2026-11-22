import tempfile
import unittest
from pathlib import Path

import runner
import runner_core as core
from resource_worker import verify_selection_gate


class SupplementTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.manifest=dict(heads=['linear','mlp'],seeds=[17,44,203],
            conditions=['clean','mask25','mask50','mask75','mask90'],pytorch_allocator_limit_gib=8,
            epochs=200,patience=30,batch_size=1024,learning_rate=.001,weight_decay=.01,data_root='/data',
            feature_caches={k:dict(path='/cache/'+k) for k in ['train_clean','val_clean','test_clean',
                'test_mask25','test_mask50','test_mask75','test_mask90']})
        self.phases=runner.task_specs(self.manifest,self.root,self.root/'run')

    def test_only_six_original_model_spatial_attribute_heads(self):
        self.assertEqual({k:len(v) for k,v in self.phases.items()},dict(fit=6,evaluate=30))
        for job in self.phases['fit']:
            self.assertTrue(job['id'].startswith('baseline200_attributes_'))
            cmd=job['command']
            for key,value in [('--readout','spatial'),('--task','attributes'),('--train-condition','clean'),('--fraction','1.0')]:
                self.assertEqual(cmd[cmd.index(key)+1],value)
        self.assertEqual(len({j['receipt'] for jobs in self.phases.values() for j in jobs}),36)

    def test_gate_rejects_unfinished_heads(self):
        matrix=dict(jobs={j['id']:dict(status='pending') for j in self.phases['fit']})
        with self.assertRaisesRegex(ValueError,'All six'):
            runner.open_gate(self.root,self.phases['fit'],matrix,'seal')

    def test_worker_rejects_foreign_checkpoint(self):
        checkpoint=self.root/'best.pt';checkpoint.write_bytes(b'wrong')
        gate=self.root/'gate.json'
        core.write(gate,dict(completed=True,test_used_for_selection=False,expected_head_count=6,
            selected_heads={str(i):str(i) for i in range(6)}))
        with self.assertRaisesRegex(ValueError,'outside'):
            verify_selection_gate(gate,checkpoint)

    def test_both_actual_heads_support_6144_input_and_40_attribute_gradients(self):
        import torch
        from train_probe import build_head
        torch.set_num_threads(2)
        for kind in ['linear','mlp']:
            head=build_head('attributes',kind,readout='spatial')
            logits=head(torch.randn(8,6144))
            self.assertEqual(tuple(logits.shape),(8,40))
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.zeros_like(logits))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))


if __name__=='__main__':unittest.main()

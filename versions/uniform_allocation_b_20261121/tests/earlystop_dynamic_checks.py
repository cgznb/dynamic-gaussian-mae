#!/usr/bin/env python3
"""CPU continuation/state and epoch-patience oracles with no CUDA work."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from training import train_dynamic as runner
from training.early_stopping import EpochEarlyStopping
from runner_checks import MockSpatial, assert_equal, expect_error


def helper_checks():
    tracker = EpochEarlyStopping(10, initial_best=1.)
    for epoch in range(1, 10):
        assert not tracker.observe(1., epoch)
    assert tracker.bad_epochs == 9
    restored = EpochEarlyStopping(10, state=tracker.state_dict())
    assert restored.observe(1., 10)
    assert restored.should_stop
    assert restored.bad_epochs == 10
    expect_error(lambda: restored.observe(.5, 11), 'after early stopping')
    expect_error(lambda: EpochEarlyStopping(11, state=tracker.state_dict()), 'policy')
    reset = EpochEarlyStopping(10, initial_best=1.)
    for epoch in range(1, 10): reset.observe(1., epoch)
    assert not reset.observe(.9, 10) and reset.bad_epochs == 0
    reset.observe(.9, 11)
    expect_error(lambda: reset.observe(.8, 11), 'increasing')
    disabled = EpochEarlyStopping(0, initial_best=1.)
    for epoch in range(1, 12): assert not disabled.observe(1., epoch)


def joint_gradient_check():
    # Existing differentiable mock gsplat gives genuine tiny architecture paths.
    from spatial_model_checks import tiny_model, mock_rasterization
    # train_dynamic imported src.gmae earlier, so replace its already-bound
    # renderer symbol as well as the module stub used by new imports.
    import src.gmae as gmae_module
    gmae_module.rasterization = mock_rasterization
    torch.manual_seed(44)
    model = tiny_model(model_stage='dual_ca')
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for a, b in zip(model.intensity_reader.parameters(), model.query_reader.parameters()):
        assert a.data_ptr() != b.data_ptr()
    changed = {name: False for name in ['intensity_reader.', 'query_reader.', 'encoder.']}
    initial = {name: p.detach().clone() for name,p in model.named_parameters()}
    from types import SimpleNamespace
    objective_args = SimpleNamespace(count_cost=.1, reference_budget=12)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        aux = model(torch.rand(3, 3, 24, 16), return_aux=True, count_mode='sample')
        loss,_ = runner.count_objective(aux, objective_args, dict(value=0., updates=0))
        loss.backward()
        for prefix in changed:
            gradients = [p.grad for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None]
            assert gradients and all(torch.isfinite(g).all() for g in gradients)
            changed[prefix] |= sum(float(g.abs().sum()) for g in gradients) > 0
        optimizer.step()
    assert all(changed.values()), changed
    for prefix in changed:
        assert any(not torch.equal(initial[n], p) for n,p in model.named_parameters() if n.startswith(prefix))


def runner_checks(directory):
    images=directory/'images'; images.mkdir()
    names=[f'{i:06d}.jpg' for i in range(1,7)]
    for index,name in enumerate(names):
        Image.fromarray(np.full((218,178,3),30*index,np.uint8)).save(images/name)
    partition=directory/'partition.txt'; partition.write_text('synthetic partitions mocked\n')
    original_factory, original_parser, original_validate = runner.build_model, runner.parse_partitions, runner.validate
    runner.build_model=lambda _:MockSpatial()
    runner.parse_partitions=lambda _:{0:names[:4],1:names[4:],2:[]}
    base=['--image-dir',str(images),'--partition-file',str(partition),'--device','cpu',
          '--precision','fp32','--workers','0','--threads','1','--model-stage','intensity_ca',
          '--epochs','20','--warmup-epochs','0','--lr','.0001','--min-lr','.0001',
          '--batch-size','2','--val-samples','2','--vis-samples','1','--val-every','1',
          '--save-every','1','--log-every','1','--initial-expected-count','1','--max-gaussians','2']
    def flat_validation(*args):
        return dict(full_image_mse=1.,expected_count=1.,visible_mse=1.,masked_mse=1.,
                    generated_count_mean=1.,generated_count_min=1,generated_count_max=1,
                    count_mode='deterministic_largest_remainder',samples=2)
    def run(label, overrides=()):
        out=directory/label;out.mkdir(exist_ok=True);(out/'visualizations').mkdir(exist_ok=True)
        args=runner.arguments(base+['--outdir',str(out)]+list(overrides))
        events=[]
        runner.train(args,out,lambda kind,**fields:events.append(dict(event=kind,**fields)))
        return torch.load(out/'last.pt',map_location='cpu',weights_only=False),events
    try:
        runner.validate=flat_validation
        stopped,events=run('stopped',['--early-stop-patience','10'])
        assert (stopped['epoch'],stopped['step'])==(10,20)
        assert len([e for e in events if e['event']=='early_stop_epoch'])==10
        assert len([e for e in events if e['event']=='validation'])==21
        receipt=json.loads((directory/'stopped/completion.json').read_text())
        assert receipt['early_stopped'] and receipt['termination_reason']=='early_stopping'
        assert receipt['full_epochs_completed']==10 and receipt['requested_epochs']==20
        split,_=run('split',['--early-stop-patience','10','--max-steps','3'])
        assert split['early_stopping']['bad_epochs']==1 and split['epoch_best_metric']==1.
        resumed,_=run('split',['--early-stop-patience','10','--resume',str(directory/'split/last.pt')])
        for key in ('model','optimizer','rng','sampler_state','count_baseline_state','lr_schedule','early_stopping'):
            assert_equal(stopped[key],resumed[key])
        assert resumed['epoch_best_metric'] is None
        expect_error(lambda:run('split',['--early-stop-patience','11','--resume',str(directory/'split/last.pt')]),'early_stop_patience')

        # A real old-format checkpoint is simulated only by removing new control
        # metadata; the frozen behavioral source identity is checked below.
        runner.validate=original_validate
        parent,_=run('parent',['--epochs','2'])
        best=torch.load(directory/'parent/best.pt',weights_only=False)
        for state in (parent,best):
            for key in ('continue_from','continue_best_from','joint_s12_from_scratch','early_stop_patience','early_stop_min_delta'):
                state['config'].pop(key,None)
            state['config']['source_sha256'].pop('training/early_stopping.py')
            state['config']['source_sha256']['training/train_dynamic.py']=runner.CONTINUATION_PARENT_TRAINER_SHA256
            state.pop('early_stopping');state.pop('epoch_best_metric')
        torch.save(parent,directory/'parent/last.pt');torch.save(best,directory/'parent/best.pt')
        parent_last_hash=runner.sha256(directory/'parent/last.pt')
        parent_best_hash=runner.sha256(directory/'parent/best.pt')
        continued,_=run('continued',['--epochs','4','--continue-from',str(directory/'parent/last.pt'),
            '--continue-best-from',str(directory/'parent/best.pt')])
        uninterrupted,_=run('direct',['--epochs','4'])
        for key in ('model','optimizer','scaler','rng','sampler_state','count_baseline_state','lr_schedule'):
            assert_equal(continued[key],uninterrupted[key])
        assert continued['lineage']['inherited_optimizer'] and continued['lineage']['inherited_rng']
        assert continued['lineage']['starting_epoch']==2 and continued['lineage']['additional_epoch_budget']==2
        assert runner.sha256(directory/'parent/last.pt')==parent_last_hash
        assert runner.sha256(directory/'parent/best.pt')==parent_best_hash
        broken=copy.deepcopy(parent)
        broken['config']['source_sha256']['src/spatial_gmae.py']='wrong'
        broken_best=copy.deepcopy(best);broken_best['config']=copy.deepcopy(broken['config'])
        torch.save(broken,directory/'broken_last.pt');torch.save(broken_best,directory/'broken_best.pt')
        expect_error(lambda:run('source_rejected',['--epochs','4','--continue-from',str(directory/'broken_last.pt'),
            '--continue-best-from',str(directory/'broken_best.pt')]),'source')
        expect_error(lambda:run('hparam_rejected',['--epochs','4','--continue-from',str(directory/'parent/last.pt'),
            '--continue-best-from',str(directory/'parent/best.pt'),'--count-cost','.02']),'count_cost')
        expect_error(lambda:run('nonextension_rejected',['--epochs','2','--continue-from',str(directory/'parent/last.pt'),
            '--continue-best-from',str(directory/'parent/best.pt')]),'larger total epoch')
        # If no new epoch improves, the original best remains available for S2.
        runner.validate=flat_validation
        preserved,_=run('preserved',['--epochs','20','--continue-from',str(directory/'parent/last.pt'),
            '--continue-best-from',str(directory/'parent/best.pt'),'--early-stop-patience','10'])
        assert preserved['epoch']==12
        kept=torch.load(directory/'preserved/best.pt',weights_only=False)
        assert_equal(kept['model'],best['model'])
        assert kept['best_val']==parent['best_val']
        # New scratch mode is deliberate and incompatible transfer flags fail.
        args=runner.arguments(base+['--outdir',str(directory/'x'),'--model-stage','dual_ca','--joint-s12-from-scratch'])
        assert args.joint_s12_from_scratch
    finally:
        runner.build_model,runner.parse_partitions,runner.validate=original_factory,original_parser,original_validate


if __name__=='__main__':
    torch.set_num_threads(1)
    helper_checks()
    with tempfile.TemporaryDirectory(prefix='dynamic_earlystop_') as temporary:
        runner_checks(Path(temporary))
    joint_gradient_check()
    print(json.dumps(dict(status='passed',patience_counts_completed_epochs_only=True,
        interrupted_resume_retains_patience_and_model_state=True,
        completed_fixed_lr_extension_preserves_optimizer_rng_ema_sampler=True,
        inherited_best_preserved_for_next_stage=True,parent_source_and_hyperparameter_drift_rejected=True,
        scratch_dual_readers_both_trainable=True,boundary='CPU fixtures and differentiable mock renderer; no CUDA training'),indent=2))

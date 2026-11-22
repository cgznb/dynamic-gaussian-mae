#!/usr/bin/env python3
"""Resume oracle: actual tiny transport model, synthetic data, mock rendering."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
from spatial_model_checks import mock_rasterization
from runner_checks import assert_equal, expect_error
from training import train_dynamic as runner
from training.reparam_runtime import SamplingGenerators
import src.gmae as gmae_module
gmae_module.rasterization = mock_rasterization
torch.set_num_threads(1)


def main(mode='transport_score', fixed=None):
    original_config = runner.MODEL_CONFIG
    original_data, original_parse = runner.CelebA, runner.parse_partitions
    runner.MODEL_CONFIG = dict(image_size=(24,16),patch_size=8,encoder_dim=16,encoder_depth=1,
        encoder_heads=2,encoder_dim_head=8,decoder_dim=16,decoder_depth=1,decoder_heads=2,
        decoder_dim_head=8,masking_ratio=.65,dropout=.1,emb_dropout=0.,channels=3,
        num_gaussians=5,add_gauss_pos=False)
    class TinyData(original_data):
        def __getitem__(self,index): return super().__getitem__(index)[:,:24,:16]
    runner.CelebA = TinyData
    try:
        with tempfile.TemporaryDirectory(prefix='s12_transport_runner_') as temporary:
            directory = Path(temporary)
            images = directory/'images'; images.mkdir()
            names = [f'{i:06d}.png' for i in range(7)]
            rng = np.random.default_rng(17)
            for name in names:
                Image.fromarray(rng.integers(0,256,(218,178,3),dtype=np.uint8)).save(images/name)
            partition = directory/'partition.txt'; partition.write_text('synthetic CPU fixture\n')
            runner.parse_partitions = lambda _: {0:names[:5],1:names[5:],2:[]}
            base = ['--image-dir',str(images),'--partition-file',str(partition),'--outdir',str(directory),
                '--device','cpu','--precision','fp32','--workers','0','--threads','1',
                '--model-stage','dual_ca','--joint-s12-from-scratch','--poisson-mode',mode,
                '--epochs','3','--warmup-epochs','0','--lr','.001','--min-lr','.001',
                '--batch-size','2','--gradient-accumulation','2','--reader-heads','2',
                '--intensity-grid','2','2','--max-gaussians','8','--initial-expected-count','4',
                '--reference-budget','8','--val-samples','2','--vis-samples','1',
                '--val-every','2','--save-every','1','--log-every','1','--sampling-gradient-every','1']
            if fixed is not None:
                base += ['--fixed-gaussians',str(fixed),'--count-cost','0']
            def run(name,steps,resume=None,extra=()):
                out = directory/name;out.mkdir(exist_ok=True);(out/'visualizations').mkdir(exist_ok=True)
                argv = base+['--outdir',str(out),'--max-steps',str(steps)]
                if resume: argv += ['--resume',str(resume)]
                args = runner.arguments(argv+list(extra))
                events=[]
                runner.train(args,out,lambda kind,**fields:events.append(dict(event=kind,**fields)))
                return torch.load(out/'last.pt',map_location='cpu',weights_only=False),events,args
            initial,_,_ = run('resumed',1)
            resumed,events,args = run('resumed',6,directory/'resumed/last.pt')
            direct,direct_events,_ = run('direct',6)
            for key in ('model','optimizer','scaler','rng','sampling_rng','lr_schedule','sampler_state','count_baseline_state','early_stopping'):
                assert_equal(resumed[key],direct[key])
            assert (resumed['epoch'],resumed['next_batch'],resumed['step']) == (3,0,6)
            assert resumed['variant'] == runner.model_variant('dual_ca',fixed,mode)
            assert resumed['count_baseline_state']['updates'] == 6
            training = [e for e in direct_events if e['event']=='train']
            assert [e['optimizer_group_samples'] for e in training] == [4,1]*3
            if mode == 'density_score':
                assert all(e['position_rate_grad_norm']==0 for e in training)
                assert any(e['spatial_score_rate_grad_norm']>0 for e in training)
            else:
                assert any(e['position_rate_grad_norm']>0 for e in training)
            if fixed is not None:
                assert all(e['total_rate_grad_norm']==0 for e in training)
                assert all(e['sampled_count_min']==fixed and e['sampled_count_max']==fixed for e in training)
            assert any(e['intensity_reader_grad_norm']>0 for e in training[1:])
            assert all(e['cdf_residual_max'] < 2e-6 for e in training)
            assert 'random_hard' in direct['last_validation']
            assert not direct['last_validation']['random_hard']['selection_used']
            assert direct['last_validation']['count_mode'] == ('fixed_total_and_sobol_transport' if fixed is not None else 'rounded_bounded_expectation_and_sobol_transport')
            model=runner.build_model(args).train()
            global_state=runner.rng_state()
            streams=SamplingGenerators('cpu',args.seed);stream_state=streams.state_dict()
            runner.validate(model,TinyData(images,names[5:]),args,directory/'direct',100,
                            sampling_mode='sample')
            assert_equal(global_state,runner.rng_state())
            assert_equal(stream_state,streams.state_dict())
            for flag,value in (('--density-bandwidth-cells','.8'),('--eval-position-seed','99')):
                expect_error(lambda:run('resumed',6,directory/'resumed/last.pt',[flag,value]),'manifest')
            for key in ('sampling_rng','variant'):
                corrupt=copy.deepcopy(initial)
                corrupt[key]=None if key=='sampling_rng' else 'spatial_dual_ca_v1'
                path=directory/f'bad_{key}.pt';torch.save(corrupt,path)
                expect_error(lambda:run('bad_resume_'+key,6,path))
            for extra in (['--fixed-gaussians','9','--count-cost','0'],['--model-stage','intensity_ca'],
                          ['--transfer-from','parent.pt'],['--density-uniform-mix','0']):
                with contextlib.redirect_stderr(io.StringIO()):
                    try: runner.arguments(base+extra)
                    except SystemExit as error: assert error.code != 0
                    else: raise AssertionError('invalid configuration accepted')
            if fixed is not None:
                other = 'density_score' if mode == 'transport_score' else 'transport_score'
                expect_error(lambda:run('resumed',6,directory/'resumed/last.pt',['--poisson-mode',other]),'manifest')
            result=dict(status='passed',poisson_mode=mode,fixed_gaussians=fixed,actual_tiny_transport_model=True,synthetic_optimizer_steps=6,
                model_optimizer_global_and_sampling_rng_resume_exact=True,
                short_accumulation_groups_and_singleton_baseline=True,
                deterministic_and_random_validation_rng_isolated=True,
                variant_sampling_config_and_rng_corruption_rejected=True,
                mode_correct_spatial_gradient_and_later_s1_reader_gradient_nonzero=True,
                boundary='CPU tiny model and differentiable mock renderer; no CUDA or efficacy claim')
    finally:
        runner.MODEL_CONFIG=original_config;runner.CelebA=original_data;runner.parse_partitions=original_parse
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()

"""CPU-only mechanism tests using tiny real-family models and a fake renderer.

These tests do not establish real-checkpoint CUDA/gsplat parity; --smoke-test does.
"""
from __future__ import annotations
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from .adapter import ModelAdapter, load_source
from .common import Stage, verify_stage_completion


def fake_renderer(means,quats,scales,opacities,colors,viewmat,ks,width,height,**kwargs):
    batch_shape=means.shape[:-2]
    signal=(colors.float()*opacities[...,None]).mean(-2)+means.float().mean(-2)*.01
    if 'covars' in kwargs: signal=signal+kwargs['covars'].mean((-3,-2,-1))[...,None]*.01
    signal=signal.sigmoid()
    image=signal[...,None,None,None,:].expand(*batch_shape,1,height,width,3).contiguous()
    return image,torch.ones_like(image[...,:1]),{}


def adapter_for(model,data,family):
    adapter=ModelAdapter.__new__(ModelAdapter)
    adapter.family=family; adapter.model=model.eval().requires_grad_(False)
    adapter.device=torch.device('cpu'); adapter.data=data
    adapter.focal=150. if family=='count' else 560.
    adapter.scale=1.
    return adapter


def check_adapter(family,root):
    source,data=load_source(root,family)
    kwargs=dict(image_size=16,patch_size=4,encoder_dim=32,encoder_depth=1,encoder_heads=4,encoder_dim_head=8,
                decoder_dim=32,decoder_depth=1,decoder_heads=4,decoder_dim_head=8,rasterizer_fn=fake_renderer)
    camera=dict(camera_dim=32,camera_heads=4,camera_trunk_depth=1,camera_reader_depth=1,camera_iterations=2)
    images=torch.rand(2,3,16,16)
    trials=[]
    for variant in ('fixed','camera_head','camera_token'):
        modes=('none','hard') if family=='symbreak' else ('none',)
        for mode in modes:
            if family=='count':
                model=source.build_imagenet_count_only_camera_model(variant,{**kwargs,'max_gaussians':8,'initial_expected_count':4.,'intensity_grid':(2,2),'reader_heads':4,'fourier_bands':2},camera)
            else:
                model=source.build_paper_exact_gmae_model(variant,{**kwargs,'num_gaussians':8,'canonical_mode':mode,'camera_shift_mode':'principal_point',
                                                                'camera_max_log_focal_delta':.5,'camera_max_shift':.5,'batched_rasterize':True},camera)
            adapter=adapter_for(model,data,family)
            for mask in (0.,.75):
                perm=data.deterministic_patch_perm(1044,torch.tensor([2,9]),model.num_patches)
                forced_values=(None,torch.tensor([0,3]),torch.tensor([1,7])) if family=='count' else (None,)
                for forced in forced_values:
                    state=adapter.decode(images,mask,perm,forced_counts=forced)
                    actual=adapter.render(state)
                    native_kwargs=dict(focal_length=adapter.focal,scale_factor=1.,masking_ratio=mask,rand_perm=perm,return_imgs=True)
                    if family=='count': native_kwargs.update(count_mode='deterministic',forced_counts=forced)
                    expected=model(images,**native_kwargs)[1]
                    error=float((actual-expected).abs().max())
                    if error>1e-7: raise AssertionError((family,variant,mode,mask,error))
                    if forced is not None and forced[0]==0:
                        assert torch.equal(actual[0],torch.ones_like(actual[0]))
                    copies=[tuple(t.clone() for t in g) for g in state['gaussians']]
                    adapter.render(state,torch.tensor([adapter.focal*1.2,.1,-.2]))
                    assert all(torch.equal(a,b) for old,new in zip(copies,state['gaussians']) for a,b in zip(old,new))
                    trials.append({'variant':variant,'canonical_mode':mode,'mask':mask,'counts':state['counts'].tolist(),'native_max_abs':error})
            cls,mean=adapter.encode(images)
            assert cls.shape==mean.shape==(2,32)
    return trials


def test_receipts():
    with tempfile.TemporaryDirectory() as tmp:
        entry={'id':'fixture','checkpoint_sha256':'a'}
        stage=Stage(tmp,'example',{'entry':entry},{'n':3})
        assert not stage.done()
        (stage.root/'artifact.txt').write_text('sealed')
        stage.finish({'n':3},['artifact.txt'])
        assert stage.done() and verify_stage_completion(stage.root,entry)
        (stage.root/'artifact.txt').write_text('broken')
        try: verify_stage_completion(stage.root,entry)
        except ValueError: pass
        else: raise AssertionError('Tampered artifact accepted')


def test_layers_and_estimators():
    from .layer2 import layer_cuts,compute_layer_maps
    from .estimators import segmentation_counts,evaluate_boundaries_bin
    assert layer_cuts(512,64)==list(range(8,513,8))
    assert layer_cuts(512,16)==list(range(32,513,32))
    assert layer_cuts(0,64)==[0]*64
    assert layer_cuts(3,4)==[0,1,2,3]
    # Canonicalization safety: layer maps only receive already decoded tensors.
    # A render-only fixture has no decode function, so a re-decode would fail.
    class RenderOnly:
        device=torch.device('cpu')
        model=type('Shape',(),{'image_size':(8,8)})()
        def render_one(self,gaussians,camera):
            return torch.ones(8,8,3)*(1-len(gaussians[0])*.02)
    adapter=RenderOnly()
    for count in (0,3,512):
        gaussian=tuple(torch.zeros(shape) for shape in ((count,3),(count,4),(count,3),(count,),(count,3)))
        maps=compute_layer_maps(adapter,gaussian,None,'fixture')
        assert maps['depth_L64'].shape==(8,8)
        assert int(maps['depth_L64'].max())<=64
        if not count: assert not maps['depth_L64'].any()
    gt=np.array([[0,1],[255,2]],dtype=np.uint8)
    assert segmentation_counts(np.ones_like(gt,dtype=bool),gt)['intersection']==2
    edge=np.zeros((16,16),dtype=bool); edge[:,8]=True
    assert tuple(evaluate_boundaries_bin(edge,[edge]))==(16,16,16,16)



def test_probe_resume():
    from . import layer3
    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(123)
        train=torch.randn(64,8)
        labels=torch.arange(64)%7
        evaluation=torch.randn(17,8)
        eval_labels=torch.arange(17)%7
        identity={"entry":{"id":"cpu_fixture"}}
        reference=Stage(tmp,'reference',identity,{'epochs':3})
        layer3.train_cached_head(train,labels,evaluation,eval_labels,torch.device('cpu'),reference,epochs=3,warmup_epochs=1,batch_size=16)
        resumed=Stage(tmp,'resumed',identity,{'epochs':3})
        original=layer3.atomic_torch_save
        def interrupt_after_first(path,value):
            original(path,value)
            if Path(path).name=='last.pt' and value['epoch']==1:
                raise InterruptedError('simulated preemption after atomic epoch checkpoint')
        layer3.atomic_torch_save=interrupt_after_first
        try:
            layer3.train_cached_head(train,labels,evaluation,eval_labels,torch.device('cpu'),resumed,epochs=3,warmup_epochs=1,batch_size=16)
        except InterruptedError:
            pass
        finally:
            layer3.atomic_torch_save=original
        layer3.train_cached_head(train,labels,evaluation,eval_labels,torch.device('cpu'),resumed,epochs=3,warmup_epochs=1,batch_size=16)
        expected=torch.load(reference.root/'head_final.pt',map_location='cpu',weights_only=False)['head']
        actual=torch.load(resumed.root/'head_final.pt',map_location='cpu',weights_only=False)['head']
        assert all(torch.equal(expected[key],actual[key]) for key in expected)
        assert reference.summary()['final']==resumed.summary()['final']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--family',choices=['count','symbreak'])
    parser.add_argument('--source-root')
    parser.add_argument('--estimators',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(44)
    test_receipts()
    trials=check_adapter(args.family,args.source_root) if args.family else []
    if args.estimators:
        test_layers_and_estimators()
        test_probe_resume()
    print(json.dumps({'status':'passed','device':'cpu','family':args.family,'trials':trials,'estimator_tests':args.estimators},indent=2))


if __name__=='__main__': main()

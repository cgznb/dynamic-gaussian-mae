#!/usr/bin/env python3
"""CPU verification of checkpoint identity, masking and the full job grid."""
from pathlib import Path
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
import ast
import copy
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'source'))
import torch
import run_fixed
from data import CelebADataset
from encoder import FrozenEncoder, make_visible_mask
import extract_fixed


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main():
    torch.set_num_threads(2)
    manifest = json.loads((ROOT/'suite.json').read_text())
    run_fixed.validate_protocol(manifest)
    phases = run_fixed.task_specs(manifest, ROOT, Path(manifest['data_root']), ROOT/'run')
    counts = {key:len(value) for key,value in phases.items()}
    assert counts == dict(features_train_val=6,fit=63,features_test=6,evaluate=63,retrieval=9)
    assert len({j['id'] for jobs in phases.values() for j in jobs}) == 147
    assert [j['id'].split('_attributes_')[0] for j in phases['fit'][:3]] == manifest['selected_model_ids']
    for name, expected in manifest['scientific_workers_match_reference'].items():
        assert sha(ROOT/'source'/name) == expected
    rejected = []
    for key,value in [('encoder_frozen',False),('mask_ratio',0.25),('head','linear'),('selection_condition','clean'),('seeds',[44]),('test_gallery_mask_seed',1044)]:
        changed = copy.deepcopy(manifest)
        changed[key]=value
        try:
            run_fixed.validate_protocol(changed)
        except ValueError:
            rejected.append(key)
        else:
            raise AssertionError(f'Invalid protocol accepted: {key}')
    image, name = CelebADataset(Path(manifest['data_root']), ['000001.jpg'])[0]
    checks = []
    for model in manifest['models']:
        path=ROOT/model['checkpoint']
        assert sha(path)==model['checkpoint_sha256']==model['original_checkpoint_sha256']
        encoder=FrozenEncoder.load(path)
        assert not any(p.requires_grad for p in encoder.parameters())
        mask=make_visible_mask([name],'mask75',1044,encoder.num_patches)
        gallery=make_visible_mask([name],'mask75',2044,encoder.num_patches)
        assert encoder.num_patches==572 and int(mask.sum())==143 and not torch.equal(mask,gallery)
        visible=mask.reshape(1,1,26,22).repeat_interleave(8,2).repeat_interleave(8,3)
        changed=torch.where(visible,image.unsqueeze(0),torch.ones_like(image.unsqueeze(0)))
        with torch.inference_mode():
            outputs=encoder(image.unsqueeze(0),mask)
            perturbed=encoder(changed,mask)
        for key,width in [('global',384),('cls',384),('mean_cls',768),('spatial',6144)]:
            assert outputs[key].shape==(1,width) and torch.isfinite(outputs[key]).all()
            assert torch.equal(outputs[key],perturbed[key]),(model['id'],key)
        assert torch.equal(outputs['mean_cls'],torch.cat((outputs['global'],outputs['cls']),1))
        checks.append(dict(model=model['id'],epoch=model['original_epoch'],strict_original_spatial_checkpoint_load=True,
            all_parameters_frozen=True,mask75_visible_patches=143,finite_readout_dimensions=[384,384,768,6144],
            hidden_pixel_perturbation_max_error=0.0,query_gallery_masks_differ=True))
    cache_checks=[]
    with TemporaryDirectory(prefix='cpu_verify_',dir=ROOT) as temporary:
        signatures=[]
        views=[]
        for seed in [1044,2044]:
            target=Path(temporary)/str(seed)
            args=['--checkpoint',str(ROOT/manifest['models'][0]['checkpoint']), '--data-root',manifest['data_root'],
                '--split','train','--condition','mask75','--model-id',manifest['models'][0]['id'],
                '--mask-seed',str(seed),'--limit','2','--device','cpu','--workers','0','--batch-size','2','--outdir',str(target)]
            receipt=extract_fixed.main(args)
            resumed=extract_fixed.main(args)
            assert receipt['completed'] and resumed['completed']
            metadata=json.loads((target/'metadata.json').read_text())
            signatures.append(metadata['extraction_signature']);views.append(metadata['view_signature'])
            cache_checks.append(dict(seed=seed,samples=2,extracted_and_resume_verified=True))
        assert signatures[0]==signatures[1] and views[0]!=views[1]
    for path in (ROOT/'source').rglob('*.py'):
        ast.parse(path.read_text(),filename=str(path))
    report=dict(passed=True,checked_at=datetime.now(timezone.utc).isoformat(),gpu_training_started=False,
        cuda_initialized=torch.cuda.is_initialized(),models=checks,jobs=counts,total_jobs=147,
        rejected_protocol_mutations=rejected,bounded_cpu_training_cache_extraction=cache_checks,
        scientific_workers_unchanged=True)
    assert report['cuda_initialized'] is False
    (ROOT/'preparation_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,models=len(checks),jobs=counts,cuda_initialized=False)))


if __name__=='__main__':
    main()

#!/usr/bin/env python3
"""Prepare isolated native Uniform Gaussian diagnostics; never use CUDA here."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REFERENCE = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_camera_six_downstream_20261125/decoder')
PROBES = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_uniform_three_mask75_downstream_20261129')
DEST = PROBES.parent / 'gmae_uniform_three_gaussian_downstream_20261129'
TRAIN_SOURCE = Path('/personal_fast_storage/GMAE/versions/uniform_allocation_b_20261121')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def write(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def main():
    if DEST.exists():
        raise FileExistsError(f'Refusing to overwrite {DEST}')
    DEST.mkdir(parents=True)
    shutil.copytree(REFERENCE/'source', DEST/'source', ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (DEST/'run').mkdir()
    (DEST/'data').mkdir()
    for name in ['env','vendor']:
        (DEST/name).symlink_to((REFERENCE/name).resolve(),target_is_directory=True)
    for name in ['voc2012','bsds500']:
        (DEST/'data'/name).symlink_to((REFERENCE/'data'/name).resolve(),target_is_directory=True)
        shutil.copyfile(REFERENCE/'data'/f'{name}_download.json',DEST/'data'/f'{name}_download.json')
    probe = json.loads((PROBES/'suite.json').read_text())
    inventory=[]
    for entry in probe['models']:
        model_id=entry['id']
        root=Path(entry['original_checkpoint']).parent
        cfg=json.loads((root/'config.json').read_text())
        snapshot=DEST/'model_sources'/model_id
        source=snapshot/'source'
        source.mkdir(parents=True)
        hashes={}
        for rel,expected in cfg['source_sha256'].items():
            original=TRAIN_SOURCE/rel
            if sha(original)!=expected:
                raise ValueError(f'Training source identity mismatch: {original}')
            target=source/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(original,target)
            hashes[rel]=sha(target)
        (source/'src/__init__.py').write_text('')
        hashes['src/__init__.py']=sha(source/'src/__init__.py')
        checkpoint=snapshot/'best.pt'
        shutil.copyfile(PROBES/entry['checkpoint'],checkpoint)
        if sha(checkpoint)!=entry['checkpoint_sha256']:
            raise ValueError('Checkpoint snapshot differs')
        for name in ['config.json','manifest.json','lineage.json','completion.json','validation_filenames.json']:
            shutil.copyfile(root/name,snapshot/name)
        completion=json.loads((root/'completion.json').read_text())
        inventory.append(dict(id=model_id,label=entry['label'],checkpoint=str(checkpoint),
            checkpoint_sha256=entry['checkpoint_sha256'],original_checkpoint=entry['original_checkpoint'],
            run=str(root),snapshot=str(snapshot),source=str(source),source_sha256=hashes,
            selected_epoch=entry['original_epoch'],selected_step=entry['original_step'],
            selected_reconstruction_mse=entry['selected_reconstruction_mse'],
            model_stage=cfg['model_stage'],variant=entry['variant'],allocation_mode=cfg['allocation_mode'],
            fixed_gaussians=cfg['fixed_gaussians'],max_gaussians=cfg['max_gaussians'],
            pretraining_seed=44,pretraining_budget_epochs=200,full_epochs_completed=entry['full_epochs_completed'],
            pretraining_complete=True,model_config=cfg,completion=completion,
            dataset_manifest=json.loads((root/'manifest.json').read_text()),
            checkpoint_selection='pretraining validation-best full_image_mse; downstream labels unused'))
    write(DEST/'models.json',dict(models=inventory,source_probe_suite=str(PROBES),
        source_probe_suite_sha256=sha(PROBES/'suite.json')))
    for name in ['prepare_cpu.py','exclusive_entry.py']:
        shutil.copyfile(HERE/name,DEST/'source'/name)
    for name in ['launch_1gpu.sh','README_ZH.md']:
        shutil.copyfile(HERE/name,DEST/name)
    (DEST/'launch_1gpu.sh').chmod(0o755)
    p=DEST/'source/common.py';text=p.read_text()
    text=text.replace("name='decoder_layers_native_camera_mask75_v1'", "name='decoder_layers_native_uniform_mask75_v1'")
    text=text.replace("native_camera='preserve predicted focal and translations in all rerenders'", "native_camera='preserve native fixed orthographic focal150 and zero translations in all rerenders'")
    text=text.replace("'200-epoch versus 300-epoch checkpoints have different training budgets; all use 512 Gaussians'", "'Uniform checkpoints stop at epochs99/122/85; best89/112/75; native dynamic K versus fixed512/1024 budgets differ'")
    text=text.replace("cpu_workers=2, cuda_allocator_fraction=0.10,", "cpu_workers=2, cuda_allocator_fraction=0.10, count_mode='native deterministic evaluation; uniform allocation preserved',")
    p.write_text(text)
    p=DEST/'source/infer.py';text=p.read_text()
    old="""    build_camera_model=importlib.import_module(package+'.gmae_camera').build_camera_model
    variant=config['variant']
    if variant not in {'fixed','camera_head','camera_token'}:raise RuntimeError('Unsupported camera variant')
    model=build_camera_model(variant,config['model'],config.get('camera',{}))"""
    new="""    if config['allocation_mode'] != 'uniform' or config['intensity_model']['allocation_mode'] != 'uniform':
        raise RuntimeError('Native Uniform allocation identity differs')
    if config['fixed_gaussians'] != spec['fixed_gaussians'] or config['intensity_model'].get('fixed_gaussians') != spec['fixed_gaussians']:
        raise RuntimeError('Fixed Gaussian count identity differs')
    if config['model_stage'] != 'dual_ca' or p['epoch'] != spec['selected_epoch']:
        raise RuntimeError('Model stage or validation-best epoch differs')
    SpatialIntensityGMAE=importlib.import_module(package+'.spatial_gmae').SpatialIntensityGMAE
    kwargs=dict(config['model'],**config['intensity_model'],model_stage=config['model_stage'])
    for key in ['reader_heads','reader_depth','reader_chunk_size','reader_dropout','reader_ffn_ratio']:
        kwargs[key]=config[key]
    model=SpatialIntensityGMAE(**kwargs)
    if model.allocation_mode != 'uniform' or model.fixed_gaussians != spec['fixed_gaussians']:
        raise RuntimeError('Constructed model changed native count/allocation policy')"""
    assert old in text
    text=text.replace(old,new)
    p.write_text(text)
    p=DEST/'source/smoke_pipeline.py';text=p.read_text()
    text=text.replace('One image per external dataset and camera architecture', 'One image per external dataset and Uniform checkpoint')
    old="""    representatives=[]
    for variant in ['fixed','camera_head','camera_token']:
        representatives.append(next(m['id'] for m in inventory if m['variant']==variant and m['pretraining_budget_epochs']==200))"""
    assert old in text
    text=text.replace(old,"    representatives=[m['id'] for m in inventory]")
    p.write_text(text)
    p=DEST/'source/controller.py';text=p.read_text()
    text=text.replace('six native camera checkpoints', 'three native Uniform checkpoints')
    # CPU selection/hashing is also required when a suite has already been sealed.
    text=text.replace("    for spec in suite['models']:\n        if sha(spec['checkpoint'])!=spec['checkpoint_sha256']:raise RuntimeError('Frozen checkpoint changed')", "    for spec in suite['models']:\n        if sha(spec['checkpoint'])!=spec['checkpoint_sha256']:raise RuntimeError('Frozen checkpoint changed')\n        for rel,expected in spec['source_sha256'].items():\n            if sha(Path(spec['source'])/rel)!=expected:raise RuntimeError('Frozen model source changed')")
    text=text.replace("        assert_idle()\n        run_formal(suite)", "        assert_idle()\n        atomic_json(ROOT/'run/launch_receipt.json',dict(at=now(),pid=os.getpid(),command=sys.argv,\n            gpu_uuid=GPU_UUID,preflight_only=False,foreground=True,suite_sha256=sha(ROOT/'suite.json')))\n        run_formal(suite)")
    p.write_text(text)
    p=DEST/'source/report.py';text=p.read_text()
    text=text.replace('六个 checkpoint 均为512个高斯；200与300 epoch训练预算不同', '三组采用原生动态高斯数／固定512／固定1024；最佳epoch89／112／75，训练时长不同')
    text=text.replace('All models use 512 Gaussians; 200 vs 300 epochs differ in training budget. Native learned cameras preserved.', 'Uniform allocation: native dynamic K / fixed512 / fixed1024. Best epochs89 /112 /75; unequal pretraining durations.')
    p.write_text(text)
    subprocess.run(['bash',str(DEST/'launch_1gpu.sh'),'--prepare-cpu'],check=True)
    subprocess.run(['bash',str(DEST/'launch_1gpu.sh'),'--check-only'],check=True)
    print(json.dumps(dict(root=str(DEST),cpu_prepared=True,gpu_launched=False,inference_jobs=12,quantitative_jobs=6)))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Read sealed GMAE experiment receipts; write an isolated comparison export."""
import csv, hashlib, json, pathlib, collections, math, sys, statistics

OUT = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path('/projects/xts0030/public/cxx/planned_tasks')

def read(p, default=None):
    return json.loads(pathlib.Path(p).read_text()) if pathlib.Path(p).is_file() else default

def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def csvout(name, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)

def unwrap(m):
    while isinstance(m.get('source_model'),dict): m=m['source_model']
    return m

def inventory():
    suites=[];excluded=[];models={}
    for d in sorted(ROOT.glob('gmae*')):
        for p in [d,d/'decoder',d/'probes']:
            if not (p/'suite.json').is_file():continue
            s=read(p/'suite.json');c=read(p/'run/completion.json',{})
            result=read(p/'run/results_summary.json')
            if result is None:
                if 'downstream' in d.name or 'decoder_layers' in d.name:
                    matrix=read(p/'run/matrix.json',{})
                    excluded.append({'suite':str(p.relative_to(ROOT)),'path':str(p),'completion':c,'matrix':matrix})
                continue
            suite={'id':str(p.relative_to(ROOT)),'path':str(p),'manifest':s,'completion':c,
                   'kind':'decoder' if 'models' in result else 'probes', 'result':result}
            suites.append(suite)
            for m0 in s['models']:
                m=unwrap(m0);cfg=m.get('model_config',{})
                cp=m.get('original_checkpoint',m.get('snapshot',{}).get('source',''))
                run=m.get('run',cfg.get('outdir',str(pathlib.Path(cp).parent) if cp else None))
                step=m.get('original_step',m.get('selected_step'))
                key=f'{run}::{step}'
                if key not in models:
                    models[key]={'id':m0['id'],'aliases':[],'run':run,'step':step,'appearances':[]}
                x=models[key]
                if m0['id'] not in x['aliases']:x['aliases'].append(m0['id'])
                x['appearances'].append({'suite':suite['id'],'model_id':m0['id'],'manifest':m,'outer_manifest':m0})
    for m in models.values():
        p=pathlib.Path(m['run']);m['training']={n:read(p/(n+'.json'),{}) for n in ['config','resume_config','lineage','completion','progress','manifest','parent_completion_75ep']}
        m['validation_events']=[];m['event_types']=collections.Counter()
        if (p/'events.jsonl').is_file():
            for line in (p/'events.jsonl').open():
                try:e=json.loads(line)
                except (ValueError,TypeError):continue
                m['event_types'][e.get('event',e.get('type','?'))]+=1
                if e.get('step')==m['step'] and ('val' in e.get('event',e.get('type','')) or 'full_image_mse' in e):m['validation_events'].append(e)
    dump('inventory_raw.json',{'suites':suites,'excluded':excluded,'models':list(models.values())})
    print(json.dumps({'completed_result_suites':len(suites),'unique_snapshots':len(models),'excluded':len(excluded),'model_ids':[m['id'] for m in models.values()]},ensure_ascii=False))

LABELS = {
 'baseline200':'原版·论文200轮', 'original_75to200_snapshot':'原版75→200·中途', 'original':'原版75→200·最终最佳',
 'spatial_s1_140':'Spatial S1', 'spatial_s2_100':'Spatial S2', 'joint_s12_b103':'Joint B·count_cost=0.001',
 'countcost0_b_snapshot':'Dynamic B·早期', 'countcost0_b_halflr_snapshot':'Dynamic B·半LR中途', 'dynamic_b':'Dynamic B·半LR最佳',
 'legacy_fixed512_b137':'Fixed512 B·4×8最佳', 'old_fixed512_b':'Fixed512 B·4×8末轮',
 'density_score_fixed512_e98':'Density-score Fixed512', 'batch32_dynamic_b':'Dynamic B·32×1末轮',
 'batch32_fixed512_b':'Fixed512 B·32×1末轮', 'fixed512_b':'Fixed512 B·半LR最佳',
 'fixed1024_micro4_best164':'Fixed1024 B·4×8最佳', 'fixed1024_halflr_best130':'Fixed1024 B·半LR最佳',
 'old_countcost0_a_s2':'A-S2·count_cost=0末轮', 'count_only_max512':'Count-only·上限512末轮',
 'count_only_max1024':'Count-only·上限1024末轮',
}

def normalized_training(m):
    t=m['training'];c=t['config'];co=t['completion'];l=t['lineage']
    v=m['validation_events'][0] if m['validation_events'] else next(a['manifest']['selected_validation'] for a in m['appearances'] if a['manifest'].get('selected_validation'))
    spe=c.get('steps_per_epoch',co.get('lr_schedule',{}).get('steps_per_epoch',5087))
    batch=c['batch_size'];acc=c.get('gradient_accumulation',1);mid=m['id'];step=m['step'];ep=step/spe
    parent_ep=l.get('parent_step',0)/spe if l.get('initialization')=='cross_stage_model_transfer' else 0
    start=l.get('starting_step',l.get('start_step',0))
    lrtext=f"{c['lr']:g} 恒定"
    if c.get('warmup_epochs',0):lrtext=f"峰值{c['lr']:g}; warmup {c['warmup_epochs']:g}轮→cosine至{c.get('min_lr',0):g}"
    if l.get('initialization')=='best_checkpoint_half_lr_branch':lrtext=f"1e-4→5e-5（step {start} / {start/spe:.3f}轮分支）"
    if mid=='spatial_s2_100':lrtext='S1峰值1e-4→S2峰值1e-5; 各warmup5轮+cosine至0'
    fixed=c.get('fixed_gaussians')
    if not c.get('model_stage'):fixed=c.get('model',{}).get('num_gaussians',512)
    gauss=f'固定{fixed}' if fixed else f"动态{v.get('generated_count_mean',float('nan')):.2f} / 上限{c.get('max_gaussians')}"
    hashes=list(dict.fromkeys(a['manifest'].get('original_checkpoint_sha256',a['manifest'].get('snapshot',{}).get('sha256')) for a in m['appearances']))
    hashes=[h for h in hashes if h]
    is_last=any('six_models' in a['suite'] for a in m['appearances'])
    eptext=f'{ep:.2f} / {co.get("full_epochs_completed", "?")}'
    if parent_ep:eptext=f'{parent_ep:.2f}+{ep:.2f} / '+('50+50' if mid=='spatial_s2_100' else '28+98')
    r={'model_id':mid,'model_name':LABELS[mid], 'checkpoint_step':step,'epoch_summary':eptext,
       'checkpoint_epoch_step_div_steps_per_epoch':ep,'parent_checkpoint_epochs':parent_ep,'checkpoint_total_lineage_epochs':ep+parent_ep,
       'run_final_epochs':co.get('full_epochs_completed'),'run_final_status':co.get('status'),
       'training_budget_all_stages_epochs':co.get('full_epochs_completed',0)+(50 if mid=='spatial_s2_100' else 28 if mid=='old_countcost0_a_s2' else 0),
       'training_finished_utc':co.get('finished_at'),'early_stopped':co.get('early_stopped',False),'steps_per_epoch':spe,
       'branch_start_step':start,'branch_selected_increment_epochs':(step-start)/spe,
       'learning_rate_schedule':lrtext,'configured_lr':c['lr'],'lr_at_checkpoint':v.get('learning_rate',c['lr']),
       'physical_batch':batch,'gradient_accumulation':acc,'effective_batch':batch*acc,'batch_summary':f'{batch}×{acc}={batch*acc}',
       'gaussian_summary':gauss,'fixed_gaussians':fixed,'max_gaussians':c.get('max_gaussians',fixed),
       'validation_generated_count_mean':v.get('generated_count_mean',fixed),'validation_generated_count_min':v.get('generated_count_min',fixed),
       'validation_generated_count_max':v.get('generated_count_max',fixed),'validation_expected_count':v.get('expected_count',fixed),
       'validation_mse_evaluated_checkpoint':v['full_image_mse'],'validation_samples':v['samples'],
       'run_best_validation_mse':co.get('best_val_mse'),'run_terminal_validation_mse':co.get('last_validation',{}).get('full_image_mse'),
       'checkpoint_selection':'末轮 last.pt' if is_last else '验证选择 best.pt（部分是中途冻结）',
       'count_cost':c.get('count_cost',0),'precision':c.get('precision'),'pretraining_seed':c.get('seed'),
       'optimizer':'AdamW','optimizer_betas':c.get('optimizer_betas',[0.9,0.999] if mid in ['original','original_75to200_snapshot'] else [0.9,0.95]),
       'weight_decay':c.get('weight_decay'),'mask_ratio':c.get('model',{}).get('masking_ratio',0.75),
       'model_stage':c.get('model_stage','original'),'initialization':l.get('initialization',l.get('kind')),
       'run_path':m['run'],'full_original_checkpoint_sha256':hashes,
       'evaluation_suites':list(dict.fromkeys(a['suite'] for a in m['appearances'])),
       'validation_evidence':str(pathlib.Path(m['run'])/'events.jsonl'),
       'notes':'验证MSE为256张子集；不是完整验证集，也不是测试重建MSE。'}
    if is_last:r['notes']+=' 本次下游使用末轮权重，不是该训练的最优权重。'
    if mid in ['original','original_75to200_snapshot']:r['notes']+=' 与baseline200是不同训练：恒定LR、WD0.01、AdamW beta2=0.999。'
    if mid=='spatial_s2_100':r['notes']+=' 权重继承S1的47.57轮；S1实际训练50轮，S2实际训练50轮；迁移后step归零。'
    if mid=='old_countcost0_a_s2':r['notes']+=' 权重继承S1第18轮；S1实际训练28轮，S2实际训练98轮。'
    if mid=='density_score_fixed512_e98':r['notes']+=' 重建验证使用Sobol连续位置输运，与legacy位置采样不同。'
    return r

def normalize_group(s,g,model_lookup):
    initial='celeba_20261112' in s['id'];task=g['task'];a=s['manifest']
    return {'suite':s['id'],'model_id':model_lookup[(s['id'],g['model'])],
            'task':task,'recipe':g.get('recipe','initial_linear_'+str(g.get('fraction'))),
            'head':g.get('head','linear'),'readout':g.get('readout','mean' if task=='attributes' else 'spatial'),
            'train_condition':g.get('train_condition','clean'),'test_condition':g['condition'],'label_fraction':g.get('fraction',1),
            'seeds':g.get('seeds',[17,44,203]),'probe_max_epochs':a.get('epochs',50 if initial else 200),
            'probe_patience':a.get('patience',10 if initial else 30),
            'probe_lr':(a.get('learning_rates') or {}).get(task,0.001 if task=='attributes' or initial else 0.0001),
            'probe_batch':a.get('probe_batch_size',a.get('batch_size',1024)),
            'validation_condition':'mask75' if 'all5_fixedcache' in s['id'] else 'clean',
            'summary_path':str(pathlib.Path(s['path'])/'run/results_summary.json')}

def export():
    x=read(OUT/'inventory_raw.json');models=sorted(x['models'],key=lambda m:list(LABELS).index(m['id']))
    training=[normalized_training(m) for m in models]
    lookup={(a['suite'],a['model_id']):m['id'] for m in models for a in m['appearances']}
    groups=[];long=[];per_seed=[];retrieval=[];decoder=[];audit=[];suites=[];head_training=[]
    hashcache={}
    def verify(p,expected,kind,suite):
        p=pathlib.Path(p);st=p.stat() if p.exists() else None
        key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns) if st else None
        if key and key not in hashcache:hashcache[key]=sha(p)
        actual=hashcache.get(key)
        audit.append({'suite':suite,'kind':kind,'path':str(p),'expected_sha256':expected,'actual_sha256':actual,'ok':actual==expected})
    for s in x['suites']:
        p=pathlib.Path(s['path']);c=s['completion'];a=s['manifest'];result=s['result']
        assert c.get('completed') is True,s['id']
        verify(p/'suite.json',c.get('suite_sha256',c.get('contract',{}).get('suite_sha256')),'suite_manifest',s['id'])
        for name,h in c.get('results_sha256',{}).items():verify(p/name if (p/name).exists() else p/'run'/name,h,'result',s['id'])
        for name,h in c.get('receipts_sha256',{}).items():verify(p/name,h,'decoder_job_receipt',s['id'])
        if a.get('models_sha256'):verify(p/'models.json',a['models_sha256'],'models_manifest',s['id'])
        for m0 in a['models']:
            cp=pathlib.Path(m0['checkpoint']);cp=cp if cp.is_absolute() else p/cp
            verify(cp,m0['checkpoint_sha256'],'evaluated_checkpoint',s['id'])
        suites.append({'suite':s['id'],'kind':s['kind'],'completed':True,'completed_utc':c.get('finished_at',c.get('completed_at')),
                       'models':len(a['models']),'trained_heads':c.get('trained_heads',0),'evaluations':c.get('evaluations',0),
                       'retrievals':c.get('retrievals',0),'inference_jobs':c.get('inference_jobs',0),'quantitative_jobs':c.get('quantitative_jobs',0),
                       'manifest':str(p/'suite.json'),'completion':str(p/'run/completion.json'),
                       'protocol':a.get('protocol',a.get('scope','')),'test_used_for_selection':c.get('test_used_for_selection')})
        if s['kind']=='probes':
            matrix=read(p/'run/matrix.json');jobs=matrix['jobs'];jobs=jobs.values() if isinstance(jobs,dict) else jobs
            suite_heads=[]
            for j in jobs:
                if j.get('phase') not in ['fit','fit_models']:continue
                receipt=read(j['receipt']);ct=receipt['contract']
                verify(j['receipt'],j['receipt_sha256'],'probe_training_receipt',s['id'])
                identity=ct['train_cache']['identity'];mid=lookup[(s['id'],identity['model_id'])]
                h={'suite':s['id'],'model_id':mid,'task':ct['task'],'head':ct.get('head','linear'),
                   'readout':ct.get('readout','mean' if ct['task']=='attributes' else 'spatial'),
                   'seed':ct['seed'],'label_fraction':ct['fraction'],'train_condition':ct['train_cache'].get('condition','clean'),
                   'validation_condition':ct.get('selection_condition','clean'),'configured_epochs':ct['epochs'],
                   'epochs_completed':receipt.get('epochs_completed'),'best_epoch_zero_based':receipt['best_epoch'],
                   'early_stopped':receipt.get('early_stopped'),'lr':ct['lr'],'batch_size':ct['batch_size'],
                   'patience':ct['patience'],'precision':ct.get('numeric_precision'),'head_config':ct.get('head_config'),
                   'selection_metric':receipt.get('selection_metric'),'selection_value':receipt.get('selection_value'),
                   'best_checkpoint_sha256':receipt['best_checkpoint_sha256'],'receipt':j['receipt']}
                suite_heads.append(h);head_training.append(h)
            assert len(suite_heads)==c['trained_heads'],(s['id'],len(suite_heads))
            for g in result['groups']:
                info=normalize_group(s,g,lookup);row=dict(info)
                for metric,stats in g['metrics'].items():
                    row[metric+'_mean']=stats.get('mean');row[metric+'_sd']=stats.get('sd')
                    long.append({**info,'metric':metric,**stats})
                groups.append(row)
            with (p/'run/results_per_seed.csv').open(encoding='utf-8-sig') as f:
                for rr in csv.DictReader(f):
                    g={k:rr[k] for k in ['model','task','condition']}
                    for k in ['recipe','head','readout','train_condition']:
                        if rr.get(k):g[k]=rr[k]
                    g['fraction']=float(rr['fraction']);info=normalize_group(s,g,lookup);info.pop('seeds')
                    row={**info,'seed':int(rr['seed'])}
                    for k,v in rr.items():
                        if k in ['model','task','condition','fraction','recipe','head','readout','train_condition','seed']:continue
                        if v=='':row[k]=None;continue
                        try:row[k]=float(v)
                        except ValueError:row[k]=v
                    per_seed.append(row)
            for rr in result.get('retrieval',[]):
                retrieval.append({'suite':s['id'],'model_id':lookup[(s['id'],rr['model'])],'readout':rr.get('readout','mean'),
                                  'test_condition':rr['condition'],'gallery_condition':'mask75_independent_view' if 'all5_fixedcache' in s['id'] else 'clean',
                                  **rr['metrics'],'summary_path':str(p/'run/results_summary.json')})
        else:
            for mid,dm in result['models'].items():
                for dataset,rec in dm['reconstruction'].items():
                    for metric,value in rec['means'].items():decoder.append({'suite':s['id'],'model_id':lookup[(s['id'],mid)],'dataset':dataset,'method':'reconstruction','metric':metric,'value':value,'samples':rec['samples'],'is_primary':dataset=='celeba_reconstruction','source':str(p/'run/results_summary.json')})
                for dataset,rec in dm['quantitative'].items():
                    for method,metrics in rec['methods'].items():
                        for metric,value in metrics.items():
                            if not isinstance(value,(dict,list)):decoder.append({'suite':s['id'],'model_id':lookup[(s['id'],mid)],'dataset':dataset,'method':method,'metric':metric,'value':value,'samples':rec['samples'],'is_primary':method=='depth_L16','source':str(p/'run/results_summary.json')})
        print('collected',s['id'],flush=True)
    # Check identity, validation provenance and aggregate consistency.
    consistency=[]
    for m in models:
        v=m['validation_events'][0]
        for a in m['appearances']:
            sv=a['manifest'].get('selected_validation')
            if sv:consistency.append({'kind':'validation_snapshot','model':m['id'],'suite':a['suite'],'ok':math.isclose(v['full_image_mse'],sv['full_image_mse'],abs_tol=1e-12)})
    by_group=collections.defaultdict(list)
    keyfields=['suite','model_id','task','recipe','head','readout','train_condition','test_condition','label_fraction']
    for r in per_seed:by_group[tuple(r[k] for k in keyfields)].append(r)
    for g in groups:
        rows=by_group[tuple(g[k] for k in keyfields)]
        assert len(rows)==len(g['seeds'])
        for key,value in g.items():
            if key.endswith('_mean'):
                metric=key[:-5];vals=[r[metric] for r in rows if isinstance(r.get(metric),(float,int)) and math.isfinite(r[metric])]
                if vals and isinstance(value,(float,int)):
                    consistency.append({'kind':'seed_mean','model':g['model_id'],'suite':g['suite'],'metric':metric,'ok':math.isclose(statistics.mean(vals),value,abs_tol=1e-10)})
                    sd=g.get(metric+'_sd')
                    if len(vals)>1 and sd is not None:consistency.append({'kind':'seed_sd','model':g['model_id'],'suite':g['suite'],'metric':metric,'ok':math.isclose(statistics.stdev(vals),sd,abs_tol=1e-10)})
    excluded=[]
    for e in x['excluded']:
        jobs=e['matrix'].get('jobs',{});counts=collections.Counter(j.get('status') for j in jobs.values())
        evaluations=[j for j in jobs.values() if 'evaluate' in str(j.get('id','')) and j.get('status')=='completed']
        excluded.append({'suite':e['suite'],'formal_completion':False,'summary_available':False,'recorded_job_states':dict(counts),'completed_evaluation_jobs':len(evaluations),
                         'note':'未发现正式完成回执与测试汇总；历史running字段不作为当前运行状态。','path':e['path']})
    # The overview uses one fixed protocol shared by all eleven evaluated encoders.
    priority=['gmae_downstream_readouts_20261115','gmae_downstream_extended_20261113','gmae_downstream_joint_b_20261115']
    def probe(mid,task,readout,metric,condition='clean',train='clean'):
        hits=[g for g in groups if g['model_id']==mid and g['task']==task and g['readout']==readout and g['head']=='mlp' and g['train_condition']==train and g['test_condition']==condition and g['label_fraction']==1 and g['probe_max_epochs']==200]
        hits.sort(key=lambda g:priority.index(g['suite']) if g['suite'] in priority else 100)
        if not hits:return None,None,None
        g=hits[0];return g.get(metric+'_mean'),g.get(metric+'_sd'),g['suite']
    def dec(mid,dataset,method,metric):
        hits=[r for r in decoder if r['model_id']==mid and r['dataset']==dataset and r['method']==method and r['metric']==metric]
        assert len(hits)<=1
        return hits[0]['value'] if hits else None
    overview=[]
    for t in training:
        r=dict(t);mid=t['model_id']
        for task,readout,metric,name in [('attributes','mean','macro_ap','attr_mean_ap'),('attributes','mean_cls','macro_ap','attr_mean_cls_ap'),('landmarks','spatial','nme','landmark_spatial_nme'),('landmarks','mean_cls','nme','landmark_mean_cls_nme')]:
            val,sd,source=probe(mid,task,readout,metric);r[name]=val;r[name+'_sd']=sd;r[name+'_suite']=source
        for dataset,method,metric,name in [('celeba_reconstruction','reconstruction','mse','test_reconstruction_mse'),('celeba_reconstruction','reconstruction','psnr','test_reconstruction_psnr'),('celeba_reconstruction','reconstruction','ssim','test_reconstruction_ssim'),('voc2012','depth_L16','mean_image_iou','foreground_iou'),('voc2012','depth_L16','mean_image_dice','foreground_dice'),('voc2012','depth_L16','pooled_foreground_iou','foreground_global_iou'),('bsds500','depth_L16','ods','edge_ods'),('bsds500','depth_L16','ois','edge_ois'),('bsds500','depth_L16','ap','edge_ap')]:r[name]=dec(mid,dataset,method,metric)
        ret=[v for v in retrieval if v['model_id']==mid and v['readout']=='mean' and v['test_condition']=='mask75' and v['gallery_condition']=='clean']
        ret.sort(key=lambda g:priority.index(g['suite']) if g['suite'] in priority else 100)
        for metric in ['recall_at_1','recall_at_5','recall_at_10','mrr','median_rank']:r['retrieval_mask75_mean_'+metric]=ret[0][metric] if ret else None
        r['retrieval_suite']=ret[0]['suite'] if ret else None
        overview.append(r)
    data={'overview':overview,'training':training,'probe_groups':groups,'probe_metrics_long':long,'probe_per_seed':per_seed,'probe_head_training':head_training,'retrieval':retrieval,'decoder_metrics':decoder,'suites':suites,'excluded':excluded}
    for name,rows in data.items():csvout(name+'.csv',rows)
    dump('comparison_data.json',data);dump('hash_audit.json',audit)
    verification={'date_utc':'2026-11-25','unique_checkpoint_snapshots':len(models),'distinct_training_runs':len(set(m['run'] for m in models)),
                  'completed_suites':len(suites),'excluded_suites':len(excluded),'rows':{k:len(v) for k,v in data.items()},
                  'trained_heads_sum_receipts':sum(s['trained_heads'] for s in suites),'evaluations_sum_receipts':sum(s['evaluations'] for s in suites),
                  'retrievals_sum_receipts':sum(s['retrievals'] for s in suites),'hash_checks':len(audit),'hash_failures':[r for r in audit if not r['ok']],
                  'consistency_checks':len(consistency),'consistency_failures':[r for r in consistency if not r['ok']],
                  'scope':'Completed downstream suite receipts under planned_tasks; repeated protocol results are retained with suite ids and not re-averaged.'}
    dump('verification.json',verification)
    print(json.dumps(verification,ensure_ascii=False,indent=2))

if __name__=='__main__':
    if '--export' in sys.argv:export()
    else:inventory()

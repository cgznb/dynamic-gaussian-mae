"""Read-only diagnosis of saved count-only training logs; CPU plots only."""
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np

OUT = Path(__file__).resolve().parent
BASE = Path('/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_count_only_camera_ddp_20261202')
fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'],
                     'axes.unicode_minus': False, 'font.size': 10, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})

data = {}
sources = []
for folder in sorted(BASE.glob('*_seed44')):
    if not (folder/'metrics.csv').exists():
        continue
    for name in ['metrics.csv', 'config.json', 'events.jsonl']:
        path = folder/name
        sources.append({'path':str(path), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    rows = list(csv.DictReader((folder/'metrics.csv').open()))
    data[folder.name] = {'train':[r for r in rows if r['kind']=='train'],
                         'val':[r for r in rows if r['kind']=='val'],
                         'events':[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]}

head_name = next(k for k in data if k.startswith('camera_head_max512'))
head = data[head_name]
selected = []
for epoch in [100, 120, 125, 128, 135, 140, 145, 150, 155, 160, 200, 312]:
    val = next(r for r in head['val'] if int(r['epoch'])==epoch)
    tr = [r for r in head['train'] if int(r['epoch'])==epoch]
    selected.append({'epoch':epoch, 'train_logged_steps':len(tr),
                     'train_masked_mse_logged_mean':float(np.mean([float(x['train_masked_mse']) for x in tr])),
                     'train_visible_mse_logged_mean':float(np.mean([float(x['train_visible_mse']) for x in tr])),
                     **{k:float(val[k]) for k in ['val_masked_mse','val_visible_mse','val_expected_count','val_generated_count_mean',
                                                 'val_generated_count_max','val_focal_mean','val_tx_mean','val_ty_mean','lr']}})
with (OUT/'head512_selected_epochs.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)

def values(rows, column, step=False):
    return (np.array([float(r['step'])/312 if step else int(r['epoch']) for r in rows]),
            np.array([float(r[column]) for r in rows]))

def smooth(y, window=11):
    return np.array([np.mean(y[max(0,i-window+1):i+1]) for i in range(len(y))])

fig,axs = plt.subplots(2,2,figsize=(13,8))
tx,ty=values(head['train'],'train_masked_mse',True)
vx,vy=values(head['val'],'val_masked_mse')
axs[0,0].plot(tx,ty,lw=.6,alpha=.2,color='#2767a2',label='训练：原始日志点')
axs[0,0].plot(tx,smooth(ty),lw=1.4,color='#2767a2',label='训练：11点滑动均值')
axs[0,0].plot(vx,vy,'.-',ms=3,lw=1.1,color='#d66b21',label='验证：原始点')
axs[0,0].set(title='训练与验证同时退化',ylabel='masked MSE',ylim=(.019,.029))
for rows,col,label,color in [(head['train'],'train_expected_count','训练 E[K]','#2767a2'),
                              (head['val'],'val_generated_count_mean','验证实际平均 K','#d66b21')]:
    x,y=values(rows,col,rows is head['train'])
    if rows is head['train']:
        axs[0,1].plot(x,y,lw=.6,alpha=.2,color=color)
        axs[0,1].plot(x,smooth(y),lw=1.3,color=color,label=label+'：11点均值')
    else:
        axs[0,1].plot(x,y,'.-',ms=3,lw=1.1,color=color,label=label)
axs[0,1].set(title='高斯数量增多；数量与解码器共同变化',ylabel='K',ylim=(75,280))
x,y=values(head['val'],'val_focal_mean')
axs[1,0].plot(x,y,'.-',ms=3,lw=1.2,label='验证焦距均值',color='#588653')
axs[1,0].set(title='焦距均值变化较小，未出现暴涨',ylabel='focal',ylim=(114,119))
x,y=values(head['train'],'lr',True)
axs[1,1].plot(x,y,lw=1.3,label='AdamW学习率',color='#9467bd')
axs[1,1].set(title='学习率连续下降；没有阶段切换',ylabel='LR')
for ax in axs.flat:
    ax.axvspan(125,155,color='#ebae71',alpha=.12)
    ax.axvline(125,color='#999999',ls=':',lw=.8)
    ax.axvline(155,color='#999999',ls=':',lw=.8)
    ax.set(xlim=(100,175),xlabel='训练轮次');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Head max512：第125–155轮反弹的同步诊断',fontsize=16)
fig.tight_layout(rect=(0,.04,1,.95))
fig.text(.02,.015,'训练CSV每约20步记录一个optimizer step，并非完整epoch均值；验证为固定4096图/固定mask/确定性K。',fontsize=9)
fig.savefig(OUT/'head512_instability_diagnostics.png',dpi=160)
fig.savefig(OUT/'head512_instability_diagnostics.pdf')
plt.close(fig)

windows={}
for name,record in data.items():
    windows[name]=[]
    for a,b in [(115,125),(145,155)]:
        v=[r for r in record['val'] if a<=int(r['epoch'])<=b]
        t=[r for r in record['train'] if a<=int(r['epoch'])<=b]
        windows[name].append({'first_epoch':a,'last_epoch':b,
                              'val_mse_mean':float(np.mean([float(r['val_masked_mse']) for r in v])),
                              'val_K_mean':float(np.mean([float(r['val_generated_count_mean']) for r in v])),
                              'train_logged_mse_mean':float(np.mean([float(r['train_masked_mse']) for r in t]))})
extremes=[r for r in head['train'] if 115<=int(r['epoch'])<=165 and float(r['train_sampled_count_max'])>=350]
result={'observed_at':datetime.now(timezone.utc).isoformat(),'selected_epochs':selected,
        'matched_windows':windows,'head_restarts':sum(r.get('kind',r.get('event'))=='resumed' for r in head['events']),
        'head_training_tail_K_events':extremes,'sources':sources,
        'scope':'Existing logs and saved PNGs only; no checkpoint inference, new training, or task mutation.',
        'limitations':['Train epoch summaries average logged steps, not all epoch samples.',
                       'Count and reconstruction changes are observational; causal order is not identified.',
                       'Per-module gradients and per-image count-tail frequencies were not logged.']}
(OUT/'diagnosis_evidence.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'runs':len(data),'head_restart_events':result['head_restarts'],
                  'tail_events':[(r['epoch'],r['step'],r['train_sampled_count_max']) for r in extremes]}))

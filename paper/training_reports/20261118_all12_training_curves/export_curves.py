#!/usr/bin/env python3
"""Export all twelve requested experiments from frozen log prefixes, using CPU only."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import fitz
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

import base_exporter as base


ROOT = Path(__file__).resolve().parent
GROUPS = [('batch32', '新 batch32 · 三组旧版 B', '02_batch32_overview'),
          ('legacy', '旧版实验 · batch4 × 累积8', '03_legacy_overview'),
          ('continuous', '连续坐标 / 连续密度 · batch16 × 累积2', '04_continuous_overview')]


def specifications():
    old = {s['id']: dict(s, group='legacy') for s in base.RUNS}
    old['cost0_a_s2'].update(title='旧 countcost0 A · S2', short='旧 A · S2')
    old['cost0_b'].update(title='旧 countcost0 B', short='旧动态 B')
    old['fixed512'].update(title='旧固定512 B', short='旧固定512')
    old['fixed1024'].update(title='旧固定1024 B', short='旧固定1024')
    new = []
    for identity, title, name, group, color in [
            ('batch32_dynamic', '新 batch32 · 动态 B', 'b_countcost0', 'dynamic', '#008B74'),
            ('batch32_fixed512', '新 batch32 · 固定512 B', 'b_fixed512', 'fixed', '#3475BE'),
            ('batch32_fixed1024', '新 batch32 · 固定1024 B', 'b_fixed1024', 'fixed', '#D75262')]:
        new.append(dict(id=identity, title=title, short=title.replace('新 batch32 · ', ''), color=color,
            group='batch32', relative=f'spatial_legacy_b_{group}_batch32_20261118/{name}/joint_s12',
            note='seed44随机初始化；joint S1+S2；batch32 × 累积1；count_cost=0；固定学习率1e-4',
            validation='BF16验证；旧版网格分配；固定256张图及验证掩码'))
    continuous = []
    for name, title, short, color, method in [
            ('transport_cost001', '坐标反传 · 动态数 · cost=0.001', '反传动态 · cost=.001', '#BA7130', '坐标路径导数＋总数REINFORCE'),
            ('transport_cost0', '坐标反传 · 动态数 · cost=0', '反传动态 · cost=0', '#A8495F', '坐标路径导数＋总数REINFORCE'),
            ('transport_fixed512', '坐标反传 · 固定512', '坐标反传 · 固定512', '#276DB0', '仅坐标路径导数；固定总数512'),
            ('density_score_fixed512', '密度 REINFORCE · 固定512', '密度REINFORCE · 固定512', '#138A76', '连续密度REINFORCE；固定总数512')]:
        continuous.append(dict(id=name, title=title, short=short, color=color, group='continuous',
            relative=f's12_poisson_ablation_4gpu_20261117/{name}/joint_s12',
            note=f'seed44随机初始化；joint S1+S2；batch16 × 累积2；{method}',
            validation='BF16验证；固定Sobol坐标及掩码；另记随机采样验证（不用于选模）'))
    return new + [old[k] for k in ('cost0_a_s2', 'cost0_b', 'fixed512', 'fixed1024', 'joint_s123')] + continuous


def legend_handles():
    return [Line2D([], [], color='#8996A6', alpha=.45, lw=1, label='原始训练日志'),
            Line2D([], [], color='#43576F', lw=1.6, label='训练51点滑动均值'),
            Line2D([], [], color='#B56B43', marker='o', ms=3, label='验证原始点'),
            Line2D([], [], color='#394554', marker='*', ls='', ms=10, label='最低验证 MSE'),
            Line2D([], [], color='#394554', marker='D', ls='', mfc='none', ms=6, label='S123 按综合目标选模')]


def overview(runs, stamp, title, *, all_runs=False):
    count = len(runs)
    ncols = 3 if count in (3, 5, 12) else 2
    nrows = (count + ncols - 1) // ncols
    size = (18.0, 18.3) if all_runs else ((17.2, 6.4) if count == 3 else (17.2, 10.7))
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False)
    top = .87 if all_runs else (.71 if nrows == 1 else .80)
    fig.subplots_adjust(left=.065, right=.976, top=top, bottom=.12 if nrows == 1 else .085,
                        hspace=.54, wspace=.29)
    base.heading(fig, title, '原始训练记录＋短窗口均值；验证点不平滑。纵轴为对数刻度，保留训练初期的高误差。', stamp)
    handles = legend_handles() if any(r['spec']['id']=='joint_s123' for r in runs) else legend_handles()[:-1]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.06, .91 if all_runs else .88),
               ncol=5, frameon=False, fontsize=9)
    upper = max(max(base.values(r['train'], 'train_mse').max(),
                    base.values(r['val'], 'full_image_mse').max()) for r in runs) * 1.08
    lower = min(min(base.values(r['train'], 'train_mse').min(),
                    base.values(r['val'], 'full_image_mse').min()) for r in runs) * .88
    for ax, run in zip(axes.flat, runs):
        base.mse_panel(ax, run, common_ylim=(lower, upper))
        s = run['summary']
        ax.set_title(run['spec']['title'], loc='left', color=run['spec']['color'], pad=27, fontsize=11.5)
        ax.text(0, 1.03, f"{s['status']} · {s['fractional_epochs']:.2f}轮 | 最低 {run['best']['full_image_mse']:.6f}",
                transform=ax.transAxes, fontsize=8.5, color='#526477')
    for ax in list(axes.flat)[count:]:
        ax.axis('off')
        notes = ['横轴为本阶段优化步 / 5087。', 'A 的 S2 从自身 S1 最佳权重迁移，轮数单独计算。',
                 '其余任务从随机权重开始；有效 batch 均为32。', 'S123 采用 FP32 验证，其余采用 BF16。',
                 'S123 空心菱形按 MSE＋数量惩罚选模。', '虚线竖线标记已完成任务的结束轮数。',
                 '相同验证样本不代表训练预算和采样方式相同。']
        for i, line in enumerate(notes):
            ax.text(.01, .92-i*.12, line, transform=ax.transAxes, fontsize=9.4, color='#43566C')
    return fig


def grouped_comparison(runs, stamp):
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.6))
    fig.subplots_adjust(left=.065, right=.976, top=.77, bottom=.10, hspace=.43, wspace=.28)
    base.heading(fig, '三类实验 · 验证走势与高斯数量',
                 '各组内部叠加验证原始点；不平滑、不外推。早停实验只展示实际记录的33轮。', stamp)
    for col, (group, title, _) in enumerate(GROUPS):
        chosen = [r for r in runs if r['spec']['group'] == group]
        for r in chosen:
            color = r['spec']['color']
            axes[0, col].plot(r['vx'], base.values(r['val'], 'full_image_mse'),
                              color=color, lw=1, marker='o', ms=1.7, label=r['spec']['short'])
            axes[1, col].plot(r['vx'], base.values(r['val'], 'generated_count_mean'), color=color, lw=1.1)
        axes[0, col].set_title(title, fontsize=11, loc='left', pad=74)
        axes[0, col].legend(loc='lower left', bbox_to_anchor=(-.03, 1.01), ncol=2, fontsize=7.8, frameon=False)
        base.mse_scale(axes[0, col], True)
        base.style_ax(axes[0, col], '验证全图 RGB MSE ↓')
        base.style_ax(axes[1, col], '验证每图平均高斯数')
        axes[1, col].axhline(1024, color='#64748B', ls='--', lw=.7)
        axes[1, col].set_ylim(0, 1080)
        for row in (0, 1):
            axes[row, col].set_xlim(left=0)
    return fig


def batch_comparison(runs, stamp):
    by_id = {r['spec']['id']: r for r in runs}
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.5))
    fig.subplots_adjust(left=.065, right=.976, top=.80, bottom=.13, hspace=.48, wspace=.28)
    base.heading(fig, '旧版 B · 实际 batch4 与 batch32 的训练轨迹',
                 '有效 batch 均为32；微批量会改变随机数与 REINFORCE 基线分组，两种训练轨迹不要求相同。', stamp)
    fig.legend(handles=[Line2D([], [], color='#64748B', lw=1.5, label='旧版：batch4 × 累积8'),
                        Line2D([], [], color='#247FAD', lw=1.5, label='新版：batch32 × 累积1')],
               loc='upper left', bbox_to_anchor=(.06, .88), ncol=2, frameon=False)
    for col, (old, new, title) in enumerate([('cost0_b', 'batch32_dynamic', '动态数量 · count_cost=0'),
            ('fixed512', 'batch32_fixed512', '固定512'), ('fixed1024', 'batch32_fixed1024', '固定1024')]):
        pair = [by_id[old], by_id[new]]
        common = min(r['vx'][-1] for r in pair)
        low = min(5., common/2)
        visible = []
        for r, color in zip(pair, ('#64748B', '#247FAD')):
            y = base.values(r['val'], 'full_image_mse')
            for ax in axes[:, col]:
                ax.plot(r['vx'], y, color=color, lw=1.1, marker='o', ms=2)
            visible.extend(y[(r['vx'] >= low) & (r['vx'] <= common)])
        axes[0, col].set_title(title+' · 完整历史', loc='left', fontsize=11)
        base.mse_scale(axes[0, col], True)
        axes[0, col].set_xlim(left=0)
        axes[1, col].set_title(f'共同覆盖轮数 · 第{low:.0f}—{common:.1f}轮', loc='left', fontsize=11)
        axes[1, col].set_xlim(low, common)
        axes[1, col].set_ylim(min(visible)*.94, max(visible)*1.06)
        base.mse_scale(axes[1, col], False)
        for ax in axes[:, col]:
            base.style_ax(ax, '验证全图 MSE ↓')
    fig.text(.065, .065, '上排保留完整日志；下排只放大双方已覆盖的相同轮数范围。单次 seed44 轨迹不能替代多随机种子的统计比较。',
             fontsize=9, color='#586B7F')
    return fig


def detail(run, stamp):
    fig = base.detail(run, stamp)
    if run['spec']['group'] == 'continuous':
        y = np.array([v['random_hard']['full_image_mse_mean'] for v in run['val']])
        for ax in fig.axes[:2]:
            ax.plot(run['vx'], y, color='#B08247', ls='--', lw=.8, alpha=.75)
        full_y = np.r_[base.values(run['train'], 'train_mse'), base.values(run['val'], 'full_image_mse'), y]
        fig.axes[0].set_ylim(full_y.min()*.87, full_y.max()*1.12)
        lower_epoch = max(0, run['summary']['fractional_epochs']-10)
        recent = np.r_[base.values(run['train'], 'train_mse')[run['tx'] >= lower_epoch],
                       base.values(run['val'], 'full_image_mse')[run['vx'] >= lower_epoch],
                       y[run['vx'] >= lower_epoch]]
        spread = np.ptp(recent)
        fig.axes[1].set_ylim(recent.min()-.08*spread, recent.max()+.12*spread)
        fig.legends[0].remove()
        fig.legend(handles=legend_handles()[:3]+[Line2D([], [], color='#B08247', ls='--', lw=1,
                   label='随机采样验证（每次1次，不选模）')],
                   loc='upper left', bbox_to_anchor=(.07, .855), ncol=4, frameon=False, fontsize=8.3)
    if run['spec']['id'] == 'transport_fixed512':
        fig.axes[3].set_title('D. 优化目标（此分支 REINFORCE 项为0）', loc='left', fontsize=11)
    if run['summary']['completed']:
        fig.text(.73, .885, '虚线：第33轮正常早停', fontsize=9, color='#94556A')
    return fig


def load_snapshot(outdir):
    audit = json.loads((outdir/'snapshot.json').read_text())
    runs = []
    for summary in audit['runs']:
        dest = outdir/'data'/summary['id']
        events = [json.loads(line) for line in gzip.decompress((dest/'events.jsonl.gz').read_bytes()).splitlines()]
        train = [r for r in events if r['event']=='train']
        val = [r for r in events if r['event']=='validation']
        spec = {k:summary[k] for k in ('id','title','short','color','group','relative','note','validation')}
        runs.append(dict(spec=spec, config=summary['config'], manifest=json.loads((dest/'manifest.json').read_text()),
            train=train, val=val, events=events, tx=base.values(train,'step')/5087,
            vx=base.values(val,'step')/5087, best=summary['lowest_validation_mse'],
            selected=summary['selected_best_validation'], summary=summary))
    return audit, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path)
    parser.add_argument('--reuse-snapshot', type=Path)
    args = parser.parse_args()
    if args.reuse_snapshot:
        outdir = args.reuse_snapshot.resolve()
        audit, runs = load_snapshot(outdir)
    else:
        cutoff = datetime.now(timezone.utc)
        outdir = args.outdir or base.REPORTS/('all12_training_curves_'+cutoff.strftime('%Y%m%dT%H%M%SZ'))
        outdir.mkdir(parents=True, exist_ok=False)
        runs = [base.capture(s, cutoff, outdir) for s in specifications()]
        assert len({r['manifest']['val_names_sha256'] for r in runs}) == 1
        assert {r['config']['val_seed'] for r in runs} == {1044}
        assert len(runs) == 12
        a = next(r for r in runs if r['spec']['id']=='cost0_a_s2')['summary']['lineage']
        assert a['parent_epoch']==18 and a['inherited_optimizer'] is False
        for r in runs:
            expected = {'batch32':(32,1), 'legacy':(4,8), 'continuous':(16,2)}[r['spec']['group']]
            assert (r['config']['batch_size'],r['config']['gradient_accumulation']) == expected
            if not r['summary']['completed']:
                assert (cutoff-datetime.fromisoformat(r['summary']['last_logged_at'])).total_seconds() < 600
        audit = dict(created_at_beijing=cutoff.astimezone(base.BJ).strftime('%Y-%m-%d %H:%M:%S'),
            cutoff_utc=cutoff.isoformat(), runs=[r['summary'] for r in runs],
            train_smoothing='trailing mean of 51 logged interval means; raw traces retained; about 0.20 epoch',
            validation_smoothing='none', selection='S123 uses MSE plus count cost; all other runs use validation MSE',
            x_axis='optimizer steps / 5087; A S2 counter excludes its S1 parent',
            training_launched=False, training_processes_modified=False, model_checkpoints_loaded=False)
        base.write_json(outdir/'snapshot.json', audit)
    print(json.dumps(dict(phase='snapshot_ready',outdir=str(outdir),runs=len(runs))),flush=True)
    base.setup_style()
    plt.rcParams.update({'font.size':10, 'figure.max_open_warning':0})
    stamp = audit['created_at_beijing']
    constructors = [('01_all12_overview',lambda:overview(runs,stamp,'12 个实验 · 训练与验证总览',all_runs=True))]
    constructors += [(name,lambda group=group,title=title:overview([r for r in runs if r['spec']['group']==group],stamp,title))
                     for group,title,name in GROUPS]
    constructors += [('05_validation_and_count',lambda:grouped_comparison(runs,stamp)),
                     ('06_batch4_vs_batch32',lambda:batch_comparison(runs,stamp))]
    constructors += [(f"{i+7:02d}_{r['spec']['id']}",lambda r=r:detail(r,stamp)) for i,r in enumerate(runs)]
    constructors += [('19_joint_s123_gain',lambda:base.joint_gain(next(r for r in runs if r['spec']['id']=='joint_s123'),stamp))]
    artifacts, layout_checks = [], []
    with PdfPages(outdir/'all_training_curves.pdf', metadata={'Title':'GMAE - twelve training experiments', 'Subject':stamp}) as pdf:
        for name, constructor in constructors:
            fig = constructor()
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            outside = []
            ticklabels = [t for ax in fig.axes for t in ax.get_xticklabels()+ax.get_yticklabels()]
            for text in fig.findobj(matplotlib.text.Text):
                if not text.get_visible() or not text.get_text() or text.get_clip_on() or text in ticklabels:
                    continue
                box = text.get_window_extent(renderer)
                if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1:
                    outside.append(text.get_text())
            assert not outside,(name,outside)
            overlaps=[]
            for i,text in enumerate(fig.texts):
                for other in fig.texts[i+1:]:
                    if text.get_text() and other.get_text() and text.get_window_extent(renderer).overlaps(other.get_window_extent(renderer)):
                        overlaps.append([text.get_text(),other.get_text()])
            assert not overlaps,(name,overlaps)
            layout_checks.append(dict(figure=name,outside_text=outside,overlapping_figure_text=overlaps))
            fig.savefig(outdir/f'{name}.png',dpi=170)
            fig.savefig(outdir/f'{name}.pdf')
            pdf.savefig(fig)
            plt.close(fig)
            artifacts += [f'{name}.png',f'{name}.pdf']
            print(json.dumps(dict(phase='rendered',figure=name)),flush=True)
    flat = [dict(run_id=r['spec']['id'],task=r['spec']['title'],status=r['summary']['status'],
            batch=r['config']['batch_size'],accumulation=r['config']['gradient_accumulation'],
            epochs=r['summary']['fractional_epochs'],latest_validation_mse=r['val'][-1]['full_image_mse'],
            lowest_mse=r['best']['full_image_mse'],selected_mse=r['selected']['full_image_mse'],
            selected_step=r['selected']['step'],latest_count=r['val'][-1]['generated_count_mean'],
            early_stop_bad_epochs=r['summary']['early_stopping'].get('bad_epochs'),
            train_points=len(r['train']),validation_points=len(r['val'])) for r in runs]
    with (outdir/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    audit.update(pdf_pages=len(constructors),active_runs=sum(not r['summary']['completed'] for r in runs),
                 completed_runs=sum(r['summary']['completed'] for r in runs),layout_checks=layout_checks,
                 total_train_points=sum(len(r['train']) for r in runs),total_validation_points=sum(len(r['val']) for r in runs),
                 artifacts=artifacts+['all_training_curves.pdf','summary.csv'])
    base.write_json(outdir/'summary.json',audit)
    for name in ('export_curves.py','base_exporter.py'):
        shutil.copyfile(ROOT/name,outdir/name)
    readme=[f'# 12个实验的训练曲线\n\n日志截止北京时间 {stamp}。完整 PDF 共19页。\n',
        '- 浅灰：原始训练日志；深灰：51点滑动均值，约0.20轮；彩色点：验证原值，未平滑。',
        '- 原始训练 MSE 已是日志区间内的样本加权均值，通常覆盖20次优化更新；不代表单个 batch。',
        '- 全历史重建误差使用对数纵轴；最近10轮和共同覆盖区间使用线性纵轴。',
        '- 星号是最低原始验证 MSE；S123 空心菱形是按 MSE＋数量惩罚选出的最佳模型，二者可能不同。',
        '- 完成实验只画到真实终点，不延长到200轮；A只展示S2本阶段，S1父阶段不拼接到横轴。',
        '- S123 使用 FP32 验证，其余 BF16。旧版验证使用网格分配，连续实验使用固定Sobol坐标。',
        '- 连续实验详情页的棕色虚线为每次单次随机采样验证，仅作诊断，不用于选模。',
        '- 所有模型使用同一批256张验证图和 val_seed1044；有效batch32。训练阶段、采样方式和预算仍不同。',
        '- 第6页比较旧B的batch4×8和batch32×1；微批量改变随机采样和REINFORCE基线分组。',
        '- data目录保存逐任务CSV、压缩日志快照、配置与谱系；summary.json记录来源、哈希和选模语义。\n',
        '|任务|状态|batch×累积|本阶段轮数|最新MSE|最低MSE|所选模型MSE|\n|---|---|---|---:|---:|---:|---:|']
    for r in flat:
        readme.append(f"|{r['task']}|{r['status']}|{r['batch']}×{r['accumulation']}|{r['epochs']:.2f}|{r['latest_validation_mse']:.6f}|{r['lowest_mse']:.6f}|{r['selected_mse']:.6f}|")
    (outdir/'README_zh.md').write_text('\n'.join(readme)+'\n')
    verify(outdir,audit,runs)
    print(json.dumps(dict(status='verified',outdir=str(outdir),snapshot_beijing=stamp,pdf_pages=len(constructors),
                         training_points=audit['total_train_points'],validation_points=audit['total_validation_points'],summary=flat),ensure_ascii=False,indent=2))


def verify(outdir,audit,runs):
    verified_rows=0
    for r in runs:
        s=r['summary'];dest=outdir/'data'/s['id']
        raw=gzip.decompress((dest/'events.jsonl.gz').read_bytes())
        assert base.digest(raw)==s['log_snapshot_sha256']
        for name,origin in s['source_files'].items():
            assert base.digest((dest/name).read_bytes())==origin['sha256']
        with (dest/'metrics.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(r['train'])+len(r['val'])
        for row,event in zip(rows,[x for x in r['events'] if x['event'] in ('train','validation')]):
            assert int(row['step'])==event['step']
            field='train_mse' if row['event']=='train' else 'full_image_mse'
            assert float(row[field])==event[field]
        verified_rows+=len(rows)
    thumbnails=[]
    document=fitz.open(outdir/'all_training_curves.pdf')
    assert len(document)==audit['pdf_pages']==19
    for index,page in enumerate(document):
        assert len(page.get_text())>100,(index,'empty PDF page')
        pix=page.get_pixmap(matrix=fitz.Matrix(.37,.37),alpha=False)
        image=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
        image.thumbnail((380,390))
        tile=Image.new('RGB',(400,420),'#e9edf2');tile.paste(image,((400-image.width)//2,10))
        ImageDraw.Draw(tile).text((12,400),f'Page {index+1:02d}',fill='#243548')
        thumbnails.append(tile)
    contact=Image.new('RGB',(4*400,5*420),'white')
    for index,tile in enumerate(thumbnails):contact.paste(tile,((index%4)*400,(index//4)*420))
    contact.save(outdir/'contact_sheet.jpg',quality=92)
    for path in outdir.glob('*.png'):
        with Image.open(path) as image:
            image.verify()
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in outdir.iterdir() if p.is_file() and p.name!='verification.json'}
    base.write_json(outdir/'verification.json',dict(status='passed',runs_checked=12,pdf_pages=19,
        csv_metric_rows_checked=verified_rows,all_snapshot_hashes_verified=True,
        all_source_metadata_snapshot_hashes_verified=True,common_validation_identity=True,
        validation_smoothing='none',train_smoothing_points=51,training_processes_modified=False,
        model_checkpoints_loaded=False,layout_checks=audit['layout_checks'],artifact_sha256=hashes))


if __name__=='__main__':
    main()

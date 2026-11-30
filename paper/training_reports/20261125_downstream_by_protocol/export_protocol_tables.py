#!/usr/bin/env python3
"""Regroup completed downstream results without changing scientific records."""
from pathlib import Path
import collections
import csv
import hashlib
import html
import json
import sys
import zipfile
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / '20261125_all_downstream_comparison'
sys.path.insert(0, str(SOURCE))
from render_comparison import write_xlsx, compact_lr, mdtable

DATA = json.loads((SOURCE / 'comparison_data.json').read_text())
INVENTORY = json.loads((SOURCE / 'inventory_raw.json').read_text())
TRAIN = {r['model_id']: r for r in DATA['training']}
ORDER = {mid: n for n, mid in enumerate(TRAIN)}
READOUTS = ['mean', 'cls', 'mean_cls', 'spatial']
PRIORITY = {'gmae_downstream_readouts_20261115': 0,
            'gmae_downstream_extended_20261113': 1,
            'gmae_downstream_joint_b_20261115': 2}
TASKS = {'attributes': '属性分类', 'landmarks': '五点定位'}
READOUT_LABELS = {'mean': 'mean', 'cls': 'CLS', 'mean_cls': 'mean+CLS', 'spatial': 'spatial4×4'}
ATTR = [('macro_ap', 'AP'), ('macro_auroc', 'AUROC'), ('macro_f1', 'F1'),
        ('macro_accuracy', '准确率'), ('macro_balanced_accuracy', '平衡准确率'),
        ('macro_sensitivity', '敏感度'), ('macro_specificity', '特异度')]
LAND = [('nme', 'NME'), ('median_nme', '中位NME'), ('failure_rate', '失败率'),
        ('ced_auc', 'CED AUC'), ('mean_point_error_pixels', '平均像素误差')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def csvout(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in r.items()})


def base(mid):
    r = TRAIN[mid]
    return {'模型': r['model_name'], '模型ID': mid, '权重step': r['checkpoint_step'],
            '权重epoch / 最终训练epoch': r['epoch_summary'], '预训练LR': compact_lr(r),
            '物理batch×累积=有效batch': r['batch_summary'], '高斯数': r['gaussian_summary'],
            '权重验证MSE↓': r['validation_mse_evaluated_checkpoint']}


def pm(value, sd, scale=100):
    if value is None:
        return '未定义'
    return f'{value * scale:.3f} ± {sd * scale:.3f}' if sd is not None else f'{value * scale:.3f}'


def key_protocol(g):
    return tuple(str(g[k]) for k in ['task', 'head', 'readout', 'label_fraction',
                  'train_condition', 'validation_condition', 'test_condition',
                  'probe_max_epochs', 'probe_patience', 'probe_lr', 'probe_batch', 'seeds'])


def probe_row(g):
    row = base(g['model_id'])
    row.update({'任务': TASKS[g['task']], '读出': READOUT_LABELS[g['readout']], '头': g['head'],
                '标签比例': g['label_fraction'], '训练输入': g['train_condition'],
                '选模验证输入': g['validation_condition'], '测试输入': g['test_condition'],
                '头LR': g['probe_lr'], '头batch': g['probe_batch'],
                '头最大epoch': g['probe_max_epochs'], '头patience': g['probe_patience']})
    for metric, label in ATTR if g['task'] == 'attributes' else LAND:
        pixel = metric == 'mean_point_error_pixels'
        row[label + (' pixel' if pixel else ' %')] = pm(g.get(metric + '_mean'), g.get(metric + '_sd'), 1 if pixel else 100)
    row.update({'下游seeds': g['seeds'], '样本数': g['samples_mean'], '来源suite': g['suite']})
    return row


def choose_probes(train, val, test):
    candidates = [g for g in DATA['probe_groups'] if g['head'] == 'mlp' and g['label_fraction'] == 1
                  and g['probe_max_epochs'] == 200 and g['probe_patience'] == 30
                  and (g['train_condition'], g['validation_condition'], g['test_condition']) == (train, val, test)]
    candidates.sort(key=lambda g: (PRIORITY.get(g['suite'], 100), g['suite']))
    selected = {}
    for g in candidates:
        selected.setdefault((g['model_id'], key_protocol(g)), g)
    return sorted(selected.values(), key=lambda g: (g['task'], READOUTS.index(g['readout']), ORDER[g['model_id']])), len(candidates)


def choose_retrieval(gallery):
    candidates = [r for r in DATA['retrieval'] if r['test_condition'] == 'mask75' and r['gallery_condition'] == gallery]
    candidates.sort(key=lambda r: (PRIORITY.get(r['suite'], 100), r['suite']))
    selected = {}
    for r in candidates:
        selected.setdefault((r['model_id'], r['readout']), r)
    return sorted(selected.values(), key=lambda r: (READOUTS.index(r['readout']), ORDER[r['model_id']])), len(candidates)


def retrieval_row(r):
    row = base(r['model_id'])
    row.update({'读出': READOUT_LABELS[r['readout']], 'query': r['test_condition'],
                'gallery': r['gallery_condition'],
                'R@1 %↑': 100*r['recall_at_1'], 'R@5 %↑': 100*r['recall_at_5'],
                'R@10 %↑': 100*r['recall_at_10'], 'MRR↑': r['mrr'], '中位rank↓': r['median_rank'],
                'queries': r['queries'], 'gallery图片': r['gallery_images'], '来源suite': r['suite']})
    return row


def decoder_row(r):
    row = base(r['model_id'])
    row.update({'输入': 'mask75', '读出': 'depth_L16', '测试重建MSE↓': r['test_reconstruction_mse'],
                'PSNR↑': r['test_reconstruction_psnr'], 'SSIM↑': r['test_reconstruction_ssim'],
                '逐图前景IoU %↑': 100*r['foreground_iou'], '逐图Dice %↑': 100*r['foreground_dice'],
                '池化前景IoU %↑': 100*r['foreground_global_iou'], '边缘ODS↑': r['edge_ods'],
                '边缘OIS↑': r['edge_ois'], '边缘AP↑': r['edge_ap'], '权重类型': r['checkpoint_selection']})
    return row


def table(rows):
    if not rows:
        return '<p>没有已完成结果。</p>'
    keys = list(dict.fromkeys(k for r in rows for k in r))
    def text(v):
        if v is None:
            return '—'
        if isinstance(v, float):
            return f'{v:.8f}'.rstrip('0').rstrip('.')
        return str(v)
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>'+html.escape(k)+'</th>' for k in keys) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+html.escape(text(r.get(k)))+'</td>' for k in keys)+'</tr>' for r in rows) + '</tbody></table></div>'


def main():
    source_before = {name: sha(SOURCE / name) for name in ['comparison_data.json', 'inventory_raw.json']}
    receipt_audit = []
    originals = {r['id']: r for r in INVENTORY['suites']}
    for suite in DATA['suites']:
        manifest = Path(suite['manifest']); completion = json.loads(Path(suite['completion']).read_text())
        assert completion['completed'] is True
        assert sha(manifest) == completion.get('suite_sha256', completion.get('contract', {}).get('suite_sha256'))
        summary = manifest.parent / 'run/results_summary.json'
        assert sha(summary) == completion['results_sha256']['results_summary.json']
        assert json.loads(summary.read_text()) == originals[suite['suite']]['result']
        receipt_audit.append({'suite': suite['suite'], 'manifest_and_summary_verified': True,
                              'summary_sha256': sha(summary), 'summary_matches_audited_inventory': True})

    specs = [
        ('01 完整输入编码器', 'clean', 'clean', 'clean'),
        ('02 完整训练遮挡测试', 'clean', 'clean', 'mask75'),
        ('03 固定75遮挡训练测试', 'mask75', 'mask75', 'mask75')]
    main_tables = []; groups_main = []; counts = []
    for name, tr, va, te in specs:
        groups, n = choose_probes(tr, va, te)
        main_tables.append((name, [probe_row(g) for g in groups])); groups_main.append(groups)
        counts.append({'表': name, '训练输入': tr, '验证输入': va, '测试或query输入': te,
                       'gallery': '不适用', '权重数': len({g['model_id'] for g in groups}),
                       '选取结果组': len(groups), '含重复来源结果组': n})
    retrieval_groups = []
    for name, gallery in [('04 遮挡query完整gallery', 'clean'), ('05 双侧独立75遮挡检索', 'mask75_independent_view')]:
        groups, n = choose_retrieval(gallery); retrieval_groups.append(groups)
        main_tables.append((name, [retrieval_row(g) for g in groups]))
        counts.append({'表': name, '训练输入': '无需训练头', '验证输入': '无需选头',
                       '测试或query输入': 'mask75', 'gallery': gallery,
                       '权重数': len({g['model_id'] for g in groups}), '选取结果组': len(groups), '含重复来源结果组': n})
    decoders = [r for r in DATA['overview'] if r['edge_ods'] is not None]
    main_tables.append(('06 原生75遮挡解码器L16', [decoder_row(r) for r in decoders]))
    counts.append({'表': main_tables[-1][0], '训练输入': '无需训练任务头', '验证输入': '固定读出规则',
                   '测试或query输入': 'mask75', 'gallery': '不适用', '权重数': len(decoders),
                   '选取结果组': len(decoders), '含重复来源结果组': len(decoders)})
    assert [r['权重数'] for r in counts] == [11, 11, 5, 11, 5, 11]

    coverage = []
    for mid in TRAIN:
        row = base(mid)
        for (name, rows) in main_tables:
            matching = [r for r in rows if r['模型ID'] == mid]
            row[name] = '已完成（'+str(len(matching))+'组读出/任务）' if matching else '该权重无已完成结果'
        coverage.append(row)

    protocol_ids = {k: f'P{n:03d}' for n, k in enumerate(sorted({key_protocol(g) for g in DATA['probe_groups']}), 1)}
    probe_all = [{'协议ID': protocol_ids[key_protocol(g)], **probe_row(g)} for g in DATA['probe_groups']]
    protocols = []
    for key, pid in protocol_ids.items():
        selected = [g for g in DATA['probe_groups'] if key_protocol(g) == key]
        g = selected[0]
        protocols.append({'协议ID': pid, **{k: g[k] for k in ['task','head','readout','label_fraction',
                          'train_condition','validation_condition','test_condition','probe_max_epochs',
                          'probe_patience','probe_lr','probe_batch','seeds']},
                          '权重数': len({s['model_id'] for s in selected}), '含重复来源组数': len(selected)})

    notes = [
        {'项目':'范围','说明':'2026-11-25 UTC；沿用上表20份checkpoint、17条训练、12套正式完成评估。仅重排已有结果。'},
        {'项目':'分表原则','说明':'按任务、下游训练输入、选模验证输入、测试输入、readout、头类型、标签比例、头训练预算分组；同输入并不足以保证同协议。'},
        {'项目':'三种编码器条件','说明':'clean/clean/clean；clean/clean/mask75；固定mask75/mask75/mask75必须分开。前两表复用同一个已选任务头。'},
        {'项目':'固定遮挡','说明':'表03每张图遮挡视图固定，不是每epoch重采样；不能与历史online遮挡准备任务混合。'},
        {'项目':'检索条件','说明':'表04 query mask75→clean gallery；表05 query/gallery均mask75且独立视图，种子1044/2044。均是同图检索，每query一个正样本。'},
        {'项目':'2026-11-24 Fixed1024','说明':'两份Fixed1024的MLP是clean训练和clean验证，测试包括clean和mask25/50/75/90；decoder是mask75。没有已完成的Fixed1024全程mask75 MLP结果。'},
        {'项目':'权重身份','说明':'模型ID+step+训练路径确定checkpoint。中途、最终best、last不合并；同训练不同step不能补填彼此缺失任务。'},
        {'项目':'原表空白','说明':'11份编码器权重与11份解码器权重仅重叠2份Fixed1024；9份仅编码器，9份仅解码器。先前主表还未展示其他输入和读出设置。'},
        {'项目':'主表读出','说明':'表01-03分别按任务/readout展示所有已测读出；表04-05按readout分块。不同readout不取各模型测试最优值拼表。'},
        {'项目':'主表头设置','说明':'MLP、100%标签、最多200epoch、patience30、batch1024；属性LR1e-3，关键点LR1e-4；17/44/203三个seed均值±样本SD。'},
        {'项目':'完整保留','说明':'附表保留全部801组探针统计、2403逐seed评价、579头训练配置、143检索、2695解码器指标。包括线性头、1%/10%标签、50轮预算、mask50/75训练但clean验证、其他测试遮挡率。'},
        {'项目':'重复来源','说明':'主表同协议同checkpoint重复时按固定suite优先级readouts→extended→joint_b→其他字典序选择；不依据分数挑选，不重新平均重复试验。附表保留全部来源。'},
        {'项目':'MSE与epoch','说明':'MSE对应实际评估checkpoint的256张预训练验证子集；epoch列区分权重位置和最终训练轮数；它不是下游任务头epoch。'},
        {'项目':'解码器','说明':'表06统一mask75和L16；CelebA重建、VOC前景、BSDS边缘的全部主指标分别显示。L16是高斯深度分组数，不是encoder层。'},
        {'项目':'缺失和未定义','说明':'分表只列已完成该协议的模型。覆盖表明确未完成项；某指标未定义仍保留，不以0代替。'},
        {'项目':'比较边界','说明':'分表保证评估协议一致；预训练轮数、学习率、batch与高斯预算仍不同，不能称为严格单因素结构消融。'}]

    paired = []
    for g in groups_main[2]:
        old = [v for v in groups_main[1] if v['model_id'] == g['model_id'] and v['task'] == g['task'] and v['readout'] == g['readout']]
        assert len(old) == 1
        metric = 'macro_ap' if g['task'] == 'attributes' else 'nme'
        paired.append({**base(g['model_id']), '任务': TASKS[g['task']], '读出': READOUT_LABELS[g['readout']],
                       '指标': metric, 'clean训练_clean验证_mask75测试 %': 100*old[0][metric+'_mean'],
                       'mask75训练_mask75验证_mask75测试 %': 100*g[metric+'_mean'],
                       '差值_后者减前者_百分点': 100*(g[metric+'_mean']-old[0][metric+'_mean']),
                       '解释': '训练和选模验证条件同时改变；不是只改变训练遮挡率的单因素对照。'})

    sheets = [('阅读说明', notes), ('协议分表目录', counts), *main_tables,
              ('20权重评估覆盖', coverage), ('预训练精确配置', DATA['training']),
              ('固定测试75的跨协议对照', paired), ('全部协议索引', protocols),
              ('全部探针分协议', probe_all), ('全部逐seed结果', DATA['probe_per_seed']),
              ('全部头训练配置', DATA['probe_head_training']), ('全部检索结果', DATA['retrieval']),
              ('全部解码器指标', DATA['decoder_metrics']), ('探针指标长表', DATA['probe_metrics_long']),
              ('已完成套件', DATA['suites']), ('无正式完成结果', DATA['excluded']), ('本次回执核对', receipt_audit)]
    assert len(probe_all) == 801 and len(DATA['probe_per_seed']) == 2403
    workbook = OUT / 'GMAE_按输入和协议分组对照_20261125.xlsx'
    write_xlsx(workbook, sheets)
    for name, rows in sheets:
        csvout(name + '.csv', rows)
    dump('tables.json', {'notes': notes, 'counts': counts, 'main_tables': dict(main_tables),
                        'coverage': coverage, 'protocols': protocols, 'paired_mask75_comparison': paired})

    lead = '同条件分组：先看训练、选模验证和测试输入，再核对任务头、读出、标签比例与训练预算。表内只列已完成该协议的checkpoint。'
    doc = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
           '<title>GMAE 按输入与协议分组比较</title><style>body{font:15px/1.65 system-ui,sans-serif;color:#183047;margin:32px;background:#f7f9fc}h1{font-size:28px}h2{margin-top:40px}h3{margin-top:26px}.scroll{overflow:auto;max-height:75vh;background:white;border:1px solid #ccd8e3;border-radius:8px}table{border-collapse:collapse;white-space:nowrap;font-size:13px;width:100%}th,td{padding:9px 12px;border-bottom:1px solid #e4eaf1;text-align:left}th{position:sticky;top:0;background:#e7eef6;z-index:1}tr:hover{background:#f0f6ff}a{color:#185faa}details{margin:18px 0}summary{cursor:pointer;font-weight:650}nav{display:flex;gap:14px;flex-wrap:wrap}p{max-width:1100px}.note{background:#e8f1fb;padding:16px;border-radius:8px}</style>',
           '<h1>GMAE：按输入与评估协议分组比较</h1>', '<p>2026-11-25 UTC · 20份权重 · 12套已完成评估</p>',
           '<p class="note">'+lead+'</p>', '<p><a href="'+workbook.name+'">下载完整 Excel</a></p>',
           table(counts), '<nav>'+''.join(f'<a href="#t{i}">{html.escape(name)}</a>' for i,(name,_) in enumerate(main_tables,1))+'</nav>']
    md = ['# GMAE 按输入与协议分组比较', '', lead, '', mdtable(counts)]
    rendered_main_rows = 0
    for i, (name, rows) in enumerate(main_tables, 1):
        doc.append(f'<h2 id="t{i}">{html.escape(name)}</h2>'); md.extend(['', '## '+name, ''])
        panels = collections.defaultdict(list)
        for row in rows:
            panel = (row.get('任务', '检索' if i in (4,5) else '高斯解码器'), row['读出'])
            panels[panel].append(row)
        for (task, readout), values in panels.items():
            assert len({r['模型ID'] for r in values}) == len(values)
            title = task+' · '+readout
            doc.extend(['<h3>'+html.escape(title)+'</h3>', table(values)])
            # Compact Markdown; all metadata and all metrics remain in HTML/Excel/CSV.
            keys = ['模型','权重step','权重epoch / 最终训练epoch','预训练LR','物理batch×累积=有效batch','高斯数','权重验证MSE↓']
            keys += [k for k in values[0] if k in ['AP %','NME %','R@1 %↑','R@5 %↑','R@10 %↑','MRR↑','逐图前景IoU %↑','逐图Dice %↑','边缘ODS↑','边缘OIS↑','边缘AP↑','测试重建MSE↓']]
            md.extend(['### '+title, '', mdtable([{k:r[k] for k in keys} for r in values]), ''])
            rendered_main_rows += len(values)
    doc.append('<h2>其他已完成协议与完整指标</h2><p>以下保留全部结果来源，包括主表已展示记录。协议ID相同表示任务、读出、训练/验证/测试输入、标签比例和头训练预算一致；同checkpoint的重复来源分别保留。</p>')
    for name, rows in [('阅读说明', notes), ('20权重评估覆盖', coverage), ('固定测试75的跨协议对照', paired), ('全部协议索引', protocols)]:
        doc.extend(['<details><summary>'+html.escape(name)+'</summary>', table(rows), '</details>'])
    for p in protocols:
        pid=p['协议ID'];rows=[r for r in probe_all if r['协议ID']==pid]
        label=f"{pid} · {TASKS[p['task']]} · {p['head']} · {p['readout']} · 标签{100*p['label_fraction']:g}% · {p['train_condition']}/{p['validation_condition']}/{p['test_condition']} · {p['probe_max_epochs']}轮 · {p['权重数']}份权重"
        doc.extend(['<details><summary>'+html.escape(label)+'</summary>',table(rows),'</details>'])
    doc.extend(['<p>全部逐seed结果、头训练配置、其他检索遮挡率、其他解码器层数和控制实验见 Excel 对应工作表及 CSV。</p>', '</html>'])
    (OUT/'comparison_by_protocol.html').write_text('\n'.join(doc))
    (OUT/'REPORT_ZH.md').write_text('\n'.join(md)+'\n')

    for name, expected in source_before.items():
        assert sha(SOURCE/name) == expected
    with zipfile.ZipFile(workbook) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            if name.endswith('.xml'):
                ET.fromstring(archive.read(name))
        ns = {'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        for i, (_, rows) in enumerate(sheets, 1):
            root = ET.fromstring(archive.read(f'xl/worksheets/sheet{i}.xml'))
            assert len(root.findall('m:sheetData/m:row',ns))-1 == len(rows)
    assert rendered_main_rows == sum(len(rows) for _,rows in main_tables)
    verification = {'status':'passed', 'source_sha256':source_before, 'source_files_unchanged':True,
                    'source_summaries_verified':len(receipt_audit), 'main_tables':counts,
                    'main_rows_rendered':rendered_main_rows, 'exact_probe_protocols':len(protocols),
                    'sheet_rows':{n:len(r) for n,r in sheets}, 'raw_probe_groups_retained':len(probe_all),
                    'raw_seed_evaluations_retained':len(DATA['probe_per_seed']),
                    'raw_retrieval_results_retained':len(DATA['retrieval']),
                    'raw_decoder_metric_rows_retained':len(DATA['decoder_metrics']),
                    'new_training_or_inference':False, 'xlsx_crc_xml_and_rows_verified':True,
                    'artifact_sha256':{p.name:sha(p) for p in [workbook,OUT/'comparison_by_protocol.html',OUT/'REPORT_ZH.md']}}
    dump('verification.json', verification)
    package=OUT/'GMAE_分协议对照_完整资料_20261125.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.iterdir()):
            if path.is_file() and path.suffix in ['.csv','.json','.xlsx','.html','.md','.py']:
                z.write(path,path.name)
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None
    print(json.dumps({'status':'passed','main_tables':counts,'protocols':len(protocols),
                      'sheets':len(sheets),'main_rows':rendered_main_rows,
                      'workbook':str(workbook),'archive_bytes':package.stat().st_size},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()

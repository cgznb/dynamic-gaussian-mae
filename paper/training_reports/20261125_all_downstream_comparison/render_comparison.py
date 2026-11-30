#!/usr/bin/env python3
"""Render the audited comparison as CSV, Markdown, HTML and a stdlib XLSX."""
import json, pathlib, html, math, zipfile, xml.etree.ElementTree as ET, hashlib
from collect_comparison import OUT, LABELS, read, dump, csvout

DATA=read(OUT/'comparison_data.json')
VERIFY=read(OUT/'verification.json')
assert not VERIFY['hash_failures'] and not VERIFY['consistency_failures']

def num(v,n=4):return '—' if v is None else f'{v:.{n}f}'
def pct(v,n=3):return '—' if v is None else f'{100*v:.{n}f}'
def pm(v,sd,n=3):return '—' if v is None else f'{100*v:.{n}f} ± {100*sd:.{n}f}'
def scalar(v):
    if v is None:return ''
    if isinstance(v,(dict,list)):return json.dumps(v,ensure_ascii=False,separators=(',',':'))
    return str(v)

def compact_lr(r):
    if r['model_id']=='baseline200':return '1e-4峰值 / W20+cos'
    if r['model_id']=='spatial_s2_100':return 'S1 1e-4→S2 1e-5 / W5+cos'
    if r['configured_lr']==5e-5:return '1e-4→5e-5'
    return '1e-4恒定'

def master_rows():
    out=[]
    for r in DATA['overview']:
        out.append({'模型':r['model_name'],'模型ID':r['model_id'],'权重step':r['checkpoint_step'],
                    '权重epoch / 最终训练epoch':r['epoch_summary'],'训练学习率':compact_lr(r),
                    '物理batch×累积=有效batch':r['batch_summary'],'高斯数':r['gaussian_summary'],
                    '权重验证MSE↓':r['validation_mse_evaluated_checkpoint'],
                    '属性AP mean %↑':pm(r['attr_mean_ap'],r['attr_mean_ap_sd']),
                    '属性AP mean+CLS %↑':pm(r['attr_mean_cls_ap'],r['attr_mean_cls_ap_sd']),
                    '关键点NME spatial %↓':pm(r['landmark_spatial_nme'],r['landmark_spatial_nme_sd']),
                    '关键点NME mean+CLS %↓':pm(r['landmark_mean_cls_nme'],r['landmark_mean_cls_nme_sd']),
                    'mask75检索mean R@1 %↑':None if r['retrieval_mask75_mean_recall_at_1'] is None else 100*r['retrieval_mask75_mean_recall_at_1'],
                    'mask75检索mean R@5 %↑':None if r['retrieval_mask75_mean_recall_at_5'] is None else 100*r['retrieval_mask75_mean_recall_at_5'],
                    'mask75检索mean R@10 %↑':None if r['retrieval_mask75_mean_recall_at_10'] is None else 100*r['retrieval_mask75_mean_recall_at_10'],
                    'mask75检索mean MRR↑':r['retrieval_mask75_mean_mrr'],'mask75检索mean中位rank↓':r['retrieval_mask75_mean_median_rank'],
                    '测试重建MSE↓':r['test_reconstruction_mse'],'测试PSNR↑':r['test_reconstruction_psnr'],'测试SSIM↑':r['test_reconstruction_ssim'],
                    'L16前景IoU %↑':None if r['foreground_iou'] is None else 100*r['foreground_iou'],
                    'L16前景Dice %↑':None if r['foreground_dice'] is None else 100*r['foreground_dice'],
                    'L16边缘ODS↑':r['edge_ods'],'L16边缘OIS↑':r['edge_ois'],'L16边缘AP↑':r['edge_ap'],
                    '该训练全程最低验证MSE↓':r['run_best_validation_mse'],'选取方式':r['checkpoint_selection'],
                    '完整学习率说明':r['learning_rate_schedule'],'证据目录':r['run_path'],'备注':r['notes']})
    return out

def clean_groups(task):
    candidates=[g for g in DATA['probe_groups'] if g['head']=='mlp' and g['task']==task and g['train_condition']=='clean' and g['test_condition']=='clean' and g['label_fraction']==1 and g['probe_max_epochs']==200]
    rank={'gmae_downstream_readouts_20261115':0,'gmae_downstream_extended_20261113':1,'gmae_downstream_joint_b_20261115':2}
    candidates.sort(key=lambda g:rank.get(g['suite'],3))
    order=list(LABELS)
    return sorted(candidates,key=lambda g:(order.index(g['model_id']),['mean','cls','mean_cls','spatial'].index(g['readout']),rank.get(g['suite'],3)))

def pretty_probe(groups):
    out=[]
    for g in groups:
        r={'模型':LABELS[g['model_id']],'模型ID':g['model_id'],'任务':g['task'],'读出':g['readout'],'头':g['head'],
           '训练输入':g['train_condition'],'测试输入':g['test_condition'],'标签比例':g['label_fraction']}
        metrics=['macro_ap','macro_auroc','macro_f1','macro_accuracy','macro_balanced_accuracy','macro_sensitivity','macro_specificity'] if g['task']=='attributes' else ['nme','median_nme','failure_rate','ced_auc','mean_point_error_pixels']
        for metric in metrics:
            value=g.get(metric+'_mean');sd=g.get(metric+'_sd')
            r[metric+(' pixel' if metric=='mean_point_error_pixels' else ' %')]=(f'{value:.4f} ± {sd:.4f}' if metric=='mean_point_error_pixels' else pm(value,sd))
        r['样本数']=int(g.get('samples_mean',19962));r['下游seeds']='17 / 44 / 203';r['来源suite']=g['suite'];out.append(r)
    return out

def main_markdown_rows():
    return [{'模型':r['model_name'],'权重 / 训练epoch':r['epoch_summary'],'学习率':compact_lr(r),
             'batch×累积':f"{r['physical_batch']}×{r['gradient_accumulation']}",
             '高斯数':str(r['fixed_gaussians']) if r['fixed_gaussians'] else f"≈{r['validation_generated_count_mean']:.1f} / ≤{r['max_gaussians']}",
             '验证MSE↓':num(r['validation_mse_evaluated_checkpoint'],8),'属性AP %↑':pct(r['attr_mean_ap']),
             '关键点NME %↓':pct(r['landmark_spatial_nme']),'检索R@1 %↑':pct(r['retrieval_mask75_mean_recall_at_1']),
             '前景IoU %↑':pct(r['foreground_iou']),'边缘ODS↑':num(r['edge_ods'])} for r in DATA['overview']]

def decoder_rows():
    return [{'模型':r['model_name'],'模型ID':r['model_id'],'step':r['checkpoint_step'],
             '权重验证MSE↓':r['validation_mse_evaluated_checkpoint'],'测试重建MSE↓':r['test_reconstruction_mse'],
             'PSNR↑':r['test_reconstruction_psnr'],'SSIM↑':r['test_reconstruction_ssim'],
             'IoU %↑':100*r['foreground_iou'],'Dice %↑':100*r['foreground_dice'],'池化IoU %↑':100*r['foreground_global_iou'],
             'ODS↑':r['edge_ods'],'OIS↑':r['edge_ois'],'边缘AP↑':r['edge_ap']} for r in DATA['overview'] if r['edge_ods'] is not None]

def mdtable(rows):
    if not rows:return ''
    keys=list(rows[0]);val=lambda v:scalar(v).replace('|',' / ').replace('\n',' ') or '—'
    return '\n'.join(['| '+' | '.join(keys)+' |','|'+'|'.join(['---']*len(keys))+'|']+['| '+' | '.join(val(r.get(k)) for k in keys)+' |' for r in rows])

def htable(rows):
    if not rows:return ''
    keys=list(rows[0]);e=html.escape
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+e(k)+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(scalar(r.get(k)) or '—')+'</td>' for k in keys)+'</tr>' for r in rows)+'</tbody></table></div>'

NOTES=[
 ('范围','2026-11-25 UTC核对；17条独立训练目录、20份实际评估权重、12套完成评估。11份编码器权重、11份解码器权重，其中2份Fixed1024同时完成两类评估。'),
 ('总表协议','属性：冻结编码器、MLP头、mean读出、全标签、clean训练/验证/测试。关键点：同样协议，读出为spatial4×4。20模型总表不按各模型测试最优读出拼接。'),
 ('与先前表的关系','之前常用的属性mean+CLS另列在总表及clean属性明细。mean和mean+CLS不是同一个指标设置。Spatial S1/S2没有mean+CLS评估。baseline另有spatial属性补充，完整保留。'),
 ('epoch','权重epoch用step÷5087计算，允许小数；最终训练epoch来自完成回执。跨阶段迁移分开列父权重和本阶段，训练投入另列父阶段实际完成轮数。续训继承step，不把继承部分重复累计。'),
 ('S2特别说明','Spatial S2权重继承47.57轮S1，再训练45.41轮S2；实际训练投入为50+50轮。A-S2 count_cost=0继承S1第18轮，再训练98轮；实际投入28+98轮。'),
 ('半学习率分支','Dynamic B从step516000（101.435轮）分支；Fixed512从914000（179.674轮）分支；Fixed1024从520000（102.221轮）分支。父段1e-4、续训5e-5；最终160/198/140均为继承step后的轮数。'),
 ('batch','全部预训练有效batch为32；4×8、16×2、32×1分别表示物理batch×梯度累积。物理batch不同会改变REINFORCE的组内基线，不能视为完全等价实验。'),
 ('高斯数量','固定数直接列K；动态数是该权重在256张重建验证样本上的确定性生成均值，同时列上限。它不是训练采样的固定K，也不是编码器token数。冻结编码器探针本身不运行高斯解码器。'),
 ('验证MSE','全部为同一256张CelebA验证子集上的整图重建MSE，已核对文件名列表一致。对应实际评估step，绝不以更晚best.pt的MSE替换。采样/读出机制仍有差别。'),
 ('末轮权重','六模型解码器批次实际均为last.pt，导出文件SHA与训练完成回执中的last.pt SHA一致：batch32_dynamic、batch32_fixed512、old_countcost0_a_s2、old_fixed512、count_only_max512/1024。它们的best MSE只在单独列展示。'),
 ('两条原版训练','baseline200：20轮warmup、峰值1e-4、cosine至0、WD0.05、AdamW beta2=0.95。Original75→200：恒定1e-4、WD0.01、beta2=0.999。两者都固定512，但不是同一次训练。'),
 ('探针训练','扩展及后续套件：最多200轮、patience30、batch1024；属性LR1e-3、关键点LR1e-4。首批探针为50轮、patience10、LR1e-3，其结果保留但不混入200轮主表。所有579个头的精确配置与完成epoch在下游头训练表。'),
 ('均值与SD','每个指标先在每个下游seed独立计算，再取17/44/203三个seed的均值和样本SD（ddof=1）；不是先平均预测。不是预训练多seed误差或置信区间。'),
 ('属性指标','Macro AP/AUROC/F1/准确率/平衡准确率/敏感度/特异度均先在40个属性分别计算再macro平均；阈值由对应验证集逐属性选择最大F1。raw表保留定义数量、样本数和未定义值；逐属性阈值与混淆计数见metrics_file指向的原始记录。'),
 ('关键点指标','五点定位，NME按真实双眼距离归一化；failure=逐图NME>0.1，CED AUC截止0.1。提供均值/中位NME、failure、CED AUC与平均像素误差。百分数表乘100，像素误差不乘100。'),
 ('输入遮挡','clean训练后测试clean/mask25/50/75/90，与mask75固定缓存训练/验证/测试是不同协议。早期扩展套件还有mask50/75训练但clean验证，均在明细中明确标注。'),
 ('检索','同一图像跨遮挡视图检索，每query仅1个正样本；19962张gallery。普通套件是masked query→clean gallery，fixedcache是独立mask75 query/gallery。报告R@1/R@5/R@10/MRR/median rank，不是身份识别。'),
 ('解码器协议','原生mask75、seed1044、FP32、batch1、TF32关闭。主表固定L16；附表保留L4/8/16/32/64、随机顺序与补集敏感性等对照。CelebA测试19962、VOC2012验证1449、BSDS测试200。'),
 ('解码器指标','前景主IoU/Dice是逐图计算后平均，另附跨像素池化值；边缘ODS/OIS/AP是基准阈值扫描统计，ODS/OIS包含标准评测规定的阈值汇总，不表示额外选择了checkpoint。无训练分割或边缘头。'),
 ('重复与缺失','同权重多套评估按suite保留，不重新平均、不增加独立样本量。总表固定优先使用readouts套件；clean明细保留各suite的重复评估，部分复现差异约1e-8。空白/—表示该权重没有对应的已完成评估，不是0。'),
 ('结论边界','这些是已有权重的对照，训练轮数、LR、数量、读出维度和物理batch不同；单个预训练seed且测试集多次复用，不能单凭表格归因于某项结构改动。'),
 ('未完成','另有4套无正式完成结果的准备/部分执行套件，单列排除；online mask75的历史running记录不作为当前运行证据。未启动新训练或新评估。'),
 ('验证','735项文件哈希和23651项验证事件/逐seed均值SD一致性核对均通过；仅比较原始文件和回执，没有重新运行神经网络。'),
]

def write_xlsx(path,sheets):
    ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    def col(i):
        s=''
        while i:i,j=divmod(i-1,26);s=chr(65+j)+s
        return s
    def cell(ref,v,head=False):
        if v is None:return f'<c r="{ref}"/>'
        if isinstance(v,bool):return f'<c r="{ref}" t="b"><v>{int(v)}</v></c>'
        if isinstance(v,(float,int)) and math.isfinite(v):return f'<c r="{ref}" s="2"><v>{v}</v></c>'
        text=html.escape(scalar(v),quote=False)
        assert len(text)<32767
        return f'<c r="{ref}" t="inlineStr" s="{1 if head else 0}"><is><t xml:space="preserve">{text}</t></is></c>'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        types=['<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>','<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>']
        wb=[];rels=[]
        for i,(name,rows) in enumerate(sheets,1):
            keys=list(dict.fromkeys(k for r in rows for k in r));columns=len(keys);last=f'{col(columns)}{len(rows)+1}'
            ws=[f'<worksheet xmlns="{ns}"><dimension ref="A1:{last}"/><sheetViews><sheetView workbookViewId="0"><pane xSplit="1" ySplit="1" topLeftCell="B2" activePane="bottomRight" state="frozen"/></sheetView></sheetViews><sheetFormatPr defaultRowHeight="18"/><cols>']
            for j,k in enumerate(keys,1):
                width=34 if j==1 else min(42,max(14,len(k)*1.3))
                if '学习率' in k or 'epoch' in k or '目录' in k or '备注' in k:width=40
                ws.append(f'<col min="{j}" max="{j}" width="{width}" customWidth="1"/>')
            ws.append('</cols><sheetData><row r="1" ht="42" customHeight="1">'+''.join(cell(col(j)+'1',k,True) for j,k in enumerate(keys,1))+'</row>')
            for n,r in enumerate(rows,2):ws.append(f'<row r="{n}">'+''.join(cell(f'{col(j)}{n}',r.get(k)) for j,k in enumerate(keys,1))+'</row>')
            ws.append(f'</sheetData><autoFilter ref="A1:{last}"/><pageMargins left="0.3" right="0.3" top="0.5" bottom="0.5" header="0.2" footer="0.2"/></worksheet>')
            z.writestr(f'xl/worksheets/sheet{i}.xml',''.join(ws))
            wb.append(f'<sheet name="{html.escape(name,quote=True)}" sheetId="{i}" r:id="rId{i}"/>')
            rels.append(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>')
            types.append(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
        rels.append(f'<Relationship Id="rId{len(sheets)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>')
        z.writestr('xl/workbook.xml',f'<workbook xmlns="{ns}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><bookViews><workbookView/></bookViews><sheets>'+''.join(wb)+'</sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(rels)+'</Relationships>')
        z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'+''.join(types)+'</Types>')
        z.writestr('xl/styles.xml',f'''<styleSheet xmlns="{ns}"><numFmts count="1"><numFmt numFmtId="164" formatCode="0.########"/></numFmts><fonts count="2"><font><sz val="11"/><name val="Microsoft YaHei"/></font><font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Microsoft YaHei"/></font></fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF17324D"/><bgColor indexed="64"/></patternFill></fill></fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"><alignment vertical="top"/></xf><xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf><xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>''')
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for name in z.namelist():ET.fromstring(z.read(name))
        for i,(_,rows) in enumerate(sheets,1):
            root=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            assert len(root.find('{'+ns+'}sheetData'))==len(rows)+1

def main():
    mainrows=master_rows();short=main_markdown_rows();attrs=pretty_probe(clean_groups('attributes'));land=pretty_probe(clean_groups('landmarks'))
    mask=pretty_probe([g for g in DATA['probe_groups'] if 'all5_fixedcache' in g['suite']]);native=decoder_rows()
    headkeys=['suite','model_id','task','head','readout','seed','label_fraction','train_condition']
    heads={tuple(h[k] for k in headkeys):h for h in DATA['probe_head_training']}
    for r in DATA['probe_per_seed']:
        h=heads[tuple(r[k] for k in headkeys)]
        for k,j in [('probe_max_epochs','configured_epochs'),('probe_lr','lr'),('probe_batch','batch_size'),('probe_patience','patience')]:assert r[k]==h[j]
    # Check the shared pretraining validation subset independently of formatting.
    raw=read(OUT/'inventory_raw.json');filename_sets=[]
    for m in raw['models']:
        names=read(pathlib.Path(m['run'])/'validation_filenames.json');filename_sets.append(names)
    assert all(v==filename_sets[0] for v in filename_sets)
    assert len(native)==11 and len({g['模型ID'] for g in attrs})==11
    notes=[{'项目':k,'说明':v} for k,v in NOTES]
    sheets=[('阅读说明',notes),('20模型总表',mainrows),('训练精确配置',DATA['training']),('clean属性MLP',attrs),('clean关键点MLP',land),
            ('固定mask75训练',mask),('解码器L16主表',native),('全部探针均值SD',DATA['probe_groups']),('逐seed测试',DATA['probe_per_seed']),
            ('下游头训练配置',DATA['probe_head_training']),('检索全部结果',DATA['retrieval']),('解码器全部指标',DATA['decoder_metrics']),
            ('探针指标长表',DATA['probe_metrics_long']),('完成评估清单',DATA['suites']),('未完成评估',DATA['excluded']),('文件哈希核对',read(OUT/'hash_audit.json'))]
    xlsx=OUT/'GMAE_全部下游模型对照_20261125.xlsx';write_xlsx(xlsx,sheets)
    csvout('总表_中文.csv',mainrows);csvout('clean属性_全部指标.csv',attrs);csvout('clean关键点_全部指标.csv',land);csvout('decoder_L16.csv',native)
    lead='截至2026-11-25 UTC，共17条训练、20份实际评估权重，来自12套完成评估。总表同时列训练配置、权重验证MSE及已完成下游结果。'
    scope='总表属性为MLP+mean读出，关键点为MLP+spatial4×4；均为全标签、clean训练/验证/测试，数字是3个下游seed的均值。Excel另列SD和mean+CLS。检索为mean读出、mask75 query→clean gallery的同图检索。前景/边缘固定L16、原生mask75。所有预训练有效batch=32。'
    findings=[
      '同协议冻结编码器结果中，原版论文配方与原版75→200中途快照的表现领先：mean属性AP分别70.529%与70.097%，spatial关键点NME分别3.199%与3.206%。Spatial S2的重建验证MSE较高，但mean属性AP高于本表多种B模型，重建MSE与表征任务排序不一致。',
      '已测解码器主协议L16：原版75→200最终最佳的前景IoU最高，为28.679%；Dynamic B物理batch32末轮的边缘ODS最高，为0.3794。后者的验证MSE为0.00602663，不能替换成其run-best 0.00598742。不同任务没有同一个全面最优模型。',
      '两份Fixed1024最终最佳均已完成编码器和解码器评估。4×8 vs 半LR32×1：验证MSE 0.00587062 vs 0.00559773；mean+CLS属性AP 60.819% vs 61.272%；spatial NME 3.966% vs 3.949%；IoU 27.622% vs 27.478%；ODS 0.2778 vs 0.3181。物理batch和训练分支也不同，不能把差别全部归因于学习率。',
      'Original、Dynamic B、旧Fixed512 B各有两个不同step的下游快照。最终训练epoch不表示所有下游成绩都来自最终最优权重；例如count_cost=0的早期编码器step280000只有55.04轮，尽管其源训练后来已完成172轮。',
    ]
    sections=[('总表',short),('Clean属性：所有MLP读出与指标',attrs),('Clean关键点：所有MLP读出与指标',land),('固定mask75训练：所有MLP读出与指标',mask),('原生解码器L16：全部主指标',native)]
    md=['# GMAE全部已完成下游模型对照','',lead,'',scope,'','“权重 / 训练epoch”左侧是本次评估权重经历的训练轮数，右侧是源训练最终完成轮数。动态高斯列为验证均值/上限；—表示该权重无对应已完成评估。','']
    md+=['## 主要观察','']+[f'- {t}' for t in findings]+['']
    for title,rows in sections:md+=['## '+title,'',mdtable(rows),'']
    md+=['## 协议与字段说明','']+[f'- **{k}**：{v}' for k,v in NOTES]+['','## 全量文件','',
        '- Excel：`GMAE_全部下游模型对照_20261125.xlsx`，16个工作表，包含所有读出、遮挡、标签比例、逐seed与精确训练设置。',
        '- `comparison_data.json` / `inventory_raw.json`：归一化数据与原始证据快照。',
        '- `probe_groups.csv` / `probe_per_seed.csv`：801组均值SD、2403条逐seed测试。',
        '- `probe_head_training.csv`：579个下游头训练配置、实际完成epoch及选中epoch。',
        '- `retrieval.csv`：143组检索；`decoder_metrics.csv`：2695条所有方法/层数的标量结果。',
        '- `hash_audit.json` / `verification.json` / `delivery_verification.json`：来源与交付核对。',
        '- 文件夹内所有CSV均为UTF-8 BOM，数值型指标除中文汇总表标%的列外保留原始单位。','']
    (OUT/'REPORT_ZH.md').write_text('\n'.join(md))
    body=['<h1>GMAE · 全部下游模型对照</h1>','<p>'+html.escape(lead)+'</p>','<p>'+html.escape(scope)+'</p>',
          '<div class="stats"><span>20 权重快照</span><span>17 条训练</span><span>12 套完成评估</span><span>579 下游头</span><span>2,403 逐seed测试</span></div>',
          '<p><a href="GMAE_全部下游模型对照_20261125.xlsx">下载完整Excel（16表）</a> · <a href="总表_中文.csv">下载总表CSV</a></p>',
          '<label>筛选模型 / 配置：<input id="filter" placeholder="输入 Fixed1024、S2、mean_cls 等"></label>',
          '<p class="hint">横向滚动可查看全部列。权重epoch / 最终训练epoch；—为没有对应完成评估。mean属性AP与之前mean+CLS表的设置不同，完整读出见下方。</p>',
          '<h2>主要观察</h2><ul>'+''.join('<li>'+html.escape(t)+'</li>' for t in findings)+'</ul>']
    for title,rows in sections:body+=['<h2>'+html.escape(title)+'</h2>',htable(rows)]
    body+=['<h2>协议与字段说明</h2>',htable(notes),'<h2>完成与未完成清单</h2>',htable([{'suite':s['suite'],'完成时间UTC':s['completed_utc'],'模型数':s['models'],'头训练':s['trained_heads'],'逐seed测试':s['evaluations'],'检索':s['retrievals']} for s in DATA['suites']]),htable(DATA['excluded'])]
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GMAE全部下游模型对照</title><style>body{font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#1d3346;background:#f5f7fa;margin:0;padding:36px}h1{font-size:30px;margin:0}h2{margin:36px 0 12px;font-size:22px}.stats{display:flex;flex-wrap:wrap;gap:12px;margin:24px 0}.stats span{background:white;border-left:4px solid #157a8b;padding:12px 18px;border-radius:4px}input{padding:10px;font:inherit;width:340px;max-width:80%;border:1px solid #bdcbd8;border-radius:6px}.hint{font-size:13px;color:#536a7d}.table-wrap{max-height:680px;overflow:auto;border:1px solid #d6dfe7;background:white}table{border-collapse:separate;border-spacing:0;width:100%;font-size:13px}th,td{padding:9px 12px;text-align:left;border-bottom:1px solid #e6edf2;white-space:nowrap}th{position:sticky;top:0;background:#17324d;color:white;z-index:1}td:first-child{font-weight:600}tr:nth-child(even){background:#f4f8fb}a{color:#086d89}li{margin:8px 0}@media print{body{padding:0}input,label{display:none}.table-wrap{max-height:none;overflow:visible}table{font-size:8px}th,td{padding:3px}}</style><body>'''+''.join(body)+'''<script>document.getElementById('filter').addEventListener('input',e=>{let q=e.target.value.trim().toLowerCase();document.querySelectorAll('tbody tr').forEach(r=>{r.hidden=q&&!r.textContent.toLowerCase().includes(q)})});</script></body></html>'''
    (OUT/'comparison.html').write_text(page)
    # Store presentation-sized table for the conversational answer.
    (OUT/'answer_table.md').write_text(mdtable(short)+'\n')
    delivery={'workbook':xlsx.name,'sheet_count':len(sheets),'sheet_rows':{k:len(v) for k,v in sheets},
              'zip_crc_valid':True,'all_xml_parse':True,'sheet_row_counts_valid':True,'same_pretraining_validation_filenames':True,
              'head_test_config_comparisons':4*len(DATA['probe_per_seed']),'head_test_config_mismatches':0,
              'encoder_snapshots':11,'decoder_snapshots':11,'common_snapshots':2,'hash_failures':0,'source_consistency_failures':0,
              'report_source':'comparison_data.json; no new model inference or training performed'}
    dump('delivery_verification.json',delivery)
    archive=OUT/'GMAE_全部下游比较_完整资料_20261125.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file() and p.suffix in ['.csv','.json','.xlsx','.html','.md','.py'] and p.name!='answer_table.md':z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps(delivery,ensure_ascii=False,indent=2))
    print('xlsx_bytes',xlsx.stat().st_size,'archive_bytes',archive.stat().st_size)

if __name__=='__main__':main()

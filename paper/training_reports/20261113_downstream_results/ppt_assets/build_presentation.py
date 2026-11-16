from pathlib import Path
from collections import Counter
import csv
import json
import math
import hashlib
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHARTS = HERE/'charts'
BASE = Path('/projects/xts0030/public/cxx/planned_tasks')
PATHS = {'initial': BASE/'gmae_downstream_celeba_20261112'/'run', 'extended': BASE/'gmae_downstream_extended_20261113'/'run'}
DATA = {k:json.loads((v/'results_summary.json').read_text()) for k,v in PATHS.items()}
MODELS = ['baseline200','spatial_s1_140','spatial_s2_100']
NAMES = ['原版 GMAE','空间 S1','空间 S2']
NAVY = '142B43'; BLUE = '2563A6'; ORANGE = 'D88328'; TEAL = '188977'
INK = '253C53'; MUTED = '63758A'; LIGHT = 'F2F5F9'; LINE = 'DCE4EE'; WHITE = 'FFFFFF'; RED = 'A64742'
COLORS = [BLUE,ORANGE,TEAL]
W,H = 13.333333,7.5
prs=Presentation();prs.slide_width=Inches(W);prs.slide_height=Inches(H)
prs.core_properties.title='GMAE 下游任务实验结果汇报'
prs.core_properties.subject='CelebA 属性识别、五点定位、遮挡鲁棒性与同图检索'
prs.core_properties.author='GMAE research project'
prs.core_properties.keywords='GMAE,CelebA,冻结编码器,下游评价,2026-11-13'
notes_records=[];layout_records=[]

def rgb(hexstr): return RGBColor.from_string(hexstr)
def rect(sl,x,y,w,h,fill=WHITE,line=None,radius=False):
    sh=sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid();sh.fill.fore_color.rgb=rgb(fill)
    if line:sh.line.color.rgb=rgb(line);sh.line.width=Pt(.7)
    else:sh.line.fill.background()
    if radius:
        try:sh.adjustments[0]=.12
        except Exception:pass
    return sh

def font(run,size=18,color=INK,bold=False):
    run.font.name='DejaVu Sans';run.font.size=Pt(size);run.font.bold=bold;run.font.color.rgb=rgb(color)
    rpr=run._r.get_or_add_rPr()
    ea=rpr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}ea')
    if ea is None:ea=OxmlElement('a:ea');rpr.append(ea)
    ea.set('typeface','Droid Sans Fallback')

def text(sl,content,x,y,w,h,size=18,color=INK,bold=False,align=PP_ALIGN.LEFT,valign=MSO_ANCHOR.TOP,margin=0):
    shape=sl.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=shape.text_frame;tf.clear();tf.word_wrap=True
    tf.margin_left=tf.margin_right=Inches(margin);tf.margin_top=tf.margin_bottom=Inches(margin);tf.vertical_anchor=valign
    for i,line in enumerate(str(content).split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.alignment=align;p.space_after=Pt(5);p.line_spacing=1.13
        r=p.add_run();r.text=line;font(r,size,color,bold)
    return shape

def add_notes(sl,note,source):
    full=note+'\n\n数据来源：\n'+source+'\n\n口径：CelebA test=19,962；除检索外，均为3个下游种子17/44/203；预训练均为seed44。±为样本SD，不是置信区间。'
    sl.notes_slide.notes_text_frame.text=full
    notes_records.append({'slide':len(prs.slides),'title':getattr(sl,'_report_title',''),'notes':full})

def new(title,kicker='实验结果',subtitle='',note='',source='extended',dark=False):
    sl=prs.slides.add_slide(prs.slide_layouts[6]);sl._report_title=title
    bg=sl.background.fill;bg.solid();bg.fore_color.rgb=rgb(NAVY if dark else WHITE)
    rect(sl,.45,.34,.09,.26,TEAL if dark else BLUE)
    text(sl,kicker,.66,.31,11,.3,11, 'B6CCDD' if dark else MUTED,True)
    text(sl,title,.62,.88,12.0,.65,28,WHITE if dark else NAVY,True)
    if subtitle:text(sl,subtitle,.65,1.59,12.0,.55,14,'C6D7E5' if dark else MUTED)
    rect(sl,.65,7.02,12.0,.012,'365169' if dark else LINE)
    source_label={'extended':'扩展轮正式测试结果','initial':'首轮正式测试结果','protocol':'实验协议 / 选优回执','audit':'正式完成回执 / 审计记录','report':'综合分析 / 建议'}.get(source,source)
    text(sl,source_label+'  ·  GMAE / CelebA  ·  2026.11.13',.65,7.13,11.4,.2,9,'A8BECE' if dark else MUTED)
    text(sl,f'{len(prs.slides):02d}',12.1,7.1,.52,.25,11,'A8BECE' if dark else MUTED,align=PP_ALIGN.RIGHT)
    src=str(PATHS[source]/'results_summary.json') if source in PATHS else str(ROOT/'REPORT_ZH.md')
    add_notes(sl,note or subtitle,src)
    return sl

def bullets(sl,items,x,y,w,size=19,color=INK,gap=.96):
    for i,item in enumerate(items):
        rect(sl,x,y+i*gap+.11,.07,.07,TEAL)
        text(sl,item,x+.2,y+i*gap,w-.2,gap-.12,size,color)

def callout(sl,content,x=.65,y=6.33,w=12.0,h=.49,fill=LIGHT,color=INK,size=15):
    rect(sl,x,y,w,h,fill,radius=True)
    text(sl,content,x+.16,y+.06,w-.32,h-.08,size,color)

def card(sl,x,y,w,h,label,value,detail,color=BLUE):
    rect(sl,x,y,w,h,LIGHT,radius=True)
    rect(sl,x,y,.06,h,color)
    text(sl,label,x+.22,y+.20,w-.42,.5,17,MUTED)
    text(sl,value,x+.22,y+.87,w-.42,.85,35,color,True)
    text(sl,detail,x+.22,y+1.85,w-.42,h-1.98,16,INK)

def table(sl,headers,rows,x=.65,y=2.15,w=12.0,h=3.8,widths=None,size=16,first_col=True):
    shape=sl.shapes.add_table(len(rows)+1,len(headers),Inches(x),Inches(y),Inches(w),Inches(h))
    tbl=shape.table
    if widths:
        total=sum(widths)
        for c,v in zip(tbl.columns,widths):c.width=Inches(w*v/total)
    for i,row in enumerate([headers]+rows):
        for j,val in enumerate(row):
            c=tbl.cell(i,j);c.text='';c.margin_left=Inches(.10);c.margin_right=Inches(.08);c.margin_top=Inches(.06);c.margin_bottom=Inches(.04)
            c.vertical_anchor=MSO_ANCHOR.MIDDLE;c.fill.solid();c.fill.fore_color.rgb=rgb(NAVY if i==0 else (LIGHT if i%2 else WHITE))
            tf=c.text_frame;tf.word_wrap=True
            p=tf.paragraphs[0];p.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER;p.line_spacing=1.0
            run=p.add_run();run.text=str(val)
            font(run,size if i else max(size-1,11),WHITE if i==0 else INK,i==0 or (first_col and j==0))
    return shape

def image(sl,file,x,y,w,h):
    file=Path(file)
    iw,ih=Image.open(file).size
    scale=min(w/iw,h/ih);rw,rh=iw*scale,ih*scale
    return sl.shapes.add_picture(str(file),Inches(x+(w-rw)/2),Inches(y+(h-rh)/2),width=Inches(rw),height=Inches(rh))

def chart(sl,name,items=None,full=False):
    if full:image(sl,CHARTS/(name+'.png'),.62,2.02,12.05,4.67)
    else:
        image(sl,CHARTS/(name+'.png'),.57,2.05,8.45,4.15)
        if items:
            rect(sl,9.18,2.12,3.48,3.98,LIGHT,radius=True)
            bullets(sl,items,9.39,2.38,3.0,size=17,gap=1.12)

def g(m,task,recipe,condition='clean',sid='extended'):
    return next(v for v in DATA[sid]['groups'] if v['model']==m and v['task']==task and v['condition']==condition
                and (v.get('recipe')==recipe if sid=='extended' else v['fraction']==recipe))
def v(m,task,recipe,key,condition='clean',sd=False,sid='extended'):
    met=g(m,task,recipe,condition,sid)['metrics'][key]
    return f"{met['mean']*100:.3f}"+(f" ± {met['sd']*100:.3f}" if sd else '')

# 01
s=new('GMAE 下游任务实验结果汇报','研究进展汇报  /  2026年11月13日',dark=True,source='audit',note='本次汇报基于两套已正式完成的CelebA冻结encoder下游实验。主线是现有权重比较、读出头选择、少标签表现、遮挡鲁棒性和失败诊断。所有结果来自已核验产物，没有启动新实验。')
text(s,'属性识别 · 五点定位\n遮挡鲁棒性 · 同图检索',.78,2.3,11.8,1.45,32,WHITE,True)
text(s,'3 套预训练权重  /  144 个任务头  /  648 项测试评价  /  12 项检索',.82,4.2,11.8,.65,19,'BDD1E2')
rect(s,.82,5.35,11.65,.85,'203D57',radius=True)
text(s,'核心发现：原版整体领先；空间 S1 / S2 尚未显示普遍下游优势',1.05,5.57,11.15,.45,21,WHITE,True)

# 02
s=new('当前最强结果来自原版 GMAE','主要发现','以下是三套现有权重的比较，训练预算并未匹配。',source='extended',note='原版在扩展轮30组属性设置中全部领先，在30组定位设置中领先28组。三张卡分别展示完整输入MLP属性AP、完整输入MLP定位NME，以及90%遮挡同图检索R@1。它们属于不同任务，不能合成一个总分。')
card(s,.65,2.25,3.88,3.65,'完整图 · MLP · 属性 AP↑','70.529%','属性 30 / 30 组领先\n完整图40项属性均领先',BLUE)
card(s,4.72,2.25,3.88,3.65,'完整图 · MLP · 定位 NME↓','3.199%','定位 28 / 30 组领先\n失败率仅 0.918%',TEAL)
card(s,8.79,2.25,3.88,3.65,'90%遮挡 · 同图检索 R@1↑','99.619%','S1：91.143%\nS2：77.813%',ORANGE)
callout(s,'领先组数按三种子均值排序；不是独立统计检验，也不构成匹配预算的结构消融。')

# 03
s=new('两轮实验均已正式完成','实验完成情况','完成依据：终态任务矩阵、训练与评价回执、选定权重和汇总文件。',source='audit',note='初轮完成于北京时间2026-11-13 01:00:39；扩展轮完成于02:47:53。合计881个矩阵任务包括提取、容量及训练评价，不等于881个科学结果。科学任务计数为144头、648评价和12检索。全部216组的均值与SD复算一致，未重新推理或重算所有预测NPZ。')
table(s,['套件','训练头','测试评价','同图检索','正式完成，北京时间'],[
 ['首轮：最多50轮','36 / 36','108 / 108','—','11月13日 01:00'],
 ['扩展：最多200轮','108 / 108','540 / 540','12 / 12','11月13日 02:47'],
 ['合计','144','648','12','全部完成']],h=2.2,widths=[2.6,1.3,1.4,1.3,3.0],size=18)
bullets(s,['881个矩阵任务回执与144个所选任务头权重已核对。','216个汇总组的均值与SD复算一致；测试集始终为同一批19,962张图。'],.83,4.77,11.6,size=18,gap=.74)
callout(s,'648项评价共享同一个测试集，不能解释为648个独立测试集。')

# 04
s=new('三套权重的来源与预算不同','比较对象','所有预训练种子均为44；采用各自重建验证集选中的best checkpoint。',source='protocol',note='原版预算200轮，best位于step977000约192.06轮；空间S1成本140轮，best step657000约129.15轮；S2成本为父S1的50轮加S2自身50轮，best为自身step231000约45.41轮。S2父模型来自另一条余弦S1支线，不是本次S1_140。预算和best位置不能混淆。')
table(s,['模型','预训练成本','训练谱系','所选best位置'],[
 ['原版 GMAE / 编号3','200轮','从头训练\n20轮warmup＋余弦','约192.06轮'],
 ['空间 S1 / 编号11','140轮','固定LR\n原50轮＋续训90轮','约129.15轮'],
 ['空间 S2 / 编号10','S1 50＋S2 50轮','另一条余弦S1支线迁移','S2自身约45.41轮']],h=3.0,widths=[2.6,2.0,3.6,2.6],size=17)
text(s,'另一条 S1（余弦，50轮）  →  本次 S2',1.0,5.52,11.3,.5,21,TEAL,True)
callout(s,'本次 S1_140 不是本次 S2 的父模型。当前结论是“现有权重比较”。',color=RED)

# 05
s=new('官方划分与统一的输入协议','数据设计','CelebA aligned；中心裁剪208×176，patch8；测试集不参与每套内部的选优。',source='protocol',note='图像保持原aligned CelebA中心裁剪，不增加resize和训练增强。特征提取FP32并关闭TF32，磁盘缓存float16。子集由种子无放回抽样，相同标签比例与种子在三个模型间完全一致。特征标准化只使用该训练子集。')
card(s,.65,2.23,3.88,2.65,'训练集','162,770','用于任务头训练与标准化',BLUE)
card(s,4.72,2.23,3.88,2.65,'验证集','19,867','干净输入选checkpoint与F1阈值',TEAL)
card(s,8.79,2.23,3.88,2.65,'测试集','19,962','所有模型与设置使用同一测试集',ORANGE)
table(s,['标注比例','100%','10%','1%'],[['实际训练图数','162,770','16,277','1,627']],y=5.17,h=.86,size=18,widths=[2.6,3.1,3.1,3.1])
callout(s,'下游种子17 / 44 / 203；同一比例与种子使用相同图像名单，标准化只在训练子集拟合。',size=14)

# 06
s=new('只读 encoder，分别评价三种能力','任务与模型读出','所有实验冻结encoder；任务头训练不更新Gaussian策略、reader或decoder。',source='protocol',note='属性从可见patch的384维均值特征读出，使用线性或MLP输出40项属性。定位采用4×4空间池化得到6144维，输出五点10坐标。同图检索使用384维特征L2归一化，余弦排序。MLP hidden256/GELU/dropout0.1。本协议不能直接评价动态Gaussian解码器或S3。')
rect(s,.72,2.48,2.50,1.23,NAVY,radius=True);text(s,'冻结的\nGMAE encoder',.90,2.72,2.15,.8,23,WHITE,True,align=PP_ALIGN.CENTER)
for y,color,title,body in [(2.2,BLUE,'40项属性识别','384维均值特征 → 线性 / MLP'),(3.64,TEAL,'五点定位','6144维空间特征 → 10个坐标'),(5.08,ORANGE,'同图检索','384维归一化特征 → 余弦排序')]:
    text(s,'→',3.45,y+.30,.8,.5,31,color,True)
    rect(s,4.35,y,8.15,1.16,LIGHT,radius=True)
    text(s,title,4.58,y+.13,7.65,.38,20,color,True)
    text(s,body,4.58,y+.62,7.65,.35,17,INK)

# 07
s=new('指标必须与任务、阈值和单位一起解释','评价口径','以下图表中的比例型指标均×100；NME并不限定在0–100%。',source='protocol',note='AP和AUROC评价排序；F1和平衡准确率依赖阈值。40属性均逐属性计算后宏平均。F1阈值在best checkpoint的干净验证集确定并在遮挡测试复用。NME逐图以真实眼间距归一化，再对图像求平均；失败率为每图NME>0.1的比例。±是3个下游种子的ddof=1标准差，不是预训练seed或置信区间。')
table(s,['任务','主指标','解释 / 方向'],[
 ['40项多标签分类','macro AP ↑','40项AP等权平均；不等于准确率'],
 ['属性补充指标','AUROC / F1 / BA ↑','F1阈值只由干净验证集确定'],
 ['五点定位','NME ↓','五点平均像素误差 ÷ 真实双眼距离'],
 ['定位失败','失败率 ↓','每图NME > 10%的样本比例'],
 ['同图检索','R@1 / 5 / 10、MRR ↑','在完整图gallery中找回同一张图']],h=3.75,widths=[2.4,3.0,6.6],size=17)
callout(s,'均值±SD来自3个下游种子；不包含预训练多种子变化，不能当作置信区间。',size=15)

# 08
s=new('扩展轮覆盖六种任务头设置','实验矩阵','3模型 × 2任务 × 6设置 × 3种子 = 108个任务头。',source='protocol',note='初轮只有linear clean100和clean10，最多50轮、patience10。扩展轮添加1%标签、MLP和固定mask50/mask75训练，最多200轮、patience30。每个头均在clean/mask25/mask50/mask75/mask90下测试，得到540评价，另有12检索。验证始终干净输入。')
table(s,['设置','头','标注','训练输入'],[
 ['linear_clean100','线性','100%','完整'],['linear_clean10','线性','10%','完整'],['linear_clean1','线性','1%','完整'],['mlp_clean100','MLP','100%','完整'],['linear_mask50_100','线性','100%','固定50% patch缺失'],['linear_mask75_100','线性','100%','固定75% patch缺失']],h=3.65,widths=[3.8,1.8,1.6,4.8],size=17)
callout(s,'每个头测试5种输入条件 → 540项评价；3模型×4遮挡条件 → 12项同图检索。',size=15)

# 09
s=new('每套内部先完成验证选优，再进入测试','评价时间线','所有任务头选定并封存后，才提取测试特征和计算指标。',source='protocol',note='初轮最后fit结束00:57:03.264，封存00:57:03.417，test特征开始00:57:03.424。扩展轮最后fit结束02:37:41.639，封存02:37:43.514，test特征开始02:37:43.718。虽然每套内部没有test checkpoint/threshold selection，但扩展方案根据首轮表现调整并复用test，属于发展性实验。')
steps=[('01','训练任务头','仅训练集'),('02','验证选优','干净验证集'),('03','封存best','登记权重哈希'),('04','测试评价','冻结选择后执行')]
for i,(n,t,d) in enumerate(steps):
    x=.65+i*3.06;rect(s,x,2.48,2.82,2.24,LIGHT,radius=True)
    text(s,n,x+.2,2.68,2.4,.55,31,COLORS[i%3],True)
    text(s,t,x+.2,3.38,2.4,.45,22,NAVY,True)
    text(s,d,x+.2,4.0,2.4,.4,16,MUTED)
text(s,'首轮封存 00:57:03    →    完成 01:00:39',.89,5.05,11.5,.45,19,INK)
text(s,'扩展封存 02:37:43    →    完成 02:47:53',.89,5.63,11.5,.45,19,INK)
callout(s,'扩展轮复用了已查看过的同一测试集：属于发展性比较，尚非全新独立确认。',fill='FBF2E9',color=RED,size=14)

# 10
s=new('属性识别：原版在四种核心设置中领先','属性识别','macro AP，越高越好；误差线为3个下游种子的样本SD。',note='主图比较1%、10%、100%线性头及100%MLP。原版全量线性68.396，S1 59.318，S2 59.705；原版MLP70.529。MLP对S1/S2提升较大，但未改变原版领先的排序。所有测试使用完整图。')
chart(s,'attr_clean_bars',['全量线性：领先S1 / S2约9.08 / 8.69个百分点。','MLP提升三模型，空间模型仍未追平。','原版10%标签AP为65.552%，超过空间模型全量线性头。'])
callout(s,'原版 / S1 / S2 的全量MLP AP：70.529 / 63.461 / 64.830。')

# 11
s=new('少标签下，模型排序保持一致','标签效率','完整输入，线性头；1%标签仅包含1,627张训练图。',note='小标签比例的均值和SD同时包含任务头初始化与训练子集差异。100%比例则训练图集合固定，主要反映头初始化和优化顺序。三个预训练权重都只有seed44。')
table(s,['标注比例','训练图数','原版 AP↑','S1 AP↑','S2 AP↑'],[[label,n]+[v(m,'attributes',recipe,'macro_ap',sd=True) for m in MODELS] for label,n,recipe in [('100%','162,770','linear_clean100'),('10%','16,277','linear_clean10'),('1%','1,627','linear_clean1')]],h=2.5,widths=[1.3,1.6,3,3,3],size=17)
bullets(s,['原版1%标签AP=57.952%，仍领先S1约9.80、S2约8.27个百分点。','1%标签的种子差异更大；不能把这些SD解释为预训练的重复实验。'],.84,5.0,11.6,size=18,gap=.8)

# 12
s=new('原版优势覆盖全部40项属性','逐属性分析','全量线性头、完整测试输入；颜色表示各属性AP×100。',note='原版在全量clean线性和MLP两种读出中均40/40项属性AP领先两空间模型。热力图只展示线性头，完整逐属性数值在CSV。戴眼镜原版79.373、S1 48.084、S2 53.038；戴帽子89.018、62.617、69.944。此分析是事后描述，不推断具体因果机制。')
chart(s,'attr40_heatmap',full=True)

# 13
s=new('AUROC、F1与平衡准确率支持同一排序','属性补充指标','全量标签、完整输入；所有指标为40项属性宏平均，均×100。',note='这页避免只用一个AP判断性能。原版MLP AUROC91.321 F1 66.790 BA80.434；原版线性也全面高于空间模型。敏感度与特异度详见附录。F1阈值由干净验证确定，不在test优化。')
rows=[]
for recipe,head in [('linear_clean100','线性'),('mlp_clean100','MLP')]:
    for m,n in zip(MODELS,NAMES):rows.append([n,head]+[v(m,'attributes',recipe,k) for k in ['macro_ap','macro_auroc','macro_f1','macro_balanced_accuracy']])
table(s,['模型','头','AP↑','AUROC↑','F1↑','BA↑'],rows,h=3.75,widths=[2.4,1.2,2.1,2.1,2.1,2.1],size=18)
callout(s,'AP / AUROC评价排序；F1 / BA依赖验证集确定的阈值。')

# 14
s=new('五点定位：原版MLP达到3.199% NME','五点定位','完整输入；NME越低越好；虚线为训练均值常数预测器。',note='原版全量线性NME3.989，S1 4.813，S2 5.099。MLP分别3.199/3.784/3.834。原版10%线性4.005与全量接近，但不能据此断言数据无价值，因为任务头优化和早停存在影响。1%定位S2优于S1，表明空间两模型没有统一排序。')
chart(s,'landmark_clean_bars',['完整输入的所有扩展设置都优于常数基线。','原版全量MLP NME=3.199%，三模型最低。','S1通常优于S2；1%标签时S2更好。'])
callout(s,'训练均值常数基线 NME=8.711%；不读图像，只预测训练集平均五点位置。')

# 15
s=new('定位提升同时体现在失败率上','五点定位诊断','失败定义：单张图NME > 10%；全量标签、完整输入。',note='必须区分平均NME与失败率。常数预测器25.5435%的图像失败。原版MLP仅0.9184%；S1/S2 MLP为1.5429/1.6147。此页所有比较在完整输入，不能延伸到极端遮挡。')
rows=[['训练均值常数','无图像','8.711','25.543']]
for recipe,head in [('linear_clean100','线性'),('mlp_clean100','MLP')]:
    for m,n in zip(MODELS,NAMES):rows.append([n,head,v(m,'landmarks',recipe,'nme'),v(m,'landmarks',recipe,'failure_rate')])
table(s,['模型','任务头','NME↓','失败率↓'],rows,h=3.92,widths=[3.3,2.0,3.2,3.5],size=17)
callout(s,'完整图定位已获得有效图像信息；后续仍需单独检验遮挡与优化稳定性。',size=15)

# 16
s=new('属性遮挡测试：原版保持绝对领先','遮挡鲁棒性','完整图训练的全量线性头；固定随机patch缺失。',note='遮挡由文件名和seed1044生成，跨模型一致并且各级可见集合嵌套。隐藏patch不进入encoder。原版clean至mask90 AP68.396到47.695；S1 59.318到45.191；S2 59.705到42.128。S1跌幅较小但绝对AP仍低于原版，不应仅靠相对降幅宣称更强。')
chart(s,'attr_occlusion',['原版五种输入条件均领先。','S1相对降幅较小，严重遮挡时超过S2。','相对掉分较少不等于绝对性能更好。'])
callout(s,'90%遮挡AP：原版47.695 / S1 45.191 / S2 42.128。')

# 17
s=new('线性定位头在严重遮挡下仍明显退化','遮挡鲁棒性','完整图训练、全量标签；NME×100，越低越好。',note='原版线性NME从3.989升至8.050，S1从4.813升至9.644，S2从5.099升至9.549。90%遮挡空间模型已超过约8.711的常数基线。随机patch遮挡并不代表真实遮挡场景。')
chart(s,'landmark_occlusion',['90%遮挡原版NME=8.050%。','S1 / S2为9.644% / 9.549%，超过常数基线。','完整输入的优势不能替代对缺失输入的验证。'])
callout(s,'图中遮挡是patch缺失，不是身份变化、姿态变化或真实物体遮挡。')

# 18
s=new('MLP的完整图优势在重遮挡定位中反转','任务头与鲁棒性','完整图训练、全量标签；各面板比较线性头与MLP。',note='90%遮挡MLP NME分别10.750/9.946/13.686，失败率48.420/41.612/68.118，三者都差于8.711常数基线。S1只在MLP mask75和mask90两组优于原版，分别6.072 vs6.234以及9.946 vs10.750。承认例外但不能据此宣称S1普遍更强。')
image(s,CHARTS/'mlp_vs_linear_occlusion.png',.63,2.1,12.05,3.9)
callout(s,'90%遮挡MLP失败率：原版48.420% / S1 41.612% / S2 68.118%。',y=6.19,color=RED)
text(s,'S1领先的两组：MLP＋75% / 90%遮挡；其90%遮挡结果仍差于常数基线。',.80,6.76,11.9,.22,11,MUTED)

# 19
s=new('遮挡训练明显改善缺失输入表现','鲁棒性改进','原版GMAE、全量标签、线性头；只改变任务头训练输入。',note='三种训练输入为clean、固定mask50、固定mask75。75%遮挡训练在90%测试遮挡下AP从47.695到57.794，NME从8.050到5.855。它并未继续训练encoder，不能归因于预训练结构改进。训练mask固定，每epoch不重新采样。')
image(s,CHARTS/'mask_training_tradeoff.png',.62,2.1,12.05,4.05)
callout(s,'原版75%遮挡训练：90%遮挡AP +10.099个百分点，NME相对降低27.3%。',y=6.28)

# 20
s=new('鲁棒性收益伴随完整图性能代价','收益与代价','比较完整图训练 → 75%遮挡训练；全量标签线性头。',note='原版clean AP下降1.589，S1下降1.326，S2下降1.984个百分点。clean定位NME分别增加0.249、0.351、0.231个百分点。mask90均明显改善。全部头仍按干净验证选优，这不是为mask90单独选优的结果。')
rows=[]
for m,n in zip(MODELS,NAMES):
    rows.append([n,v(m,'attributes','linear_clean100','macro_ap','mask90')+' → '+v(m,'attributes','linear_mask75_100','macro_ap','mask90'),v(m,'landmarks','linear_clean100','nme','mask90')+' → '+v(m,'landmarks','linear_mask75_100','nme','mask90'),v(m,'attributes','linear_clean100','macro_ap')+' → '+v(m,'attributes','linear_mask75_100','macro_ap')])
table(s,['模型','90%遮挡 AP↑','90%遮挡 NME↓','完整图 AP↑'],rows,h=2.7,widths=[2.1,3.3,3.3,3.3],size=17)
bullets(s,['应用场景决定训练输入：普通完整图与严重缺失输入存在取舍。','当前是固定遮挡缓存；随机重采样、多种遮挡混合仍属于待验证方向。'],.82,5.22,11.6,size=18,gap=.73)

# 21
s=new('同图检索：90%遮挡拉开模型差距','同图检索','19,962张干净图为gallery；其遮挡版为query；余弦相似度排序。',note='每query仅同一文件对应的原图是正例，不使用身份标签。mask25至75接近饱和，mask90原版R@1 99.619，S1 91.143，S2 77.813。三者中位排名均为1，因此中位排名会掩盖尾部失败。此处没有3个任务头种子的SD。')
chart(s,'retrieval_r1',['90%遮挡R@1：99.619 / 91.143 / 77.813%。','25%—75%遮挡大多接近饱和。','这是同图稳定性，不是同一人物跨照片识别。'])
callout(s,'三模型中位排名都为1；需要结合Recall和MRR观察尾部失败。')

# 22
s=new('首轮定位失败必须保留为诊断证据','负结果与协议修正','初轮所有定位设置都差于对应的训练均值常数预测器。',source='initial',note='首轮全量clean NME17.090/18.819/19.865，失败率约93至96%。10%标签clean NME64.055/62.880/62.754，所有18个聚合条件均差于对应常数基线。扩展将定位LR由1e-3降至1e-4、末层零权重和训练均值bias初始化，同时最长50改200轮。不是只延长轮数造成的提升，不能拿旧失败判断encoder无定位信息。')
chart(s,'initial_vs_extended_landmarks',['学习率：1e−3 → 1e−4。','初始化：随机输出 → 从训练均值学习残差。','预算：最多50 → 200轮；不能只归因于轮数。'])
callout(s,'首轮任务头优化失败；扩展修正后完整图定位有效，但结构因果结论仍需公平对照。',color=RED,size=14)

# 23
s=new('正式完成不等于所有设置充分收敛','训练诊断','扩展轮最长200轮，patience30；全部头按预算或早停规则结束。',source='audit',note='扩展54属性头45满200轮、9早停，54定位头全部早停。多数全量线性定位头best_epoch=0即第一轮训练后，不是未训练。best1或2轮提示训练目标与验证指标、步长及正则等仍可研究，但不能凭本审计确定具体原因。首轮27满50轮，9个全量定位头早停。')
card(s,.65,2.2,3.88,2.9,'属性任务头','45 / 54','达到200轮预算\n另9个按协议早停',BLUE)
card(s,4.72,2.2,3.88,2.9,'定位任务头','54 / 54','全部正式早停\n并非训练中断',TEAL)
card(s,8.79,2.2,3.88,2.9,'全量线性定位','第1–2轮','多个头很早取得验证最优\n优化仍有研究空间',ORANGE)
text(s,'best_epoch=0 表示第1轮训练结束后的checkpoint。',.90,5.52,11.7,.48,21,NAVY,True)
callout(s,'后续优化假设应在训练 / 验证阶段检验，避免继续依据同一测试集反复调参。',size=15)

# 24
s=new('结论的范围与下一步实验设计','研究判断','当前最可靠的结论是现有encoder权重的效果排序与任务头鲁棒性差异。',source='report',note='可确认原版在当前权重比较中整体更强、MLP改善完整图、遮挡训练改善缺失场景。尚不能证明结构优劣，因为预算/学习率/谱系不同、每个模型只有一个预训练种子、测试集重复使用且没有评价Gaussian和S3完整链路。建议统一训练配方与预算、多预训练种子、新保留评估集；先明确encoder表征收益与decoder/控制器收益分别测试。仅建议，没有启动新实验。')
rect(s,.65,2.15,5.84,3.94,LIGHT,radius=True);rect(s,6.72,2.15,5.94,3.94,'EDF6F3',radius=True)
text(s,'当前证据支持',.90,2.42,5.35,.45,22,BLUE,True)
bullets(s,['原版作为当前下游主基线。','完整图场景优先考察MLP。','严重缺失场景优先考察遮挡训练线性头。'],.92,3.14,5.25,size=18,gap=.84)
text(s,'下一步需要验证',6.97,2.42,5.40,.45,22,TEAL,True)
bullets(s,['统一预训练预算、配方与初始化。','多个预训练种子＋新保留评估集。','分别评价encoder收益与Gaussian / S3完整链路。'],6.99,3.14,5.15,size=18,gap=.84)
callout(s,'本次没有正式的分割、检测、身份识别、ImageNet迁移或S3追加收益结果。',size=15)

# 25
s=new('附录：完整数据与答辩备查','结果证据',dark=True,source='audit',note='附录保留扩展轮180个聚合组、首轮36个聚合组、检索12项、辅助指标、逐种子核心结果和训练诊断，避免选择性报告。完整CSV共有648评价行和12960条逐属性记录。源文件路径和摘要保存在同目录的provenance.json与中文报告。')
text(s,'完整矩阵 · 逐种子结果 · 训练诊断\n指标定义 · 证据路径 · 常见问题',.82,2.58,11.7,1.5,29,WHITE,True)
text(s,'648 条逐种子评价    /    216 个汇总组    /    12,960 条逐属性记录',.85,4.62,11.6,.6,19,'BED4E5')
text(s,'正文所述结论均可追溯到正式结果文件。',.85,5.65,11.4,.6,22,WHITE)

# Data appendices generated independently from original results.
appendix=json.loads((HERE/'appendix_data.json').read_text())
if isinstance(appendix,dict): appendix=appendix.get('slides',appendix.get('tables',[]))
for a in appendix:
    rows=a['rows'];headers=a['headers'];ncols=len(headers)
    title=a['title'];sub=a.get('subtitle','')
    note=a.get('notes','')
    if isinstance(note,list):note='\n'.join(note)
    s=new(title,'附录 / 完整数据',sub,note=note,source='report')
    if ncols>=7:
        sizes=12.5 if len(rows)>10 else 13
        widths=[2.0,1.2]+[1.76]*(ncols-2)
    elif ncols==6: sizes=14; widths=[2.2,1.1,2.2,2.2,2.2,2.1]
    else:sizes=15; widths=None
    if 'widths' in a:widths=a['widths']
    if '训练与选优诊断' in title:
        widths=[1.0,3.8,1.2,1.2,2.4,2.4]
        sizes=13
    table(s,headers,rows,y=2.18,h=min(4.24,.40*(len(rows)+1)),widths=widths,size=sizes,first_col=False)
    footer=a.get('footnote','比例指标均×100；±为3个下游种子的样本SD。完整CSV保留原始数值。')
    if '训练与选优诊断' in title:footer='轮数均从1开始计数；每组汇总3模型×3下游种子。早停是协议允许的正式完成。'
    elif '同图检索' in title:footer='Recall与MRR均×100，中位排名保留原值；检索没有任务头种子维度。'
    callout(s,footer,y=6.56,h=.29,size=11)
    # Preserve exact data provenance in speaker notes.
    s.notes_slide.notes_text_frame.text+='\n附录来源：'+str(a.get('source',''))

# Questions and source map
s=new('答辩备查：如何解释当前结果','附录 / 常见问题','结论强度与证据范围保持一致。',source='report',note='这些回答用于防止将结果过度解释。原版胜出并不证明空间结构无效；MLP可以暴露线性读出不足但仍需独立测试。首轮失败属于下游优化问题，扩展改变多个因素不能做单因素归因。')
table(s,['常见问题','建议回答'],[
 ['能否证明空间结构无效？','不能。预算、学习率和谱系不同，只能判断现有权重的效果。'],
 ['MLP是否已解决空间模型差距？','没有。完整图AP虽提高，仍落后原版；极端遮挡定位还可能恶化。'],
 ['三个种子是否证明预训练稳定？','不能。种子仅用于下游头 / 标签子集，预训练都只有seed44。'],
 ['检索接近100%是否等于人脸识别好？','不是。任务是同一图像的遮挡版找原图，并非跨照片身份识别。'],
 ['首轮定位差是否意味着表征无效？','不能。修正任务头学习率和初始化后，完整图定位已超过常数基线。'],
 ['下一步应如何确认结构收益？','统一预训练协议与预算，多预训练种子，并使用新保留评估集。']],h=4.1,widths=[4.1,7.9],size=15)

s=new('结果文件与复现入口','附录 / 数据来源','完整数据、图表、讲稿与PPT生成脚本保存在同一报告目录。',source='audit',note='源目录1：'+str(PATHS['initial'])+'；源目录2：'+str(PATHS['extended'])+'。主要证据为completion.json、matrix.json、validation_selection_complete.json、results_summary.json及results_per_seed.csv。附件的数据单位需注意：CSV保留未乘100的原值，NME可以大于1，像素误差和计数保持各自单位。')
table(s,['文件','用途'],[
 ['REPORT_ZH.md','完整中文分析与全部主指标矩阵'],
 ['all_per_seed_results.csv','648项逐种子测试评价'],
 ['all_summary_results.csv','216组均值 / 样本SD'],
 ['all_per_attribute_results.csv','12,960条逐属性指标'],
 ['training_diagnostics.csv / retrieval_results.csv','144个任务头诊断 / 12项检索'],
 ['audit.json / ppt_assets/provenance.json','结果核验记录与生成来源'],
 ['GMAE_下游任务汇报_讲稿.md','逐页讲解提示，亦已写入PPT备注']],h=3.9,widths=[5.3,6.7],size=16)
callout(s,'原始套件：gmae_downstream_celeba_20261112  /  gmae_downstream_extended_20261113',y=6.44,size=11)

output=ROOT/'GMAE_下游任务详细汇报_20261113.pptx'
prs.save(output)
md=['GMAE 下游任务详细汇报：逐页讲稿\n','日期：2026年11月13日（北京时间）\n']
for r in notes_records:md.extend([f"\n第{r['slide']:02d}页｜{r['title']}\n",r['notes']+'\n'])
(ROOT/'GMAE_下游任务汇报_讲稿.md').write_text('\n'.join(md),encoding='utf-8')

# Geometry check: all visual objects must remain inside the 16:9 canvas.
outside=[]
for i,sl in enumerate(prs.slides,1):
    for sh in sl.shapes:
        if sh.left<0 or sh.top<0 or sh.left+sh.width>prs.slide_width+100 or sh.top+sh.height>prs.slide_height+100:
            outside.append({'slide':i,'shape':sh.name})
    layout_records.append({'slide':i,'title':getattr(sl,'_report_title',''),'shape_count':len(sl.shapes),'notes':bool(sl.notes_slide.notes_text_frame.text)})
assert not outside,outside
(HERE/'slides_manifest.json').write_text(json.dumps(layout_records,ensure_ascii=False,indent=2))
provenance={'created_beijing':'2026-11-13','slide_count':len(prs.slides),'canvas':'16:9','sources':{},'pptx_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'scope':'No inference or training rerun. Figures derived from completed evaluation metrics. All slide notes included.'}
for sid,path in PATHS.items():
    provenance['sources'][sid]={str(path/f):hashlib.sha256((path/f).read_bytes()).hexdigest() for f in ['completion.json','results_summary.json','results_per_seed.csv','validation_selection_complete.json']}
(HERE/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2))
print(json.dumps({'pptx':str(output),'slides':len(prs.slides),'notes':len(notes_records),'outside_shapes':outside},ensure_ascii=False))

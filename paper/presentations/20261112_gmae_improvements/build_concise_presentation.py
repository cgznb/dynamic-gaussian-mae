"""Build the concise, editable methods talk from the original frozen evidence.

Only presentation artifacts are written. No training state is read or modified.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'concise_20261113'
ASSETS = OUT / 'assets'
ASSETS.mkdir(parents=True, exist_ok=True)
NAME = 'GMAE_当前改进_精简汇报_20261113'
STAMP = '2026-11-12 23:38（北京时间）'
FONT = 'Noto Sans CJK SC'
FONT_DIR = ROOT / 'assets' / 'fonts'
C = dict(bg='F7F6F2', paper='FFFFFF', ink='172F3B', muted='66777D',
         line='DCE3E2', teal='087F82', teal_bg='E4F1EE', blue='486DC5',
         blue_bg='E9EEF9', amber='AF711D', amber_bg='F7EEDB',
         dark='142E3B', pale='C7D6DC', red='A9504E')
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333333), Inches(7.5)
prs.core_properties.title = 'GMAE 当前改进｜数量分配、内容读取与增益决策'
prs.core_properties.author = 'GMAE 研究项目'
prs.core_properties.subject = '11 页精简技术汇报；实验沿用 2026-11-12 原稿快照'
RECORDS, PAGES = [], []
OLD = json.loads((ROOT / 'slide_manifest.json').read_text())
SOURCE = {'fixed':'src/gmae.py','legacy':'src/intensity_gmae.py',
          'spatial':'src/spatial_gmae.py','reader':'src/spatial_reader.py',
          'train':'training/train_dynamic.py','transfer':'training/checkpoint_loading.py',
          'gain':'src/gain_predictor.py','controller':'src/gain_controller.py',
          'label':'training/gain_supervision.py',
          'joint':'versions/joint_s123_20261110/training/train_joint.py'}


def rgb(c):
    return RGBColor.from_string(C.get(c, c))


def shape(s, x, y, w, h, fill='paper', line=None, kind=MSO_SHAPE.RECTANGLE, alpha=None):
    q = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    q.fill.solid()
    q.fill.fore_color.rgb = rgb(fill)
    if alpha is not None:
        a = OxmlElement('a:alpha'); a.set('val', str(int(alpha * 100000)))
        q.fill._xPr.solidFill.srgbClr.append(a)
    if line:
        q.line.color.rgb = rgb(line); q.line.width = Pt(.8)
    else:
        q.line.fill.background()
    q._element.spPr.append(OxmlElement('a:effectLst'))
    for e in q._element.xpath('./p:style/a:effectRef'):
        e.set('idx', '0')
    return q


def tx(s, x, y, w, h, value, size=20, color='ink', bold=False, align=PP_ALIGN.LEFT):
    q = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = q.text_frame
    tf.clear(); tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(str(value).split('\n')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(0); p.space_before = Pt(0)
        p.line_spacing = 1.13
        run = p.add_run(); run.text = line
        run.font.name = FONT; run.font.size = Pt(size)
        run.font.bold = bold; run.font.color.rgb = rgb(color)
        props = run._r.get_or_add_rPr()
        props.set('lang', 'zh-CN')
        for tag in ('a:ea', 'a:cs'):
            e = OxmlElement(tag); e.set('typeface', FONT); props.append(e)
    RECORDS.append(dict(slide=len(prs.slides), text=str(value), x=x, y=y, w=w, h=h, size=size, bold=bold))
    return q


def ln(s, x1, y1, x2, y2, color='line', width=1.2, arrow=False):
    q = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    q.line.color.rgb = rgb(color); q.line.width = Pt(width)
    q._element.spPr.append(OxmlElement('a:effectLst'))
    for e in q._element.xpath('./p:style/a:effectRef'):
        e.set('idx', '0')
    if arrow:
        end = OxmlElement('a:tailEnd'); end.set('type', 'triangle'); end.set('w', 'sm'); end.set('len', 'sm')
        q.line._get_or_add_ln().append(end)
    return q


def arr(s, x1, y1, x2, y2, color='muted', width=1.6):
    return ln(s, x1, y1, x2, y2, color, width, True)


def dot(s, x, y, r=.055, color='teal', alpha=None):
    return shape(s, x-r, y-r, r*2, r*2, color, kind=MSO_SHAPE.OVAL, alpha=alpha)


def node(s, x, y, w, h, title, sub='', accent='teal', size=21):
    shape(s, x, y, w, h, accent+'_bg')
    shape(s, x, y, .035, h, accent)
    tx(s, x+.18, y+.16, w-.34, .42, title, size, accent, True)
    if sub:
        tx(s, x+.18, y+.72, w-.34, h-.77, sub, 16, 'muted')


def takeaway(s, text, accent='teal'):
    ln(s, .62, 6.55, 12.70, 6.55)
    dot(s, .71, 6.88, .045, accent)
    tx(s, .90, 6.70, 11.7, .43, text, 18, accent, True)


def new(title, kicker, original_pages, notes='', dark=False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb('dark' if dark else 'bg')
    n = len(prs.slides)
    if not dark:
        tx(s, .63, .30, 10.9, .23, 'GMAE   /   '+kicker, 10, 'teal', True)
        tx(s, .62, .82, 12.06, .72, title, 30, 'ink', True)
    tx(s, .65, 7.23, 10.9, .18, '方法精简版  ·  实验沿用 2026-11-12 快照', 8.5, 'pale' if dark else 'muted')
    tx(s, 11.85, 7.16, .82, .26, f'{n:02d} / 11', 10, 'pale' if dark else 'muted', align=PP_ALIGN.RIGHT)
    details = '\n\n'.join(OLD[i-1]['narration'] for i in original_pages)
    keys = list(dict.fromkeys(a for i in original_pages for a in OLD[i-1]['sources']))
    sources = [str(Path('/personal_fast_storage/GMAE')/SOURCE[a]) if a in SOURCE else
               str(ROOT/a) if a=='evidence_snapshot.json' else a for a in keys]
    note = notes+'\n\n讲解细节：\n'+details+'\n\n来源：\n'+'\n'.join(sources)+'\n\n实验快照：'+STAMP
    s.notes_slide.notes_text_frame.text = note
    PAGES.append(dict(number=n, title=title, original_pages=original_pages, notes=note))
    return s


def formula(name, expression):
    p = ASSETS / (name+'.png')
    mathtext.math_to_image(expression, str(p), prop=FontProperties(size=28), dpi=360,
                          color='#172F3B', format='png')
    return p


def pic(s, p, x, y, w):
    return s.shapes.add_picture(str(p), Inches(x), Inches(y), width=Inches(w))


def make():
    attention = formula('attention', r'$a_{ij}=\mathrm{softmax}_{j}\!\left(\frac{q_i^{\mathsf{T}}k_j}{\sqrt{d}}-\frac{\|p_i-p_j\|^2}{2\sigma^2}\right)$')
    gain = formula('gain', r'$\Delta_j=\mathrm{MSE}_{\mathrm{before}}-\mathrm{MSE}_{\mathrm{after},j}$')

    # 01 — generous title, with a single visual metaphor.
    s = new('GMAE 当前改进', '方法总览', [1, 2, 34], dark=True)
    tx(s, .72, .55, 7, .35, 'GMAE  /  METHOD UPDATE', 14, 'pale', True)
    tx(s, .70, 1.62, 8.5, .85, '让高斯按内容分配', 39, 'paper', True)
    tx(s, .72, 2.63, 8.5, .80, '并判断何时继续加点', 34, 'paper', True)
    tx(s, .76, 3.80, 8.0, .48, '数量分配  /  内容读取  /  增益决策', 21, 'pale')
    for i, (tag, label, accent) in enumerate([('S1', '区域读信息', 'teal'), ('S2', '高斯读信息', 'blue'), ('S3', '预测追加收益', 'amber')]):
        x=.76+i*3.02
        ln(s, x, 5.27, x+2.54, 5.27, accent, 3)
        tx(s, x, 5.52, 2.7, .46, tag, 25, 'paper', True)
        tx(s, x, 6.10, 2.7, .40, label, 17, 'pale')
    rng = random.Random(34)
    for i in range(32):
        x, y = 10.82+rng.uniform(-1.42, 1.43), 3.18+rng.uniform(-1.55, 1.65)
        r = rng.uniform(.10,.26)
        dot(s, x, y, r*1.85, ['teal','blue','amber'][i%3], .07)
        dot(s, x, y, r, ['teal','blue','amber'][i%3], .55)
        dot(s, x, y, .032, 'paper', .85)
    tx(s, 9.5, 5.50, 3.1, .65, '从一次性重建\n到按收益追加', 18, 'pale', align=PP_ALIGN.CENTER)

    # 02 — lineage plus the architecture's three intervention points.
    s = new('我们改了哪三处', '改动位置', [4,5,8,20])
    tx(s, .72, 1.77, 2.8, .40, '原始 GMAE', 18, 'muted')
    tx(s, 3.90, 1.77, 3.7, .40, '第一版动态 GMAE', 18, 'muted')
    tx(s, 8.21, 1.77, 4.1, .40, '本次空间与增益改进', 18, 'teal', True)
    tx(s, .72, 2.38, 2.8, .70, '固定 512 个', 26, 'ink', True)
    arr(s, 3.12, 2.71, 3.59, 2.71)
    tx(s, 3.90, 2.38, 3.5, .70, '数量随图像变化', 26, 'ink', True)
    arr(s, 7.43, 2.71, 7.94, 2.71)
    tx(s, 8.21, 2.38, 4.1, .70, '学习读取，按收益追加', 25, 'teal', True)
    ln(s, .72, 3.40, 12.6, 3.40)
    stages=[('S1', '区域强度读取', '决定哪里分多少点', 'teal'),
            ('S2', '逐高斯内容读取', '决定每个点读什么', 'blue'),
            ('S3', '重建增益预测', '决定是否继续加点', 'amber')]
    for i,(tag,title,sub,accent) in enumerate(stages):
        x=.76+i*4.10
        tx(s,x,3.93,1.0,.70,tag,32,accent,True)
        tx(s,x,4.82,3.85,.48,title,23,'ink',True)
        tx(s,x,5.45,3.85,.45,sub,19,'muted')
        if i<2: ln(s,x+3.72,4.04,x+3.72,5.91)
    takeaway(s,'动态数量已经存在；这次重点改进特征读取，并引入追加决策。')

    # 03 — separate allocation cells from the resulting Gaussian count.
    s = new('动态高斯：同时决定数量与分布', '数量机制', [3,5,6])
    tx(s,.75,1.77,5.5,.42,'01   预测 64 个区域的数量强度',21,'teal',True)
    tx(s,7.15,1.77,5.5,.42,'02   生成可变数量的高斯锚点',21,'blue',True)
    rng = random.Random(10)
    for row in range(8):
        for col in range(8):
            v=.12+.72*math.exp(-((col-4.5)**2+(row-3.4)**2)/8)
            shape(s,1.0+col*.37,2.55+row*.37,.335,.335,'teal',alpha=v)
    tx(s,4.22,2.65,2.05,.70,'64',42,'teal',True)
    tx(s,4.22,3.55,2.45,1.25,'固定区域数\n强度越大\n分配倾向越强',18,'muted')
    arr(s,6.35,3.94,6.91,3.94,'muted',2)
    shape(s,7.20,2.55,3.0,2.94,'paper','line')
    for i in range(108):
        x=min(.94,max(.06,rng.gauss(.57,.19)))
        y=min(.94,max(.06,rng.gauss(.46,.22)))
        dot(s,7.2+3*x,2.55+2.94*y,.035,'blue')
    tx(s,10.53,2.65,1.7,.70,'K',42,'blue',True)
    tx(s,10.53,3.55,2.1,1.20,'实际高斯数\n每张图可变\n上限 1024',18,'muted')
    tx(s,1.0,5.80,5.9,.40,'可见信息 → 区域强度 → 总数与区域分配',17,'muted')
    tx(s,7.2,5.80,5.2,.40,'训练随机采样；验证确定性分配',17,'muted')
    takeaway(s,'64 个区域不是 64 个高斯；数量和空间分布共同随图像变化。')
    # Explicitly label synthetic diagrams in the notes and footer.
    tx(s,9.23,6.26,3.2,.20,'网格与点分布为机制示意',10,'muted',align=PP_ALIGN.RIGHT)

    # 04 — native geometry plus one rasterized mathematical expression.
    s = new('S1：让区域主动读取可见内容', '数量读取', [7,9,11,12,13,15,16])
    tx(s,.72,1.72,11.9,.42,'从固定池化与插值，改为“内容相关性 + 软空间偏置”。',21,'muted')
    node(s,.75,2.55,3.02,1.52,'64 个区域中心','位置 + 图像全局摘要','teal')
    node(s,4.50,2.55,3.60,1.52,'空间交叉注意力','从可见 token 读取信息','teal')
    node(s,8.83,2.55,3.72,1.52,'64 个区域强度','区域特征 → 数量预测头','teal')
    arr(s,3.83,3.28,4.40,3.28,'teal'); arr(s,8.17,3.28,8.72,3.28,'teal')
    tx(s,4.55,4.36,3.6,.38,'共享的可见 token',17,'blue',True)
    arr(s,6.30,4.31,6.30,4.13,'blue')
    shape(s,.75,5.03,6.80,1.04,'paper')
    pic(s,attention,.98,5.17,6.33)
    tx(s,8.09,5.04,4.45,.45,'相近位置优先，远处仍可读取',19,'ink',True)
    tx(s,8.09,5.65,4.45,.43,'7 个空间偏置头 + 1 个无偏置头',16,'muted')
    takeaway(s,'S1 改造数量分配所需的读取；实际高斯查询仍沿用旧分支。')

    # 05 — two independent readers, same visible feature source.
    s = new('S2：每个高斯读取自己的内容', '高斯内容读取', [17,18,19])
    tx(s,.74,1.73,11.8,.43,'两套独立的读取器，分别服务数量分配与高斯表征。',21,'muted')
    node(s,.77,3.09,2.71,1.58,'可见 token','同一批编码特征','blue')
    node(s,4.35,2.47,3.45,1.47,'数量读取器','64 个区域中心查询','teal')
    node(s,8.63,2.47,3.89,1.47,'数量 + 锚点','分配出实际 K 个位置','teal')
    node(s,4.35,4.58,3.45,1.47,'内容读取器','K 个实际锚点查询','blue')
    node(s,8.63,4.58,3.89,1.47,'高斯查询 → 重建','生成每个高斯的内容','blue')
    arr(s,3.55,3.55,4.23,3.18,'teal'); arr(s,3.55,4.14,4.23,5.28,'blue')
    arr(s,7.87,3.18,8.51,3.18,'teal'); arr(s,7.87,5.30,8.51,5.30,'blue')
    ln(s,10.55,4.0,10.55,4.24,'teal',1.5)
    ln(s,10.55,4.24,6.12,4.24,'teal',1.5)
    arr(s,6.12,4.24,6.12,4.51,'teal')
    tx(s,8.03,4.18,2.2,.25,'提供锚点坐标',11,'teal')
    takeaway(s,'两套 reader 参数独立；都直接读取可见信息，不在区域特征间插值。','blue')

    # 06 — explain the objective without turning the slide into a derivation.
    s = new('怎样同时训练重建与数量', '训练目标', [21,27])
    cols=[('01','重建误差','让输出图像更准确','全图 RGB MSE\n更新连续重建路径','blue'),
          ('02','数量策略梯度','让离散分配学会取舍','REINFORCE\n用重建反馈训练分配','teal'),
          ('03','显式数量成本','抑制不必要的高斯','惩罚有界期望数量\n控制质量与数量权衡','amber')]
    for i,(tag,title,sub,detail,accent) in enumerate(cols):
        x=.76+i*4.10
        shape(s,x,2.13,3.61,3.64,'paper')
        tx(s,x+.22,2.37,2.9,.65,tag,35,accent,True)
        tx(s,x+.22,3.25,3.0,.46,title,24,'ink',True)
        tx(s,x+.22,3.91,3.12,.43,sub,18,accent)
        ln(s,x+.22,4.52,x+3.35,4.52)
        tx(s,x+.22,4.82,3.13,.78,detail,17,'muted')
        if i<2: tx(s,x+3.72,3.51,.35,.52,'+',26,'muted',True)
    takeaway(s,'无数量成本对照从全新 S1 开始；保留重建与数量策略学习。')

    # 07 — shared starting state, independent counterfactual candidate actions.
    s = new('S3：怎样学会判断“加点值不值”', '增益监督', [22,23,24])
    tx(s,.74,1.73,11.9,.43,'独立 S3 冻结 S2，用追加前后的误差变化训练增益预测器。',21,'muted')
    node(s,.77,3.00,2.90,1.63,'同一当前重建','保留已有高斯集合','amber')
    for y,label in [(2.42,'候选区域 A  +8'),(3.29,'候选区域 B  +8'),(4.16,'候选区域 C  +8')]:
        shape(s,4.55,y,3.27,.64,'amber_bg')
        tx(s,4.74,y+.12,2.9,.40,label,18,'amber',True)
        arr(s,3.75,3.81,4.43,y+.32,'amber',1.25)
        arr(s,7.90,y+.32,8.51,3.81,'amber',1.25)
    node(s,8.63,3.00,3.88,1.63,'冻结 S2 重建','每个候选独立计算误差','amber')
    tx(s,4.57,5.02,3.7,.26,'独立探测，图中仅列 3 个候选示意',11,'muted')
    shape(s,.77,5.52,6.80,.65,'paper')
    pic(s,gain,.96,5.62,6.37)
    tx(s,7.98,5.56,4.60,.57,'收益可正可负；正值代表误差下降',17,'amber',True)
    takeaway(s,'完整目标图只用于计算训练标签；每个候选都从相同状态出发。','amber')

    # 08 — policy uses observable inputs and predicted gain only.
    s = new('S3 推理：预测、追加、更新、停止', '增益决策', [24,25],
            notes='追加成本阈值为 count_cost × 8 / 512，预测全图 MSE 收益必须严格超过该阈值。'
                  'countcost0 下阈值为零，仍只接受严格正的预测收益。')
    tx(s,.74,1.75,11.9,.42,'输入只有可见信息、当前重建与数量状态。',21,'muted')
    nodes=[(.77,2.40,'基础重建','由 S2 生成'),(4.92,2.40,'预测区域增益','取预测收益最高区域'),
           (9.07,2.40,'通过成本门槛','且剩余容量足够')]
    for x,y,title,sub in nodes:
        node(s,x,y,3.46,1.45,title,sub,'amber',21)
    arr(s,4.31,3.10,4.80,3.10,'amber'); arr(s,8.46,3.10,8.95,3.10,'amber')
    node(s,4.92,4.67,3.46,1.30,'追加 8 个高斯','重新解码整个集合','amber',21)
    node(s,9.07,4.67,3.46,1.30,'停止并输出','收益不足 / 容量不足','blue',21)
    ln(s,10.82,3.90,10.82,4.18,'amber',1.5)
    ln(s,10.82,4.18,6.66,4.18,'amber',1.5)
    arr(s,6.66,4.18,6.66,4.60,'amber')
    tx(s,7.88,4.16,.55,.26,'通过',11,'amber')
    arr(s,11.81,3.92,11.81,4.60,'blue')
    tx(s,11.91,4.11,.70,.28,'未通过',11,'blue')
    ln(s,4.85,5.31,4.44,5.31,'amber',1.5)
    ln(s,4.44,5.31,4.44,3.58,'amber',1.5)
    arr(s,4.44,3.58,4.85,3.58,'amber')
    tx(s,.80,4.62,3.24,.45,'每轮 +8 · 最多 4 轮',20,'ink',True)
    tx(s,.80,5.28,3.24,.63,'总量不超过 1024\n达到轮数上限即输出',16,'muted')
    takeaway(s,'按预测收益决定追加；推理时不查看完整目标，也不按真实误差回滚。','amber')

    # 09 — training histories, separate from module definitions.
    s = new('结构相同，训练历史需要分开比较', '训练安排', [19,26,27])
    rows=[(2.10,'A  分阶段','S1','继承 S1 → S2','冻结 S2 → S3','teal'),
          (3.56,'B  联合 S1/S2','S1 + S2 从头联训','','冻结骨干 → S3','blue'),
          (5.02,'联合 S123 变体','骨干 + 增益头一起更新','','','amber')]
    for y,label,a,b,c,accent in rows:
        tx(s,.78,y+.20,2.61,.52,label,21,accent,True)
        if label.startswith('A'):
            for x,w,t in [(3.65,1.80,a),(6.06,2.75,b),(9.41,3.12,c)]:
                shape(s,x,y,w,.98,accent+'_bg'); tx(s,x+.15,y+.28,w-.3,.44,t,18,accent,True)
            arr(s,5.53,y+.49,5.95,y+.49,accent); arr(s,8.88,y+.49,9.30,y+.49,accent)
        elif label.startswith('B'):
            shape(s,3.65,y,5.16,.98,accent+'_bg'); tx(s,3.85,y+.28,4.73,.44,a,19,accent,True)
            shape(s,9.41,y,3.12,.98,accent+'_bg'); tx(s,9.56,y+.28,2.82,.44,c,18,accent,True)
            arr(s,8.88,y+.49,9.30,y+.49,accent)
        else:
            shape(s,3.65,y,8.88,.98,accent+'_bg'); tx(s,3.85,y+.28,8.38,.44,a+'，作为独立实验',19,accent,True)
    takeaway(s,'比较时匹配初始化、训练预算和数量成本；独立 S3 与联合 S123 分开报告。')

    # 10 — only matched completed numbers, and explicitly historical S3 state.
    s = new('目前证据：机制已实现，收益仍需验证', '实验边界', [28,30,32,33])
    tx(s,.75,1.73,11.8,.35,'快照：'+STAMP+'  ·  CelebA 验证 256 图像  ·  全图 RGB MSE',15,'muted')
    tx(s,.78,2.40,7.2,.45,'已完成的 200 轮对照',23,'ink',True)
    widths=[2.65,2.15,2.30]; x=.78
    for w,t in zip(widths,['模型','最佳 MSE ↓','最终平均点数']):
        tx(s,x,3.19,w,.37,t,16,'muted'); x+=w
    ln(s,.78,3.70,7.88,3.70)
    for y,label,mse,k,accent in [(3.94,'原始固定 GMAE','0.005859','512','blue'),(4.76,'第一版动态','0.012887','373.78','amber')]:
        tx(s,.78,y,2.65,.45,label,20,'ink',True)
        tx(s,3.43,y,2.15,.45,mse,21,accent,True)
        tx(s,5.58,y,2.30,.45,k,21,accent,True)
    tx(s,.78,5.63,7.12,.59,'点数减少约 27%，但重建误差更高。',22,'amber',True)
    shape(s,8.55,2.40,3.98,3.77,'paper')
    tx(s,8.79,2.64,3.46,.46,'空间模型与 S3',22,'ink',True)
    tx(s,8.79,3.40,3.42,.82,'S1 / S2：已有训练进展\n匹配预算的消融待完成',17,'muted')
    ln(s,8.79,4.46,12.27,4.46)
    tx(s,8.79,4.77,3.42,.45,'S3：验证平均追加为 0',18,'amber',True)
    tx(s,8.79,5.40,3.42,.42,'尚未观察到追加收益',17,'muted')
    takeaway(s,'最佳 MSE 与最终点数分开统计；点数减少也不等于实测提速。','amber')

    # 11 — leave the audience with three concrete mechanisms.
    s = new('三项改进，围绕同一个重建过程', '方法落点', [33,34])
    for y,tag,title,sub,accent in [
        (2.02,'S1','区域条件化的数量读取','让分配依据来自相关的可见内容','teal'),
        (3.38,'S2','逐高斯的独立内容读取','让每个锚点获得自己的重建表征','blue'),
        (4.74,'S3','按预测收益追加或停止','让当前重建状态参与后续资源分配','amber')]:
        tx(s,.78,y,.95,.65,tag,32,accent,True)
        tx(s,2.13,y+.03,6.30,.49,title,26,'ink',True)
        tx(s,2.15,y+.67,7.8,.40,sub,18,'muted')
        dot(s,11.70,y+.45,.25,accent,.12)
        dot(s,11.70,y+.45,.085,accent)
    takeaway(s,'下一步：匹配预算消融 + 同一 S2 的追加对照 + 真实时间与显存评估。')


def save():
    assert len(prs.slides)==11
    errors=[]
    fonts={False:ImageFont.truetype(str(FONT_DIR/'NotoSansCJKsc-Regular.otf'),1000),
           True:ImageFont.truetype(str(FONT_DIR/'NotoSansCJKsc-Bold.otf'),1000)}
    for r in RECORDS:
        for line in r['text'].split('\n'):
            width=fonts[r['bold']].getlength(line)*r['size']/1000/72
            if width>r['w']+.02:
                errors.append(dict(slide=r['slide'],text=line,required=round(width,3),available=r['w']))
    for i,s in enumerate(prs.slides,1):
        for q in s.shapes:
            if min(q.left,q.top)<0 or q.left+q.width>prs.slide_width+1000 or q.top+q.height>prs.slide_height+1000:
                errors.append(dict(slide=i,shape=q.name,error='outside_slide'))
    if errors:
        raise RuntimeError(json.dumps(errors,ensure_ascii=False,indent=2))
    prs.save(OUT/(NAME+'.pptx'))
    (OUT/'text_layout.json').write_text(json.dumps(RECORDS,ensure_ascii=False,indent=2)+'\n')
    (OUT/'slide_manifest.json').write_text(json.dumps(PAGES,ensure_ascii=False,indent=2)+'\n')
    note=['# GMAE 精简版讲稿','',f'11 页；实验快照：{STAMP}。','']
    for p in PAGES:
        note += [f"## {p['number']:02d} {p['title']}",'',p['notes'],'']
    (OUT/'演讲备注与来源.md').write_text('\n'.join(note))
    fc=ROOT/'fontconfig.xml'
    (OUT/'说明.md').write_text(
        '# GMAE 当前改进精简汇报\n\n'
        '由原 36 页精简为 11 页。正文聚焦方法，维度、实现边界和来源移入 PowerPoint 演讲备注。\n\n'
        '文字与主要框图可编辑；两条公式使用 360 dpi 渲染图，避免上下标和特殊符号兼容问题。'
        '公式源表达式保存在构建脚本中。中文字体为 Noto Sans CJK SC；PDF 提供固定排版预览。'
        '字体文件位于上一级 assets/fonts。\n\n'
        f'实验数据沿用 {STAMP} 原稿冻结快照，不代表 11 月 13 日实时训练状态。'
        '原始详细版保留。\n\n'
        '重建：\n\n```bash\n'
        f'python {Path(__file__).resolve()}\n'
        f'FONTCONFIG_FILE={fc} libreoffice -env:UserInstallation=file:///tmp/gmae-concise-lo '
        f'--headless --convert-to pdf --outdir {OUT} {OUT/(NAME+".pptx")}\n```\n')
    old=Presentation(ROOT/'GMAE_当前改进_详细技术汇报_20261112.pptx')
    old_chars=sum(len(q.text) for s in old.slides for q in s.shapes if q.has_text_frame)
    new_chars=sum(len(q.text) for s in prs.slides for q in s.shapes if q.has_text_frame)
    print(json.dumps(dict(pptx=str(OUT/(NAME+'.pptx')),slides=11,original_slides=len(old.slides),
                          visible_characters_before=old_chars,visible_characters_after=new_chars,
                          text_reduction=round(1-new_chars/old_chars,3)),ensure_ascii=False,indent=2))


if __name__=='__main__':
    make()
    save()

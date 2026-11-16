"""Create an editable Chinese technical presentation from the frozen audit."""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent
ASSETS = OUT / 'assets'
ASSETS.mkdir(exist_ok=True)
DATA = json.loads((OUT / 'evidence_snapshot.json').read_text())
STAMP = datetime.fromisoformat(DATA['snapshot_beijing']).strftime('%Y-%m-%d %H:%M')
FONT = 'Noto Sans CJK SC'
FONT_PATH = str(ASSETS / 'fonts' / 'NotoSansCJKsc-Regular.otf')
fontManager.addfont(FONT_PATH)
fontManager.addfont(str(ASSETS / 'fonts' / 'NotoSansCJKsc-Bold.otf'))
FP = FontProperties(fname=FONT_PATH)
plt.rcParams.update({'font.family': [FP.get_name(), 'DejaVu Sans'], 'axes.unicode_minus': False,
                     'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

C = {'ink': '183047', 'muted': '5B6D7E', 'teal': '007F86', 'teal_light': 'E5F4F2',
     'blue': '2668AC', 'blue_light': 'EAF1FA', 'orange': 'B86C0E', 'orange_light': 'FFF2DB',
     'purple': '7153A0', 'purple_light': 'F0EBF7', 'line': 'D9E2EA', 'white': 'FFFFFF',
     'bg': 'F7F9FC', 'red': 'AA4153', 'red_light': 'F9ECF0'}
SOURCE = {
    'fixed': '/personal_fast_storage/GMAE/src/gmae.py',
    'legacy': '/personal_fast_storage/GMAE/src/intensity_gmae.py',
    'spatial': '/personal_fast_storage/GMAE/src/spatial_gmae.py',
    'reader': '/personal_fast_storage/GMAE/src/spatial_reader.py',
    'train': '/personal_fast_storage/GMAE/training/train_dynamic.py',
    'transfer': '/personal_fast_storage/GMAE/training/checkpoint_loading.py',
    'gain': '/personal_fast_storage/GMAE/src/gain_predictor.py',
    'controller': '/personal_fast_storage/GMAE/src/gain_controller.py',
    'label': '/personal_fast_storage/GMAE/training/gain_supervision.py',
    'joint': '/personal_fast_storage/GMAE/versions/joint_s123_20261110/training/train_joint.py',
}


def rgb(color):
    return RGBColor.from_string(C.get(color, color))


def series(phase, column=None):
    key = column or phase.get('mse_column')
    points = []
    spe = phase['config'].get('steps_per_epoch', 5087)
    for row in phase.get('metrics_rows', []):
        try:
            x, y = float(row['step']) / spe, float(row[key])
            if math.isfinite(y) and y > 0:
                points.append((x, y))
        except (ValueError, TypeError, KeyError):
            pass
    return np.array(points)


def make_figures():
    fig, ax = plt.subplots(figsize=(10.6, 3.8))
    for key, label, color in [('baseline', '原始固定 GMAE：512 个高斯', '#2668AC'),
                               ('dynamic', '最初动态高斯：数量可变', '#B86C0E')]:
        p = DATA['historical'][key]
        xy = series(p)
        if len(xy):
            ax.plot(xy[:, 0], xy[:, 1], lw=2, color=color, label=label)
    ax.set(xlabel='训练轮数（step / 5087）', ylabel='验证集全图 RGB MSE', xlim=(0, 200))
    ax.set_yscale('log')
    ax.grid(axis='y', alpha=.18)
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ASSETS / f'historical_curves.{ext}', dpi=190, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 4.8))
    entries = [('main_A', 's2', '主 A：S2（继承自己的 S1）', '#007F86'),
               ('main_B', 'joint_s12', '主 B：S1+S2 从头联训', '#2668AC'),
               ('count0_A', 's1', 'countcost0 A：全新 S1', '#B86C0E'),
               ('count0_B', 'joint_s12', 'countcost0 B：从头联训', '#7153A0')]
    for ax, (key, stage, label, color) in zip(axes.ravel(), entries):
        phase = DATA['runs'][key]['stages'][stage]
        xy = series(phase)
        if len(xy):
            ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.6)
            # Startup spikes are kept in the log axis rather than discarded.
            ax.set_yscale('log')
        ax.set_title(label, loc='left', fontsize=11)
        ax.set_xlabel('本阶段数据遍历轮数', fontsize=9)
        ax.set_ylabel('验证全图 MSE', fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(axis='y', alpha=.16)
    fig.tight_layout(w_pad=2.5, h_pad=1.5)
    for ext in ('png', 'pdf'):
        fig.savefig(ASSETS / f'active_curves.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # Mechanism illustration, not a dump of learned attention weights.
    rng = np.random.default_rng(44)
    visible = np.zeros(572, dtype=bool)
    visible[rng.choice(572, 143, replace=False)] = True
    yy, xx = np.meshgrid((np.arange(26) + .5) / 26,
                         (np.arange(22) + .5) / 22, indexing='ij')
    center = (.4375, .4375)
    d2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8))
    for ax, sigma, label in zip(axes, [.08, .25, None],
                                ['局部头示意：σ = 0.08', '初始局部头：σ = 0.25', '无距离偏置头']):
        logits = np.zeros_like(d2) if sigma is None else -d2 / (2 * sigma ** 2)
        weights = np.exp(logits - logits.max()) * visible.reshape(26, 22)
        weights /= weights.sum()
        shown = np.ma.masked_where(~visible.reshape(26, 22), weights)
        ax.imshow(shown, cmap='YlGnBu', extent=(0, 1, 1, 0), interpolation='nearest')
        ax.scatter([center[0]], [center[1]], marker='+', s=130, c='#AA4153', linewidths=2)
        ax.set_title(label, fontsize=11)
        ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
        ax.set_xlabel('归一化 x')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ASSETS / f'spatial_prior_demo.{ext}', dpi=190, bbox_inches='tight')
    plt.close(fig)


prs = Presentation()
prs.slide_width = Inches(13.333333)
prs.slide_height = Inches(7.5)
prs.core_properties.title = 'GMAE 当前改进：空间交叉注意力与重建增益决策'
prs.core_properties.subject = '原始 GMAE、动态高斯、S1、S2、S3 的代码与实验介绍'
prs.core_properties.author = 'GMAE 研究项目'
prs.core_properties.keywords = 'GMAE, Gaussian, S1, S2, S3, spatial cross attention, reconstruction gain'
SLIDES = []
TEXT_RECORDS = []
MEASURE_FONT = ImageFont.truetype(FONT_PATH, 1000)
MEASURE_BOLD = ImageFont.truetype(str(ASSETS / 'fonts' / 'NotoSansCJKsc-Bold.otf'), 1000)


def wrap_count(value, width_points, size, bold=False):
    font = MEASURE_BOLD if bold else MEASURE_FONT
    total = 0
    for paragraph in value.split('\n'):
        count, current = 1, 0.0
        for character in paragraph:
            advance = font.getlength(character) * size / 1000
            if current + advance > width_points and current > 0:
                count += 1; current = 0
            current += advance
        total += count
    return total


def shape(slide, x, y, w, h, fill='white', line=None, kind=MSO_SHAPE.RECTANGLE):
    item = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        item.fill.solid(); item.fill.fore_color.rgb = rgb(fill)
    else:
        item.fill.background()
    if line:
        item.line.color.rgb = rgb(line); item.line.width = Pt(.8)
    else:
        item.line.fill.background()
    # Neutralize the default Office theme's shadow on simple diagram geometry.
    effects = OxmlElement('a:effectLst')
    item._element.spPr.append(effects)
    for effect_ref in item._element.xpath('./p:style/a:effectRef'):
        effect_ref.set('idx', '0')
    return item


def text(slide, x, y, w, h, value, size=20, color='ink', bold=False,
         align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, font=FONT):
    item = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = item.text_frame
    tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(.015)
    tf.margin_top = tf.margin_bottom = Inches(.01)
    tf.vertical_anchor = valign
    lines = str(value).split('\n')
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_before = Pt(0); p.space_after = Pt(5)
        p.line_spacing = 1.12
        run = p.add_run(); run.text = line
        run.font.name = font; run.font.size = Pt(size)
        run.font.bold = bold; run.font.color.rgb = rgb(color)
        rpr = run._r.get_or_add_rPr()
        ea = OxmlElement('a:ea'); ea.set('typeface', font); rpr.append(ea)
    TEXT_RECORDS.append({'slide': len(prs.slides), 'text': str(value),
                         'x': x, 'y': y, 'w': w, 'h': h, 'size': size})
    return item


def arrow(slide, x1, y1, x2, y2, color='muted', width=1.5):
    item = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
        Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    item.line.color.rgb = rgb(color); item.line.width = Pt(width)
    tail = OxmlElement('a:tailEnd'); tail.set('type', 'triangle')
    item.line._get_or_add_ln().append(tail)
    return item


def box(slide, x, y, w, h, title, detail='', accent='teal', size=22):
    shape(slide, x, y, w, h, accent + '_light')
    shape(slide, x, y, .045, h, accent)
    available_width = (w-.37)*72*.95
    title_size = size
    while title_size > 16 and wrap_count(title, available_width, title_size, bold=True) > 1:
        title_size -= .5
    title_lines = wrap_count(title, available_width, title_size, bold=True)
    title_h = (1.45*title_size + max(0,title_lines-1)*1.18*title_size)/72 + .02
    text(slide, x+.18, y+.12, w-.34, title_h, title, size=title_size, color=accent, bold=True)
    if detail:
        detail_y = y+.12+title_h+.055
        available_height = max(.25,y+h-.08-detail_y)
        detail_size = 17.5
        while detail_size > 14.5:
            lines = wrap_count(detail, available_width, detail_size)
            predicted = 1.45*detail_size + max(0,lines-1)*1.18*detail_size + detail.count('\n')*5
            if predicted <= available_height*72:
                break
            detail_size -= .5
        text(slide, x+.18, detail_y, w-.34, available_height, detail, size=detail_size)


def note(slide, value, y=6.36, accent='teal', size=17):
    shape(slide, .58, y, 12.17, .53, accent+'_light')
    text(slide, .77, y+.09, 11.78, .35, value, size=size, color=accent)


def bullets(slide, x, y, w, items, size=20, gap=.84, accent='teal'):
    for i, item in enumerate(items):
        shape(slide, x, y+i*gap+.13, .065, .065, accent, kind=MSO_SHAPE.OVAL)
        text(slide, x+.20, y+i*gap, w-.2, gap-.08, item, size=size)


def base(title, subtitle='', section='方法', sources=(), narration=''):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = rgb('white')
    shape(slide, 0, 0, 13.333, .075, 'teal')
    text(slide, .60, .25, 11.9, .25, f'GMAE / {section}', size=11, color='teal', bold=True)
    text(slide, .58, .67, 12.15, .61, title, size=29, bold=True)
    if subtitle:
        text(slide, .61, 1.31, 12.1, .40, subtitle, size=14, color='muted')
    shape(slide, .60, 7.11, 12.13, .012, 'line')
    source_labels = []
    for source in sources:
        if source in SOURCE:
            source_labels.append(Path(SOURCE[source]).name)
        elif source.startswith('/'):
            path = Path(source)
            source_labels.append(path.parent.name + '/' + path.name)
        else:
            source_labels.append(source)
    source_label = ' · '.join(source_labels)
    text(slide, .61, 7.20, 10.8, .18, source_label or 'GMAE 方法与实验进展', size=8.5, color='muted')
    text(slide, 11.74, 7.16, 1.0, .25, f'{len(prs.slides):02d}', size=11, color='muted', align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = narration + '\n\n证据与来源：\n' + '\n'.join(
        SOURCE.get(source, source) for source in sources) + '\n实验快照（北京时间）：' + STAMP
    SLIDES.append({'number': len(prs.slides), 'title': title, 'subtitle': subtitle,
                   'narration': narration, 'sources': list(sources)})
    return slide


def table(slide, x, y, widths, headers, rows, row_h=.63, size=16, header_size=16):
    total = sum(widths)
    shape(slide, x, y, total, .54, 'ink')
    xx = x
    for width, value in zip(widths, headers):
        text(slide, xx+.12, y+.11, width-.21, .36, value, size=header_size, color='white', bold=True)
        xx += width
    for i, row in enumerate(rows):
        yy = y+.54+i*row_h
        shape(slide, x, yy, total, row_h-.015, 'bg' if i % 2 == 0 else 'white')
        xx = x
        for width, value in zip(widths, row):
            text(slide, xx+.12, yy+.11, width-.22, row_h-.13, value, size=size)
            xx += width


def picture(slide, path, x, y, w=None, h=None):
    kwargs = {}
    if w is not None: kwargs['width'] = Inches(w)
    if h is not None: kwargs['height'] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kwargs)


def phase(key, stage=None):
    run = DATA['runs'][key]
    return run['stages'][stage or run['status'].get('stage', 'training')]


def fmt(value):
    return '—' if value is None else f'{value:.6f}'


def build():
    # 01
    s = base('GMAE 当前改进', '从动态高斯数量分配，到空间读取与重建增益决策', section='技术汇报',
             sources=('spatial', 'reader', 'gain', 'controller'),
             narration='本次介绍围绕实际实现：原始固定 GMAE、最初动态高斯、S1 强度读取、S2 高斯查询读取、S3 增益预测与追加决策。所有阶段名称来自代码。实验部分为明确时间的只读快照，不能当作最终论文结果。')
    text(s, .65, 2.05, 11.8, 1.16, '让高斯点知道\n在哪里分配、读取什么、何时追加', size=35, bold=True)
    for i, (title, detail, accent) in enumerate([
        ('S1  数量分配', '64 个区域读取可见信息', 'teal'),
        ('S2  内容读取', '每个高斯锚点直接查询', 'blue'),
        ('S3  增益决策', '预测追加 8 个点的收益', 'purple')]):
        box(s, .66+i*4.08, 4.05, 3.88, 1.38, title, detail, accent)
    text(s, .68, 6.16, 11.8, .5, f'中文组会技术版  ·  实验快照：{STAMP}（北京时间）', size=16, color='muted')

    # 02
    s = base('三个改进，分别解决三个问题', '数量分配、内容表征与追加决策，对应不同代码路径', sources=('spatial', 'reader', 'controller'),
             narration='三阶段不是简单重复训练。S1 把强度预测的固定特征采样替换成空间交叉注意力；S2 再替换每个高斯锚点的特征读取；S3 在冻结 S2 的独立方案中学习有符号重建收益，并据此决定是否追加。')
    for i, (title, detail, accent) in enumerate([
        ('01  这里要多少点？', 'S1 / intensity_ca\n区域中心 → 可见 token\n预测 64 个分配强度 λ', 'teal'),
        ('02  这个点读什么？', 'S2 / dual_ca\n高斯锚点 → 可见 token\n生成数量可变的 Gaussian Query', 'blue'),
        ('03  继续加点有用吗？', 'S3 / gain\n当前重建 → 预测收益\n选择区域、追加或停止', 'purple')]):
        box(s, .65+i*4.08, 2.00, 3.88, 3.25, title, detail, accent)
    note(s, '结构与训练路径已经实现；重建收益是否成立，必须由完成的对照实验验证。')

    # 03
    s = base('当前任务与统一符号', '以下维度对应当前 CelebA 配置；表中保留 batch 维 B', sources=('fixed', 'spatial'),
             narration='输入是 RGB 图像，208 高、176 宽；8 像素 patch 得到 26×22 网格。遮挡 75%，572 个 patch 中剩 143 个可见。384 是本配置的特征维数；64 是强度网格区域数；K 是实际高斯数，两者不可混同。验证统计为 256 图像全图 RGB MSE，测试集未使用。')
    table(s, .65, 1.92, [3.25, 3.65, 5.05], ['对象', '当前维度 / 数值', '含义'], [
        ('输入图像', '[B, 3, 208, 176]', '重建完整 RGB 图像'),
        ('图像 patch', '26 × 22 = 572', '每个 patch 为 8 × 8 像素'),
        ('可见特征 F', '[B, 143, 384]', '75% 遮挡后，编码器处理可见输入'),
        ('全局特征 g', '[B, 384]', '由同一批可见输入得到的 CLS 摘要'),
        ('强度网格', '8 × 8 = 64 个区域', '用于分配高斯数量'),
        ('实际高斯数 K', '0 ≤ K ≤ 1024', '512 是初始数量尺度，并非固定 K'),
    ], row_h=.61, size=17)
    note(s, '后续图中的“区域中心 Query”与“Gaussian Query”分属不同步骤。', y=6.39)

    # 04
    s = base('起点：原始固定数量 GMAE', '先看共同骨架：可见编码 → 查询解码 → 高斯参数 → 渲染', sources=('fixed',),
             narration='原始模型固定使用 512 个可学习 Gaussian token，和可见特征一起进入解码器。每个 token 输出 14 个参数：位置 3、四元数 4、尺度 3、不透明度 1、颜色 3。使用正交渲染时深度是潜在排序/裁剪量，不能解读为医学或物理深度。')
    nodes = [('可见 patch', '143 个输入'), ('图像编码器', '可见特征 / 全局特征'),
             ('共享解码器', '可见特征＋512 个查询'), ('高斯渲染', '14 参数 / 高斯')]
    for i, (title, detail) in enumerate(nodes):
        box(s, .68+i*3.13, 2.13, 2.82, 1.55, title, detail, 'blue', size=21)
        if i < 3: arrow(s, 3.53+i*3.13, 2.9, 3.77+i*3.13, 2.9)
    box(s, 4.12, 4.24, 4.63, 1.10, '固定 512 个可学习查询', '每张图使用相同数量的 Gaussian token', 'orange', size=20)
    arrow(s, 7.85, 4.24, 8.20, 3.70)
    note(s, '已有编码器和解码器自注意力；后续新增 reader 位于编码器之后。', accent='blue')

    # 05
    s = base('第一版动态高斯：让 K 和位置分配随图像变化', 'IntensityGMAE / legacy：移除固定的逐高斯查询库', sources=('legacy',),
             narration='第一版动态模型已经没有逐高斯学习 token 库。它用可见信息预测 64 个区域的强度，采样总数与各区域数量，在区域内生成锚点，再通过共享 MLP 构造 Gaussian Query。动态数量并不是 S1 才加入的。')
    box(s, .70, 2.0, 3.25, 1.35, '编码可见 patch', '得到 F、g 与可见位置', 'blue')
    box(s, 4.45, 2.0, 3.65, 1.35, '固定规则读取特征', '5×5 可见支持均值 → 插值', 'orange')
    box(s, 8.60, 2.0, 3.98, 1.35, '预测强度 λ', '64 个正数 → 动态计数', 'teal')
    arrow(s, 3.98, 2.66, 4.40, 2.66); arrow(s, 8.13, 2.66, 8.55, 2.66)
    box(s, .70, 4.18, 3.25, 1.35, '生成 K 个锚点', '按各区域数量放置坐标', 'teal')
    box(s, 4.45, 4.18, 3.65, 1.35, '共享查询 MLP', '局部特征＋坐标＋g → 查询', 'blue')
    box(s, 8.60, 4.18, 3.98, 1.35, '解码＋渲染', '输出完整图像，优化 MSE', 'blue')
    arrow(s, 10.55, 3.38, 10.55, 3.83); arrow(s, 10.55, 3.83, 2.32, 3.83)
    arrow(s, 2.32, 3.83, 2.32, 4.12)
    arrow(s, 3.98, 4.86, 4.40, 4.86); arrow(s, 8.13, 4.86, 8.55, 4.86)
    note(s, 'S1/S2 改进的是动态模型中的“特征怎样读”，动态计数本身已经存在。')

    # 06
    s = base('动态数量如何产生：强度、总数与空间分配', '训练时采样；验证时使用有界期望和确定性分配', sources=('legacy',),
             narration='联合计数分布等价于各区域独立 Poisson 在总数不超过 1024 的条件下的分布。先采样有界总数 K，再按 lambda 比例分配区域。由于截断，lambda 不是实际区域计数的精确期望。验证将有界总数期望取整，再用最大余数法分配各区域，K=0 被允许。')
    box(s, .7, 1.97, 5.75, 1.34, 'λ：区域的数量强度', 'λ_j > 0；初始每区 λ = 512 / 64 = 8', 'teal')
    box(s, 6.90, 1.97, 5.72, 1.34, 'Λ 与 π：总尺度及空间比例', 'Λ = Σ λ_j；π_j = λ_j / Λ', 'blue')
    text(s, .85, 3.68, 11.8, .58, 'K ~ Poisson(Λ) | K ≤ 1024', size=31, font='DejaVu Sans')
    text(s, .85, 4.39, 11.8, .58, '(N₁, …, N₆₄) | K ~ Multinomial(K, π)', size=25, font='DejaVu Sans')
    bullets(s, .82, 5.22, 11.8, ['验证：E[K | K≤1024] 取整，再按最大余数法分配各区域整数数量。'], size=18, gap=.7)
    note(s, '64 是分配区域数；K 是高斯数。λ 是正的强度参数，64 项不要求和为 1。')

    # 07
    s = base('旧版怎样读区域特征：5×5 支持均值＋插值', '编码器已融合可见上下文；这里讨论的是编码器之后的读取规则', sources=('legacy',),
             narration='旧版把可见编码特征 scatter 回 26×22 网格；对特征和可见支持分别做 5×5 平均池化，再相除，从而只平均有观测的特征；无支持位置退回全局特征。随后通过双线性插值读取区域中心或锚点特征。局限是读取权重由固定规则决定，而不是区域查询的内容匹配。这是设计动机，不是已证明的性能病因。')
    for i, (title, detail) in enumerate([
        ('放回 patch 网格', '已观测特征 scatter\n未观测位置填零'),
        ('5×5 支持归一化', '特征均值 / 可见支持\n无支持则回退全局特征'),
        ('在坐标处插值', '区域中心或高斯锚点\n读取一个 384 维特征')]):
        box(s, .70+i*4.15, 2.1, 3.75, 2.38, title, detail, 'orange', size=22)
        if i < 2: arrow(s, 4.48+i*4.15, 3.25, 4.79+i*4.15, 3.25)
    bullets(s, .85, 4.91, 11.7, ['读取权重来自固定空间规则；可见信息对当前区域的重要性没有单独学习。'], size=21, gap=.92, accent='orange')
    note(s, '改进假设：让读取权重依赖“区域位置＋图像内容”，可能更适合数量与表征分配。', accent='orange')

    # 08
    s = base('从最初动态高斯到 S3：模块变化总表', '逐步定位改动，避免把训练策略和模型结构混为一谈', sources=('legacy', 'spatial', 'gain', 'controller'),
             narration='这里以最初动态模型作为比较基准。S1 只新增 intensity_reader 并更换观测位置特征；S2 保留它，再加独立 query_reader。S3 冻结完整 S2，训练 gain predictor 并加控制器。固定原始 GMAE 没有这套动态计数。')
    table(s, .65, 1.99, [2.10, 3.05, 3.45, 3.40], ['版本', '区域强度读取', 'Gaussian Query 读取', '追加与停止'], [
        ('最初动态高斯', '5×5 特征场＋插值', '5×5 特征场＋插值', '无增益决策'),
        ('S1 / intensity_ca', 'intensity_reader', '保留旧特征场', '无增益决策'),
        ('S2 / dual_ca', '保留 intensity_reader', '独立 query_reader', '无增益决策'),
        ('S3 / 分阶段', '冻结在 S2 内', '冻结在 S2 内', '增益预测＋追加控制器'),
    ], row_h=.86, size=16.5)
    note(s, 'S1 与 S2 都训练整个重建模型；独立 S3 的优化器只训练增益预测器。')

    # 09
    s = base('S1 总体结构：区域中心向可见 token 查询', 'intensity_ca：把强度预测的固定采样换成空间交叉注意力', sources=('spatial', 'reader'),
             narration='请沿图解释：64 个中心坐标与全局 g 构成区域查询；所有 143 个可见特征供给 K/V。reader 输出每区 384 维，再拼接位置 18 维和 g 384 维，输入原来的 intensity_head。实际 Gaussian Query 分支此时仍使用旧特征场。')
    box(s, .72, 1.98, 3.03, 1.18, '64 个区域中心', '[B,64,2] → 坐标编码', 'teal', size=21)
    box(s, .72, 3.73, 3.03, 1.18, '143 个可见 token', 'F：[B,143,384]', 'blue', size=20)
    box(s, 4.38, 2.65, 3.58, 1.57, 'intensity_reader', '中心坐标＋g 生成 Q\n可见特征提供 K / V', 'teal', size=23)
    box(s, 8.60, 2.65, 4.00, 1.57, '64 个区域特征', '[B,64,384]\n每区汇总自己的相关信息', 'teal', size=23)
    arrow(s, 3.80, 2.57, 4.32, 3.04, 'teal'); arrow(s, 3.80, 4.27, 4.32, 3.75, 'blue')
    arrow(s, 8.00, 3.42, 8.54, 3.42, 'teal')
    box(s, 4.38, 4.87, 8.22, 1.05, '拼接区域特征＋坐标编码＋g → 强度头 → 64 个 λ', '384 + 18 + 384 = 786；共享 MLP 输出每区一个正数', 'orange', size=20)
    arrow(s, 10.60, 4.27, 10.60, 4.82)
    note(s, '这些中心 Query 用于数量分配；实际 K 个 Gaussian Query 在后续单独生成。')

    # 10
    s = base('两个网格必须分清：图像信息与数量分配', '左侧提供可见内容，右侧提出 64 个空间查询', sources=('legacy', 'spatial'),
             narration='左图是示意遮挡，并非某个验证样本。图像有 26×22 patch 网格；当前可见 143。右图为 8×8 区域分配网格，中心固定。分配网格并不需要与可见 patch 一一对应，一个区域可以完全没有可见 patch，仍可向其他可见 token 读信息。')
    rng = np.random.default_rng(44); ids = set(rng.choice(572,143,replace=False).tolist())
    x0,y0,cell = 1.0,2.13,.135
    for r in range(26):
        for c in range(22):
            shape(s,x0+c*cell,y0+r*cell,cell-.013,cell-.013,'blue' if r*22+c in ids else 'line')
    text(s,.95,5.86,4.4,.43,'26×22 个 patch；其中 143 个可见',size=17,color='blue')
    x0,y0,cell = 7.22,2.13,.43
    for r in range(8):
        for c in range(8):
            shape(s,x0+c*cell,y0+r*cell,cell-.02,cell-.02,'teal_light',line='line')
            shape(s,x0+c*cell+.177,y0+r*cell+.177,.065,.065,'teal',kind=MSO_SHAPE.OVAL)
    text(s,7.16,5.86,4.8,.43,'8×8 个区域；每个中心对应一个查询',size=17,color='teal')
    arrow(s,4.60,3.87,6.60,3.87)
    text(s,4.80,4.05,1.9,.85,'全部可见 token\n供每个中心读取',size=16,align=PP_ALIGN.CENTER)
    note(s,'区域中心只指定读取位置；区域特征由可见信息和全局上下文共同生成。')

    # 11
    s = base('S1 的 Query 如何构造：位置＋当前图像摘要', '每个区域的查询随图像内容变化；固定中心没有独立的可学习 token 库', sources=('reader',),
             narration='fourier_bands=4，使二维坐标变为 18 维：原坐标 2 维，加 4 组频率的 sin/cos 共 16 维。与 384 维 g 拼接为 402，经 seed MLP 得到 384，再 LayerNorm 和 to_q，拆成 8×48。相同中心在不同图像上因为 g 不同而生成不同查询。')
    box(s,.75,2.04,4.65,1.30,'区域中心 c_j：(x,y)','坐标 / sin / cos → Fourier 编码 18 维','teal')
    box(s,.75,3.86,4.65,1.30,'全局特征 g：384 维','由同一批可见 patch 的 CLS 得到','blue')
    box(s,6.16,2.55,6.31,1.61,'拼接 402 维 → seed MLP → 384 维','seed：[B,64,384]\nLayerNorm → to_q → 8 头，每头 48 维','teal')
    arrow(s,5.45,2.72,6.10,3.02,'teal'); arrow(s,5.45,4.44,6.10,3.71,'blue')
    text(s,6.34,4.63,5.89,.96,'位置告诉模型“读哪里”\n全局特征帮助模型判断“这张图里读什么”',size=21)
    note(s,'18＋384 的查询构造，与后面 384＋18＋384 的强度头输入是两个步骤。')

    # 12
    s = base('S1 的 Key / Value 来自什么？', '143 个可见 token 及其真实空间坐标，组成所有区域共享的信息库', sources=('reader', 'spatial'),
             narration='Key 由归一化可见特征加位置投影，再经线性层得到；Value 仅由归一化可见特征投影。可见 patch 的位置是原图中 patch 中心的归一化坐标。143 个 token 已经过编码器自注意力，不能称为纯局部原像素。隐藏像素不作为 reader 输入。')
    box(s,.75,2.0,5.62,2.55,'Key：匹配依据','LayerNorm(F)\n＋ Linear(Fourier(可见 patch 坐标))\n→ to_k → [B,8,143,48]','blue')
    box(s,6.88,2.0,5.62,2.55,'Value：被汇总的信息','LayerNorm(F)\n→ to_v\n→ [B,8,143,48]','teal')
    bullets(s,.84,4.95,11.65,['每个区域都访问全部 143 个可见 token；不同区域得到不同的权重。',
                               '被遮挡内容作为训练目标使用；reader 的输入来自可见观测。'],size=19,gap=.64)
    note(s,'可见特征已包含编码器上下文；新增的是按坐标查询的交叉注意力读取。',accent='blue')

    # 13
    s = base('S1 注意力：内容匹配＋软空间偏置', '每个头得到 [64,143] 的区域—可见 token 权重矩阵', sources=('reader',),
             narration='score 为内容点积除 sqrt(48)，加负的归一化空间距离平方项。对 143 个可见 token 做 softmax。7 个头有可学习 sigma，初始 0.25，范围 0.02 到 1；最后一个头无距离惩罚。距离只改变权重，不会把远处 token 硬删除。所有区域查询之间没有单独的自注意力。')
    text(s,.85,2.04,11.7,.72,'score = QKᵀ / √48 − distance² / (2σ²)',size=30,font='DejaVu Sans')
    text(s,.87,2.94,11.5,.62,'weights = softmax(score, over 143 visible tokens)',size=22,font='DejaVu Sans')
    box(s,.80,4.03,5.65,1.62,'7 个带距离偏置的头','σ 可以学习：初始 0.25；范围 0.02～1\n偏好附近，但保留全部可见信息','teal',size=22)
    box(s,6.93,4.03,5.60,1.62,'1 个无距离偏置的头','按内容匹配读取\n为远处相关信息保留直接通路','purple',size=22)
    note(s,'完整注意力权重：[B,8,64,143]；每个区域、每个头在 143 个可见 token 上归一化。')

    # 14
    s = base('空间偏置如何改变读取范围？', '机制示意：内容得分设为 0，仅展示距离项；红色“＋”为查询中心', sources=('reader',),
             narration='本页不是训练注意力可视化。它将内容项设为零，在同一个示意可见网格上显示 softmax 后的空间先验。sigma 小时更集中；初始 sigma 0.25 更宽；无距离偏置头在这个受控示例下为均匀权重。实际模型还叠加可学习内容项，因此实际注意力不会等于这三张图。')
    picture(s,ASSETS/'spatial_prior_demo.png',.85,1.95,w=11.66)
    note(s,'真实权重还取决于 Query / Key 的内容匹配；图中没有使用任何训练模型的注意力数据。',accent='orange')

    # 15
    s = base('从区域特征到 64 个强度：共享预测头', 'reader 负责读信息；intensity_head 负责把信息映射为数量参数', sources=('spatial', 'legacy', 'reader'),
             narration='8 个头的加权 Value 合并为 384 维，经过 to_out、seed 残差、前馈残差及归一化，得到区域特征 h。再拼接 h 384、中心编码 18、g 384，形成 786。所有 64 个区域共享 786→384→1 的 MLP，以 Softplus 保证正强度。全局特征在 Query 和强度头两处出现，分别服务读取和最终预测。')
    table(s,.79,1.96,[4.0,3.1,4.62],['输入部分','每个区域维度','作用'],[
        ('reader 输出 h_j','384','汇总与该区域相关的可见信息'),
        ('区域中心 Fourier 编码','18','保留明确的位置条件'),
        ('全局特征 g','384','提供整图上下文条件'),
    ],row_h=.72,size=18)
    box(s,.80,4.93,11.75,.98,'786 → Linear(384) → GELU → Linear(1) → Softplus','输出 rates：[B,64]；各区域共享参数，强度之和无需等于 1','teal',size=22)
    note(s,'这里产生数量强度；接着动态采样 K，再生成实际高斯锚点。')

    # 16
    s = base('S1 相对第一版动态模型，具体改变了什么？', '固定规则读取 → 可学习、按区域条件化的读取', sources=('legacy','spatial','reader'),
             narration='S1 最主要的新模块是 intensity_reader。旧强度头的结构、动态计数分布和动态查询 MLP 保留，实际高斯查询的特征读取仍走旧分支。整个 S1 模型一起训练，编码器和解码器不是冻结。为了支持新路径，还改了观测位置投影与可见上下文接口，后页说明。')
    table(s,.65,1.97,[3.0,4.43,4.57],['项目','最初动态高斯','S1'],[
        ('强度特征读取','5×5 支持均值＋双线性插值','区域中心交叉注意力'),
        ('读取权重','固定空间规则','内容匹配＋可学习空间偏置'),
        ('强度头与计数分布','共享 MLP＋有界 Poisson','沿用'),
        ('Gaussian Query 分支','旧特征场读取','仍沿用旧特征场'),
        ('更新的模型范围','编码器、查询、解码器等','整个模型＋新增 reader'),
    ],row_h=.72,size=16.5)
    note(s,'S1 的目标：改善“在哪里分配多少点”；性能提升需要独立对照验证。')

    # 17
    s = base('S2 总体结构：两套 reader 分工', 'dual_ca：保留强度读取，再给每个实际高斯锚点添加独立读取', sources=('spatial','reader'),
             narration='S2 中 intensity_reader 以 64 个中心查询可见 token，决定计数和锚点。独立 query_reader 以实际 K 个锚点为查询，直接读取原来的可见 token。它不是在 64 个 intensity cell feature 上插值。随后 dynamic_query MLP 生成 Gaussian Query，与可见特征一起解码渲染。')
    box(s,.73,2.0,3.15,1.12,'143 个可见 token','共享特征 F、g 与坐标','blue',size=21)
    box(s,4.55,1.99,3.35,1.20,'intensity_reader','64 个中心查询 → 64 个 λ','teal',size=21)
    box(s,8.53,1.99,4.02,1.20,'采样数量并放置锚点','K 个锚点：[B,K,2]','teal',size=21)
    arrow(s,3.93,2.55,4.49,2.55);arrow(s,7.95,2.55,8.47,2.55)
    box(s,4.55,4.12,3.35,1.44,'独立 query_reader','K 个锚点直接查询 F\n输出 [B,K,384]','blue',size=21)
    box(s,8.53,4.12,4.02,1.44,'高斯查询 MLP＋解码渲染','局部特征＋坐标＋g\n生成 K 个 Gaussian Query','blue',size=21)
    arrow(s,10.5,3.24,6.24,4.07,'teal');arrow(s,2.3,3.17,4.49,4.75,'blue')
    arrow(s,7.95,4.82,8.47,4.82)
    note(s,'两个 reader 参数独立：一个服务数量分配，一个服务每个高斯的内容表征。',accent='blue')

    # 18
    s = base('S2 中 K 个高斯怎样读信息？', '查询位置从固定的 64 个区域中心，变成当前图像的 K 个实际锚点', sources=('spatial','reader'),
             narration='K 随图片变化，因此 batch 以 Kpad 对齐，并用 valid_mask 屏蔽填充。query_reader 输出仍为 384 维，但查询数由 64 变为 Kpad。拼接坐标和 g 后进入共享 dynamic_query MLP。解码器同时直接接收观测 token，reader 并未替换这条已有的可见输入路径。')
    table(s,.70,1.99,[3.0,4.35,4.55],['比较项','intensity_reader','query_reader'],[
        ('查询位置','64 个固定区域中心','采样后的实际高斯锚点'),
        ('查询数','固定 64','每张图 K 可变，batch 中补齐'),
        ('被读取的信息','可见 token F','同一批原始可见 token F'),
        ('输出用途','预测区域数量强度','生成每个高斯的内容查询'),
    ],row_h=.73,size=17)
    text(s,.90,5.70,11.7,.38,'[B,Kpad,2] → query_reader → [B,Kpad,384] → dynamic_query',size=20,font='DejaVu Sans')
    note(s,'有效高斯参与解码与损失；补齐位置先安全置零，再在注意力与输出中屏蔽。',accent='blue')

    # 19
    s = base('S1 → S2 的训练迁移：继承模型，重新开始阶段状态', 'query_reader 从训练过的 intensity_reader 复制初始化，之后独立更新', sources=('transfer','spatial'),
             narration='阶段迁移严格载入 S1 的所有已有模型参数。新 query_reader 复制 S1 intensity_reader 各参数，而非共享对象。迁移不继承 optimizer、scheduler、RNG、step 或 count baseline。阶段 epoch 从 0 开始不意味着把已有 S1 权重随机化。B 是直接用 dual_ca 结构从头联训，区别在训练历史。')
    box(s,.75,2.05,4.6,2.7,'S1 最佳模型','编码器 / 解码器 / 强度头\nintensity_reader\ndynamic_query / 观测位置投影','teal')
    box(s,6.28,2.05,6.25,2.7,'S2 初始化','已有参数完整迁移\n新 query_reader ← intensity_reader 的参数副本\n两个 reader 之后独立更新','blue')
    arrow(s,5.40,3.32,6.22,3.32,'blue')
    text(s,.90,5.22,11.8,.64,'重新初始化阶段状态：epoch、step、优化器、学习率调度、RNG、数量基线',size=20)
    note(s,'“本阶段从第 0 轮开始”与“模型随机初始化”是两个不同概念。',accent='blue')

    # 20
    s = base('共同配套改动：真实位置与可复用上下文', '这些实现变化支持 S1/S2，也为 S3 的同状态比较提供基础', sources=('spatial','reader'),
             narration='旧 decoder feat_pos_emb 按随机可见列表顺序索引，新的 observed_pos_proj 使用真实图像坐标 Fourier 编码并零初始化。编码器原先已有正确 patch 位置编码，不能说此前完全缺失位置信息。新 encode_visible 先选可见原始 patch 再 embedding，避免隐藏内容进入新接口，但不能据此声称旧实现存在目标泄漏。另有 context、placement、decode/render 的拆分与 padding 安全处理。')
    for i,(title,detail,accent) in enumerate([
        ('真实观测位置','观测 token 加真实坐标投影\n替换随机可见列表顺序的位置项\n投影零初始化，编码器原本已有位置编码','teal'),
        ('可复用的可见上下文','一次编码固定的可见 patch\n保存特征、坐标、可见 RGB 与 mask\n支持多个候选复用同一观测','blue'),
        ('显式锚点与安全补齐','placement 独立记录坐标与区域\n无效 padding 在几何算子前置零\n支持可变 K 和候选追加','purple')]):
        box(s,.70+i*4.15,2.05,3.76,3.44,title,detail,accent,size=21)
    note(s,'S3 比较候选时，复用同一观测、同一已有锚点；减少无关随机差异。')

    # 21
    s = base('S1/S2 的训练目标：重建、离散计数与成本', '两种 reader 的主要梯度来源不同；countcost0 只移除显式数量惩罚', sources=('train','legacy'),
             narration='目标包括平均重建 MSE、REINFORCE score-function 代理项以及 count_cost×有界数量期望/512。离散采样处 detach，所以 intensity_reader 的数量策略主要由 REINFORCE 和成本项训练；S2 query_reader 有连续的重建梯度。多样本 baseline 为 leave-one-out，单样本用之前 batch 的 EMA。代理项可以为负，不能把 objective 数值当重建 MSE。')
    box(s,.78,1.99,11.74,1.24,'L = MSE + REINFORCE 代理项 + count_cost × E[K | K≤1024] / 512',
        '代理项 = mean[(stopgrad(MSE) − baseline) × log P(采样计数)]','teal',size=21)
    table(s,.79,3.72,[3.15,4.45,4.15],['模块 / 量','主要学习通路','解释'],[
        ('intensity_reader','离散计数的 REINFORCE＋成本','学习数量与空间分配'),
        ('query_reader（S2）','连续的重建 MSE 梯度','学习高斯的内容表征'),
        ('共享编码器','数量策略＋重建两类通路','同时支持分配与表征'),
    ],row_h=.65,size=17)
    note(s,'countcost0：保留动态采样、REINFORCE 和 reader；只把显式数量惩罚系数设为 0。')

    # 22
    s = base('S3：根据当前重建，判断是否值得继续加点', '分阶段 S3 冻结完整 S2，只训练 ReconstructionGainPredictor', sources=('gain','controller'),
             narration='S1/S2 从观测直接产生基础集合。S3 增加一个基于当前重建状态的增益预测器，输出每个区域加 8 个点后的预期全图 MSE 改善，控制器选择最大预测收益区域或停止。这里说的是独立分阶段 S3；联合 S123 的骨干同时更新，属于另一个实验。')
    for i,(title,detail,accent) in enumerate([
        ('S2 基础重建','固定观测＋当前高斯集合\n得到当前图像预测','blue'),
        ('增益预测','读取当前可观测状态\n预测 64 个区域的追加收益','purple'),
        ('追加或停止','选择最大预测增益\n超过成本阈值则加 8 个点','teal')]):
        box(s,.73+i*4.13,2.13,3.75,2.55,title,detail,accent,size=23)
        if i<2:arrow(s,4.51+i*4.13,3.35,4.80+i*4.13,3.35)
    text(s,.94,5.17,11.5,.77,'核心问题从“这里要多少点”进一步变为：\n“基于现在的重建，在这里再加 8 个点能改善多少？”',size=23)
    note(s,'S3 的决策输入包含当前模型重建；推理时不读取完整目标图像。',accent='purple')

    # 23
    s = base('S3 的监督标签：同一状态下的反事实收益', '每个训练状态探测 4 个候选区域；每个候选独立追加 8 个锚点', sources=('label','controller'),
             narration='候选不是连续累积的四个动作。每个候选都独立从同一当前 placement 出发，保持已有锚点不变，追加 8 个确定性锚点，再让冻结的 S2 对整个集合重解码与渲染。标签为全图 RGB MSE 当前减候选，因此可以为负。完整目标仅用于训练标签和离线评估；控制器输入不包含目标。')
    box(s,.73,2.02,3.20,1.31,'相同的当前状态','固定观测与已有锚点','blue',size=21)
    for i in range(4):
        y=1.99+i*.88
        box(s,4.64,y,3.22,.68,f'候选区域 {i+1}：独立＋8',accent='purple',size=17)
        arrow(s,3.98,2.67,4.58,y+.34,'purple',width=1.0)
    box(s,8.57,2.25,3.96,2.35,'冻结 S2 重解码并渲染','对每个候选得到整图预测\n与同一目标图像计算误差差','blue',size=22)
    arrow(s,7.92,3.12,8.51,3.12)
    text(s,.91,5.32,11.8,.56,'gain_j = MSE(current, target) − MSE(candidate_j, target)',size=21,font='DejaVu Sans')
    note(s,'标签保留正负：加点可能改善，也可能让全图误差变大。',accent='purple')

    # 24
    s = base('S3 增益预测器：只读取推理时可观测的状态', '10 通道图像分支＋区域语义、坐标与数量状态 → 64 个有符号增益', sources=('gain',),
             narration='图像分支的 10 通道由当前重建 3、可见 RGB 3、可见 mask 1、仅可见区域残差 3 组成。两层 stride2 CNN 产生 64 通道状态特征，再在 64 区域中心采样。每区拼接局部 384、全局 384、坐标 18、状态 64、局部计数 1、总计数 1，共 852 维。经投影与一层区域 Transformer 输出标准化有符号增益，乘训练 pilot 保存的 gain_scale 恢复 MSE 单位。')
    table(s,.73,1.98,[4.28,2.72,4.88],['输入组成','维度','来源 / 边界'],[
        ('重建＋可见RGB＋mask＋可见残差','10 通道（3+3+1+3）','CNN → 每区 64 维状态特征'),
        ('S2 区域特征＋全局特征','384＋384','来自冻结的可见上下文'),
        ('区域坐标编码','18','64 个固定区域中心'),
        ('局部计数＋总计数','1＋1','归一化数量状态'),
    ],row_h=.70,size=16.5)
    box(s,.79,5.55,11.73,.59,'每区 852 维 → Linear(384) → 区域 Transformer → 标准化有符号 gain',accent='purple',size=19)
    note(s,'完整目标、隐藏区域真实残差只用于标签 / 评估；不进入增益预测器或推理控制器。',accent='purple')

    # 25
    s = base('S3 推理控制器：最大收益、成本阈值与停止', '每轮更新重建后重新预测；最多 4 轮，每轮追加 8 个点', sources=('controller',),
             narration='控制器先生成确定性的 S2 基础重建，然后预测每区实际 MSE 单位的增益。选择最大增益，如果小于等于成本阈值停止，容量不足也停止；否则追加 8，重解码、更新状态，最多四轮。countcost0 阈值为零，仍要求严格正的预测增益。总量上限 1024，所以最多加 32 但也可能一轮都不加。')
    box(s,.76,2.03,5.65,2.86,'动作与停止规则','1  预测全部区域的收益，选最大者\n2  收益 ≤ 成本阈值：停止\n3  超出容量 1024：停止\n4  否则加 8 个点，重建后进入下一轮','purple',size=22)
    box(s,6.91,2.03,5.63,2.86,'当前默认成本阈值','threshold = count_cost × 8 / 512\ncount_cost = 0.001 时：\nthreshold = 0.000015625 MSE\n最多 4 轮，最多追加 32 个点','teal',size=22)
    text(s,.94,5.35,11.6,.65,'countcost0：threshold = 0；只有预测增益 > 0 且容量足够时才执行追加。',size=21)
    note(s,'S3 的数量成本用于动作决策与选择目标；增益头训练使用回归损失。',accent='purple')

    # 26
    s = base('三种训练安排：分阶段与联合优化', 'A 分阶段、B 的 S1+S2 联训，以及独立的联合 S123 变体', sources=('transfer','joint'),
             narration='A 先训练 S1，再从自己的 S1 最佳模型迁移 S2，最后冻结自己的 S2 训练 S3。B 用 dual_ca 结构直接从头联训 S1/S2 部分，再进入独立冻结 S3。联合 S123 则从头更新整个骨干与在线增益头，候选标签 detach。这三者不能按名称当成等价训练。主队列各阶段上限 200、patience10；旧链为 50/50/20，联合 S123 200。')
    table(s,.72,2.00,[2.6,4.68,4.6],['安排','训练路径','关键区别'],[
        ('A：分阶段','S1 → 迁移 S2 → 冻结 S2 训练 S3','先学数量读取，再学高斯读取'),
        ('B：S1+S2 联训','dual_ca 从头训练 → 冻结后 S3','两套 reader 一开始共同学习'),
        ('联合 S123','重建骨干＋增益头一起更新','标签在线生成；非冻结教师方案'),
    ],row_h=.91,size=17)
    bullets(s,.90,5.43,11.5,['主 A/B 与零成本队列：每阶段最多 200 轮；旧链为 50 / 50 / 20 轮。'],size=18,gap=.7)
    note(s,'200 轮是上限，不能把提前停止或仍在训练的阶段写成已完成 200 轮。')

    # 27
    s = base('countcost0 A 的修正：整个血缘从无成本 S1 开始', '已经废弃“接着有成本的前 50 轮训练”的初始化路径', sources=(DATA['runs']['count0_A']['path']+'/plan.json',),
             narration='用户指出原 cost-zero A 继承了 count_cost=0.001 的 S1 前 50 轮，不能作为从头的 countcost0 路径。现行 A 是 a_s1_scratch：随机初始化全新 S1，无前序训练 checkpoint；S2 迁移自己的零成本 S1；S3 冻结自己的零成本 S2。每个新阶段 epoch/optimizer 重新开始，S2 并非丢弃自己 S1 的模型知识。旧记录被保留为 superseded。')
    box(s,.76,2.03,11.78,1.12,'已废弃：有成本 S1 的 50 轮 → 切换 count_cost=0 后续训',
        '该路径包含有成本训练历史，不能用于当前从头零成本 A','red',size=22)
    for i,(title,detail) in enumerate([
        ('全新零成本 S1','随机初始化，无预训练继承\ncount_cost = 0'),
        ('自己的零成本 S2','迁移本链 S1 最佳模型\n阶段 epoch / 优化器重置'),
        ('自己的零成本 S3','冻结本链 S2\n决策成本阈值为 0')]):
        box(s,.76+i*4.11,4.01,3.72,1.63,title,detail,'teal',size=21)
        if i<2:arrow(s,4.51+i*4.11,4.8,4.81+i*4.11,4.8)
    note(s,'当前有效路径：spatial_countcost0_gpu1_20261111 / a_s1_scratch。')

    # 28
    baseline = DATA['historical']['baseline']['completion']
    dynamic = DATA['historical']['dynamic']['completion']
    s = base('原始 200 轮结果：固定数量基线仍然更好', '均已完成 200 轮；同 seed44 / batch32 / 20 轮 warmup＋cosine', section='实验',
             sources=(DATA['historical']['baseline']['path']+'/completion.json',DATA['historical']['dynamic']['path']+'/completion.json'),
             narration='这是历史完成结果，不能称为正式 ImageNet 论文复现。两者使用当前 CelebA 配置，验证 256 图像全图 RGB MSE，未用测试集。固定模型最佳 .0058588586，动态最佳 .0128866493。动态最终平均点数 373.78125，较 512 减少约 27%，但误差更大。数量减少不能自动等于 GPU 时间下降，因为还存在模型与调度开销。')
    table(s,.73,2.01,[3.38,2.67,2.67,3.16],['模型','最佳验证 MSE','最终验证 MSE','最终平均高斯数'],[
        ('原始固定 GMAE',fmt(baseline['best_val_mse']),fmt(baseline['last_validation']['full_image_mse']),'512'),
        ('最初动态高斯',fmt(dynamic['best_val_mse']),fmt(dynamic['last_validation']['full_image_mse']),'373.78'),
    ],row_h=1.02,size=19)
    box(s,.80,5.04,5.65,.90,'动态高斯点数减少约 27%','', 'teal',size=23)
    box(s,6.91,5.04,5.63,.90,'但最佳 MSE 约为固定基线的 2.20 倍','', 'orange',size=21)
    note(s,'本报告中的改进结构具有实验动机；尚不能宣称整体已超过原始固定数量 GMAE。',accent='orange')

    # 29
    s=base('历史训练曲线：动态数量带来的质量代价', '固定 256 图像验证；全图 RGB MSE，越低越好；纵轴为对数', section='实验',
           sources=(DATA['historical']['baseline']['path']+'/metrics.csv',DATA['historical']['dynamic']['path']+'/metrics.csv'),
           narration='曲线直接从冻结快照中的 metrics.csv 生成，保留初始高误差点，用对数轴展示。横轴是 optimizer step 除以每轮 5087 个更新。图只比较历史两个 200 轮 recipe 相同的模型；不把主 A 多阶段累计成本折算成单阶段 200 轮。')
    picture(s,ASSETS/'historical_curves.png',.80,1.90,w=11.80)
    note(s,'曲线用于描述已完成历史实验；后续空间 reader 的效果仍需匹配训练预算与初始化验证。',accent='blue')

    # 30
    s=base('当前六条实验链：阶段与最好纯 MSE', f'只读快照：{STAMP}（北京时间）；训练轮数均指当前阶段，非累计成本', section='实验',
           sources=('evidence_snapshot.json',),
           narration='表格是控制器 heartbeat、阶段 progress、events 和 metrics 的快照。epoch 是日志零基值加一，表示当前所在轮，并非已经完成。最佳为纯验证 MSE 的历史最小值，不等于按带成本目标选中的 checkpoint。独立 S3 无 metrics.csv，展示最后验证 final_mse。各链训练轮数、LR 与初始化不同，不能据此得出消融因果结论。')
    rows=[]
    names={'main_A':'主 A','main_B':'主 B','count0_A':'countcost0 A','count0_B':'countcost0 B','old_staged':'旧分阶段链','joint_S123':'联合 S123'}
    for key in names:
        p=phase(key); stage=DATA['runs'][key]['status'].get('stage','training')
        ep=p.get('current_epoch0'); cap=p.get('config',{}).get('epochs',200)
        progress=f'当前第 {int(ep)+1}/{cap} 轮' if ep is not None else '训练中'
        label={'s2':'S2','s1':'S1','joint_s12':'S1+S2 联训','s3':'S3','training':'S123 联合'}[stage]
        if key=='main_A':
            completed=DATA['runs'][key]['stages']['s1_continue']['progress']['full_epochs_completed']
            label=f'S2（S1 已 {completed} 轮）'
        if key=='old_staged':
            label='S3（前两阶段各 50 轮）'
        val=p.get('best_pure_mse')
        if key=='old_staged': val=p['last_validation']['final_mse']
        rows.append((names[key],label,progress,fmt(val)))
    table(s,.69,1.99,[2.55,3.25,3.27,2.86],['实验链','阶段 / 前序完成','当前所在轮 / 上限','最好纯 MSE'],rows,row_h=.58,size=16)
    text(s,.86,6.16,11.6,.45,'旧链 S3 一行采用“最新 final MSE”；其余为本阶段日志中的最低纯 MSE。',size=14,color='muted')
    note(s,'仍在训练的链尚无完整终结结果；最好纯 MSE 与正式 checkpoint 选择指标须分开。',y=6.54,accent='orange',size=16)

    # 31
    s=base('当前空间模型曲线：进度与优化条件不同', '四个训练阶段分别作图；横轴在各自阶段从 0 开始，纵轴为对数', section='实验',
           sources=('evidence_snapshot.json',),
           narration='每个面板取各自阶段 metrics.csv 的 val_mse，不把阶段迁移点连成同一条曲线，也不把有成本和无成本、不同训练进度直接当作匹配消融。初始高损失保留，对数纵轴可见。零成本 A 最近点数约 1023，B 约 956.8，提示数量与重建之间关系需要后续评估。')
    picture(s,ASSETS/'active_curves.png',.85,1.87,w=11.65)
    note(s,'这些是运行中快照；阶段长度、初始化与预算不同，尚不能做最终的 A/B 或成本消融结论。',y=6.58,accent='orange',size=16)

    # 32
    p=phase('old_staged','s3'); val=p['last_validation']
    s=base('S3 当前在学什么？尚未观察到追加收益', f'旧分阶段链：S1 完成 50 轮 → S2 完成 50 轮 → 当前 S3 第 1/20 轮', section='实验',
           sources=(p['path']+'/progress.json',),
           narration='快照下 S3 仍冻结教师，仅训练 gain predictor。最新验证平均追加为零，base 和 final MSE 完全相同，所有样本因预测收益没有超过阈值停止，并非因为容量不足。训练仍然会主动探测候选生成标签，即使部署控制器当前选择不加点，也不代表训练没有更新。归一化 gain loss 约 .966 不等于图像 MSE。')
    table(s,.76,2.00,[4.30,3.10,4.35],['验证量','最新数值','如何解读'],[
        ('基础 / 最终 MSE',fmt(val['base_mse'])+' / '+fmt(val['final_mse']),'当前两者相同'),
        ('基础 / 最终平均点数',f"{val['base_count']:.2f} / {val['final_count']:.2f}",'平均追加 0 个'),
        ('停止原因','100% predicted_gain','预测增益没有超过阈值'),
        ('gain loss / 教师状态',f"{val['gain_loss']:.3f} / frozen",'归一化回归损失；教师冻结'),
    ],row_h=.77,size=16.5)
    note(s,'S3 继续探测候选并训练预测器；当前验证尚未证明追加动作改善重建。',accent='purple')

    # 33
    s=base('接下来怎样验证：把结构收益与训练历史分开', '下列是建议的评估矩阵；未完成项不能写成已有结论', section='评估设计',sources=('evidence_snapshot.json',),
           narration='推荐匹配种子、可见 mask、初始化血缘、优化器、LR、总更新预算与完整评估协议。S1 应与同起点 legacy 比较；S2 单独评估新增 query reader；成本系数做从头平行对照；S3 对同一个冻结 S2 比较 max_rounds0 和增益决策。除了全图 MSE，还保留遮挡与可见 MSE、点数和真实吞吐、时间与显存。多种子并且决策与调参仅在验证选择。')
    table(s,.71,1.98,[2.13,5.04,4.72],['要验证什么','必要对照','同时记录'],[
        ('S1 读取收益','同起点 legacy ↔ intensity_ca','全图 / masked MSE，K'),
        ('S2 查询收益','S1 ↔ 迁移 dual_ca；核算总预算','重建 MSE，累计更新 / GPU 时间'),
        ('数量成本效应','从头平行 cost=.001 ↔ cost=0','质量—数量曲线、容量饱和情况'),
        ('S3 决策收益','同一冻结 S2：max_rounds=0 ↔ gain','ΔMSE、追加数、动作准确性、耗时'),
        ('训练安排效应','分阶段 A ↔ 从头 dual_ca 联训 B','多种子、同预算、完整终结验证'),
    ],row_h=.70,size=15.5)
    note(s,'少用高斯不必然更快：必须实测包含 reader、解码、渲染与决策开销的总成本。')

    # 34
    s=base('当前可以支持的三项方法贡献', '方法实现已经明确；实验优势仍需完成匹配对照', section='讨论',sources=('spatial','reader','gain','controller'),
           narration='可支持的方法描述有三条：按区域条件化的空间交叉注意力数量读取；直接从可见 token 生成每个实际高斯锚点的查询内容；从可观测重建状态预测追加收益并与数量成本结合决策。尚不能把结构改进等同于已超过固定数量基线，固定原始基线当前最好。最后明确后续工作是完成消融和冻结教师 S3 效果验证。')
    bullets(s,.86,2.03,11.65,[
        'S1：区域条件化的空间读取，让数量分配依赖可学习的内容与位置匹配。',
        'S2：把数量分配与高斯内容读取分工，由两套独立 reader 共同支持重建。',
        'S3：学习有符号追加收益，用当前重建状态驱动带成本的增量决策。',
    ],size=24,gap=1.18)
    note(s,'截至快照：空间模型已有训练进展；原始固定基线仍最好，独立 S3 尚未显示追加收益。',accent='orange',size=16)

    # 35
    s=base('附录：从输入到增益的张量维度速查', 'D=384，Nv=143，J=64；Kpad 是 batch 内补齐后的高斯数', section='附录',sources=('spatial','reader','gain'),
           narration='本页供问答时定位维度。注意 reader 的每头 48 维只适用于新 reader dim384/heads8；原始编码器和解码器中 dim_head=64 是另一处配置，不可混写。query_reader 的查询数是 Kpad，intensity_reader 的查询数才固定 64。S3 每区 852 维由 384+384+18+64+1+1 构成。')
    table(s,.70,1.91,[4.37,3.89,3.62],['变量 / 模块','形状','备注'],[
        ('可见特征 F / 全局特征 g','[B,143,384] / [B,384]','由可见输入编码'),
        ('区域中心 / 坐标编码','[B,64,2] / [B,64,18]','固定归一化位置'),
        ('intensity_reader 的 Q / 权重','[B,8,64,48] / [B,8,64,143]','8 个头'),
        ('区域特征 / rates','[B,64,384] / [B,64]','786 维输入强度头'),
        ('高斯锚点 / query_reader 输出','[B,Kpad,2] / [B,Kpad,384]','有 valid_mask'),
        ('Gaussian Query / 高斯参数','[B,Kpad,384] / [B,Kpad,14]','解码后渲染'),
        ('S3 图像状态 / 每区拼接特征','[B,10,208,176] / [B,64,852]','隐藏目标不输入'),
        ('S3 标准化增益','[B,64]','乘 gain_scale 恢复 MSE 单位'),
    ],row_h=.54,size=14.5,header_size=15)

    # 36
    s=base('附录：证据入口与讲解时容易混淆的边界', '源码、配置、日志与快照共同支持本报告；每页备注包含详细讲解与来源', section='附录',sources=('evidence_snapshot.json',),
           narration='本文件的主要框图和表格为可编辑 PowerPoint 元素；统计曲线为从快照生成的独立 PNG/PDF。evidence_snapshot.json 保留原配置、进度、完成回执、源代码校验和日志字段。要更新状态需重新采集，而不是手改报告数字。最重要的边界是固定64区域与可变K、阶段epoch0与随机初始化、纯MSE与带成本选择目标、冻结S3与联合S123。')
    table(s,.72,1.99,[3.28,8.58],['主题','源码入口'],[
        ('最初动态数量与旧读取','src/intensity_gmae.py：predict_intensity / sample_counts'),
        ('S1 / S2 模型与空间读取','src/spatial_gmae.py；src/spatial_reader.py'),
        ('目标函数与阶段迁移','training/train_dynamic.py；training/checkpoint_loading.py'),
        ('S3 标签 / 增益头 / 控制器','training/gain_supervision.py；src/gain_predictor.py；src/gain_controller.py'),
        ('实验快照与可重建文件','evidence_snapshot.json；collect_evidence.py；build_presentation.py'),
    ],row_h=.70,size=15.5)
    note(s,'问答重点：64≠K；阶段 epoch0≠随机化；纯 MSE≠选择目标；冻结 S3≠联合 S123。',size=16)


def validate_and_save():
    out = OUT / 'GMAE_当前改进_详细技术汇报_20261112.pptx'
    problems=[]
    for idx, slide in enumerate(prs.slides,1):
        for item in slide.shapes:
            if item.left < -1000 or item.top < -1000 or item.left+item.width > prs.slide_width+10000 or item.top+item.height > prs.slide_height+10000:
                problems.append({'slide':idx,'shape':item.name,'kind':'outside_slide'})
    if problems:
        raise RuntimeError(problems)
    prs.save(out)
    (OUT/'slide_manifest.json').write_text(json.dumps(SLIDES,ensure_ascii=False,indent=2)+'\n')
    (OUT/'text_layout.json').write_text(json.dumps(TEXT_RECORDS,ensure_ascii=False,indent=2)+'\n')
    script=['# GMAE 当前改进：逐页讲稿','',f'实验快照：{STAMP}（北京时间）','']
    for slide in SLIDES:
        script.extend([f"## {slide['number']:02d}  {slide['title']}",'',slide['narration'],'',
                       '来源：'+'；'.join(SOURCE.get(source,source) for source in slide['sources']),''])
    (OUT/'逐页讲稿与来源.md').write_text('\n'.join(script))
    (OUT/'交付说明.md').write_text(
        '# GMAE 当前改进汇报\n\n'
        f'- 页数：{len(prs.slides)} 页，16:9 中文技术汇报。\n'
        '- PPT 中主要框图、文字和表格可编辑；训练曲线由冻结日志生成。\n'
        '- 每页 PowerPoint 备注含讲解与证据路径，另附逐页讲稿。\n'
        f'- 运行中实验状态为 {STAMP}（北京时间）快照，不会自动更新。\n'
        '- 机制示意图明确注明其为示意，不冒充训练 attention。\n'
        '- evidence_snapshot.json 保留配置、进度、回执和源码哈希匹配信息。\n'
        '- 构建：python build_presentation.py；刷新快照：python collect_evidence.py。\n'
        '- 字体：Noto Sans CJK SC；另提供 PDF 用于稳定显示。\n')
    print(json.dumps({'pptx':str(out),'slides':len(prs.slides),'snapshot':STAMP},ensure_ascii=False))


if __name__=='__main__':
    make_figures()
    build()
    validate_and_save()

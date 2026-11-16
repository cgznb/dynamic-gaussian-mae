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
CHARTS = ROOT/'ppt_assets'/'charts'
VIS = HERE/'visuals'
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
    full=note+'\n\n数据来源：\n'+source+'\n\n口径：CelebA test=19,962。属性/定位正式汇总使用3个下游种子17/44/203；属性/定位单图及PR、CDF固定seed44；检索没有任务头种子维度。预训练均为seed44。±为下游种子样本SD，不是置信区间。'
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


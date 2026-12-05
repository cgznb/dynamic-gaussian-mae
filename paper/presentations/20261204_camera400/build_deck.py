#!/usr/bin/env python3
"""Build an editable, evidence-backed Chinese camera-GMAE talk. CPU only."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE, MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
REPO = Path('/personal_fast_storage/GMAE')
EVAL = Path('/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet1k_vitb_camera_20261202')
RUN = Path('/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_camera_ddp_20261130')
ASSETS = ROOT / 'assets_generated'
SNAP = ROOT / 'evidence'
SNAP.mkdir(exist_ok=True, parents=True)
NAME = 'GMAE_400轮相机三模型_网络与评测_20261204'
FONT = 'Noto Sans CJK SC'
V = ['fixed', 'camera_head', 'camera_token']
LABEL = {'fixed': 'Fixed', 'camera_head': 'Camera Head', 'camera_token': 'Camera Token'}
C = {'ink':'142B3C', 'muted':'637381', 'line':'E2E8ED', 'bg':'F7F9FB', 'white':'FFFFFF',
     'fixed':'64748B', 'camera_head':'087F8C', 'camera_token':'8B5CF6',
     'teal':'087F8C','pale':'E8F4F4','purple_bg':'F1EBFC','gray_bg':'EDF1F5',
     'dark':'132C3D','light':'CBD8E1','amber':'A56614', 'amber_bg':'FBF2E4'}
prs=Presentation()
prs.slide_width, prs.slide_height = Inches(13.333333), Inches(7.5)
prs.core_properties.title='400轮相机GMAE：网络、任务与结果'
prs.core_properties.author='GMAE 研究项目'
prs.core_properties.subject='已完成的 ImageNet-1K 400-epoch Fixed / Camera Head / Camera Token；不含 PE2'
prs.core_properties.comments='10页主讲 + 2页附录；数字由原始JSON生成；每页含讲者备注与来源。'
LAYOUT=[]
MANIFEST=[]
FILES=[]


def read(path):
    path=Path(path)
    data=json.loads(path.read_text())
    dest=SNAP/path.name
    if dest.exists() and dest.read_bytes()!=path.read_bytes():
        dest=SNAP/(path.parent.name+'_'+path.name)
    shutil.copyfile(path,dest)
    FILES.append({'path':str(path),'snapshot':str(dest.relative_to(ROOT)),
                  'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    return data


L1=read(EVAL/'layer1_summary.json')
L2=read(EVAL/'layer2_summary.json')
L3=read(EVAL/'layer3_summary.json')
LP=read(EVAL/'online_linear_probe_90ep/suite_summary.json')
for v in V:
    train=read(RUN/f'{v}_vitb_mask75_sf1_b4096_seed44/completion.json')
    comp=read(EVAL/'online_linear_probe_90ep'/v/'completion.json')
    assert train['status']=='completed' and train['full_epochs_completed']==400
    assert comp['status']=='completed' and comp['epochs_completed']==90
    assert LP['variants'][v]['final_val']==comp['final_val']


def color(c): return RGBColor.from_string(C.get(c,c))


def box(s,x,y,w,h,fill='white',line=None,kind=MSO_SHAPE.RECTANGLE):
    q=s.shapes.add_shape(kind,Inches(x),Inches(y),Inches(w),Inches(h))
    q.fill.solid();q.fill.fore_color.rgb=color(fill)
    if line:
        q.line.color.rgb=color(line);q.line.width=Pt(.7)
    else:q.line.fill.background()
    q._element.spPr.append(OxmlElement('a:effectLst'))
    for e in q._element.xpath('./p:style/a:effectRef'):e.set('idx','0')
    return q


def text(s,x,y,w,h,t,size=20,c='ink',bold=False,align=PP_ALIGN.LEFT):
    q=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=q.text_frame;tf.clear();tf.word_wrap=True;tf.auto_size=MSO_AUTO_SIZE.NONE
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    tf.vertical_anchor=MSO_ANCHOR.TOP
    for i,line in enumerate(str(t).split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.alignment=align;p.space_before=Pt(0);p.space_after=Pt(0);p.line_spacing=1.12
        r=p.add_run();r.text=line;r.font.name=FONT;r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=color(c)
        rp=r._r.get_or_add_rPr();rp.set('lang','zh-CN')
        for tag in ('a:ea','a:cs'):
            e=OxmlElement(tag);e.set('typeface',FONT);rp.append(e)
    LAYOUT.append({'slide':len(prs.slides),'text':str(t),'x':x,'y':y,'w':w,'h':h,'size':size})
    return q


def line(s,x1,y1,x2,y2,c='line',width=1,arrow=False):
    q=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2))
    q.line.color.rgb=color(c);q.line.width=Pt(width)
    q._element.spPr.append(OxmlElement('a:effectLst'))
    for e in q._element.xpath('./p:style/a:effectRef'):e.set('idx','0')
    if arrow:
        e=OxmlElement('a:tailEnd');e.set('type','triangle');q.line._get_or_add_ln().append(e)
    return q


def arrow(s,x1,y1,x2,y2,c='muted'):return line(s,x1,y1,x2,y2,c,1.6,True)


def picture(s,path,x,y,w=None,h=None):
    im=Image.open(path)
    if w is None:w=h*im.width/im.height
    if h is None:h=w*im.height/im.width
    return s.shapes.add_picture(str(path),Inches(x),Inches(y),width=Inches(w),height=Inches(h))


def fitpic(s,path,x,y,w,h):
    im=Image.open(path);scale=min(w/im.width,h/im.height)
    ww,hh=im.width*scale,im.height*scale
    return picture(s,path,x+(w-ww)/2,y+(h-hh)/2,ww,hh)


def new(title,kicker,subtitle='',notes='',sources=(),dark=False):
    s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid()
    s.background.fill.fore_color.rgb=color('dark' if dark else 'bg')
    num=len(prs.slides)
    text(s,.55,.27,11.8,.25,'GMAE / '+kicker,10,'light' if dark else 'teal',True)
    text(s,.55,.76,12.2,.66,title,30,'white' if dark else 'ink',True)
    if subtitle:text(s,.57,1.51,12.1,.55,subtitle,15,'light' if dark else 'muted')
    text(s,.57,7.18,11.6,.20,'ImageNet-1K · 400 epochs · seed 44 · 2026-12-04 | 受测版本：20261130',8.5,'light' if dark else 'muted')
    text(s,12.1,7.12,.68,.30,f'{num:02d}/12',10,'light' if dark else 'muted',align=PP_ALIGN.RIGHT)
    n=notes+'\n\n来源：\n'+'\n'.join(str(a) for a in sources)
    n+='\n\n范围：已完成的20261130版三模型，不含Paper-Exact v2。所有模型各自独立训练。预训练seed44；单seed不提供跨seed标准差。'
    s.notes_slide.notes_text_frame.text=n
    MANIFEST.append({'slide':num,'title':title,'notes':n})
    return s


def takeaway(s,t,c='teal'):
    box(s,.55,6.55,12.23,.43,'pale' if c=='teal' else 'amber_bg')
    text(s,.73,6.61,11.85,.30,t,15,c,True)


def table(s,x,y,width,headers,rows,weights=None,fs=18,rh=.58,header_fs=14,highlight=None):
    weights=weights or [1]*len(headers)
    widths=[width*z/sum(weights) for z in weights]
    box(s,x,y,width,rh,'gray_bg')
    xx=x
    for j,(h,w) in enumerate(zip(headers,widths)):
        cc=V[j-1] if len(headers)==4 and j>0 and h in ['Fixed','Head','Token'] else 'muted'
        q=text(s,xx+.12,y+.02,w-.24,rh-.04,h,header_fs,cc,True,PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER)
        q.text_frame.vertical_anchor=MSO_ANCHOR.MIDDLE
        xx+=w
    for i,row in enumerate(rows):
        yy=y+(i+1)*rh;box(s,x,yy,width,rh,'white')
        line(s,x,yy+rh,x+width,yy+rh,'line',.6)
        xx=x
        for j,(t,w) in enumerate(zip(row,widths)):
            hi=highlight is not None and (i,j) in highlight
            cc='teal' if hi else 'ink'
            if hi:box(s,xx+.035,yy+.045,w-.07,rh-.09,'pale')
            q=text(s,xx+.12,yy+.02,w-.24,rh-.04,t,fs if j else min(fs,17),cc,hi,
                   PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER)
            q.text_frame.vertical_anchor=MSO_ANCHOR.MIDDLE
            xx+=w
    return y+(len(rows)+1)*rh


def node(s,x,y,w,h,title,detail='',accent='teal',size=20):
    fill='pale' if accent=='teal' else 'purple_bg' if accent=='camera_token' else 'gray_bg'
    box(s,x,y,w,h,fill)
    box(s,x,y,.045,h,accent)
    text(s,x+.14,y+.15,w-.28,.48,title,size,accent,True)
    if detail:text(s,x+.14,y+.76,w-.28,h-.79,detail,14,'muted')


def legend(s,x=9.2,y=.32):
    for i,v in enumerate(V):
        xx=x+i*1.17
        box(s,xx,y+.04,.12,.12,v,kind=MSO_SHAPE.OVAL)
        text(s,xx+.18,y,.95,.24,['Fixed','Head','Token'][i],10,v,True)


def jnotes(d):return '\n完整数值见下列源 JSON；本演示目录 evidence/ 保存了生成时的快照。'


def build():
    # 01 — overview does real explanatory work, rather than a separate title page.
    s=new('让相机参与高斯重建','网络与任务总览',
          'Fixed / Camera Head / Camera Token · 400 轮预训练与完整下游评测',dark=True,
          notes='本汇报回答三个问题：网络怎样从图像生成高斯；相机信息从哪里读取；学到的重建、几何和表征有什么实际收益。三模型预训练均400轮，各在线探针头均90轮。主讲10页，附录2页。',
          sources=[EVAL/'layer1_summary.json',EVAL/'online_linear_probe_90ep/suite_summary.json'])
    text(s,.65,2.30,8.9,.64,'从二维图像，学习可渲染的三维高斯',29,'white',True)
    text(s,.67,3.10,11.6,.68,'相机分支只接受重建监督；用下游任务检验学到了什么。',21,'light')
    cards=[('01','重建','像素、结构、图像分布','camera_head'),('02','几何','前景、位置、物体边界','camera_token'),('03','表征','近邻分类、冻结线性探测','fixed')]
    for i,(n,title,sub,c) in enumerate(cards):
        x=.67+4.14*i;line(s,x,4.43,x+3.72,4.43,c,4)
        text(s,x,4.72,.62,.52,n,22,c,True)
        text(s,x+.70,4.69,2.95,.55,title,25,'white',True)
        text(s,x,5.54,3.85,.55,sub,17,'light')
    text(s,.67,6.55,11.7,.34,'3/3 模型完成预训练  ·  15/15 在线探针完成 90 轮',16,'light')

    # 02 — editable diagram of the actual tested architecture.
    src=REPO/'versions/imagenet_camera_ddp_20261130/src/imagenet_camera_gmae.py'
    notes='预训练图示：224×224 RGB [0,1]，patch16，196个patch随机隐藏147，Encoder输入49+CLS=50 tokens，12层768维。Encoder最终CLS不进入主Decoder；其余49个特征投影到512维，与512个高斯queries联合自注意力，Decoder 8层512维，共561 tokens。每个Gaussian输出14维：位置3、四元数4、尺度3、不透明度1、RGB3。正交投影、白背景、固定参考深度/旋转。训练仅遮挡区域MSE。mask0评测时Encoder197，Decoder196+512=708。未使用补齐patch的mask tokens。'
    s=new('共同主干：用 512 个高斯重建图像','网络 01',
          '预训练遮挡 75% 的 patch；网络只看到剩余 25%。',notes,sources=[src])
    node(s,.60,2.33,1.55,1.62,'图像','224 × 224\n196 个 patch','fixed',19)
    node(s,2.43,2.33,1.75,1.62,'可见输入','49 个 patch\n+ 1 个 CLS','fixed',19)
    node(s,4.47,2.33,1.80,1.62,'Encoder','ViT-Base\n12 层 · 768 维',size=20)
    node(s,6.57,2.33,1.86,1.62,'Decoder','8 层 · 512 维\n49 + 512 tokens',size=20)
    node(s,8.73,2.33,1.73,1.62,'高斯参数','512 个三维高斯\n每个 14 维',size=19)
    node(s,10.75,2.33,1.98,1.62,'可微渲染','高斯 + 相机\n生成重建图像',size=20)
    for a,b in [(2.15,2.43),(4.18,4.47),(6.27,6.57),(8.43,8.73),(10.46,10.75)]:arrow(s,a,3.10,b,3.10)
    text(s,6.44,4.18,2.10,.68,'CLS 不进入主 Decoder\n拼接 512 个高斯查询',13,'muted',align=PP_ALIGN.CENTER)
    box(s,4.52,5.14,3.65,.72,'purple_bg');text(s,4.70,5.33,3.26,.34,'相机：固定 / Head / Token',17,'camera_token',True)
    line(s,8.18,5.50,11.74,5.50,'camera_token',1.6);arrow(s,11.74,5.50,11.74,4.0,'camera_token')
    text(s,.65,4.93,3.47,1.04,'高斯 = 位置 + 旋转 + 尺度\n          + 不透明度 + 颜色',16,'muted')
    takeaway(s,'训练目标：只在被遮挡区域计算像素 MSE；梯度通过渲染器回传。')

    # 03 — camera design and matched experimental budget.
    notes='Fixed相机f150/tx0/ty0。Head读取Encoder最终CLS，经LN+Linear768→384进入迭代头。Token取Decoder前49个可见输出（mask0时196），投影512→384；单个独立可学习query经1层cross-attention+FFN汇聚，进入同型迭代头。独立query不插入主Encoder/Decoder。迭代头同一组4层Transformer循环4次，输出log(f/150),tx,ty；仅迭代条件反馈detach，不等于切断分支对Encoder的梯度。旋转与参考深度固定，不是完整6DoF恢复。总参数Fixed111.79M/Head119.70M/Token121.38M。主干初始对齐，各模型独立训练。400ep，batch4096，AdamW peak1e-4，warmup20ep+cosine，BF16。评测选best epoch396/394/377，非所有epoch400。'
    s=new('三模型：相机信息从哪里来','网络 02',
          '两个可学习分支逐图预测投影缩放与平移，无相机标签。',notes,sources=[src,EVAL/'layer1_summary.json'])
    for i,(v,origin,mid,out) in enumerate([
        ('fixed','固定常量','不预测相机','f = 150；tx = ty = 0'),
        ('camera_head','Encoder 的 CLS','相机迭代头','全局图像特征 → 相机'),
        ('camera_token','Decoder 可见特征','独立 Query 汇聚 → 迭代头','解码后的上下文 → 相机')]):
        x=.60+i*4.20
        box(s,x,2.24,3.75,3.39,'white');box(s,x,2.24,3.75,.045,v)
        text(s,x+.20,2.46,3.35,.50,LABEL[v],24,v,True)
        text(s,x+.20,3.23,3.35,.52,origin,21,'ink',True)
        arrow(s,x+1.87,3.86,x+1.87,4.15,v)
        text(s,x+.20,4.33,3.35,.55,mid,17,v,True,PP_ALIGN.CENTER)
        text(s,x+.20,5.04,3.35,.38,out,14,'muted',align=PP_ALIGN.CENTER)
    text(s,.63,5.98,12,.34,'统一训练：ImageNet-1K · ViT-Base · 512 高斯 · mask75 · batch4096 · seed44',14,'muted')
    takeaway(s,'本批使用正交投影；Head 与 Token 的重建梯度都可以传回编码器。')

    # 04 — pixel, perceptual and distribution reconstruction metrics.
    notes='任务：在ImageNet val全部50,000图像上mask0重建。MSE先每图平均再全体平均；PSNR是逐图PSNR再平均，不是平均MSE取log；SSIM比较局部结构；rFID衡量真实与重建图像的Inception特征分布距离。本地rFID使用torchvision ImageNet Inception-v3，不能与论文/clean-fid绝对值直接比。示例仅用原报告的第一行，不按本次模型优劣挑选。'+jnotes(L1['reconstruction_50k_mask0'])
    s=new('重建：Head 的 MSE 略低，Fixed 其余指标更好','任务 01 / 图像重建',
          '输入完整图像 → 重建图像；ImageNet 验证集 50,000 张，mask0。',notes,sources=[EVAL/'layer1_summary.json'])
    fitpic(s,ASSETS/'reconstruction_shark_row.png',.63,2.12,6.10,2.02)
    text(s,7.09,2.22,5.46,.48,'分别衡量什么',21,'ink',True)
    text(s,7.09,2.93,5.46,1.10,'MSE / PSNR：像素误差\nSSIM：局部结构；rFID：特征分布',17,'muted')
    rec=L1['reconstruction_50k_mask0']
    rows=[['MSE ↓']+[f"{rec[v]['mean_mse']:.6f}" for v in V],
          ['PSNR ↑ / dB']+[f"{rec[v]['mean_per_image_psnr']:.3f}" for v in V],
          ['SSIM ↑']+[f"{rec[v]['mean_ssim']:.4f}" for v in V],
          ['rFID ↓ / 本地实现']+[f"{rec[v]['rFID']:.2f}" for v in V]]
    table(s,.63,4.25,12.05,['指标','Fixed','Head','Token'],rows,[1.7,1,1,1],fs=18,rh=.40,header_fs=14,highlight={(0,2),(1,1),(2,1),(3,1)})
    takeaway(s,'Head 的 MSE 相对 Fixed 仅降低 0.08%；没有全面的重建改善。')

    # 05 — actual intervention, not a retrained causal comparison.
    ab=L1['counterfactual_camera_ablation']
    notes='任务：冻结高斯与网络，仅替换推理时的整组相机参数(f,tx,ty)。4,096张按类分层的val子集；不是预训练选模使用的同一组4096。比较原生逐图相机、本模型全局均值相机、强制固定相机(150,0,0)。mask0与mask75均评估，主幻灯展示mask0。换成均值Head/Token MSE相对增加约0.01789%/0.02015%。强制150会使重建变差，但这是对已共同适应高斯的事后干预，不能解释为比独立训练Fixed好5倍，也不能单独归因于焦距。'+jnotes(ab)
    s=new('相机诊断：换成全局平均相机，几乎不损失重建','任务 02 / 相机反事实',
          '冻结网络和高斯，只替换推理相机；4,096 张图像，mask0。',notes,sources=[EVAL/'layer1_summary.json'])
    modes=[('原生预测','每张图单独预测'),('全局均值','所有图使用同一个相机'),('强制固定','替换为 (150, 0, 0)')]
    for i,(a,b) in enumerate(modes):node(s,.67+i*4.14,2.22,3.72,1.25,a,b,accent='fixed' if i==2 else 'teal',size=22)
    rows=[]
    for v in ['camera_head','camera_token']:
        d=ab[v]['mask_0.0']
        rows.append([LABEL[v]]+[f"{d[k]['full_mse']:.6f}" for k in ['native','locked_global_mean_camera','locked_base_fixed_150']])
    table(s,.67,3.82,12.0,['MSE ↓','原生预测','全局均值','强制固定'],rows,[1.2,1,1,1],fs=21,rh=.63)
    text(s,.70,6.02,11.7,.35,'全局均值替换后，MSE 仅增加约 0.02%；说明逐图相机变化的额外收益有限。',16,'muted')
    takeaway(s,'当前主要表现为全局投影校准；强制固定的劣化不等于优于 Fixed 基线。')

    # 06 — foreground segmentation and localization, kept clearly separate.
    notes='从预测高斯的z排序得到L层累积渲染，像素最后一次RGB变化超过0.02的层决定rank，再rank>0.5判前景。VOC val1449张，排除label255，所有非零物体标签合并成二值前景。IoU/Dice逐图计算后平均，不是标准21类mIoU。主表L16，与示例一致；L64IoU分别27.8067/27.1854/28.1391%。框定位由预测前景包围盒给出，不是标准检测mAP；主表只报单物体子集695张，CorLoc是框IoU>=0.5比例。全体1449图的结果见数据备注。全前景基线逐图IoU27.21499%。示例沿用原报告第一张。'+jnotes(L2['voc2012'])
    s=new('VOC：前景分割接近全前景基线，定位基本持平','任务 03–04 / 前景与位置',
          '无需训练新头：高斯分层 → 前景区域 → 物体包围框。',notes,sources=[EVAL/'layer2_summary.json',REPO/'paper/training_reports/20261203_imagenet1k_camera_result_analysis/REPORT_ZH.md'])
    fitpic(s,ASSETS/'voc_first_row_with_labels.png',.64,2.08,12.02,1.72)
    text(s,.67,3.99,5.65,.38,'前景分割 · 全部 1,449 张 · L16',18,'ink',True)
    text(s,7.00,3.99,5.65,.38,'单物体定位 · 子集 695 张 · L16',18,'ink',True)
    vv=L2['voc2012']
    seg=[[label]+[f"{100*vv[v]['methods']['depth_L16'][key]:.2f}" for v in V] for label,key in [('IoU ↑ / %','mean_image_iou'),('Dice ↑ / %','mean_image_dice')]]
    det=[[label]+[f"{100*vv[v]['detection_L16'][key]:.2f}" for v in V] for label,key in [('框 IoU ↑ / %','single_object_mean_box_iou'),('CorLoc ↑ / %','single_object_corloc_at_50')]]
    table(s,.67,4.48,5.67,['指标','Fixed','Head','Token'],seg,[1.5,1,1,1],fs=17,rh=.51)
    table(s,7.00,4.48,5.67,['指标','Fixed','Head','Token'],det,[1.6,1,1,1],fs=17,rh=.51)
    text(s,.70,6.15,11.9,.28,'IoU / Dice 衡量区域重叠；CorLoc 是预测框 IoU ≥ 0.5 的图像比例。',13,'muted')
    takeaway(s,'全前景基线 IoU 为 27.21%；分割不是多类 mIoU，定位不是检测 mAP。',c='amber')

    # 07 — primary result at L16 paired to same-layer controls.
    notes='BSDS test200张，官方py-bsds500，max_dist0.0075、99阈值。分层图的边缘与人工边界匹配。ODS在整个测试集选择一个最佳阈值；OIS每图单独最佳阈值再汇总；AP为PR曲线面积。主表L16与示例和random_L16同层；侧边给出L64增层结果。random仍用同一模型高斯与原生渲染，只随机分层顺序，不是随机模型。Sobel基于重建RGB。L64仍低于random_L16/Sobel，但跨层比较不能隔离层数，因此主图明确保留L16同层对照。视觉例子为原报告BSDS第二行；沿用各面板独立归一化色阶，只比较边缘位置，不能比较绝对亮度。'+jnotes(L2['bsds500'])
    s=new('BSDS：相机增强分层边界，但仍弱于对照','任务 05 / 物体边界',
          '高斯分层图 → 边缘强度 → 与人工边界匹配；BSDS500 测试集 200 张。',notes,sources=[EVAL/'layer2_summary.json'])
    bw=1.25*1660/215
    bx=.64+(12.02-bw)/2
    for i,label in enumerate(['输入图像','人工边界','Fixed · L16','Head · L16','Token · L16']):
        text(s,bx+bw/5*i,2.05,bw/5,.28,label,12,'muted',True,PP_ALIGN.CENTER)
    fitpic(s,ASSETS/'bsds_fish_row.png',.64,2.39,12.02,1.25)
    b=L2['bsds500']
    rows=[]
    for lab,method,key in [('L16 · ODS ↑','depth_L16','ods'),('L16 · OIS ↑','depth_L16','ois'),('L16 · AP ↑','depth_L16','ap'),('随机分组 L16 · ODS ↑','random_L16','ods'),('RGB Sobel · ODS ↑','reconstruction_sobel','ods')]:
        rows.append([lab]+[f"{b[v]['methods'][method][key]:.4f}" for v in V])
    table(s,.67,3.81,8.2,['指标','Fixed','Head','Token'],rows,[2.2,1,1,1],fs=17,rh=.39,header_fs=13)
    box(s,9.18,3.82,3.48,2.26,'purple_bg')
    text(s,9.40,4.00,3.05,.38,'更细分层：L64 ODS',17,'camera_token',True)
    for i,v in enumerate(V):
        text(s,9.40,4.59+i*.44,1.76,.33,['Fixed','Head','Token'][i],15,v,True)
        text(s,11.29,4.59+i*.44,1.12,.33,f"{b[v]['methods']['depth_L64']['ods']:.4f}",17,v,True,PP_ALIGN.RIGHT)
    text(s,.70,6.18,11.9,.27,'ODS：最佳统一阈值 F1；OIS：各图最佳阈值 F1；AP：PR 曲线面积。',13,'muted')
    takeaway(s,'Token 的分层边界响应最强；同层 L16 仍低于随机分组，尚不支持可靠语义深度。',c='amber')

    # 08 — non-parametric and trained heads on the same frozen representation.
    notes='完整ImageNet train1,281,167→val50,000，mask0。固定Resize256+CenterCrop224提取冻结Encoder。Mean=196个patch特征均值，CLS=全局token，Mean+CLS=两者拼接1536维。kNN精确余弦加权，k20,T0.07，不训练分类头。缓存LP在缓存特征上训练BN(affine=False)+Linear，90epLARS，batch4096，warmup10，标准blr0.1，最终epoch90。其他k1/k10与train10K holdout选LR见notes。Mean+CLS缓存先分别L2归一化再拼接；在线直接拼接，不能把两种LP差异仅归因于增强。预训练best使用val4096选模，50K包含此子集；不可称全流程独立测试。'+jnotes(L3)
    s=new('冻结表征：Head 在近邻分类与缓存探测中领先','任务 06–07 / 图像分类',
          '冻结 Encoder：训练集 1,281,167 张提供特征或标签，验证集 50,000 张评估。',notes,sources=[EVAL/'layer3_summary.json'])
    text(s,.68,2.23,5.65,.43,'k-NN：找相似图像，投票分类',22,'ink',True)
    text(s,7.01,2.23,5.65,.43,'缓存 LP：只训练一个线性头',22,'ink',True)
    text(s,.68,2.91,5.65,.52,'不训练参数 · 余弦加权 · k = 20',16,'muted')
    text(s,7.01,2.91,5.65,.52,'固定视图特征 · LARS · 90 轮',16,'muted')
    rows_knn=[];rows_lp=[]
    for title,key in [('Mean','mean'),('CLS','cls'),('Mean+CLS','mean_cls')]:
        rows_knn.append([title]+[f"{L3['results'][v]['knn'][key]['k20']['top1']:.2f}" for v in V])
        rows_lp.append([title]+[f"{L3['results'][v]['linear_probe_standard_blr01'][key]['top1']:.2f}" for v in V])
    for x,rows in [(.68,rows_knn),(7.01,rows_lp)]:table(s,x,3.61,5.65,['Top-1 / %','Fixed','Head','Token'],rows,[1.55,1,1,1],fs=20,rh=.56,highlight={(i,2) for i in range(3)})
    text(s,.70,6.06,11.7,.33,'Mean = patch 特征均值；CLS = 全局 token；Mean+CLS = 两者拼接。',16,'muted')
    takeaway(s,'CLS 的提升最稳定：Head 相对 Fixed，k-NN +3.09、缓存 LP +3.00 个百分点。')

    # 09 — latest completed results, not the stale report.
    notes='在线LP全部15个头已完成90ep28080steps，最后20261203T035405UTC。全程冻结Encoder eval/no_grad，mask0，仅训练独立BN+Linear。每个epoch在线RRC224+HFlip，batch4096，warmup10+cosine。LARS base0.1→1.6，AdamW base1e-4→.0016。所有表数字是统一final_val epoch90，不是best；Top5与best见附录12及notes。Head CLS在LARS/AdamW分别+3.126/+3.212pp，Mean+CLS+1.582pp；Mean-0.024/-0.068pp。不存在在线全部读出领先。'+jnotes(LP)
    s=new('在线探测：Head 的优势集中在 CLS 与拼接特征','任务 08 / 在线线性探测',
          '每轮随机裁剪与翻转，冻结 Encoder，仅训练分类头；15/15 个头均完成 90 轮。',notes,sources=[EVAL/'online_linear_probe_90ep/suite_summary.json'])
    heads=[('LARS · Mean','lars_mean'),('LARS · CLS','lars_cls'),('LARS · Mean+CLS','lars_mean_cls'),('AdamW · Mean','adamw_mean'),('AdamW · CLS','adamw_cls')]
    rows=[[label]+[f"{LP['variants'][v]['final_val'][key]['val_top1']:.3f}" for v in V] for label,key in heads]
    table(s,.65,2.28,8.00,['Top-1 / %','Fixed','Head','Token'],rows,[2.1,1,1,1],fs=20,rh=.57,highlight={(1,2),(2,2),(4,2)})
    box(s,9.02,2.28,3.65,3.43,'pale')
    text(s,9.25,2.52,3.15,.49,'LARS · Mean+CLS',18,'teal',True)
    text(s,9.23,3.28,3.15,.79,'42.816%',35,'teal',True)
    text(s,9.25,4.29,3.05,.81,'Head 比 Fixed\n高 1.582 个百分点',20,'teal',True)
    text(s,.68,6.06,11.8,.33,'统一报告第 90 轮最终结果 · 每项验证 N = 50,000 · 最佳轮次另列附录',15,'muted')
    takeaway(s,'Mean 单独读出基本持平；Token 在五种在线读出上都低于 Fixed。')

    # 10 — bounded conclusion.
    notes='结论按任务分开，不定义无条件综合赢家。Head在CLS与MeanCLS分类最有一致性；Fixed重建更简单且PSNR/SSIM/rFID领先；Token层边缘响应增强但几何控制不足。下一步可做共享可学习相机常数、Head CLS detach及多seed，均仅为建议，本次没有新训练。当前单seed，三模型分支参数量不同，没有独立多seed或显著性。与论文实现仍存在差异，不能将论文61.9%差距归因于单一已证原因。'
    s=new('结论：相机分支的收益取决于任务','研究判断',
          '最明确的收益是分类表征中的 CLS；重建和语义几何仍需分别判断。',notes,sources=[EVAL/'layer1_summary.json',EVAL/'layer2_summary.json',EVAL/'online_linear_probe_90ep/suite_summary.json'])
    cards=[('camera_head','表征','CLS 读出更强','在线 LARS +3.126 pp\nMean+CLS +1.582 pp'),('fixed','重建','简单基线仍有竞争力','PSNR / SSIM / rFID 更好\nHead 的 MSE 改善仅 0.08%'),('camera_token','分层','边缘响应更强','L64 ODS = 0.3301\n仍未胜过随机 / RGB 对照')]
    for i,(v,tag,title,body) in enumerate(cards):
        x=.66+i*4.18
        box(s,x,2.32,3.75,2.94,'white');box(s,x,2.32,3.75,.045,v)
        text(s,x+.20,2.61,3.3,.44,tag,23,v,True)
        text(s,x+.20,3.35,3.3,.65,title,21,'ink',True)
        text(s,x+.20,4.32,3.3,.77,body,16,'muted')
    text(s,.69,5.69,11.8,.56,'证据边界：单个预训练 seed；分支参数量不同；几何指标不等于真实深度。',17,'muted')
    takeaway(s,'优先验证：共享可学习相机常数 + CLS 梯度消融 + 多 seed 复现。')

    # 11 — training curves on request without overloading the main story.
    notes='两图都来自原始metrics.csv，验证值不平滑。预训练400epochs每轮312steps=124800；head/token相机分支从固定相机零初始化开始。评测权重Fixed best396、Head best394、Token best377。在线每头90轮，最终选第90轮是统一预设训练预算；并非说第90轮对每个head都是最优。最后10轮小幅提升，不代表任何延长方案必然无效。'
    s=new('附录 A：训练完成，末期验证曲线趋稳','训练与收敛',
          '左：预训练遮挡区域 MSE；右：在线 LARS Mean+CLS Top-1。验证曲线均为原始值。',notes,sources=[RUN,EVAL/'online_linear_probe_90ep'])
    fitpic(s,ASSETS/'pretrain_val_mse_ppt.png',.61,2.18,6.05,3.80)
    fitpic(s,ASSETS/'online_lars_mean_cls_top1_ppt.png',6.88,2.18,5.85,3.80)
    text(s,.68,6.17,5.7,.30,'预训练：3/3 × 400 轮；选模 epoch 396 / 394 / 377',13,'muted')
    text(s,6.98,6.17,5.65,.30,'在线探针：15/15 × 90 轮；各 28,080 steps',13,'muted')
    takeaway(s,'曲线与完成回执一致；评测不涉及重新训练骨干。')

    # 12 — final versus best, as separately defined estimands.
    notes='上表每项为final epoch90的Top1/Top5，下表为验证Top1最高epoch及该Top1；best的Top5可查源JSON中的best_val。best是同一验证集上的轮次选优，不能作为独立测试结果。论文61.9%与本实现/评测配置不同，不作直接达标比较。'+jnotes(LP)
    s=new('附录 B：最终值与最佳轮次分开报告','在线探测完整数字',
          '上表：第 90 轮 Top-1 / Top-5（%）；下表：最佳 Top-1（%）及对应轮次。',notes,sources=[EVAL/'online_linear_probe_90ep/suite_summary.json'])
    rows=[[label]+[f"{LP['variants'][v]['final_val'][key]['val_top1']:.3f} / {LP['variants'][v]['final_val'][key]['val_top5']:.3f}" for v in V] for label,key in heads]
    table(s,.66,2.16,12.0,['最终第 90 轮','Fixed','Head','Token'],rows,[1.35,1,1,1],fs=16,rh=.34,header_fs=13)
    rows=[[label]+[f"{LP['variants'][v]['best_val'][key]['val_top1']:.3f} @ {LP['variants'][v]['best_val'][key]['epoch']}轮" for v in V] for label,key in heads]
    table(s,.66,4.44,12.0,['验证集最佳','Fixed','Head','Token'],rows,[1.35,1,1,1],fs=16,rh=.34,header_fs=13)
    text(s,.69,6.70,11.8,.31,'完整协议、指标定义和数据来源已放入每页讲者备注；最优轮次不改变主要结论。',13,'muted')

    assert len(prs.slides)==12
    prs.save(ROOT/(NAME+'.pptx'))
    (ROOT/'text_layout.json').write_text(json.dumps(LAYOUT,ensure_ascii=False,indent=2))
    (ROOT/'slide_manifest.json').write_text(json.dumps(MANIFEST,ensure_ascii=False,indent=2))
    (ROOT/'讲者备注.md').write_text('# 400轮相机GMAE：逐页讲者备注\n\n'+'\n\n'.join(f"## {a['slide']:02d} {a['title']}\n\n{a['notes']}" for a in MANIFEST))
    (ROOT/'source_manifest.json').write_text(json.dumps({'sources':FILES,'date':'2026-12-04','checkpoint_hashes':'Recorded hashes from original evaluation, not rehashed in this build.'},ensure_ascii=False,indent=2))
    print(ROOT/(NAME+'.pptx'))


if __name__=='__main__':build()

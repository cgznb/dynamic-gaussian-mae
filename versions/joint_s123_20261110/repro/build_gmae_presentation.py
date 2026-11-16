#!/usr/bin/env python3
"""Build an editable Chinese research presentation from verified GMAE artifacts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
EXP = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105')
EVAL = EXP / 'comparison_matched_50ep_20261106'
OUT = EXP / 'presentation_20261106'
FONT = 'Droid Sans Fallback'
C = dict(navy='14263D', text='24364B', blue='2463EB', orange='F08B36',
         gray='62748A', pale='F3F6FA', white='FFFFFF', line='DCE4ED',
         teal='147D83', red='BA4B49', bluep='EAF0FF', orangep='FFF2E6')


def rgb(value):
    return RGBColor.from_string(C.get(value, value))


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = Inches(13.333333), Inches(7.5)
        self.p.core_properties.title = 'Gaussian MAE：固定数量与动态高斯生成的系统比较'
        self.p.core_properties.subject = 'CelebA reconstruction; intensity-based variable-cardinality generation'
        self.p.core_properties.author = 'GMAE Research'
        self.p.core_properties.keywords = 'GMAE,CelebA,Poisson,dynamic query,20261106'
        self.inventory = []
        self.boxes = []

    def rect(self, s, x, y, w, h, color='white', line=None, radius=False):
        shape = s.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else
            MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid(); shape.fill.fore_color.rgb = rgb(color)
        if line:
            shape.line.color.rgb = rgb(line); shape.line.width = Pt(.7)
        else:
            shape.line.fill.background()
        return shape

    def text(self, s, x, y, w, h, content, size=20, color='text', bold=False,
             align=None, margin=0, valign=MSO_ANCHOR.TOP):
        shape = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = shape.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(margin)
        tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = valign
        for i, line in enumerate(content.split('\n')):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = line
            p.space_after = Pt(5)
            p.line_spacing = 1.13
            if align is not None:
                p.alignment = align
            for run in p.runs:
                run.font.name = FONT; run.font.size = Pt(size)
                run.font.bold = bold; run.font.color.rgb = rgb(color)
                pr = run._r.get_or_add_rPr()
                for tag in ('a:ea', 'a:cs'):
                    child = OxmlElement(tag); child.set('typeface', FONT); pr.append(child)
        self.boxes.append(dict(slide=len(self.p.slides), text=content, x=x, y=y,
                               w=w, h=h, size=size))
        return shape

    def picture(self, s, path, x, y, w, h):
        path = Path(path)
        iw, ih = Image.open(path).size
        scale = min(w / iw, h / ih)
        ww, hh = iw * scale, ih * scale
        s.shapes.add_picture(str(path), Inches(x + (w-ww)/2), Inches(y + (h-hh)/2),
                             width=Inches(ww), height=Inches(hh))

    def slide(self, title, chapter='研究汇报', subtitle='', source='', notes=''):
        s = self.p.slides.add_slide(self.p.slide_layouts[6])
        s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb('white')
        self.rect(s, 0, 0, 13.334, .07, 'blue')
        self.text(s, .55, .24, 11.8, .24, f'GMAE  /  {chapter}', 10, 'blue', True)
        self.text(s, .55, .66, 12.15, .62, title, 29, 'navy', True)
        if subtitle:
            self.text(s, .57, 1.25, 12.1, .38, subtitle, 13, 'gray')
        self.rect(s, .55, 7.03, 12.22, .012, 'line')
        self.text(s, .57, 7.13, 10.8, .22, source or '阶段性探索 · CelebA · 2026-11-06', 8.1, 'gray')
        self.text(s, 11.95, 7.10, .8, .28, f'{len(self.p.slides):02d}', 11, 'gray',
                  align=PP_ALIGN.RIGHT)
        s.notes_slide.notes_text_frame.text = notes
        self.inventory.append(dict(number=len(self.p.slides), title=title, chapter=chapter,
                                   source=source, notes=notes))
        return s

    def card(self, s, x, y, w, h, title, body, accent='blue', body_size=18):
        self.rect(s, x, y, w, h, 'pale', radius=True)
        self.rect(s, x, y, .055, h, accent)
        if h < 1.55:
            self.text(s, x+.2, y+.1, w-.4, .32, title, 16, accent, True)
            self.text(s, x+.2, y+.49, w-.4, h-.54, body, min(body_size,18))
        else:
            self.text(s, x+.22, y+.18, w-.42, .5, title, 21, accent, True)
            self.text(s, x+.22, y+.88, w-.42, h-1.0, body, body_size)

    def metric(self, s, x, y, w, value, label, detail, color='blue'):
        self.rect(s, x, y, w, 2.0, 'bluep' if color == 'blue' else 'orangep', radius=True)
        self.text(s, x+.2, y+.15, w-.4, .65, value, 36, color, True)
        self.text(s, x+.2, y+.93, w-.4, .38, label, 19, 'navy', True)
        self.text(s, x+.2, y+1.43, w-.4, .42, detail, 12.5, 'gray')

    def table(self, s, x, y, widths, rows, row_h=.57, size=16):
        for r, row in enumerate(rows):
            xx = x
            for c, (width, value) in enumerate(zip(widths, row)):
                fill = 'navy' if r == 0 else ('pale' if r % 2 else 'white')
                self.rect(s, xx, y+r*row_h, width, row_h-.015, fill)
                self.text(s, xx+.13, y+r*row_h+.12, width-.24, row_h-.16,
                          str(value), size, 'white' if r == 0 else 'text', r == 0 or c == 0)
                xx += width

    def arrow(self, s, x, y, w=.32, h=.22, color='gray'):
        shape = s.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW, Inches(x), Inches(y),
                                   Inches(w), Inches(h))
        shape.fill.solid(); shape.fill.fore_color.rgb = rgb(color); shape.line.fill.background()

    def flow(self, s, items, y=2.1, color='blue'):
        n = len(items); gap=.35; total=12.15; w=(total-(n-1)*gap)/n
        for i, (label, desc) in enumerate(items):
            x=.57+i*(w+gap)
            self.rect(s, x, y, w, .95, 'bluep' if color == 'blue' else 'orangep', radius=True)
            self.text(s, x+.1, y+.19, w-.2, .6, label, 17, color, True, PP_ALIGN.CENTER)
            self.text(s, x+.04, y+1.17, w-.08, 1.45, desc, 15.5, 'gray', align=PP_ALIGN.CENTER)
            if i<n-1:self.arrow(s,x+w+.06,y+.36,.23,.2)

    def figure(self, title, filename, subtitle='', side=None, source='[S4] 统一评估：256张，同图片、同掩码', notes=''):
        s=self.slide(title,'结果与解释',subtitle,source,notes)
        path=OUT/'assets_results'/filename
        if side:
            self.picture(s,path,.55,1.65,9.3,5.15)
            self.card(s,10.0,1.82,2.76,4.75,side[0],side[1],accent='orange',body_size=17)
        else:
            self.picture(s,path,.55,1.65,12.2,5.15)
        return s


def build():
    a=json.loads((EVAL/'last/summary.json').read_text())
    b=json.loads((EVAL/'best/summary.json').read_text())
    bench=json.loads((OUT/'benchmark/benchmark.json').read_text())
    d=Deck()
    # 01: cover. Native text/shapes remain editable; result panels are images.
    s=d.slide('','研究汇报',source='本地第三方固定基线与动态生成改进 · 2026-11-06',notes=
        '本汇报回答三个问题：原版如何通过固定Query预测Gaussian；改进如何用强度和共享网络实现可变数量；当前模型在质量、数量和实际计算开销方面表现怎样。全文的原版指本地第三方仓库基线，论文正式ImageNet设置将另行区分。')
    d.rect(s,0,.07,6.65,6.96,'navy')
    d.text(s,.6,.5,5.6,.55,'GAUSSIAN MASKED AUTOENCODERS',16,'white',True)
    d.text(s,.6,1.35,5.65,1.65,'从固定 512\n到动态高斯集合',38,'white',True)
    d.text(s,.63,3.52,5.5,.65,'强度图 × 条件 Poisson × 共享 Query',19,'white')
    d.text(s,.63,4.61,5.3,1.25,'机制、数学与训练\n统一评估与实际开销\n边界、失败原因假设与下一步',19,'white')
    d.picture(s,OUT/'assets_results/reconstruction_first2.png',6.92,1.2,6.1,4.6)
    d.text(s,7.12,6.0,5.45,.55,'固定前两张验证图 · 实际重建输出',15,'gray')
    d.inventory[-1]['title']='从固定512到动态高斯集合'

    # 02
    s=d.slide('当前结论：数量自由度已经实现，质量与效率仍需改进','研究结论',
        '以下质量数字均来自新配对评估；不混用旧训练日志的验证数字。',source='[S4] last/summary.json；[S5] benchmark.json',notes=
        '当前动态模型确实生成不同数量的Gaussian，最后一轮平均399.4个，相对512减少约22%。但是同图片同掩码的平均MSE增加16.06%，模型总参数增加2.30%。额外推理测试也没有观察到加速。因而本阶段成功的是实现并验证机制，而不是已经证明重建质量或工程效率更好。')
    d.metric(s,.58,1.93,3.9,'−22.0%','平均高斯数量','512 → 399.4 / 图','orange')
    d.metric(s,4.72,1.93,3.9,'+16.1%','全图重建 MSE','0.007334 → 0.008512','orange')
    d.metric(s,8.86,1.93,3.9,'+2.30%','模型总参数','24.193M → 24.750M','blue')
    d.card(s,.58,4.35,12.18,2.18,'判断依据',
        '动态版：last 51/256 张优于原版；best 82/256 张优于原版。\n采用验证最优权重后，MSE差距缩小至 +10.35%；共享GPU短测中仍未加速。',body_size=19)

    # 03
    s=d.slide('先分清三个对象：论文、仓库基线、本次改进','实验定位',
        '前文“原版”指本地固定512高斯基线；不能等同于论文完整复现。',source='[S1] 论文§3.2、§4.1、Table 5；[S2] README、模型与runner',notes=
        '论文正式预训练数据是ImageNet-1k，编码器是ViT-Base，训练400轮、batch4096，损失在遮挡像素上计算。当前起点是darshanmakwana412/gaussian-mae第三方仓库，它展示CelebA重建。我们修复和增强训练基础设施后保留其小模型与全图MSE，并在独立变体里实现动态数量。ImageNet-1k与CelebA独立，CelebA不是其官方子集。')
    d.table(s,.57,1.85,[2.1,3.3,3.3,3.45],[
        ['对象','论文正式设置','本地原版基线','本次动态改进'],
        ['数据','ImageNet-1k','CelebA','相同 CelebA'],
        ['编码器','ViT-Base','6层 / 384维','兼容原版主干'],
        ['数量 / Query','512 / 可学习bank','512 / 可学习bank','0–1024 / 共享MLP'],
        ['训练','400轮 / batch4096','累计50轮 / batch32','自身50轮 / batch32'],
        ['主要损失','遮挡区域 MSE','全图 RGB MSE','全图MSE + 数量学习'],
        ['证据范围','表征与空间理解','人脸重建基线','可变集合生成探索'],
    ],row_h=.62,size=15.2)

    # 04
    s=d.slide('为何先用 CelebA：让重建链路和改进机制可检查','数据与任务',
        '仓库已有CelebA示例；先验证端到端训练，再考虑正式ImageNet复现。',source='[S2] README:7；[S3] data manifest；[S4] validation_names_sha256',notes=
        'CelebA包含对齐人脸，主体结构较一致，方便检查轮廓、五官、发丝和背景是否重建。当前采用官方训练划分162770张，验证划分19867张中的排序前256张用于固定监测，19962张测试图未使用。图像中心裁剪208×176，patch8，总572个patch，遮挡429个、可见143个。结果只能说明这个人脸任务上的当前表现。')
    d.metric(s,.58,1.94,3.9,'162,770','训练图像','官方训练划分','blue')
    d.metric(s,4.72,1.94,3.9,'256','固定验证图像','来自官方19,867张验证集','blue')
    d.metric(s,8.86,1.94,3.9,'0','测试集使用量','19,962张测试图未参与','orange')
    d.card(s,.58,4.3,5.95,2.18,'输入与遮挡','208×176 RGB · patch 8×8\n572 patches → 429遮挡 + 143可见',body_size=19)
    d.card(s,6.8,4.3,5.95,2.18,'当前任务的边界','对齐人脸有助于快速验证\n不能替代ImageNet分类与空间泛化评估',accent='orange',body_size=19)

    # 05
    s=d.slide('原版：用固定的512个Query预测一组Gaussian','原版方法',source='[S2] src/gmae.py:163–274',notes=
        '图像切成572个patch后随机保留143个。编码器加上CLS总计处理144个token，映射到384维。送入decoder前去掉CLS，给143个可见特征加位置嵌入，并拼接512个共享于所有图像的可学习Query，得到655个decoder token。decoder输出中只取512个Query位置，经同一个线性head生成14维Gaussian属性。可微渲染后用全图RGB MSE训练。')
    d.flow(s,[('图像与遮挡','572个patch\n保留143个'),('Encoder','6层 / 384维\n加入CLS'),('固定Query','512×384\n可学习参数'),('Decoder','143+512\n共655 token'),('共享Head','512×14\n每图一组属性'),('Splatting','固定正交相机\n重建RGB')],y=2.05)
    d.card(s,.6,5.14,12.1,1.42,'训练目标',
        'L_RGB = mean[(渲染图 − 原图)²]，对全图像素、RGB通道和batch取均值。',body_size=20)

    # 06
    s=d.slide('每个Gaussian输出14维，图像通过可微渲染产生','原版方法',
        '两种方案共用Gaussian属性定义与渲染后端。',source='[S2] decode_gaussian_params；rasterize；[S1] §3.1–3.2',notes=
        'Gaussian属性包括中心3维、尺度3维、旋转四元数4维、RGB3维以及不透明度1维。原版用tanh限制中心，sigmoid限制尺度、颜色和不透明度，旋转做归一化。两种本地模型均使用gsplat FP32正交相机，焦距150，白背景。二维RGB监督下的z只是用于排序和裁剪的潜在坐标，不能解释为可识别的真实物理深度。')
    d.table(s,.6,1.85,[2.1,1.0,4.0,5.0],[
        ['属性','维度','约束','含义'],['中心 p','3','tanh；动态xy另有锚点限制','Gaussian的位置'],
        ['尺度 s','3','0.15 × sigmoid(s)','Gaussian覆盖范围'],['旋转 q','4','四元数归一化','Gaussian方向'],
        ['颜色 c','3','sigmoid','RGB颜色'],['不透明度 α','1','sigmoid','参与像素混合的权重'],
    ],row_h=.58,size=16)
    d.card(s,.6,5.65,12.1,1.05,'几何解释',
        '本地相机为正交投影；预测z不等于已恢复真实三维深度。',accent='orange',body_size=18)

    # 07
    s=d.slide('固定的是数量与Query参数，位置本来就会随图像改变','原版方法',
        '避免把改进描述为“首次实现空间自适应”。',source='[S2] gaussian_tokens、to_gaussians、decode_gaussian_params',notes=
        'Query bank中的512个向量是网络参数，对不同图片复用。但它们通过self-attention读取图像特征，输出的Gaussian中心、尺度、颜色都会随输入变化。因此原版已有空间自适应能力。它的约束是每张图都产生512个输出slot，以及每个slot拥有独立存储的Query参数。改进要放开的是数量和Query来源，而不是首次让位置跟随内容。')
    d.card(s,.6,1.95,5.93,3.9,'固定部分','K = 512\nQuery bank：512×384\n共196,608个Query参数\n所有图片使用相同输出slot数',body_size=22)
    d.card(s,6.8,1.95,5.93,3.9,'随输入变化的部分','中心位置、尺度、旋转\n颜色与不透明度\n空间密度和覆盖范围\n均由图像条件预测',accent='orange',body_size=22)
    d.text(s,.65,6.16,12.0,.5,'研究问题：能否让每张图片自己决定K，并由共享函数构造所需Query？',22,'navy',True)

    # 08
    s=d.slide('动态版：先决定在哪里生成多少，再构造Query','改进方法',source='[S2] src/intensity_gmae.py:113–300',notes=
        '改进保留兼容的Encoder、Decoder和Gaussian head。首先只使用可见patch的编码构建局部特征场和全局特征。强度head在8×8网格上输出积分生成率，条件Poisson决定总数并将数量分配到单元。随后根据生成位置采样局部视觉特征，连同傅里叶位置编码和全局特征输入共享MLP，动态生成K个Query。它们与可见特征共同经过decoder，最后渲染。')
    d.flow(s,[('可见编码','局部场 F\n全局特征 z'),('强度Head','8×8 rates\nλ_j > 0'),('数量与位置','条件Poisson\n0 ≤ K ≤ 1024'),('共享Query','F(p), γ(p), z\nMLP → q_i'),('Decoder','可见token +\n动态Query'),('共享Head','属性预测\nSplatting')],y=2.0,color='orange')
    d.card(s,.6,5.12,12.1,1.48,'新增的自由度','不同图片可以生成不同K；新增Gaussian无需新增独立Query参数。',accent='orange',body_size=21)

    # 09
    s=d.slide('强度图λ：每个单元的预期生成率，不是RGB或透明度','改进方法',
        '当前实现使用8×8离散积分单元；单元内位置连续。',source='[S2] predict_intensity；_visible_feature_field；_sample_field',notes=
        '理论上连续强度lambda(u,v)的积分给出区域内点的期望数。当前实现近似为8×8积分单元lambda_j，不能将每个单元的lambda直接当作连续每像素密度。局部特征由可见patch特征和可见支持做归一化平滑得到，无支持区域使用全局特征；不会读取被遮挡目标像素。每个单元用共享MLP加Softplus给出正率。采样位置是锚点，之后高斯中心还会做有限残差调整。')
    d.card(s,.6,1.9,7.2,2.1,'数学含义','λ_j ≈ ∫单元j λ(u,v) du dv\nλ_j = Softplus[MLP(F_j, γ(p_j), z_global)]',accent='orange',body_size=22)
    d.card(s,8.05,1.9,4.65,2.1,'特征输入','局部384 + 全局384\n位置编码18 → 共786维',body_size=20)
    d.card(s,.6,4.35,5.92,2.2,'信息来源','仅由可见patch编码形成局部特征场\n无被遮挡目标内容泄漏',body_size=19)
    d.card(s,6.8,4.35,5.92,2.2,'解释边界','λ预测的是锚点生成率\n不能直接当最终中心密度图',accent='orange',body_size=19)

    # 10
    s=d.slide('数量分布：使用精确条件Poisson约束总量上限','改进方法',source='[S2] bounded_poisson_statistics；sample_counts；资源上限C=1024',notes=
        '无上限时，各区域独立Poisson的总和服从Poisson，总期望为Lambda=sum lambda。为控制资源，本实现对总数K≤1024进行条件化，而不是采样后简单截断。先从0到C的正规化概率采样总数，再以lambda_j/Lambda做多项式单元分配。条件化以后单元数量不再独立，真实E[K]由分布计算，不能继续把Lambda称为真实期望。只有远离上限时两者近似一致。')
    d.card(s,.6,1.9,7.35,2.35,'带上限的精确分布',
        'Λ = Σ_j λ_j，C = 1024\nP(K=k | K≤C) ∝ Λ^k / k!，k=0,…,C\n给定K：N ~ Multinomial(K, λ/Λ)',accent='orange',body_size=22)
    d.card(s,8.2,1.9,4.5,2.35,'真实期望','E_C[K] = Σ_k k·P_C(k)\n通常不严格等于 Λ\n允许K=0，输出白背景',body_size=20)
    d.card(s,.6,4.65,12.1,1.83,'为何不是“采样后裁掉超额”',
        '条件化分布有明确归一化常数和精确log-prob；数量损失与REINFORCE据此求梯度。',body_size=20)

    # 11
    s=d.slide('共享动态Query：数量变化时，网络参数量不会随K增加','改进方法',source='[S2] fourier_encode；dynamic_query；forward',notes=
        '对每个生成位置p_i，从可见特征场采样F(p_i)，拼接18维傅里叶位置编码与384维全局特征，输入一个共享MLP。该MLP为786→384→384并带LayerNorm。无论本次K为300还是700，所用权重相同。强度head是另一个786→384→1的共享MLP。注意“参数不随K增加”不代表改进后的总参数比基线少；本次删除196608个bank参数，却新增753409个MLP参数，因此净增556801。')
    d.text(s,.8,1.9,11.8,.8,'q_i = f_query [ F(p_i), γ(p_i), z_global ]',29,'orange',True,PP_ALIGN.CENTER)
    d.flow(s,[('局部特征','F(p_i)\n384维'),('位置编码','γ(p_i)\n18维'),('全局上下文','z_global\n384维'),('共享MLP','786→384→384\n+ LayerNorm'),('动态Query','q_i ∈ R^384\n重复应用K次')],y=3.1,color='orange')
    d.text(s,.8,6.15,11.8,.5,'K变化的是激活与计算规模；MLP权重仍共享。',22,'navy',True,PP_ALIGN.CENTER)

    # 12
    s=d.slide('如何训练离散数量：直接梯度 + REINFORCE + 数量成本','训练原理',source='[S2] repro/train_intensity_celeba.py:48–75；count_cost=0.001',notes=
        '渲染和连续Gaussian属性使用普通反向传播。采样数量及位置索引是离散的，重建误差不能直接穿过它们，因此对数量分布加入score-function估计。最小化目标时，REINFORCE代理为正号：(停止梯度的误差减baseline)乘log概率。batch大于1使用其它图像reward的leave-one-out均值，避免baseline依赖该样本自己的采样。batch为1才用之前的EMA。额外数量成本是0.001乘真实E[K]/512。训练代理值可能为负，但验证始终只看RGB MSE。')
    d.card(s,.6,1.88,12.1,1.77,'训练代理目标',
        'L = mean(ℓ_RGB) + mean[(sg(ℓ_RGB) − sg(b)) · log P(N | λ)]\n      + 0.001 × mean(E_C[K]) / 512',accent='orange',body_size=20)
    d.card(s,.6,4.03,3.85,2.55,'直接梯度','渲染 → Gaussian属性\n→ Decoder / Query / 主干',body_size=18)
    d.card(s,4.75,4.03,3.85,2.55,'概率梯度','REINFORCE估计数量决策\nbatch>1：LOO baseline',accent='orange',body_size=18)
    d.card(s,8.9,4.03,3.8,2.55,'数量成本','鼓励更小预期K\n不会硬性保证质量与速度',body_size=18)

    # 13
    s=d.slide('训练用随机采样，验证与推理用确定性分配','训练与推理',source='[S2] sample_counts；largest_remainder_counts；_positions_from_counts',notes=
        '训练中，总数按精确条件分布采样，单元分配和单元内位置也含随机性。推理不再随机抽数量，先将真实条件期望四舍五入，再按lambda权重用最大余数法分配各单元整数数量，单元内使用固定位置序列。这样重复相同可见输入可复现。Gaussian最终xy在锚点附近加半单元范围的有界残差，并截到图像内。当前评估统一使用这一确定性模式；输入mask仍随机但已对两模型逐图固定。')
    d.table(s,.6,1.9,[2.0,5.0,5.1],[['环节','训练','验证 / 推理'],
        ['总数 K','从条件Poisson采样','round(E_C[K])'],
        ['区域数量','Multinomial分配','按权重做最大余数整数分配'],
        ['锚点位置','单元内均匀随机位置','单元内固定位置序列'],
        ['Query','共享MLP构造','同一共享MLP'],
        ['Gaussian中心','锚点 + 有界xy残差','相同位置参数化'],
        ['随机性','数量 / 位置 / 输入mask','数量确定；本次mask固定'],
    ],row_h=.63,size=16)

    # 14
    s=d.slide('改动清单：哪些增加自由度，哪些保持一致','方案对照',source='[S2] 两份模型与runner；[S3] config与lineage',notes=
        '两模型共享输入几何、mask比例、兼容的encoder/decoder/Gaussian head结构、gsplat渲染后端及全图MSE。变体新增强度预测、离散数量模型、共享动态Query、有界锚点位置以及padding mask，并增加概率梯度和数量成本。因而当前差异是多个模块组成的整体方案，不能说仅改变一个Gaussian数量超参数。训练初始化也不同，后面单独说明。')
    d.table(s,.6,1.85,[2.3,4.85,4.95],[['维度','固定基线','动态方案'],
        ['数量','每张图512','每图可变，范围0–1024'],
        ['Query来源','独立可学习bank','局部+位置+全局，共享MLP'],
        ['位置参数化','直接预测中心','采样锚点 + 有界xy残差'],
        ['Decoder处理','固定655 tokens','143+批内K_max，key padding mask'],
        ['优化目标','全图RGB MSE','RGB + score-function + count cost'],
        ['共用部分','输入 / 主干规格 / 属性head','相同渲染后端与RGB评估目标'],
    ],row_h=.63,size=15.8)

    # 15
    s=d.slide('张量流与padding：K减少不等于整网计算同比减少','实现细节',source='[S2] _decode_with_padding_mask；[S4] batch8 counts',notes=
        '输入B×3×208×176转换为B×572×192的patch。75%遮挡后143个可见token，加CLS后encoder为B×144×384；decoder去CLS。原版decoder长度655。动态样本各自数量不同，但本实现dense attention按batch内最大数量补齐；无效key被mask，仍会分配和计算相应dense矩阵。因此真实计算规模不能由平均K直接替代。当前batch8的注意力二次项代理约为原版77.38%，而非按理想逐图计算得到68.80%。')
    d.table(s,.6,1.85,[3.1,4.5,4.5],[['张量 / 环节','固定基线','动态方案'],
        ['输入','B×3×208×176','相同'],['Patch embedding','B×572×384','相同'],
        ['Encoder输入（含CLS）','B×144×384','相同'],['Decoder长度','143 + 512 = 655','143 + K_max(batch)'],
        ['Gaussian输出','B×512×14','B×K_max×14 + 有效mask'],
    ],row_h=.58,size=16)
    d.card(s,.6,5.62,12.1,1.03,'复杂度口径','Dense attention二次项约为 B×(143+K_max)²；这不是完整FLOPs或端到端延迟。',accent='orange',body_size=18)

    # 16
    s=d.slide('训练谱系：当前两组不是相同初始化的严格消融','实验设计',source='[S3] baseline continuation与dynamic lineage.json',notes=
        '基线先完成2轮后严格续训到累计50轮，保留优化器和随机状态。动态模型先继承这份2轮基线中兼容的主干、decoder和属性head权重，Query和强度模块新初始化，并以新优化器、随机状态和step0开始自己的50轮。自身2轮pilot后再严格续训48轮。因此动态模型继承了额外2轮的兼容权重训练暴露。公平的评估mask并不能抹平训练经历差别。')
    d.card(s,.6,1.9,3.4,1.5,'共同父模型','原版完成2轮\n兼容权重作为分叉起点',body_size=19)
    d.arrow(s,4.18,2.45,.5,.3)
    d.card(s,4.9,1.9,7.8,1.5,'原版后续','恢复模型 + optimizer + RNG → 再48轮 → 累计50轮',body_size=19)
    d.arrow(s,4.18,4.45,.5,.3,'orange')
    d.card(s,4.9,3.9,7.8,1.85,'动态后续','继承兼容权重；新Query / 强度Head / optimizer / RNG\n自身2轮pilot + 严格续训48轮 → 自身50轮',accent='orange',body_size=19)
    d.text(s,.65,6.1,12,.52,'因此：可比较当前模型效果，但不能把差异单独归因于某一个结构改动。',21,'red',True)

    # 17
    s=d.slide('本地训练配方与论文配方的关键差别','训练配置',source='[S1] §4.1 / Table5；[S3] baseline与dynamic config',notes=
        '本地两个模型都使用seed44、batch32、BF16、AdamW和固定学习率1e-4，betas为0.9与0.999，weight decay为0.01。论文预训练使用ImageNet-1k、ViT-Base、batch4096、400轮、betas0.9与0.95、weight decay0.05、warmup20加cosine。论文只说明warmup20，没有给出起始学习率、线性形式或batch缩放公式，正式复现时应记录这些实现选择。不能将已结束的50轮训练描述成采用论文调度。')
    d.table(s,.6,1.86,[2.75,4.7,4.65],[['项目','论文预训练','本地两方案'],
        ['总轮数 / batch','400 / 4096','50 / 32'],['优化器','AdamW','AdamW'],
        ['betas / weight decay','(0.9,0.95) / 0.05','(0.9,0.999) / 0.01'],
        ['学习率','base 1e-4；warmup20+cosine','固定1e-4'],
        ['损失区域','只在遮挡像素','全图像素'],
        ['动态特有项','无本次强度数量机制','REINFORCE + 0.001·E[K]/512'],
    ],row_h=.62,size=16)

    # 18
    s=d.slide('统一评估：同图片、同掩码、同精度，分开比较last与best','评估协议',source='[S4] compare_50ep_visuals.py；两份summary.json及mask SHA256',notes=
        '选官方验证集排序前256张，batch8，BF16，模型eval，动态数量确定性分配。每个batch在两模型前向前分别重置seed1044+batch_index，并断言每张图的mask完全相同；last与best的整份mask哈希也一致。主指标为FP32渲染结果的逐图RGB全图MSE均值，同时记录遮挡MSE和逐图PSNR均值。last对last和各自validation-selected best对best分开报告，best选择使用同一验证子集，所以不是独立测试结果。')
    d.card(s,.6,1.9,5.95,2.05,'输入条件一致','相同256张 · 相同75%遮挡\nbatch8 · BF16 · eval模式\n逐图mask一致性断言',body_size=18)
    d.card(s,6.8,1.9,5.95,2.05,'输出与指标一致','动态count_mode = deterministic\nFP32输出计算主指标\nFP16缓存仅供可视化',accent='orange',body_size=18)
    d.card(s,.6,4.3,12.15,2.25,'两种检查点口径','最终：双方step254350 / 50轮。\n最优：原版step254350；动态step244600 / 自身约48.08轮。\n本次batch8掩码协议与旧runner不同，变化幅度只用新配对数值计算。',body_size=19)

    # 19
    s=d.slide('统一定量结果：last与best分别报告','主要结果',
        'MSE越低越好；PSNR越高越好。best由同一验证子集选择，非独立测试结果。',
        source='[S4] last/summary.json；best/summary.json',notes=
        '原版last与best均在step254350，其新配对MSE为0.00733422。动态last的MSE为0.00851196，平均399.41个Gaussian；动态best在step244600，MSE为0.00809296，平均441.49个Gaussian。动态best比自身last更好，但平均误差仍高于原版。采用更多Gaussian的best优于last只是当前检查点间的相关现象，不能据此证明单独增加数量会带来收益。')
    d.table(s,.57,1.85,[3.25,2.85,3.0,3.05],[
        ['指标','原版 last / best','动态 last','动态 best'],
        ['全图MSE ↓','0.00733422','0.00851196','0.00809296'],
        ['相对原版MSE','基线','+16.06%','+10.35%'],
        ['遮挡区域MSE ↓','0.00813269','0.00934535','0.00893580'],
        ['逐图PSNR均值 ↑','21.747 dB','21.133 dB','21.333 dB'],
        ['平均Gaussian数','512','399.41','441.49'],
        ['数量范围','512','301–458','407–495'],
        ['动态优于原版图数','—','51 / 256','82 / 256'],
    ],row_h=.57,size=15.7)

    # 20
    d.figure('质量与数量：数量减少伴随平均重建误差增加',
        'quality_count_comparison.png',
        subtitle='同图同掩码评估；三者的MSE、PSNR与数量同时展示。',notes=
        '这三组柱状图用来避免只展示数量下降而忽略误差。原版在主指标MSE和PSNR上都更好，动态模型则生成更少Gaussian。当前无法说存在更优的质量—效率折中：参数和实测开销也需要一起检查。这里best和last均保留，没有只选择更好的一组隐藏最终状态。')

    # 21
    d.figure('遮挡区域与逐图胜率：多数图片仍由原版占优',
        'masked_mse_and_winrate.png',
        subtitle='全图MSE是主指标；遮挡MSE作为补充，防止只看可见区域。',notes=
        '原版遮挡MSE约0.008133，动态last约0.009345，动态best约0.008936，结论与全图一致。动态last有51张优于原版，占19.92%，best有82张，占32.03%。这些比例描述固定256张验证图上的配对胜率，不是跨种子的成功概率，也没有被解释为统计显著性。')

    # 22
    d.figure('逐图配对：收益存在，但误差增加的图片更多',
        'paired_mse_scatter.png',
        subtitle='每个点为同一图片；虚线下方表示动态版MSE更低。',
        side=('最后一轮', '动态更好\n51 / 256张\n\n原版更好\n205 / 256张\n\n保留所有样本'),notes=
        '横轴是原版MSE，纵轴是动态MSE。散点大多位于身份线之上，说明动态版在较多图片上误差更大。但也存在位于线下的真实收益例子。不能把动态方案概括为所有图片都更差。颜色表示动态Gaussian数量，其与误差的关系受到图像难度和模型内容影响，不能当数量的因果效应。')

    # 23
    d.figure('可变数量已经生效：同一网络输出不同规模的集合',
        'gaussian_count_distribution.png',
        subtitle='last：301–458，均值399.41；best：407–495，均值441.49。',notes=
        '原版对所有图像都生成512个Gaussian，动态版在同一验证集上产生不同数量。last平均比512少21.99%，best平均少13.77%。这些是确定性验证数量，不是训练时Poisson采样的直方图，也不证明数量已与每张图的真实复杂度最优匹配。当前仍需验证强度是否能稳定将有限预算分配到有价值的区域。')

    # 24
    d.figure('重建实例1：固定验证集前两张，双方各有优劣',
        'reconstruction_first2.png',subtitle='原图 / 同一遮挡输入 / 固定基线 / 动态方案。未按结果选图。',
        side=('观察', '第1张\n动态MSE更低\n0.00405 vs 0.00518\n\n第2张\n原版MSE更低\n0.00900 vs 0.01056'),notes=
        '这里固定展示162771和162772，不按好坏挑选。第一张动态生成384个Gaussian而MSE更低，第二张动态生成428个而MSE更高。两种模型都能恢复主体形状与颜色，但发丝、胡须和高频边界仍明显平滑。主观细节和RGB MSE不必完全一致，因此同时保留数值与图像。')

    # 25
    d.figure('重建实例2：部分样本误差增加，细节仍待改善',
        'reconstruction_next2.png',subtitle='固定第3、4张图片；此页展示最终权重。',
        side=('观察', '第3张\n差距较小\n0.00457 vs 0.00464\n\n第4张\n动态误差更大\n0.00414 vs 0.00645'),notes=
        '第三张两者MSE非常接近，第四张最终动态权重明显更差。不能仅根据这两张图把失败归因于数量减少，因为Query构造、xy参数化、训练噪声和参数状态也同时变化。后面会展示同一第四张在动态best检查点上反而比原版更好的情况，说明训练状态的选择也重要。')

    # 26
    d.figure('细节放大：共同的瓶颈仍是纹理与精细结构',
        'zoom_first2.png',subtitle='固定前两张的相同中心裁剪：x=[40,136)，y=[60,156)。仅放大显示。',
        side=('阅读方式', '两方案都保留\n大致五官结构\n\n发丝与细纹\n仍然平滑\n\n细节印象需结合\n全图和配对指标'),notes=
        '放大范围在两模型及原图中完全相同，不做超分、不重绘、不后处理。可以检查眼睛边缘、鼻口结构和局部纹理，两种模型都有细节不足。这里不能把视觉上更锐利等同于总体重建误差更低，也不能凭两张样本推断整个数据集。共享色标误差热图作为资产error_first2.png另附。')

    # 27
    d.figure('空间行为：强度与中心分布随图片改变',
        'spatial_first2.png',subtitle='强度图是8×8单元的积分生成率；两种中心叠图均来自实际预测。',
        side=('解释边界', 'λ描述锚点生成\n\n最终xy还会偏移\n\n点不表示尺度\n或不透明度\n\n原版中心也自适应'),notes=
        '热图显示本地强度MLP输出的积分生成率，共享绝对色标。橙色点是动态方案最终Gaussian中心，蓝色点是原版中心。原版固定的是数量而非空间位置，所以不能把所有空间自适应都归功于新方案。当前强度还表现出较平滑的空间偏好；是否真正按复杂度最优分配，需要区域误差和受控实验验证。')

    # 28
    d.figure('同一张图片：动态best明显优于动态last',
        'checkpoint_last_vs_best.png',
        subtitle='固定162774.jpg；best由验证集整体MSE选择，不是为这张图单独挑选。',notes=
        '原版在这张图的MSE约0.00414，动态last约0.00645，动态best约0.00389。它说明最终训练状态不一定是效果最优状态。best选择基于整体256张验证子集，而不是这个单一案例。由于best和last的全部模型权重以及K都不同，不能把改善单独归因于某一个额外Gaussian。')

    # 29
    d.figure('训练过程：后期原版持续领先，动态曲线波动更大',
        'training_validation_mse.png',
        subtitle='历史runner指标，含父run与pilot；掩码协议不同于本次新配对评估。',
        source='[S3] events.jsonl；training_curves/validation_history.csv',notes=
        '曲线已整合原版父run前2轮、动态pilot与续训，不重复同一步日志。动态初始低误差与它继承过2轮兼容权重有关，不能解释成收敛速度的架构优势。后期原版误差更低，动态出现较明显抖动。历史runner曲线用于观察训练动态，正式模型对比仍使用新统一掩码指标。')

    # 30
    d.figure('数量轨迹：生成数量在训练中仍有明显波动',
        'training_gaussian_count.png',
        subtitle='均值与每次验证的最小—最大范围；最终均值约399，而非始终单调下降。',
        source='[S3] validation events中的expected/generated counts',notes=
        '这条轨迹显示验证数量在训练过程中明显波动；其来源及是否代表预算策略不稳定，仍需梯度方差与固定K控制验证。当前只能说模型可预测不同数量，不能说它已找到每张图最优K。数量梯度有限且非零只证明训练信号可达，不证明估计方差低或达到最优。后续应记录梯度与reward方差，并比较固定K控制。')

    # 31
    d.figure('结构规模：高斯更少，参数更多，padding削弱节省',
        'parameters_and_attention_proxy.png',
        subtitle='注意力矩阵规模代理 ≠ 完整FLOPs ≠ 实际速度。',notes=
        '删除Query bank减少196608参数，强度head增加302593，动态Query MLP增加450816，因此净增556801，总量从24.193M变为24.750M。对last模型，理想逐图attention二次项是基线68.80%，实际batch8 padding后为77.38%。只有该二次项约减少22.62%；encoder、MLP、采样和渲染等开销并未按同比例下降。')

    # 32
    s=d.slide('实测开销：当前实现没有把数量缩减转化为加速','推理基准',
        'A100 80GB · BF16 · batch8 · 同8张图同掩码 · 3次热身＋各20次交错测量。',
        source='[S5] benchmark.json；measurements.csv；共享BST负载下的探索性计时',notes=
        '推理基准预载三个模型和同一输入，不计磁盘或模型加载；每次前向同步，用固定mask、确定性数量。原版中位延迟15.55ms每批，动态last21.21ms，best22.23ms，分别增加36.4%与43.0%。临时活跃张量峰值扣除了三个模型共同常驻295.99MiB后分别372.72、407.65、449.99MiB。计时期间另有BST共享GPU，IQR很宽，所以这是探索性测量，不能外推独占速度，也不代表训练时间或训练显存。')
    d.picture(s,OUT/'benchmark/inference_benchmark.png',.55,1.67,12.2,4.55)
    d.text(s,.67,6.34,12.0,.48,'临时张量峰值：372.7 → 407.6 MiB（last）；此数不是nvidia-smi占用或训练显存。',17,'gray')

    # 33
    s=d.slide('为何可能更差或更慢：先区分观察与待验证假设','结果解释',
        '下列机制尚未通过单因素消融或profiler证实。',source='[S2–S5] 实现与观测；候选解释，非因果结论',notes=
        '已观察到的是质量差距、数量波动、总参数增加和共享环境下的推理变慢。解释假设包括score-function方差、数量惩罚与重建之间的权衡、8×8粗网格和有界残差限制表示能力，以及采样/特征采样/逐图循环等新开销。训练随机数量与确定性推理也可能有差异。需要控制训练经历、固定K消融、梯度方差记录和系统profiling后，才能确定主要原因。')
    d.card(s,.6,1.9,3.85,4.6,'学习与目标',
        '观测：MSE更高、K波动\n\n假设：REINFORCE方差\n数量成本压缩表示预算\n随机训练与确定推理差异',accent='orange',body_size=18)
    d.card(s,4.75,1.9,3.85,4.6,'表示能力',
        '观测：局部细节仍平滑\n\n假设：8×8分配较粗\nxy有界残差限制自由度\n共享Query需要更多适配',body_size=18)
    d.card(s,8.9,1.9,3.8,4.6,'实现与计算',
        '观测：未实测加速\n\n假设：动态生成额外开销\npadding与逐图循环\nGPU共享争用增加抖动',accent='orange',body_size=18)

    # 34
    s=d.slide('下一步：先做受控比较，再优化数量与实现','后续实验',
        '以下是建议实验，本次没有额外启动训练。',source='科学审计：下一组预声明控制实验设计',notes=
        '第一步从相同父模型、相同优化器起点策略和相同追加优化步数开始两条分支，固定数据顺序、mask序列、batch和学习率。第二步在动态模型内部保持Query、特征场、位置参数化一致，比较固定总K512与学习总K，减少新增模块的混淆。第三步预声明验证准则，扫count cost并记录完整质量—数量曲线，不用测试集选参数。工程侧按K分桶减少padding，profile并向量化采样与解码，最后在空闲独占GPU复测，再以多个seed验证稳健性。')
    d.table(s,.6,1.9,[1.1,3.1,5.0,2.9],[['阶段','实验','保持一致 / 关键控制','回答的问题'],
        ['01','匹配训练谱系','相同父模型、追加step、数据顺序','整体方案是否有效'],
        ['02','动态模型内固定K控制','Query / xy参数化 / 优化器不变','学习K是否有价值'],
        ['03','数量成本扫参','预声明验证准则；保留全部结果','质量—预算折中'],
        ['04','实现与复测','K分桶、向量化；独占GPU计时','潜在节省能否落地'],
        ['05','多seed与ImageNet','固定选参；对齐论文任务与配方','稳定性与泛化能力'],
    ],row_h=.69,size=15)

    # 35
    s=d.slide('阶段性结论与汇报表述','研究判断',source='[S2–S5] 当前模型与已完成评估',notes=
        '可以对外准确汇报：实现了不依赖固定Gaussian Query bank、带资源上限的图像条件可变基数生成；当前CelebA模型平均减少约22%高斯，但质量、参数量和实测开销未同时改善。不能说已超过论文、已学会真实三维深度、已经证明更高效或数量最优。下一步应将机制自由度转化为受控条件下的质量和效率收益。')
    d.card(s,.6,1.88,12.1,1.87,'已经证实','可变K + 共享动态Query可训练、可推理；数量/位置/质量均有可审计输出。',body_size=21)
    d.card(s,.6,4.05,5.95,2.55,'当前仍落后的方面','最终MSE高16.1%；参数多2.3%\n共享GPU短测中延迟和临时峰值更高',accent='orange',body_size=19)
    d.card(s,6.8,4.05,5.9,2.55,'下一阶段目标','匹配训练经历，做模块控制\n把数量自由度转化为实际收益',body_size=19)

    # 36
    s=d.slide('附录A：条件Poisson的归一化与精确期望','数学附录',
        'C=1024；为可编辑性使用文本公式，代码计算采用logsumexp。',source='[S2] bounded_poisson_statistics；bounded_poisson_log_prob',notes=
        '先定义Z_C(Lambda)=sum从k0到C的Lambda^k/k!，条件化时原始exp(-Lambda)项与条件事件概率中的同一项抵消。给定各单元数量n_j，总数不超过C时，log P等于sum[n_j log lambda_j - log(n_j!)]减log Z_C。真实期望也可以写成Lambda乘Z_{C-1}/Z_C。代码用对数域归一化和概率加权计算，远离上限时近似Lambda，接近上限时会显著不同。')
    d.card(s,.6,1.9,12.1,2.5,'条件联合概率',
        'Z_C(Λ) = Σ_(k=0…C) Λ^k / k!\nlog P(N=n | Σn≤C) = Σ_j[n_j log λ_j − log(n_j!)] − log Z_C(Λ)\nE_C[K] = Λ · Z_(C−1)(Λ) / Z_C(Λ)',accent='orange',body_size=22)
    d.card(s,.6,4.77,12.1,1.8,'与原始提案的关系','无上限：E[K]=Σλ_j。加入资源上限后，必须改用条件分布的真实期望。',body_size=20)

    # 37
    s=d.slide('附录B：如何读损失、PSNR与高斯数量','指标附录',source='[S2] count_objective；[S4] compare_50ep_visuals.py',notes=
        '主MSE先对每图所有像素和通道求均值，再对256张求均值。逐图PSNR均值是mean[-10log10(MSE_i)]，不等于把总体MSE放进对数；本报告明确使用前者。遮挡MSE的分母是3倍遮挡像素数。REINFORCE代理有带符号的log概率项，总训练目标可以为负，这不意味着RGB误差为负。数量是确定性推理K而非所有Gaussian均有效可见或有相同贡献的保证。')
    d.table(s,.6,1.9,[2.6,6.3,3.2],[['指标','定义 / 口径','注意事项'],
        ['全图 MSE','mean_i mean_RGB,pixel[(ŷ_i−y_i)²]','主质量指标'],
        ['平均 PSNR','mean_i[−10 log10(MSE_i)]，range=1','与总体MSE换算不同'],
        ['遮挡 MSE','遮挡区域平方误差 / (3×遮挡像素数)','补充质量指标'],
        ['Gaussian K','deterministic分配后的输出数量','不等于有效不透明点数'],
        ['训练代理 L','RGB + score-function + count cost','可能为负；不用于排名'],
        ['临时峰值','peak allocated − 前向前常驻allocated','推理张量；非训练显存'],
    ],row_h=.62,size=15.5)

    # 38
    s=d.slide('附录C：来源、检查与可复现交付','来源与审计',source='完整路径与SHA256见同目录claims.json、评估与benchmark凭据',notes=
        '论文来源是本地paper目录的2501.03229v1.pdf与OpenReview补充，主方法第4页、Final Model第6页、训练Table5印刷第14页。源码路径为src/gmae.py、src/intensity_gmae.py与两个repro训练runner。比较数据来自comparison_matched_50ep_20261106的last/best summary和per_image.csv。性能数据来自本汇报目录benchmark/benchmark.json及逐次测量CSV。模型source和checkpoint hash经过核验，已完成训练的权重没有被修改。PPT的文字、表格和流程框可编辑，并另附逐页讲稿和详细方法文档。')
    d.card(s,.6,1.86,5.95,3.25,'来源索引',
        'S1 论文主文 + 补充材料 Table5\nS2 两份模型 + 两份训练runner\nS3 manifests / lineage / events\nS4 统一评估 summary + 逐图CSV\nS5 推理benchmark + 逐次测量CSV',body_size=18)
    d.card(s,6.8,1.86,5.9,3.25,'已完成的核验',
        '权重及模型源码 SHA256\n256张逐图mask一致\n指标 / 缓存 / 数量对应一致\n正反样例完整，色标共享\nPPT结构与PDF实际渲染检查',accent='orange',body_size=18)
    d.text(s,.75,5.66,11.9,.85,'交付：可编辑PPT + PDF预览 + 逐页讲稿 + 方法详解\n源图、统计JSON、逐图指标与生成脚本均保留。',22,'navy',True)

    return d


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir',type=Path,default=OUT)
    args=parser.parse_args()
    args.outdir.mkdir(parents=True,exist_ok=True)
    deck=build()
    name='GMAE_原版与动态高斯改进_实验汇报_20261106'
    path=args.outdir/f'{name}.pptx'
    deck.p.save(path)
    (args.outdir/'slide_inventory.json').write_text(json.dumps(deck.inventory,ensure_ascii=False,indent=2)+'\n')
    (args.outdir/'layout_boxes.json').write_text(json.dumps(deck.boxes,ensure_ascii=False,indent=2)+'\n')
    notes=['# GMAE 原版与动态高斯改进：逐页汇报讲稿','',
           '说明：页内文字、表格、流程框与公式为可编辑对象；数据图像是已验证结果的PNG。','']
    for item in deck.inventory:
        notes += [f"## {item['number']:02d} · {item['title']}",'',item['notes'],'',
                  f"依据：{item['source']}",'']
    (args.outdir/'逐页汇报讲稿.md').write_text('\n'.join(notes)+'\n')
    print(json.dumps(dict(pptx=str(path),slides=len(deck.p.slides)),ensure_ascii=False))


if __name__=='__main__':
    main()

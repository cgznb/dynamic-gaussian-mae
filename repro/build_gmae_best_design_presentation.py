#!/usr/bin/env python3
"""Detailed best-only GMAE presentation; consumes immutable evaluation artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from pptx.enum.text import PP_ALIGN

import build_gmae_presentation as base

ROOT = Path(__file__).resolve().parents[1]
EXP = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105')
OUT = EXP / 'presentation_best_design_20261106'
EVAL = EXP / 'comparison_matched_50ep_20261106' / 'best'
NAME = 'GMAE_原版与动态生成方案_设计详解与Best结果对比_20261106'
PROTECTED = ('src/gmae.py', 'src/intensity_gmae.py', 'repro/train_celeba.py',
             'repro/train_intensity_celeba.py', 'train_gmae.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DetailedDeck(base.Deck):
    def __init__(self):
        super().__init__()
        self.p.core_properties.title = 'GMAE原版与动态生成：设计详解及Best结果对比'
        self.p.core_properties.subject = 'Feature fields, conditional Poisson, shared queries, differentiable rendering'
        self.equations = []
        self.used_assets = []

    def slide(self, title, chapter='方法设计', subtitle='', source='', notes=''):
        s = super().slide(title, chapter, subtitle,
                          source or '代码核对：src/gmae.py；src/intensity_gmae.py', notes)
        # Remove historical date only footer in imported helper via explicit source.
        return s

    def formula(self, s, expression, x, y, w, h, label=''):
        folder = OUT / 'assets_equations'
        folder.mkdir(parents=True, exist_ok=True)
        identity = hashlib.sha256(expression.encode()).hexdigest()[:14]
        path = folder / f'eq_{identity}.png'
        if not path.exists():
            plt.rcParams.update({'mathtext.fontset': 'stix', 'font.family': 'DejaVu Sans'})
            fig = plt.figure(figsize=(18, 2), dpi=240)
            fig.patch.set_alpha(0)
            fig.text(.01, .3, '$' + expression + '$', fontsize=36,
                     color='#14263D', va='baseline')
            fig.savefig(path, dpi=240, transparent=True, bbox_inches='tight', pad_inches=.12)
            fig.savefig(path.with_suffix('.svg'), transparent=True, bbox_inches='tight', pad_inches=.12)
            plt.close(fig)
        self.picture(s, path, x, y, w, h)
        self.equations.append(dict(slide=len(self.p.slides), expression=expression,
                                   label=label, png=str(path.relative_to(OUT)),
                                   svg=str(path.with_suffix('.svg').relative_to(OUT))))

    def note(self, s, text, y=6.43, color='gray'):
        self.text(s, .65, y, 12.0, .42, text, 14, color)

    def panels(self, title, left, right, chapter='方法设计', subtitle='', notes='', source=''):
        s = self.slide(title, chapter, subtitle, source, notes)
        self.card(s, .6, 1.9, 5.95, 4.25, left[0], left[1], body_size=20)
        self.card(s, 6.8, 1.9, 5.93, 4.25, right[0], right[1], accent='orange', body_size=20)
        return s

    def image_slide(self, title, asset, subtitle='', notes='', chapter='实验结果', source=''):
        p = OUT / asset
        if not p.exists():
            raise FileNotFoundError(p)
        s = self.slide(title, chapter, subtitle, source, notes)
        self.picture(s, p, .55, 1.72, 12.23, 4.95)
        self.used_assets.append(dict(slide=len(self.p.slides), path=asset, sha256=sha(p)))
        return s


def build():
    summary = json.loads((EVAL / 'summary.json').read_text())
    d = DetailedDeck()

    # 01
    s = d.slide('', '设计详解 / BEST 对比', source='CelebA阶段实验 · 2026-11-06 · 两组均采用各自验证最优权重', notes=
        '本汇报重新组织为机制详解与best对best结果比较。原版指当前第三方仓库的固定512基线。首先理解原版，再逐步解释强度、数量、锚点、共享Query、位置微调及两条梯度路径。结果只使用双方各自验证最优权重。')
    d.rect(s, 0, .07, 6.7, 6.96, 'navy')
    d.text(s, .6, .55, 5.65, .45, 'GAUSSIAN MASKED AUTOENCODERS', 16, 'white', True)
    d.text(s, .6, 1.42, 5.65, 1.8, '从固定 Query\n到动态 Gaussian 生成', 34, 'white', True)
    d.text(s, .65, 3.62, 5.45, 1.5, '原版机制与改进动机\n强度、锚点与可变集合训练\nBest 权重的多维结果比较', 21, 'white')
    d.text(s, .65, 5.76, 5.45, .7, '设计详解 · 数学解释 · 实验审视', 17, 'white')
    d.picture(s, OUT/'assets_results/reconstruction_first2_best.png', 6.95, 1.12, 6.1, 4.95)
    d.text(s, 7.15, 6.2, 5.45, .45, '实际验证图像 · 原版 best / 动态 best', 15, 'gray')
    d.inventory[-1]['title'] = '从固定Query到动态Gaussian生成'

    # 02
    s = d.slide('本次汇报回答三个问题', '汇报路线', notes=
        '第一部分说明固定Query如何产生图像条件Gaussian；第二部分用具体坐标和数字解释动态方案；第三部分以同图同掩码的best配对评估判断效果。讨论设计目的时与已经观察到的收益分开。')
    d.card(s, .6, 1.92, 3.85, 3.95, '原版如何工作', '可见 patch 编码\n固定512个Query\n14维Gaussian属性\n可微渲染与重建', body_size=20)
    d.card(s, 4.75, 1.92, 3.85, 3.95, '改进如何实现', '两套空间网格\n强度与条件Poisson\n锚点与共享Query\n连续梯度与概率梯度', accent='orange', body_size=20)
    d.card(s, 8.9, 1.92, 3.85, 3.95, '实际效果如何', '重建质量与逐图差异\nGaussian数量\n参数、计算代理、推理\n正反例及局限', body_size=20)
    d.note(s, '重点：把“设计想实现什么”“代码怎样实现”“实验实际证明什么”逐一对应。')

    # 03
    s = d.slide('先给结论：可变数量已实现，平均重建质量仍落后', 'BEST 结果概览',
        '以下均为 best 对 best，256张验证图，同图片、同掩码。',
        source='best/summary.json；非独立测试集，非相同初始化的结构消融', notes=
        '动态best平均441.492个Gaussian，减少13.771%；全图MSE从0.00733422变为0.00809296，增加10.345%。动态在82张上更低、原版在174张上更低。当前实现验证了数量自由度，但尚未显示平均重建质量和工程效率的综合优势。')
    d.metric(s, .6, 1.95, 3.85, '−13.77%', '平均 Gaussian 数', '512 → 441.49 / 图', 'orange')
    d.metric(s, 4.75, 1.95, 3.85, '+10.35%', '全图重建 MSE', '0.007334 → 0.008093', 'orange')
    d.metric(s, 8.9, 1.95, 3.85, '82 / 256', '动态版逐图获胜', '32.03%；原版获胜174张', 'blue')
    d.card(s, .6, 4.35, 12.15, 2.12, '结论的范围', '可变K与共享动态Query可训练、可推理。\n当前结果支持机制可行性；不能据此声称更优的质量—效率折中。', body_size=20)

    # 04
    s = d.slide('比较对象：论文原始方法、本地固定基线、动态变体', '实验定位',
        '本地实验沿用第三方仓库的小模型与CelebA重建设置。',
        source='论文§3–4及Table5；两份模型与训练runner', notes=
        '论文正式预训练使用ImageNet-1k和ViT-Base、400轮、batch4096。CelebA是独立人脸数据集，不是ImageNet-1k官方子集。本汇报的定量比较是本地第三方固定基线与动态变体，不是论文全部任务的复现。')
    d.table(s, .6, 1.9, [2.2, 3.3, 3.3, 3.35], [
        ['项目','论文正式设置','本地固定基线','本次动态变体'],
        ['数据','ImageNet-1k','CelebA','相同CelebA'],
        ['主干','ViT-Base','6层 / 384维','兼容同规格主干'],
        ['数量','512','512','0–1024'],
        ['Query','可学习bank','可学习bank','共享网络动态生成'],
        ['任务证据','表征与空间理解','人脸RGB重建','可变集合重建探索'],
    ], row_h=.7, size=16)

    # 05
    s = d.slide('原版总流程：可见特征 + 固定Query → Gaussian集合', '原版方法', notes=
        '图像切成572个patch，随机遮挡429个，仅143个可见patch进入编码器。加CLS后编码器处理144个token。Decoder拼接143个可见特征与512个学习Query，共655个token。共享Head从Query输出预测属性，gsplat渲染整张图。')
    d.flow(s, [('图像遮挡','572个patch\n保留143个'),('Encoder','加CLS\n144个token'),('Query bank','512个向量\n每个384维'),('Decoder','143 + 512\n共655个token'),('共享Head','512 × 14\nGaussian属性'),('Splatting','重建RGB\n与原图比较')], y=2.0)
    d.card(s, .6, 5.1, 12.15, 1.5, '核心结构', '固定的是输出槽位数；每个槽位预测的Gaussian属性仍然依赖输入图像。', body_size=21)

    # 06
    s = d.slide('原版的Query是什么：可学习的输出槽位', '原版方法', notes=
        'Query是一个384维可学习向量，不是RGB像素或某个固定patch。512个Query对所有图像复用，但经过Decoder attention与可见图像信息交互后，其输出因图像而异。固定Query不意味着固定中心位置。')
    d.formula(s, r'Q_{\mathrm{bank}}\in\mathbb{R}^{512\times384}', .9, 1.9, 11.5, .75)
    d.card(s, .6, 3.0, 5.95, 3.15, '训练时学习什么', '512个向量都是网络参数\n总计196,608个参数\n所有图像共用这一组槽位', body_size=20)
    d.card(s, 6.8, 3.0, 5.93, 3.15, '推理时如何使用', '与143个可见特征一起处理\n从图像上下文提取信息\n产生每张图自己的属性', accent='orange', body_size=20)
    d.note(s, '原版也能把Gaussian移动到不同位置；本次改进主要放开数量和Query的构造方式。')

    # 07
    s = d.slide('共享Head输出14维属性，渲染器把它们变成图像', '原版方法', notes=
        '属性包括中心xyz、三轴尺度、四元数旋转、RGB颜色和不透明度。Head对所有Query共享参数。固定正交相机焦距150、白背景，gsplat FP32渲染。z由RGB重建学习，不能解释为有真实深度监督的物理深度。')
    d.table(s, .6, 1.88, [2.3, 1.1, 4.1, 4.65], [
        ['属性','维度','作用','当前参数化'],
        ['中心','3','放在什么位置','原版tanh；动态xy另行约束'],
        ['尺度','3','覆盖多大的范围','0.15 × sigmoid'],
        ['旋转','4','朝向与形状方向','四元数归一化'],
        ['颜色','3','贡献什么RGB颜色','sigmoid'],
        ['不透明度','1','混合贡献的强弱','sigmoid'],
    ], row_h=.69, size=16)
    d.note(s, '二维图像重建没有真实深度标签；预测z不代表已恢复可识别的真实三维深度。', y=6.42)

    # 08
    s = d.slide('原版如何训练：通过渲染误差学习整套网络', '原版训练', notes=
        '本地采用全图RGB MSE。可微渲染把像素误差传回中心、尺度、旋转、颜色、不透明度，再传回共享Head、Decoder、Query bank和Encoder。没有每个Gaussian的直接属性标签。论文最终配方使用遮挡像素MSE，与本地全图目标不同。')
    d.formula(s, r'L_{\mathrm{RGB}}=\frac{1}{3BHW}\sum_{b,x,y,c}(\hat I_{bxyc}-I_{bxyc})^2', .8, 1.9, 11.7, 1.0)
    d.flow(s, [('像素误差','重建图与原图\n逐像素比较'),('可微渲染','误差对各属性\n求梯度'),('Head / Decoder','共享网络\n反向传播'),('Query / Encoder','更新可学习参数\n改善后续输出')], y=3.4)
    d.note(s, '本地两种方案均用全图RGB MSE评估；没有Gaussian中心或真实深度的直接监督。')

    # 09
    d.panels('改进目的：让“需要多少个”和“在哪里生成”也依赖图像',
        ('原版已经具备', '图像条件的位置与属性\n可微渲染端到端训练\n共享Gaussian Head\n稳定的固定长度计算'),
        ('希望增加的自由度', '每张图可以有不同数量K\n区域可以分到不同预算\nQuery由位置与特征生成\n无需为新Gaussian新增槽位'),
        notes='这是设计动机而非已经证实的收益。减少K有机会减少部分计算，但共享MLP、采样、padding和实现开销都可能抵消收益。固定512可能有冗余，但当前实验没有证明每张图最优数量。')

    # 10
    s = d.slide('动态方案总流程：先分配数量和锚点，再生成Query', '改进总览', notes=
        '保持兼容的Encoder、Decoder、Head和渲染器，新增局部特征场、强度Head、条件数量采样和共享Query MLP。强度决定锚点的生成分布，最终中心会再做有界位置残差。')
    d.flow(s, [('可见编码','局部场F\n全局特征z'),('强度预测','64个区域\n每区一个λ'),('数量与锚点','条件Poisson\n区域内选位置'),('共享Query','局部+位置+全局\nMLP生成K个'),('Decoder','可见特征\n+动态Query'),('Head / 渲染','属性与位置微调\n重建RGB')], y=2.0, color='orange')
    d.card(s, .6, 5.1, 12.15, 1.5, '两条学习路径', '连续属性与微调用普通反传；离散数量和区域分配用概率梯度估计。', accent='orange', body_size=21)

    # 11
    d.image_slide('先区分两套网格：572个patch，不是64个生成区域',
        'assets_design/grids_comparison.png',
        'patch是8×8像素；生成区域是纵向8块、横向8块。',
        chapter='改进设计 / 空间划分', notes=
        '图像176宽208高。patch每块8×8像素，网格26行22列共572块。强度网格8行8列共64个区域，每区22宽26高像素。两套边界通常不对齐，一个区域覆盖多个patch的全部或部分。',
        source='src/intensity_gmae.py：feature field 26×22；intensity_grid=(8,8)')

    # 12
    s = d.slide('坐标(u,v)表示图像上的连续位置', '改进设计 / 坐标', notes=
        'u表示横向、v表示纵向，均按图像边界归一化到0至1。像素投影坐标x=176u、y=208v，可以有小数。特征grid_sample采用align_corners=False，其网格索引为22u-0.5和26v-0.5，patch中心对应格点中心。')
    d.formula(s, r'p=(u,v)\in[0,1]^2,\qquad x=176u,\quad y=208v', .8, 1.9, 11.7, .85)
    d.table(s, .8, 3.15, [3.8, 3.8, 3.8], [
        ['归一化位置','像素位置，约','含义'],
        ['(0.5, 0.5)','(88, 104)','整张图像中心'],
        ['(0.25, 0.5)','(44, 104)','横向四分之一处'],
        ['连续取值','例如(44.3,104.7)','可位于像素中心之间'],
    ], row_h=.7, size=18)
    d.note(s, '它不是patch编号；同一个连续位置可用于查局部特征、构造Query和指定Gaussian锚点。')

    # 13
    d.image_slide('只用可见patch，构造局部特征场和全局特征',
        'assets_design/feature_field.png',
        '每个格点保存384维视觉特征；这是特征场示意，不是RGB图像。',
        chapter='改进设计 / 特征来源', notes=
        '将143个可见编码向量散射回26×22网格，遮挡格点暂置零。用可见标记提供支持，在5×5窗口做特征和与支持数归一化；无支持位置使用CLS全局向量。所有格点都会经过这一步。位置局部并不意味着特征只含局部信息，因为Encoder已通过注意力融合上下文。',
        source='src/intensity_gmae.py：_visible_encoding；_visible_feature_field')

    # 14
    s = d.slide('遮挡位置如何补特征：按可见支持归一化', '改进设计 / 特征场', notes=
        'M为可见标记，V为可见编码特征。窗口内若有6个可见patch，求它们特征向量的均值，分母是6而不是25。若没有支持，则用global。没有读取遮挡目标的RGB，局部场是已观察信息的一种平滑构造，不是真实隐藏特征。')
    d.formula(s, r'\widetilde F_{r,c}=\frac{\sum_{(a,b)\in\mathcal{W}_{r,c}}M_{a,b}V_{a,b}}{\sum_{(a,b)\in\mathcal{W}_{r,c}}M_{a,b}}', .8, 1.87, 11.7, 1.35)
    d.card(s, .6, 3.62, 5.95, 2.5, '符号与操作', 'M：可见为1，遮挡为0\nV：可见patch的384维特征\n窗口：以格点为中心的5×5', body_size=20)
    d.card(s, 6.8, 3.62, 5.93, 2.5, '例子与兜底', '6个可见 → 特征和除以6\n0个可见 → 使用全局特征\n不使用遮挡目标像素', accent='orange', body_size=20)
    d.note(s, '分母为0时走全局特征分支；这是当前实现的平滑构造，尚未做替代方法消融。')

    # 15
    d.image_slide('查询F(u,v)：对附近四个格点做双线性插值',
        'assets_design/bilinear_interpolation.png',
        '加权的是四个384维向量；权重同时应用于每个通道。',
        chapter='改进设计 / 特征查询', notes=
        '先转换xf=22u-0.5、yf=26v-0.5。例子xf5.25、yf10.6，左右比例0.25，上下比例0.6，因此四权重0.30、0.10、0.45、0.15。四个格点来自平滑特征场，不是直接寻找最近四个可见patch。边缘使用border填充。',
        source='src/intensity_gmae.py：grid_sample(mode=bilinear, align_corners=False)')

    # 16
    s = d.slide('位置编码与输入维度：786个数从哪里来', '改进设计 / 输入表示', notes=
        '局部384维、全局384维。位置编码保留u和v，并对频率1、2、4、8分别计算两坐标的正弦和余弦，共2+4×2×2=18维。拼接后786维，分别供强度MLP和Query MLP使用。傅里叶编码提供可表达细粒度位置变化的输入，并非额外观察图像。')
    d.formula(s, r'\gamma(p)=[u,v,\{\sin(2\pi2^k p),\cos(2\pi2^k p)\}_{k=0}^{3}]', .65, 1.87, 12.0, 1.0)
    d.table(s, .8, 3.2, [3.8, 2.2, 5.4], [
        ['输入','维度','信息来源'],
        ['局部特征F(p)','384','从可见特征场插值'],
        ['位置编码γ(p)','18','u,v及4组正余弦频率'],
        ['全局特征z','384','Encoder的CLS输出'],
        ['拼接总维度','786','384 + 18 + 384'],
    ], row_h=.62, size=18)

    # 17
    s = d.slide('强度λ：控制区域内生成多少个锚点', '改进设计 / 强度预测', notes=
        '在64个区域中心取特征，强度MLP 786→384→1后Softplus输出正率。lambda_j是积分区域率，不是每像素密度；也不是RGB、透明度、语义类别或最终中心密度。无资源条件时是该区的期望数量；加入总量上限后实际期望需由条件分布计算。')
    d.formula(s, r'\lambda_j=\operatorname{Softplus}\!\left(f_{\mathrm{intensity}}([F(p_j),\gamma(p_j),z])\right)>0', .7, 1.9, 11.9, 1.0)
    d.formula(s, r'\lambda_j\approx\int_{A_j}\lambda(u,v)\,du\,dv,\qquad \Lambda=\sum_{j=1}^{64}\lambda_j', .7, 3.05, 11.9, .9)
    d.card(s, .6, 4.37, 5.95, 1.9, '直观含义', '无上限时：λ=0.2通常很少生成\nλ=6.8平均生成更多锚点', body_size=19)
    d.card(s, 6.8, 4.37, 5.93, 1.9, '当前近似', '区域间强度可以不同\n区域内锚点均匀分布', accent='orange', body_size=19)
    d.note(s, '因此位置是连续的，但强度只在64个区域上变化；当前并非完全无网格的连续强度模型。')

    # 18
    s = d.slide('有资源上限时：使用条件Poisson，而非采样后裁掉', '改进设计 / 数量分布', notes=
        '为了最大1024的可控计算，先对Poisson总数条件化到0至1024。Z是归一化常数，所有合法数量概率相加等于1。真实期望为条件分布概率的加权和，通常不严格等于Lambda。远离上限时近似相等。')
    d.formula(s, r'K\sim\operatorname{Poisson}(\Lambda)\mid K\leq C,\qquad C=1024', .8, 1.85, 11.7, .85)
    d.formula(s, r'P_C(K=k)=\frac{\Lambda^k/k!}{Z_C(\Lambda)},\quad Z_C(\Lambda)=\sum_{r=0}^{C}\frac{\Lambda^r}{r!}', .8, 2.95, 11.7, 1.05)
    d.formula(s, r'\mathbb{E}_C[K]=\sum_{k=0}^{C}kP_C(K=k)=\Lambda\frac{Z_{C-1}(\Lambda)}{Z_C(\Lambda)}', .8, 4.3, 11.7, 1.05)
    d.note(s, '允许K=0；该情况下渲染白背景。实际验证best的K范围是407–495。')

    # 19
    d.image_slide('教学例子：条件分布就是在合法范围内重新归一化',
        'assets_design/conditional_poisson_example.png',
        '仅为说明计算原理：Λ=2、C=2；实验实际C=1024。',
        chapter='改进设计 / 数量分布', notes=
        '合法权重为1、2、2，总和5，因此概率0.2、0.4、0.4，期望1.2而非2。简单把普通Poisson超额都压到2，会把大于2的概率堆到2，得到不同分布。精确条件概率让logprob与数量正则一致。',
        source='数学教学例；src/intensity_gmae.py：bounded_poisson_statistics')

    # 20
    s = d.slide('总数确定后，按相对强度分配到64个区域', '改进设计 / 区域分配', notes=
        '给定总数K后，各区域数量按多项式分布分配，概率为lambda_j/Lambda。条件总数使区域数量不再独立。强度同时影响总量与空间比例，不只是一个全图预算预测器。')
    d.formula(s, r'(N_1,\ldots,N_{64})\mid K\sim\operatorname{Multinomial}\!\left(K,\frac{\lambda_1}{\Lambda},\ldots,\frac{\lambda_{64}}{\Lambda}\right)', .7, 1.9, 11.9, 1.05)
    d.card(s, .6, 3.47, 5.95, 2.65, '简化到3个区域举例', '强度：2、4、6\n相对概率：1/6、2/6、3/6\n给定K=6：平均分配1、2、3', body_size=20)
    d.card(s, 6.8, 3.47, 5.93, 2.65, '实际每次不必相同', '可能抽到0、3、3等分配\n各区数量加起来必须等于K\n同一次采样产生完整数量向量', accent='orange', body_size=20)
    d.note(s, '这里的1、2、3是给定K后的条件期望，不是每次采样都必须得到的整数分配。')

    # 21
    s = d.slide('Gaussian锚点：区域内连续采样的二维参考位置', '改进设计 / 锚点生成', notes=
        '某区域分到3个Gaussian，就在该区域均匀随机采3个二维位置作为锚点。均匀表示等面积小范围有相同概率，不表示等间距排列，点可聚集。训练时锚点是临时采样结果，不是独立持久参数。给定区域数量，采样位置分布与网络参数无关。')
    d.formula(s, r'p_i=(u_i,v_i)\sim\operatorname{Uniform}(A_j),\qquad i\in\text{cell }j', .8, 1.9, 11.7, .9)
    d.card(s, .6, 3.24, 5.95, 2.9, '锚点提供什么', '在这个位置附近生成Gaussian\n查询锚点处的局部特征\n提供该锚点的位置编码\n作为中心微调的参考位置', body_size=20)
    d.card(s, 6.8, 3.24, 5.93, 2.9, '均匀采样意味着什么', '区域内等面积机会相同\n不保证点之间等间隔\n不要求落在patch或像素中心\n位置只有二维，深度后续预测', accent='orange', body_size=20)

    # 22
    s = d.slide('共享Query：用同一个函数生成任意数量的向量', '改进设计 / 动态Query', notes=
        'Query MLP为786→384→384加LayerNorm。K300或K700时共享相同权重，新增输出不新增参数，但激活和计算随K变化。相比原版移除了196608个bank参数，却加了两个共享MLP，模型总参数反而增加。')
    d.formula(s, r'q_i=f_{\mathrm{query}}([F(p_i),\gamma(p_i),z])\in\mathbb{R}^{384}', .8, 1.9, 11.7, .9)
    d.flow(s, [('局部特征','384维\n附近看到了什么'),('位置编码','18维\n现在位于哪里'),('全局特征','384维\n整图上下文'),('共享MLP','786→384→384\n再LayerNorm'),('动态Query','重复应用K次\n得到K×384')], y=3.3, color='orange')
    d.note(s, '“参数不随本次K改变”不等于“整个动态模型参数比原版少”。')

    # 23
    s = d.slide('动态Decoder：数量不同，批内仍需补齐', '改进设计 / 集合处理', notes=
        '原版长655。动态样本各有K，当前dense实现用批内最大K补齐，key padding mask阻止无效Query影响有效输出。mask保证语义隔离，但dense张量仍有补齐计算，所以成本跟Kmax而不是仅跟平均K。')
    d.table(s, .6, 1.9, [3.3, 4.4, 4.45], [
        ['张量或环节','原版','动态方案'],
        ['Encoder含CLS','B × 144 × 384','相同'],
        ['Decoder可见特征','B × 143 × 384','相同'],
        ['Query输出','B × 512 × 384','B × Kmax × 384'],
        ['Decoder总长度','655','143 + Kmax'],
        ['有效输出','每图512个','每图前K个及有效mask'],
    ], row_h=.7, size=17)
    d.note(s, '减少平均K有望减少部分工作，但padding、采样、MLP和逐图渲染等开销仍需实测。')

    # 24
    s = d.slide('中心微调：从锚点出发，预测有界残差', '改进设计 / 位置参数化', notes=
        'head先输出raw ax ay，再tanh并乘半个生成单元尺寸，最后加到锚点并裁到图像边界。该操作在splatting之前，约束的是中心，不约束Gaussian覆盖范围。')
    d.formula(s, r'\Delta p_i=\left(\frac{1}{16}\tanh(a_{x,i}),\frac{1}{16}\tanh(a_{y,i})\right)', .8, 1.9, 11.7, 1.0)
    d.formula(s, r'c_i=\operatorname{clip}(p_i+\Delta p_i,\ 0,\ 1)', .8, 3.15, 11.7, .85)
    d.card(s, .6, 4.43, 5.95, 1.87, '控制范围', '横向位移小于约11像素\n纵向位移小于约13像素', body_size=20)
    d.card(s, 6.8, 4.43, 5.93, 1.87, '设计目的', '让最终中心保留锚点空间联系\n同时允许内容相关的位置调整', accent='orange', body_size=20)
    d.note(s, '半区域位移是本次人为设计选择；尚未证明它优于无界或其他中心参数化。')

    # 25
    d.image_slide('tanh的原理：平滑压缩到(-1,1)，再缩放移动范围',
        'assets_design/tanh_control.png',
        '正负号控制方向，绝对值控制位移；接近上限时梯度逐渐变小。',
        chapter='改进设计 / 位移控制', notes=
        'tanh定义为(exp(a)-exp(-a))/(exp(a)+exp(-a))，导数1-tanh²。ax1时横向移动约8.38像素。乘1/16来自半区域设计，不是tanh本身决定。clip作用是保证图像范围，与tanh的相对位移约束不同。',
        source='src/intensity_gmae.py：raw[:,:2].tanh() × half-cell')

    # 26
    d.image_slide('会不会移出生成区域？会，但中心仍限制在整张图内',
        'assets_design/anchor_crossing.png',
        '锚点42px + 向右8px = 最终中心50px，越过原区域右边界44px。',
        chapter='改进设计 / 空间边界', notes=
        '锚点可接近区域边缘，所以半区域最大位移并不保证最终中心仍在原区域。强度描述锚点生成分布，不是最终中心的严格区域计数。Gaussian本身有尺度，即使中心不跨区域，覆盖范围也可以跨区域。',
        source='当前约束为anchor-relative residual + image clip，不是cell内硬约束')

    # 27
    s = d.slide('反向传播更新网络参数，微调量由新参数重新计算', '改进训练 / 连续梯度', notes=
        'Delta是临时激活，不是优化器独立保存的每Gaussian参数。可微渲染的中心梯度沿clip、tanh、Head和Decoder传回theta。普通SGD公式用于解释，实际AdamW维护动量并施加权重衰减。边界clip饱和以及tanh饱和会减弱某些路径的梯度。')
    d.formula(s, r'g^{(\mathrm{center})}_\theta=\frac{\partial L}{\partial\hat I}\frac{\partial\hat I}{\partial c}\frac{\partial c}{\partial\Delta p}\frac{\partial\Delta p}{\partial a}\frac{\partial a}{\partial\theta}', .7, 1.9, 11.9, 1.05)
    d.flow(s, [('渲染误差','中心移动如何\n影响RGB误差'),('位移梯度','算出对Δp\n和raw输出的梯度'),('参数更新','优化器更新\nHead等共享参数'),('下次前向','新参数计算\n新的微调量')], y=3.4)
    d.note(s, '公式仅示中心分支贡献；总梯度还含尺度、颜色等路径。微调量是临时输出，更新的是共享参数。')

    # 28
    s = d.slide('为什么数量不能直接靠普通反向传播学习', '改进训练 / 离散决策', notes=
        '从强度到离散采样数量的计算不是普通可微映射：改变lambda未必改变这次整数K/N。固定本次采样结果时，RGB能训练Query和属性，却没有从N穿回强度Head的直接连续梯度。使用score-function补上分布参数的梯度。空间位置在给定数量后是参数无关的均匀采样，不需额外位置score。')
    d.card(s, .6, 1.92, 5.95, 3.98, '普通重建梯度', '把本次采样集合视为已给定\n优化位置、尺度、颜色等属性\n优化Query、Decoder和主干\n改善“这组Gaussian如何重建”', body_size=21)
    d.card(s, 6.8, 1.92, 5.93, 3.98, '数量概率梯度', '对离散采样使用REINFORCE\n根据重建误差调节采样概率\n同时改变总数与区域分配\n改善“以后更常生成哪种集合”', accent='orange', body_size=21)
    d.note(s, '两条路径共同优化一个期望重建目标；数量成本另外对条件期望提供直接可微梯度。')

    # 29
    s = d.slide('REINFORCE：让误差较好的数量决策更容易再出现', '改进训练 / 概率梯度', notes=
        '最小化误差，score代理前面用正号。ell低于baseline时advantage为负，梯度下降倾向提高该采样的logprob；高于baseline则反向。sg把误差差值当常数，避免重复引入logprob乘误差梯度。联合数量向量而非只有K决定logprob。')
    d.formula(s, r'L_{\mathrm{score}}=\frac{1}{B}\sum_b\operatorname{sg}(\ell_b-b_b)\log P_\theta(\mathbf{N}_b\mid X_b)', .7, 1.9, 11.9, 1.05)
    d.card(s, .6, 3.48, 5.95, 2.75, '误差比参考值低', '误差差值为负\n更新倾向提高这次分配的概率\n鼓励更常出现类似决策', body_size=20)
    d.card(s, 6.8, 3.48, 5.93, 2.75, '误差比参考值高', '误差差值为正\n更新倾向降低这次分配的概率\n减少类似决策的机会', accent='orange', body_size=20)
    d.note(s, '它不是“重建好就把全部λ增大”；概率梯度取决于采样分配相对当前期望的偏差。')

    # 30
    s = d.slide('参考值baseline：用其他图片的误差减少估计噪声', '改进训练 / 方差控制', notes=
        '这里baseline是数值控制变量，不是原版GMAE网络。batch32时每张图取其他31张误差均值，排除自身，避免baseline依赖本图采样引入偏差。batch1用前序EMA。不同图难度可能差异很大，因此LOO不保证每批或最后效果改善。')
    d.formula(s, r'b_b=\frac{1}{B-1}\sum_{r\neq b}\ell_r,\qquad B>1', .8, 1.9, 11.7, .95)
    d.table(s, .8, 3.22, [3.8, 3.8, 3.8], [
        ['四张图的例子','其他图误差均值','误差差值'],
        ['第1张：0.01','(0.02+0.02+0.03)/3','−0.0133'],
        ['第4张：0.03','(0.01+0.02+0.02)/3','+0.0133'],
    ], row_h=.78, size=17)
    d.note(s, 'stop-gradient只用于概率代理项；RGB误差本身仍通过独立的重建项正常反传。', y=6.13)

    # 31
    s = d.slide('训练用梯度代理：重建、概率学习和数量成本', '改进训练 / 目标函数', notes=
        'RGB训练连续输出；score训练随机数量的分布；数量正则0.001×实际条件E[K]/512鼓励更少Gaussian。验证排名仅用RGB MSE，不用带符号的代理总目标。score可负，所以总目标为负不意味着RGB误差为负。')
    d.formula(s, r'L=\frac{1}{B}\sum_b\ell_b+L_{\mathrm{score}}+0.001\,\frac{\frac{1}{B}\sum_b\mathbb{E}_C[K_b]}{512}', .7, 1.9, 11.9, 1.1)
    d.card(s, .6, 3.55, 3.85, 2.6, 'RGB重建', '改善给定集合\n产生的图像\n两方案共用指标', body_size=19)
    d.card(s, 4.75, 3.55, 3.85, 2.6, '概率代理', '学习总数与\n区域分配概率\n有随机估计噪声', accent='orange', body_size=19)
    d.card(s, 8.9, 3.55, 3.85, 2.6, '数量成本', '对真实条件期望\n施加软惩罚\n不保证实际加速', body_size=19)
    d.note(s, '当前0.001和512是本次配置；尚未做多种成本系数下的受控质量—开销曲线。')

    # 32
    s = d.slide('训练随机探索，推理使用确定性数量与位置', '改进训练 / 推理规则', notes=
        '训练总数为条件Poisson、区域为多项式、位置为区内均匀。推理总数取真实条件期望的round，最大余数法分配区域整数：按比例算quota，先floor，剩余分给小数余量最大区域，和严格等于K。区内用固定位置序列。给定相同可见输入，数量位置可复现；输入mask仍需要控制。')
    d.table(s, .6, 1.9, [2.5, 4.8, 4.85], [
        ['环节','训练','验证 / 推理'],
        ['总数K','条件Poisson采样','round(真实条件期望)'],
        ['各区域数量','Multinomial随机分配','最大余数法整数分配'],
        ['锚点位置','区域内均匀随机','区域内固定位置序列'],
        ['共享Query / Head','同一套网络','同一套网络'],
        ['输入mask','随机遮挡','本次逐图固定并配对'],
    ], row_h=.7, size=17)
    d.note(s, '最大余数例：配额1.2、2.7、2.1 → 先取1、2、2 → 补1个到第2区 → 1、3、2。')

    # 33
    s = d.slide('本地训练配方：两方案都完成50轮，优化器设置一致', '训练设置', notes=
        'seed44，训练162770，batch32，BF16，AdamW固定LR1e-4，betas0.9/0.999，weight decay0.01。50轮254350步。论文warmup20+cosine、betas0.9/0.95、wd0.05没有应用于这两组完成训练。当前用fullRGB不是论文masked-only。')
    d.table(s, .6, 1.88, [3.1, 4.5, 4.55], [
        ['配置','原版','动态方案'],
        ['数据 / 输入','CelebA / 208×176','相同'],
        ['seed / batch / 精度','44 / 32 / BF16','相同'],
        ['优化器 / 学习率','AdamW / 固定1e−4','相同'],
        ['betas / weight decay','(0.9,0.999) / 0.01','相同'],
        ['训练目标','全图RGB MSE','RGB + score + count cost'],
        ['累计优化步','254,350','自身254,350'],
    ], row_h=.63, size=16.5)
    d.note(s, '两组均完成50轮；后续结果只用各自best权重。论文训练配方与本地实验分别说明。')

    # 34
    s = d.slide('训练谱系不同：不能把结果当作单变量结构消融', '实验边界', notes=
        '共同父模型为完成2轮的固定基线。原版保持模型优化器RNG继续48轮，到累计50。动态继承兼容主干decoder属性head权重，新强度和Query模块、新optimizer/RNG/step，从自己的step0训练50轮。动态自身pilot2轮后严格续训48轮。因而两组有效训练暴露和初始化不相同。')
    d.card(s, .6, 1.95, 3.35, 2.1, '共同父模型', '原版已完成2轮\n主干 / Decoder / Head\n作为兼容权重来源', body_size=19)
    d.arrow(s, 4.1, 2.6, .45, .3)
    d.card(s, 4.8, 1.95, 7.9, 1.75, '原版路线', '保留optimizer与随机状态 → 再48轮 → 累计50轮', body_size=19)
    d.arrow(s, 4.1, 4.6, .45, .3, 'orange')
    d.card(s, 4.8, 4.05, 7.9, 2.05, '动态路线', '继承兼容权重，新建强度 / Query及优化器\n再训练自身50轮，额外继承父模型2轮的暴露', accent='orange', body_size=19)
    d.note(s, '可以比较当前两个模型的表现，但差异无法单独归因于“动态数量”或其中某个模块。', color='red')

    # 35
    s = d.slide('Best评估协议：同图片、同掩码、同精度', '评估协议', notes=
        '官方验证集排序前256张，batch8，BF16 eval。每batch前向前分别reset1044+batchindex并assert mask相同。主指标在FP32renderer原始输出计算，缓存FP16仅展示。best都用同验证子集选择，所以不是独立test。原版best step254350，动态best244600即自身48.083轮。')
    d.card(s, .6, 1.9, 5.95, 2.15, '输入与推理条件', '同256张 / 同75%遮挡\nbatch8 / BF16 / eval\n动态使用确定性分配', body_size=20)
    d.card(s, 6.8, 1.9, 5.93, 2.15, '指标与缓存', 'FP32渲染输出计算指标\n逐图mask一致性断言\nFP16缓存仅供展示', accent='orange', body_size=20)
    d.table(s, .6, 4.45, [3.1, 4.5, 4.55], [
        ['验证最优权重','原版best','动态best'],
        ['优化步 / 轮次','254,350 / 50轮','244,600 / 自身约48.08轮'],
    ], row_h=.72, size=18)
    d.note(s, '同一验证子集参与了best选择；测试集未使用。本次结果不作为独立泛化或显著性证明。')

    # 36
    s = d.slide('Best定量结果：数量更少，平均质量仍由原版占优', '主要结果',
        'MSE越低越好；PSNR越高越好。所有数值来自同一配对评估。',
        source='comparison_matched_50ep_20261106/best/summary.json', notes=
        '全图MSE原版0.00733422493动态0.00809296089，高10.345%；masked原版0.00813269192动态0.00893580230，高9.875%；平均逐图PSNR21.7471和21.3334，少0.4136dB。数量512和441.492，范围407到495。动态82张获胜，其余174原版获胜，无平局。')
    d.table(s, .6, 1.85, [4.05, 2.75, 2.75, 2.6], [
        ['指标','原版best','动态best','变化'],
        ['全图MSE ↓','0.00733422','0.00809296','+10.35%'],
        ['遮挡区域MSE ↓','0.00813269','0.00893580','+9.88%'],
        ['逐图PSNR均值 ↑','21.747 dB','21.333 dB','−0.414 dB'],
        ['平均Gaussian数','512','441.49','−13.77%'],
        ['Gaussian数量范围','512','407–495','每图可变'],
        ['逐图获胜数','174 / 256','82 / 256','无平局'],
    ], row_h=.66, size=17)

    # 37 onward: all plots rebuilt using best artifacts only.
    results = [
        ('质量与数量一起看：动态版数量更少，平均误差更高', 'quality_best.png',
         '全图MSE、遮挡MSE、逐图PSNR及数量；两组均为best。',
         '同时展示四种指标，防止只关注Gaussian数减少。全图与遮挡误差结论一致。不能以更少数量直接推断更低显存或更快训练。'),
        ('逐图配对：动态版有收益样本，但多数样本误差更高', 'paired_scatter_best.png',
         '每个点对应同一张图、同一个mask；对角线下方为动态版更好。',
         '256个样本全部保留。动态获胜82张，原版174张。散点说明异质性，不是跨seed成功率。'),
        ('误差差值分布：改善与退化都需要展示', 'paired_delta_best.png',
         '差值定义：动态best MSE − 原版best MSE；负值表示动态更好。',
         '保留正负差值，不选择性删除差例。差值与胜率均是固定验证子集上的描述统计，未重复训练。'),
        ('可变数量生效：同一网络输出407–495个Gaussian', 'count_distribution_best.png',
         '原版恒为512；动态best平均441.49，减少13.77%。',
         '这里统计确定性推理K，不是训练Poisson抽样方差。输出数量不是有效不透明Gaussian数，不能证明数量分配已最优。'),
        ('数量与误差的关系：相关性不能解释为因果', 'count_error_best.png',
         '同一张图的K、MSE与误差差值；图像内容与难度也同时变化。',
         'K受到图像条件影响，复杂图可能既用更多Gaussian又有更高误差。因此不能从散点直接推断增减K的因果收益，需要同图同模型预算干预。'),
        ('固定样例1：验证集前两张，不按结果挑选', 'reconstruction_first2_best.png',
         '原图 / 同一遮挡输入 / 原版best / 动态best。',
         '固定索引0和1，图中标示各自MSE与动态K。图像来自同mask缓存，未重绘、未后处理。'),
        ('固定样例2：验证集第3、4张，继续保留真实差异', 'reconstruction_next2_best.png',
         '相同图片、相同mask；数值与图像均来自best配对评估。',
         '索引2和3。第4图动态best MSE约0.00389，原版约0.00414，说明固定样例有真实局部收益。不能推广到所有人脸。'),
        ('细节放大：五官与头发的重建差异', 'zoom_best.png',
         '相同位置裁剪并放大；不做超分、锐化或后处理。',
         '高频发丝、细纹和边界仍是两种模型的难点。视觉观感不完全等同于RGB MSE，因此保留全图指标。'),
        ('收益例：动态版改善最大的两个样本', 'gains_best.png',
         '按配对MSE差值事后选例，仅用于理解成功模式。',
         '明确这是全256图中改善最大的两个，不能代表总体。与下一页同样规则展示退化最大两个，避免只讲优点。'),
        ('退化例：动态版误差增加最大的两个样本', 'losses_best.png',
         '与收益页使用对称的事后选例规则，保留负面结果。',
         '差例可能涉及全局颜色、轮廓、细节等多种来源，但不能从视觉单独诊断动态数量造成失败。Query、位置参数化与训练经历也不同。'),
        ('误差热图：比较误差出现在哪里', 'error_best.png',
         '原版best与动态best使用相同误差定义和色标。',
         '热图用于定位差异，例如边缘与五官。统一色标防止视觉放大或缩小某一模型误差。缓存用于展示，不用于重新定义主指标。'),
        ('空间行为：强度、锚点与最终中心应分别解读', 'spatial_best.png',
         'λ控制锚点生成；最终中心经微调后可以跨生成区域。',
         '实际强度与点分布随图像改变，但原版中心也依赖图像。点只代表中心，不表示尺度、可见性或不透明度。强度不等于最终中心密度。'),
        ('参数与注意力代理：数量减少不等于模型变小', 'params_attention_best.png',
         '参数是精确计数；注意力二次项代理不是完整FLOPs或端到端速度。',
         '原版24,193,166，动态24,749,967，增加556,801即2.301%。理想逐图attention二次项比值0.796889，batch8 padding实际代理0.863369。删除bank196608，新增强度302593和Query450816。'),
        ('实测推理开销：本次共享GPU短测没有显示加速', 'benchmark_best.png',
         'A100 80GB / batch8 / BF16；探索性共享GPU测量，不代表训练速度。',
         '原版best与历史原版测量checkpoint的148个模型张量逐项完全相同，已保存独立等价证据，因此可复用该权重等价测量。两组中位15.546和22.234ms，临时峰值372.723和449.986MiB。仅固定8图，3warmup20次随机交错，BST同时使用GPU，不能解释为独占设备时延。临时峰值扣除了三模型共同常驻allocated，不是NVML、reserved或训练显存。'),
    ]
    for title, file, subtitle, notes in results:
        d.image_slide(title, 'assets_results/' + file, subtitle, notes,
                      source='Best配对评估 / 逐图CSV；效率页另见权重等价与benchmark凭据')

    # 51
    s = d.slide('当前设计的收益、代价与尚未回答的问题', '结果讨论', notes=
        '实现层面获得可变数量、不依赖固定bank、图像条件强度与Query构造。当前代价包括质量落后、参数增加、共享GPU推理短测更慢。为何落后不能凭结果确定，需要动态固定K控制、位置约束和score方差等逐项消融。')
    d.card(s, .6, 1.9, 3.85, 4.15, '已经实现', '不同图像输出不同K\n共享函数动态生成Query\n概率学习与可微渲染结合\n数量和空间行为可检查', body_size=19)
    d.card(s, 4.75, 1.9, 3.85, 4.15, '当前代价', '平均MSE高10.35%\n模型参数多2.30%\n共享GPU短测未加速\n存在padding和采样开销', accent='orange', body_size=19)
    d.card(s, 8.9, 1.9, 3.85, 4.15, '仍需验证', '数量是否分配到有价值区域\n各模块独立贡献\n不同seed能否复现\n更广泛数据与任务泛化', body_size=19)
    d.note(s, '“更自由”是结构性质；“更准确、更快”需要额外实验支持。')

    # 52
    s = d.slide('下一步：先做控制实验，再优化数量与运行效率', '后续实验设计', notes=
        '仅为建议，本次未启动新的训练。优先从共同父模型同样再训练48轮或全从头同预算，动态固定K512来隔离Query与中心参数化；再增加可变数量、score、countcost。固定mask同图预算扫描，重复seed。性能优化先profile定位采样padding与render开销，再选择bucketing或向量化。')
    d.table(s, .6, 1.9, [3.1, 4.5, 4.55], [
        ['优先级','实验或优化','要回答的问题'],
        ['1 匹配训练谱系','同初始化、同暴露、同预算','整体差异能否稳定复现'],
        ['2 动态Query固定K','先固定K=512','Query / 中心参数化的作用'],
        ['3 数量与成本消融','增加可变K，扫描成本系数','质量—数量折中在哪里'],
        ['4 重复与泛化','多seed、更广数据与任务','结果是否稳健'],
        ['5 工程profile','padding / 采样 / 渲染分解','实际瓶颈与加速空间'],
    ], row_h=.7, size=16.5)
    d.note(s, '本页是后续计划；本次交付仅重新分析与制作材料，没有启动新训练。')

    # 53
    s = d.slide('数学附录：完整区域数量的联合概率', '附录 / 概率定义', notes=
        '从独立Poisson的区域数量联合分布条件化总和≤C，exp(-Lambda)项抵消，剩余各lambda_j^n_j/n_j!除Z_C。该联合分布支持同时学习总数和空间分配。若aj=loglambda_j，则score为nj-(lambda_j/Lambda)E_C[K]，等于采样数减该区条件期望。')
    d.formula(s, r'\log P_\theta(\mathbf{N}\mid K\leq C)=\sum_{j=1}^{64}\left[N_j\log\lambda_j-\log(N_j!)\right]-\log Z_C(\Lambda)', .65, 1.95, 12.0, 1.2)
    d.formula(s, r'\frac{\partial\log P}{\partial\log\lambda_j}=N_j-\frac{\lambda_j}{\Lambda}\mathbb{E}_C[K]=N_j-\mathbb{E}_C[N_j]', .65, 3.55, 12.0, 1.1)
    d.card(s, .6, 5.07, 12.15, 1.3, '直观解释', '学习信号取决于“本次采样比当前期望多或少多少”，以及这次重建误差比参考值好或差。', accent='orange', body_size=19)

    # 54
    s = d.slide('数学附录：两条梯度为何都需要', '附录 / 训练目标', notes=
        '对期望误差求导包含固定采样集合时的直接梯度与分布改变的score项。baseline与本样本采样无关时其期望score贡献为0。模型含共享主干，直接和score信号都可影响主干，但各自数学来源不同。数量正则另加。')
    d.formula(s, r'\nabla_\theta\mathbb{E}_{\mathbf{N}\sim P_\theta}[\ell_\theta(\mathbf{N})]=\mathbb{E}\!\left[\nabla_\theta\ell_\theta(\mathbf{N})+(\ell_\theta(\mathbf{N})-b)\nabla_\theta\log P_\theta(\mathbf{N})\right]', .6, 1.95, 12.15, 1.35)
    d.card(s, .6, 3.75, 5.95, 2.42, '第一项：直接梯度', '固定这次集合，改善连续输出\n由可微渲染正常反向传播\n不穿过离散数量采样', body_size=19)
    d.card(s, 6.8, 3.75, 5.93, 2.42, '第二项：分布梯度', '改变今后各种集合的概率\n由score-function估计\nbaseline用于控制方差', accent='orange', body_size=19)

    # 55
    s = d.slide('指标附录：避免把不同口径混在一起', '附录 / 指标定义', notes=
        '逐图PSNR均值不等于整体MSE换算。遮挡MSE只针对被遮挡patch对应像素。K是输出数量不等于可见有效点。注意力代理仅二次项。临时峰值为PyTorch allocated扣除前向前常驻而非NVML与训练显存。全部best结果来自同配对mask。')
    d.table(s, .6, 1.85, [2.6, 6.1, 3.45], [
        ['指标','定义或口径','解释范围'],
        ['全图MSE','逐图RGB平方误差均值再平均','主要重建指标'],
        ['平均PSNR','逐图−10log10(MSE)再平均','不是总体MSE换算'],
        ['遮挡MSE','只在429个遮挡patch区域计算','补充质量指标'],
        ['Gaussian数量K','确定性推理的输出数量','不等于可见有效点数'],
        ['注意力代理','B × (143 + Kmax)²','不是完整FLOPs'],
        ['临时显存峰值','peak allocated减前向前常驻','不是训练显存或NVML'],
    ], row_h=.65, size=16)

    # 56
    s = d.slide('来源与交付：代码、数据图、公式和检查记录可追溯', '附录 / 完整性', notes=
        '全部结果只对比best。数据来自best summary与per_image，图像来自同mask FP16缓存。数学根据当前实现逐项核对。公式使用独立高清PNG并保留SVG与LaTeX文本，避免字体替换破坏上下标分式。PPT使用真实LibreOffice渲染到PDF，逐页检查公式与版面。另交付逐页讲稿、统计、生成脚本和结构及视觉QA记录。')
    d.card(s, .6, 1.9, 5.95, 3.9, '内容来源', '论文正文与补充材料\n两份模型、两份训练runner\nBest配对summary与逐图CSV\n等价权重证据与推理短测\n设计示意与原始结果分别标注', body_size=19)
    d.card(s, 6.8, 1.9, 5.93, 3.9, '交付内容', 'PPTX与PDF预览\n逐页讲稿与章节目录\n公式PNG / SVG / LaTeX源\n结果图与统计JSON\n逐页渲染与完整性检查记录', accent='orange', body_size=19)
    d.note(s, '详细实验谱系、文件哈希及已知边界见交付说明与manifest。')
    return d


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.outdir
    base.OUT = OUT
    OUT.mkdir(parents=True, exist_ok=True)
    before = {p: sha(ROOT/p) for p in PROTECTED}
    deck = build()
    path = OUT / (NAME + '.pptx')
    deck.p.save(path)
    for filename, data in [('slide_inventory.json', deck.inventory),
                           ('layout_boxes.json', deck.boxes),
                           ('formula_assets.json', deck.equations),
                           ('used_assets.json', deck.used_assets)]:
        (OUT/filename).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    notes = ['# GMAE设计详解与Best结果对比：逐页讲稿', '',
             '全文只比较双方各自验证最优权重。正文、表格、流程框可编辑；公式使用高清排版图并保留SVG及LaTeX源。', '']
    for item in deck.inventory:
        notes.extend([f"## {item['number']:02d} · {item['title']}", '', item['notes'], '',
                      '依据：'+item['source'], ''])
        for eq in deck.equations:
            if eq['slide'] == item['number']:
                notes.extend(['公式源：', '', '$$'+eq['expression']+'$$', ''])
    (OUT/'逐页汇报讲稿.md').write_text('\n'.join(notes)+'\n')
    after = {p: sha(ROOT/p) for p in PROTECTED}
    assert before == after
    (OUT/'build_receipt.json').write_text(json.dumps(dict(slides=len(deck.p.slides),
        formula_placements=len(deck.equations), native_text_objects=len(deck.boxes),
        protected_sources_before=before, protected_sources_after=after,
        protected_sources_unchanged=True, pptx_sha256=sha(path)), ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(pptx=str(path), slides=len(deck.p.slides), equations=len(deck.equations)), ensure_ascii=False))


if __name__ == '__main__':
    main()

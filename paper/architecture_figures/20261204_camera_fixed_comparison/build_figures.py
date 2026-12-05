#!/usr/bin/env python3
"""Source-audited architecture illustrations; no model execution is required."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
font_manager.fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
plt.rcParams.update({
    'font.family': ['DejaVu Sans', 'Droid Sans Fallback'],
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'axes.unicode_minus': False,
})
C = dict(ink='#193047', muted='#596B7D', line='#758A9D', blue='#2B6596',
         bluebg='#EAF2FA', purple='#72559B', purplebg='#F1ECF7',
         teal='#187C78', tealbg='#E5F4F1', orange='#AD601C', orangebg='#FFF0E0',
         green='#267448', greenbg='#E9F5EC', gray='#66737E', graybg='#F0F3F5',
         red='#AE5364', redbg='#FBEFF2', light='#D8E1E9')


def canvas(h=1400):
    fig = plt.figure(figsize=(18, h / 100), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1800), ylim=(h, 0))
    ax.axis('off')
    return fig, ax


def txt(ax, x, y, s, size=15, color=None, weight='normal', ha='center', va='center'):
    return ax.text(x, y, s, fontsize=size, color=color or C['ink'], weight=weight,
                   ha=ha, va=va, linespacing=1.45)


def box(ax, x, y, w, h, title, sub='', color='blue', fs=15, subfs=12.5):
    patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=10',
                          linewidth=1.1, edgecolor=C[color], facecolor=C[color+'bg'])
    ax.add_patch(patch)
    if sub:
        txt(ax, x+w/2, y+h*0.35, title, fs, weight='bold')
        txt(ax, x+w/2, y+h*0.73, sub, subfs, color=C['muted'])
    else:
        txt(ax, x+w/2, y+h/2, title, fs, weight='bold')
    return (x, y, w, h)


def arrow(ax, points, color='line', dashed=False, lw=1.7, head=True):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=C[color], lw=lw,
                ls=(0, (4, 3)) if dashed else '-', solid_capstyle='round')
    a,b = points[-2:]
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>' if head else '-',
                 mutation_scale=13, lw=lw, color=C[color],
                 linestyle=(0, (4, 3)) if dashed else '-', shrinkA=0, shrinkB=1))


def title(ax, name, sub, page):
    txt(ax, 50, 48, name, 26, weight='bold', ha='left')
    txt(ax, 50, 98, sub, 13, color=C['muted'], ha='left')
    txt(ax, 1750, 49, page, 13, color=C['muted'], ha='right')


def overview():
    fig, ax = canvas(1420)
    title(ax, 'Fixed / Camera Head / Camera Token：整体结构',
          '尺寸示例：ImageNet Paper-Exact v2（2026-12-02）｜三者主干结构一致，各自训练独立权重', '01 / 02')
    box(ax, 50, 142, 1700, 88, '输入图像 224 × 224 → Patch Embedding（16 × 16）→ 196 个 patch → 遮挡 75%',
        '送入 Encoder：49 个可见 patch + 1 个 CLS；CLS 汇总可见图像内容', color='gray', fs=17, subfs=13)
    for i, (name, note, color) in enumerate([
        ('Fixed', '相机保持固定', 'gray'),
        ('Camera Head', '从编码器的全局特征预测相机', 'orange'),
        ('Camera Token', '用独立查询读取解码后的上下文', 'green'),
    ]):
        x = 50 + i*580
        if i:
            ax.plot([x-20, x-20], [278, 1280], color=C['light'], lw=1)
        txt(ax, x+260, 276, name, 22, color=C[color], weight='bold')
        txt(ax, x+260, 310, note, 12.5, color=C['muted'])
        mx, mw, cx, cw = x+4, 296, x+331, 205
        mid, cmid = mx+mw/2, cx+cw/2
        arrow(ax, [(x+10,230),(x+10,330),(mid,330),(mid,345)])
        box(ax,mx,345,mw,88,'ViT-B Encoder','12 层 · 768 维',fs=17,subfs=14)
        arrow(ax,[(mid,433),(mid,474)])
        box(ax,mx,474,mw,78,'投影 768 → 512','保留 CLS + 49 个可见特征',fs=15,subfs=12)
        arrow(ax,[(mid,552),(mid,594)])
        box(ax,mx,594,mw,92,'拼接 512 个高斯 token','50 + 512 = 562 个 token',color='purple',fs=14.5,subfs=12.5)
        arrow(ax,[(mid,686),(mid,731)])
        box(ax,mx,731,mw,92,'Gaussian Decoder','8 层 · 512 维 · 联合自注意力',color='purple',fs=16,subfs=11.9)
        arrow(ax,[(mid,823),(mid,893)])
        label = txt(ax,mid,855,'取最后 512 个高斯特征',11.5,color=C['muted'])
        label.set_bbox(dict(facecolor='white',edgecolor='none',pad=2))
        box(ax,mx,893,mw,102,'高斯参数头','Linear 512 → 14 + 参数映射\n生成 512 个 3D Gaussians',color='teal',fs=16,subfs=11.5)
        if i == 0:
            box(ax,cx,893,cw,102,'固定相机','f = 560\ntx = 0，ty = 0',color='gray',fs=16,subfs=13)
        elif i == 1:
            arrow(ax,[(mx+mw,389),(cx,389)],color='orange')
            box(ax,cx,345,cw,88,'取 Encoder CLS','LN + Linear 768 → 384',color='orange',fs=14,subfs=10.5)
            arrow(ax,[(cmid,433),(cmid,594)],color='orange')
            box(ax,cx,594,cw,92,'相机迭代头','4 层 × 4 次复用',color='orange',fs=16,subfs=12.5)
            arrow(ax,[(cmid,686),(cmid,893)],color='orange')
            box(ax,cx,893,cw,102,'逐图预测相机','f = 560 · exp(a)\ntx，ty',color='orange',fs=15,subfs=12.5)
        else:
            arrow(ax,[(mx+mw,777),(cx,777)],color='green')
            box(ax,cx,731,cw,92,'独立 Camera Reader','可学习 Q + 上下文 K/V\n1 层 Cross-Attention',color='green',fs=12.8,subfs=10.6)
            txt(ax,cmid,655,'读取 Decoder 输出\n前 50 个上下文特征\n（CLS + 49 个可见 patch）',11.2,color=C['green'])
            arrow(ax,[(cmid,823),(cmid,893)],color='green')
            box(ax,cx,893,cw,102,'相机迭代头','4 层 × 4 次复用\n输出 (a, tx, ty)',color='green',fs=16,subfs=11.5)
        arrow(ax,[(mid,995),(mid,1062)],color='teal')
        arrow(ax,[(cmid,995),(cmid,1062)],color=color)
        if i == 2:
            label = txt(ax,cmid,1030,'f = 560 · exp(a)',11.5,color=C['green'])
            label.set_bbox(dict(facecolor='white',edgecolor='none',pad=2))
        box(ax,x+4,1062,532,82,'可微透视渲染器','3D 高斯 + 相机 → 重建图像',color='teal',fs=17,subfs=13)
        arrow(ax,[(x+270,1144),(x+270,1187)])
        box(ax,x+4,1187,532,76,'重建图像 → 遮挡区域 MSE','与原图被遮挡位置比较；梯度经渲染器回传',color='red',fs=16,subfs=11.5)
    ax.plot([50,1750],[1310,1310],color=C['light'],lw=1)
    txt(ax,50,1346,'Fixed 固定的是相机，主干仍可训练。   两个 camera 由图像预测缩放 / 平移，直接影响最终重建。',14,ha='left')
    txt(ax,50,1384,'Camera Token 的独立查询只在相机 Reader 中使用。高斯 Decoder 内部没有新增 camera token。',13,ha='left',color=C['muted'])
    return fig


def camera_detail():
    fig, ax = canvas(1420)
    title(ax,'相机分支放大：区别在读取位置，后面使用同型迭代头',
          'ImageNet Paper-Exact v2｜下图的相同模块表示结构相同；Head 与 Token 两个实验不共享权重', '02 / 02')
    txt(ax,50,165,'A   Camera Head：读取一个全局摘要',18,color=C['orange'],weight='bold',ha='left')
    box(ax,50,205,340,92,'Encoder 输出的 CLS','1 × 768',color='orange',fs=17,subfs=14)
    arrow(ax,[(390,251),(477,251)],color='orange')
    box(ax,477,205,330,92,'LayerNorm + Linear','768 → 384',color='orange',fs=17,subfs=14)
    arrow(ax,[(807,251),(900,251)],color='orange')
    box(ax,900,205,330,92,'相机种子特征','1 × 384',color='orange',fs=17,subfs=14)
    arrow(ax,[(1230,251),(1320,251)],color='orange')
    txt(ax,1350,251,'送入下方迭代头',16,color=C['orange'],ha='left')

    txt(ax,50,360,'B   Camera Token：用一个可学习查询汇总解码后的上下文',18,color=C['green'],weight='bold',ha='left')
    box(ax,50,405,340,100,'Decoder 的上下文输出','CLS + 49 个可见 patch\n50 × 512',color='green',fs=16,subfs=13)
    arrow(ax,[(390,455),(477,455)],color='green')
    box(ax,477,405,330,100,'LayerNorm + Linear','512 → 384\n提供 50 个 K / V',color='green',fs=16,subfs=13)
    arrow(ax,[(807,455),(900,455)],color='green')
    box(ax,900,405,330,100,'Camera Reader','1 层 Cross-Attention + FFN\n384 维 · 6 heads',color='green',fs=17,subfs=12.5)
    box(ax,900,555,330,68,'可学习 Camera Query：1 × 384',color='green',fs=12.5)
    arrow(ax,[(1065,555),(1065,505)],color='green')
    txt(ax,1100,530,'Q',13,color=C['green'],ha='left')
    arrow(ax,[(1230,455),(1320,455)],color='green')
    box(ax,1320,405,430,100,'相机种子特征 → 迭代头','1 × 384',color='green',fs=17,subfs=14)
    txt(ax,50,560,'Reader 读取的是 Decoder 输出，因此这些上下文特征\n已经与 512 个高斯 token 做过联合自注意力。',13,ha='left',color=C['muted'])

    ax.plot([50,1750],[675,675],color=C['light'],lw=1)
    txt(ax,50,720,'C   相机迭代头：同一组 4 层 Transformer，循环使用 4 次',19,weight='bold',ha='left')
    txt(ax,50,760,'每轮读取同一个图像种子特征；首轮用可学习空状态作条件，后 3 轮用上一轮预测的相机代码作条件。',13,ha='left',color=C['muted'])
    stages=[(50,275,'条件调制','LayerNorm + AdaLN'),
            (390,275,'Transformer × 4 层','384 维 · 6 heads'),
            (730,275,'门控 + 种子残差','再做 LayerNorm'),
            (1070,275,'MLP 输出增量','384 → 192 → 3'),
            (1410,340,'累加相机代码','c(t) = c(t−1) + Δc(t)')]
    for j,(x,w,t,s) in enumerate(stages):
        box(ax,x,808,w,100,t,s,color='purple',fs=16,subfs=12.5)
        if j:
            px,pw,*_=stages[j-1]
            arrow(ax,[(px+pw,858),(x,858)],color='purple')
    arrow(ax,[(1580,908),(1580,967),(188,967),(188,908)],color='purple',dashed=True)
    txt(ax,884,950,'下一轮条件：上一轮代码 detach → Embedding → shift / scale / gate',12.5,color=C['purple'])
    txt(ax,50,1014,'4 次循环复用参数；仅条件反馈路径 detach，增量累加路径保留梯度。',12.5,ha='left',color=C['muted'])

    box(ax,50,1070,455,106,'最终相机代码 c = (a, tx, ty)','每张图输出 3 个数',color='orange',fs=18,subfs=14)
    arrow(ax,[(505,1123),(570,1123)],color='orange')
    box(ax,570,1070,535,106,'f = 560 · exp(a)，平移 tx / ty','参考深度 z = 5；旋转保持固定',color='orange',fs=17,subfs=13)
    arrow(ax,[(1105,1123),(1170,1123)],color='orange')
    box(ax,1170,1070,580,106,'与 512 个高斯一起进入可微渲染','重建图像 → 遮挡区域 MSE',color='teal',fs=17,subfs=14)
    arrow(ax,[(1460,1176),(1460,1230),(277,1230),(277,1176)],color='red',dashed=True)
    txt(ax,865,1214,'MSE 经渲染器训练相机分支，也训练高斯分支和主干',13,color=C['red'])
    ax.plot([50,1750],[1280,1280],color=C['light'],lw=1)
    txt(ax,50,1321,'相机分支末层零初始化：两种 camera 的初始相机均为 f = 560、tx = ty = 0。',14,ha='left')
    txt(ax,50,1367,'本图为基础三变体：使用重建监督，不使用相机标签。12 月 3 日新增的规范化 / 双裁剪扩展另有训练约束。',12.5,ha='left',color=C['muted'])
    return fig


def main():
    figures = [('01_architecture_overview', overview()),('02_camera_branch_detail',camera_detail())]
    with PdfPages(OUT/'camera_fixed_architecture.pdf') as pdf:
        for stem,fig in figures:
            fig.savefig(OUT/f'{stem}.png',dpi=160,facecolor='white')
            fig.savefig(OUT/f'{stem}.svg',facecolor='white')
            pdf.savefig(fig,facecolor='white')
            plt.close(fig)
    sources=[
        ROOT/'versions/imagenet_paper_exact_v2_20261202/src/paper_exact_gmae.py',
        ROOT/'versions/imagenet_camera_ddp_20261130/src/imagenet_camera_gmae.py',
        ROOT/'src/gmae.py',ROOT/'src/gmae_camera.py',
    ]
    runroot=Path('/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_paper_exact_v2_pinhole_20261202')
    sources += [runroot/f'{v}_vitb_pinhole560_pe2_b4096_seed44/config.json' for v in ['fixed','camera_head','camera_token']]
    manifest={'date_utc':'2026-12-04','scope':'ImageNet Paper-Exact v2 baseline; fixed / camera_head / camera_token',
              'source_files':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources],
              'artifacts':[p.name for p in sorted(OUT.iterdir()) if p.suffix in {'.png','.pdf','.svg'}]}
    (OUT/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()

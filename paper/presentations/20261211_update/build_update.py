from pathlib import Path
from copy import deepcopy
import json, hashlib, math
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager

ROOT=Path('/personal_fast_storage/GMAE')
OUT=ROOT/'paper/presentations/20261211_update'
AS=OUT/'assets'; AS.mkdir(exist_ok=True)
SHARED=Path('/projects/xts0030/public/cxx/gaussian_mae')
EV=SHARED/'evals'
EP=EV/'imagenet_ep100_decision_20261210'
AN=EV/'imagenet_pe2_anchors_and_s1fix_s3hard_20261210'
P0=EV/'imagenet_p0_lewm3d_s3hard_and_s1fix_fixed_20261211'
OLD=EV/'imagenet_pe2_s13_400ep_downstream_20261207'
CHK=EV/'imagenet_stage1_checkup4_20261209'
BACKUP=OUT/'GMAE_ImageNet1K_实验分析_20261210_更新前.pptx'
NAME='GMAE_ImageNet1K_实验分析_20261211_更新版'
prs=Presentation(BACKUP)
original=list(prs.slides)
records={}
def read(p):
 p=Path(p);raw=p.read_bytes();records[str(p)]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)};return json.loads(raw)
D=read(EP/'comparison.json')
S={r['id']:r for r in read(P0/'summary_comparison.json')['models']}
fontpath=ROOT/'paper/presentations/20261112_gmae_improvements/assets/fonts/NotoSansCJKsc-Regular.otf'
fontManager.addfont(str(fontpath));FONT='Noto Sans CJK SC'
plt.rcParams.update({'font.family':FONT,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#0F2942','text.color':'#0F2942','axes.titleweight':'bold','savefig.facecolor':'white'})
C={'ink':'0F2942','blue':'2563EB','teal':'0D9488','purple':'7C3AED','muted':'64748B','light':'F1F5F9','grid':'CBD5E1','red':'BE123C','white':'FFFFFF'}
def col(v):return RGBColor.from_string(C.get(v,v))
def clear(sh):
 el=sh._element;el.getparent().remove(el)
def settext(sh,text,size=None):
 tf=sh.text_frame
 p0=deepcopy(tf.paragraphs[0]._p)
 rpr=deepcopy(tf.paragraphs[0].runs[0]._r.rPr) if tf.paragraphs[0].runs and tf.paragraphs[0].runs[0]._r.rPr is not None else None
 props=deepcopy(p0.pPr) if p0.pPr is not None else None
 tf.clear();tf.word_wrap=True;tf.auto_size=MSO_AUTO_SIZE.NONE
 for i,line in enumerate(text.split('\n')):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
  if props is not None:
   if p._p.pPr is not None:p._p.remove(p._p.pPr)
   p._p.insert(0,deepcopy(props))
  r=p.add_run();r.text=line
  if rpr is not None:r._r.insert(0,deepcopy(rpr))
  if size:r.font.size=Pt(size)
  r.font.name=FONT
  for n in r._r.get_or_add_rPr().xpath('./a:ea'):n.set('typeface',FONT)
 return sh
def tx(s,x,y,w,h,text,sz=12,color='ink',bold=False,align=PP_ALIGN.LEFT):
 sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame;tf.word_wrap=True;tf.auto_size=MSO_AUTO_SIZE.NONE
 tf.margin_left=tf.margin_right=Inches(.03);tf.margin_top=tf.margin_bottom=Inches(.015)
 for i,t in enumerate(text.split('\n')):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.alignment=align;p.space_after=Pt(5);p.space_before=Pt(0);p.line_spacing=1.12
  r=p.add_run();r.text=t;r.font.name=FONT;r.font.size=Pt(sz);r.font.bold=bold;r.font.color.rgb=col(color)
  n=OxmlElement('a:ea');n.set('typeface',FONT);r._r.get_or_add_rPr().append(n)
 return sh
def box(s,x,y,w,h,fill='white'):
 sh=s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x),Inches(y),Inches(w),Inches(h));sh.fill.solid();sh.fill.fore_color.rgb=col(fill);sh.line.fill.background();return sh
def table(s,x,y,widths,heads,rows,rowh=.47,sz=11):
 sh=s.shapes.add_table(len(rows)+1,len(heads), Inches(x),Inches(y), Inches(sum(widths)), Inches(rowh*(len(rows)+1)))
 t=sh.table
 for i,w in enumerate(widths):t.columns[i].width=Inches(w)
 for i,row in enumerate([heads]+rows):
  t.rows[i].height=Inches(rowh)
  for j,value in enumerate(row):
   cell=t.cell(i,j);cell.text=str(value);cell.margin_left=cell.margin_right=Inches(.07);cell.margin_top=cell.margin_bottom=Inches(.03)
   cell.vertical_anchor=MSO_ANCHOR.MIDDLE;cell.fill.solid();cell.fill.fore_color.rgb=col('ink' if i==0 else ('white' if i%2 else 'light'))
   for p in cell.text_frame.paragraphs:
    p.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER;p.space_before=p.space_after=Pt(0)
    for r in p.runs:r.font.name=FONT;r.font.size=Pt(sz);r.font.bold=(i==0 or j==0);r.font.color.rgb=col('white' if i==0 else 'ink')
 return sh
def replace_pic(s,index,path):
 old=s.shapes[index];left,top,w,h=old.left,old.top,old.width,old.height;clear(old);s.shapes.add_picture(str(path),left,top,width=w,height=h)
def note(s,body,paths=[]):
 s.notes_slide.notes_text_frame.text=body+'\n\n核对日期：2026-12-11 UTC。数据来源：\n'+'\n'.join(str(p) for p in paths)
def newslide(tag,title,subtitle):
 s=prs.slides.add_slide(prs.slide_layouts[6])
 for q in list(original[1].shapes)[:10]:s.shapes._spTree.insert_element_before(deepcopy(q._element),'p:extLst')
 settext(s.shapes[3],tag);settext(s.shapes[4],title);settext(s.shapes[5],subtitle)
 return s

# Page 1 and 2: current conclusions.
s=original[0]
settext(s.shapes[7],'Online LP 42.82% → 61.34%')
settext(s.shapes[12],'裁剪几何改善，表征仍有代价')
settext(s.shapes[17],'100ep 已评：Cached LP +0.35pp')
settext(s.shapes[26],'重建与相机干预 · VOC 前景 / 21类探针 · k-NN / Cached / Online LP',10)
settext(s.shapes[28],'原始结果与完成回执已核对 · 更新至 2026-12-11 UTC',10.5)
s=original[1]
settext(s.shapes[5],'加入同轮次 Fixed 对照、21 类语义探针与 LeWM 100ep 结果，区分相机依赖、裁剪等变与语义表现')
settext(s.shapes[15],'验证 Fixed / Head / Token 与动态前缀计数。\n• Head 的增益主要体现于 CLS\n• v1 最终 Online LP 为 42.82%\n• Count-only 的 rFID 达 109–118')
settext(s.shapes[22],'联合修复学习率、PatchEmbed、归一化、RandAug、CLS 与透视投影。\n• 最终 Online LP 达 61.34%\n• Head 相机仍接近全局常数')
settext(s.shapes[29],'S1Fix 改善裁剪等变，但同轮次下仍有语义代价。\n• S1Fix Fixed cLP 49.28%\n• S1Fix Head cLP 44.15%\n• 相机依赖不等于物理相机正确')
settext(s.shapes[35],'LeWM3D + S3Hard（已评）',11.8)
settext(s.shapes[36],'100ep 正式下游结果已到位。\n• cLP 46.55%，较无 WM +0.35pp\n• rFID 95.87 → 87.64\n• 语义收益仍需补测与复现')
settext(s.shapes[40],'61.34%')
settext(s.shapes[42],'400ep 主干；90ep Online LARS 末轮 mean+CLS。较 v1 +18.52pp，较 PE2 Fixed +0.75pp。')
settext(s.shapes[45],'49.28%');settext(s.shapes[46],'S1Fix Fixed · 100ep Cached LP')
settext(s.shapes[47],'相对同轮 PE2 Fixed +3.588pp；50K 图像配对 95% CI 为 +3.200 至 +3.978pp。')
settext(s.shapes[50],'−76.8%');settext(s.shapes[51],'S1Fix Head · 裁剪 log-f 误差')
settext(s.shapes[52],'同轮相对 Fixed：MAE 0.3472 → 0.0807；但 VOC21 mIoU 35.01% → 30.03%。')
settext(s.shapes[55],'+0.350pp');settext(s.shapes[56],'LeWM 的同轮 Cached LP 增益')
settext(s.shapes[57],'S1Fix+S3Hard 46.204% → 加 LeWM 46.554%；仍低于 S1Fix Fixed 49.282%。')

# Page 3: final-online protocol instead of best-online values.
s=original[2]
settext(s.shapes[4],'Paper-Exact v2：联合配方对齐显著提升冻结表征（42.82% → 61.34%）',21)
settext(s.shapes[5],'均为 400ep 主干；Online LP 统一报告第 90 轮末值。多项配方同时变化，不能归因于单独的透视相机。')
settext(s.shapes[18],'Head / Token：收益依赖评测任务')
settext(s.shapes[19],'▪ Head 读取 Encoder CLS：PE2 最终 Online LP 为 61.34%，比 Fixed 高 0.75pp；但 k-NN 为 24.18%，低于 Fixed 26.84%。\n▪ Token 的相机读取分支位于解码端：m0 MSE 为 0.01219，优于 Head 0.01334；完整 90ep Online LP 尚无完成回执。',9.7)
# Replace chart with verified current native plotted values.
v1=[41.234,42.816,40.250]
pe2=[read(OLD/'results'/m/'online_linear_probe_90ep/completion.json')['final_val']['lars_mean_cls']['val_top1'] for m in ['pe2_fixed_400ep','pe2_head_400ep']]
fig,axs=plt.subplots(1,2,figsize=(10.8,6.16),gridspec_kw={'width_ratios':[1.35,1]})
labels=['v1\nFixed','v1\nHead','v1\nToken','PE2\nFixed','PE2\nHead'];vals=v1+pe2
axs[0].bar(range(5),vals,color=['#94A3B8']*3+['#2563EB','#0D9488'],width=.65)
for i,v in enumerate(vals):axs[0].text(i,v+1,f'{v:.2f}',ha='center',fontsize=12,fontweight='bold')
axs[0].set(xticks=range(5),xticklabels=labels,ylim=(0,70),ylabel='ImageNet Top-1 (%)');axs[0].set_title('Online LP：90ep 末轮',pad=14)
rows=['pe2_fixed_400ep','pe2_head_400ep','pe2_token_400ep'];ys=range(3)
axs[1].barh(ys,[S[k]['rfid'] for k in rows],color=['#0F2942','#2563EB','#7C3AED'],height=.55)
axs[1].set(yticks=ys,yticklabels=['PE2 Fixed','PE2 Head','PE2 Token'],xlim=(0,60),xlabel='50K rFID ↓');axs[1].invert_yaxis();axs[1].set_title('重建：Head 并非最优',pad=14)
for y,k in zip(ys,rows):axs[1].text(S[k]['rfid']+.6,y,f'{S[k]["rfid"]:.2f}',va='center',fontsize=12)
for a in axs:a.grid(axis='y' if a==axs[0] else 'x',alpha=.2);a.set_axisbelow(True)
fig.tight_layout(pad=1.4);fig.savefig(AS/'recipe_updated.png',dpi=200);fig.savefig(AS/'recipe_updated.pdf');plt.close(fig)
replace_pic(s,11,AS/'recipe_updated.png')

# Page 4: tighten evidence claims without changing the historical diagnostic chart.
s=original[3]
settext(s.shapes[5],'当前 PE2 实验出现相机近常数解；Count-only 的计数干预显示前缀槽位相互影响，尚不能推断机制普适性。')
settext(s.shapes[15],'▪ 实测：PE2 Head 焦距 470.7 ± 0.06 px，锁为全局均值后的 MSE 增量近零；Token 的 std 约 0.01 px。\n▪ 平移等价：相机 (tx, ty) 偏移可由高斯 (xi, yi) 反向补偿。\n▪ 缩放–XY / 尺度：焦距缩放可被高斯坐标与尺度调整吸收。\n▪ 缩放–深度：整体深度变化也可补偿焦距；原版 xy 范围限制还可能造成画面白边。',9.4)
settext(s.shapes[18],'Count-only：当前配方的负结果')
settext(s.shapes[19],'▪ cc=0.003 将 K 压至约 136–192；4 组检查点的 rFID 为 109–118，最终 Online LP 为 35.54%–40.90%。\n▪ count_head512 中 K 从 128 增至 192，前 128 个高斯的 xyz 平均漂移 0.061–0.112，表明槽位并非独立前缀。\n▪ Count Fixed 比同家族 v1 Fixed 低 0.334pp；各检查点训练预算不同，不能笼统判定计数机制无效。',9.3)


# Replace stale Count-only best-online plot with matched-family final-online comparison.
countids=['count_fixed1024','count_head1024','count_token1024','count_head512']
countvalues=[read(EV/'imagenet_stopped7_downstream_20261205/results'/m/'online_linear_probe_90ep/completion.json')['final_val']['lars_mean_cls']['val_top1'] for m in countids]
fig,ax=plt.subplots(figsize=(8,5.6))
x=list(range(4));base=[41.234,42.816,40.250,42.816]
ax.bar([i-.18 for i in x],base,width=.34,color='#94A3B8',label='同相机变体 v1 · K=512')
ax.bar([i+.18 for i in x],countvalues,width=.34,color='#2563EB',label='Count-only 检查点')
for i,(a,b) in enumerate(zip(base,countvalues)):
 ax.text(i-.18,a+.7,f'{a:.2f}',ha='center',fontsize=10)
 ax.text(i+.18,b+.7,f'{b:.2f}',ha='center',fontsize=10)
ax.set(xticks=x,xticklabels=['Fixed\nmax1024','Head\nmax1024','Token\nmax1024','Head\nmax512'],ylim=(0,52),ylabel='Online Mean+CLS Top-1 (%)')
ax.set_title('Count-only：相对同家族的描述性对照',fontsize=15,pad=15)
ax.legend(loc='upper center',fontsize=10,ncol=2,frameon=False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.tight_layout(pad=1.4);fig.savefig(AS/'count_updated.png',dpi=200);fig.savefig(AS/'count_updated.pdf');plt.close(fig)
replace_pic(s,11,AS/'count_updated.png')
note(s,'Count-only比较使用各自已完成Online LP末轮，各预训练检查点预算不同，仅为描述性结果，不能归因为计数模块单项因果效应。PE2和v1配方差异很大，不以PE2作为Count-only的同配基线。相机敏感性与真实相机参数正确性不同。',[EV/'imagenet_stopped7_downstream_20261205/manifest.json',ROOT/'paper/training_reports/20261205_all_imagenet_audit/architecture_audit.md'])

# Page 5: add formally completed new evaluations and exact checkpoint epochs.
s=original[4]
settext(s.shapes[4],'CamSymBreak：方案与已完成下游结果（含最新 LeWM / Fixed 对照）',21)
settext(s.shapes[5],'下表按实际评测检查点标注轮次；VOC 为 L16 二值前景 IoU，Cached LP 与 Online LP 分开报告。')
settext(s.shapes[17],'离线焦距伪标签与裁剪感知内参变换，为相机分支提供额外约束。伪标签相关性反映对教师的拟合，不能直接视作真实物理尺度恢复。',9.2)
settext(s.shapes[21],'不透明度加权质心归零 + XY 半径规范化，含 soft / hard 模式。单用 S3Hard 尚未诱导逐图相机分化；新增组合结果显示收益与代价并存。',9.2)
clear(s.shapes[22])
rows=[
 ['PE2 Head','400','0.01334','49.81','≈0','29.92%','58.69%','近常数；Online LP 61.34%'],
 ['S3Hard Head','197*','0.00909','63.81','≈0','31.88%','48.33%','200ep 训练的 best 检查点'],
 ['旧 S1+S3 Head','375*','0.02106','214.24','+0.02596','25.23%','50.63%','400ep 训练的 best 检查点'],
 ['S1Fix Head','92*','0.01070','69.66','+0.06665','31.15%','43.67%','exact ep100 分类另见第 7 页'],
 ['S2 Weak Head','192*','0.01416','77.31','+0.03689','27.58%','45.48%','历史快照；当前训练见第 10 页'],
 ['S1Fix + S3Hard','100','0.01175','95.87','+0.04164','32.14%','46.20%','已补齐；重建仍有代价'],
 ['+ LeWM3D Head','100','0.01062','87.64','+0.03911','33.64%','46.55%','相对上一行：cLP +0.35pp'],
 ['S1Fix Fixed','100','0.01713','49.52','不适用','30.01%','49.28%','固定相机；同轮缓存分类最高'],
]
table(s,.55,3.24,[2.0,.7,1, .85,1.05,1.18,1.1,4.35],['模型','ckpt ep','m0 MSE ↓','rFID ↓','相机 cfΔ','前景 IoU ↑','cLP ↑','结果解读'],rows,rowh=.375,sz=9)
tx(s,.57,6.67,12.2,.27,'* best / 历史快照不能直接替代同轮比较；cfΔ 使用 4096 张相机干预集；m0 MSE / rFID 使用 50K。',9,'muted')

# Page 6: anchors and readout effect.
s=original[5]
settext(s.shapes[4],'同轮次锚点已补齐：S1Fix Fixed 缓存分类最高，Head 仍有代价',21)
settext(s.shapes[5],'分类图使用精确 ep100；新增 ep200 锚点也已完成。不同主干 / readout 的有效秩需分别解读。')
for idx,text in [(15,'1. Fixed 对照改变了原先的结论'),(16,'精确 ep100：S1Fix Fixed cLP 49.282%，高于 PE2 Fixed 45.694%。S1Fix Head 仅 44.152%，相对自身 Fixed 低 5.130pp；不能将改善全部归因于可学习相机。'),(20,'2. +S3Hard 保留相机依赖，但仍有代价'),(21,'组合 cLP 46.204%，接近同轮 PE2 Head 46.242%；二值前景 IoU 32.14%，但 rFID 95.87 高于 S1Fix 的 ep92 快照 69.66。不能再概括为“不伤重建”。'),(25,'3. ep200 与有效秩：不能只看一个分数'),(26,'PE2 ep200 Fixed / Head cLP 为 51.49% / 52.12%；S3Hard ep197 为 48.33%。加 LeWM 后 CLS 有效秩 7.50→11.84，Mean 38.03→31.33，变化并非全面上升。')]:settext(s.shapes[idx],text,10 if idx in [16,21,26] else 10.5)
fig,ax=plt.subplots(figsize=(8,5.9))
labels=['PE2 Fixed','PE2 Head','S1Fix Fixed','S1Fix Head','S1Fix + S3Hard','+ LeWM3D'];vals=[45.694,46.242,49.282,44.152,46.204,46.554]
ax.barh(range(6),vals,color=['#94A3B8','#2563EB','#0D9488','#60A5FA','#8B5CF6','#7C3AED'],height=.62)
ax.set(yticks=range(6),yticklabels=labels,xlim=(0,55),xlabel='Cached Mean+CLS Top-1 (%) · 精确 ep100');ax.invert_yaxis()
for i,v in enumerate(vals):ax.text(v+.5,i,f'{v:.3f}',va='center',fontsize=13,fontweight='bold')
ax.set_title('统一 Cached LP：90ep 头末轮',fontsize=15,pad=16);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.tight_layout(pad=1.5);fig.savefig(AS/'ep100_classification.png',dpi=200);fig.savefig(AS/'ep100_classification.pdf');plt.close(fig)
replace_pic(s,11,AS/'ep100_classification.png')

# New page 7: exact epoch paired semantic/geometric comparison.
exact=newslide('06 · 新增同轮证据','精确 ep100：裁剪几何改善，但分类与 21 类语义探针存在下降','主干均为 cosine=400ep 日程的第 100 轮；ImageNet 50K；VOC21 报告 3 个探针 seed 的均值 ± SD。')
order=['pe2_fixed_100ep','pe2_head_100ep','s1fix_fixed_100ep','s1fix_head_100ep'];names=['PE2 Fixed','PE2 Head','S1Fix Fixed','S1Fix Head']
rows=[]
for k,n in zip(order,names):
 d=D['tables'][k];rows.append([n,f'{d["top1_pct"]:.3f}%',f'{d["top5_pct"]:.3f}%',f'{d["voc_miou_pct"]:.2f} ± {d["voc_seed_sd_pp"]:.2f}',f'{d["focal_mae"]:.4f}',f'{d["shift_mae_px"]:.2f}'])
table(exact,.55,1.6,[2.2,1.6,1.6,2.5,2.1,2.23],['精确 ep100','cLP Top-1 ↑','Top-5 ↑','VOC21 mIoU % ↑','裁剪 log-f MAE ↓','裁剪位移 MAE px ↓'],rows,rowh=.59,sz=11.5)
box(exact,.55,4.72,6.0,1.95,'light');box(exact,6.73,4.72,6.05,1.95,'light')
tx(exact,.72,4.85,5.66,.38,'表征对照：S1Fix Head − S1Fix Fixed',13,'ink',True)
tx(exact,.72,5.33,5.66,1.17,'Top-1：−5.130pp [−5.530, −4.716]\nVOC21：−4.976pp [−6.011, −3.983]\nS1Fix Fixed − PE2 Fixed：Top-1 +3.588pp。',12)
tx(exact,6.9,4.85,5.71,.38,'几何对照：S1Fix Head 更符合裁剪变换',13,'ink',True)
tx(exact,6.9,5.33,5.71,1.17,'log-f MAE 下降 76.8%；位移 MAE 下降 28.7%。\n这是已知双裁剪变换的一致性测试。\n尚不能据此证明真实物理相机或 3D 几何恢复。',12)
tx(exact,.58,6.75,12.15,.26,'方括号为图像配对 bootstrap 95% CI（5000 次）；3 个 seed 属于探针头，不是 3 次主干预训练。',9,'muted')
note(exact,'精确 epoch100 与历史 best.pt 结果严格分开。Top1 与 Top5 为冻结 mean+CLS Cached LP 90轮最后一轮；VOC21使用21类冻结像素探针，三head seed为17/44/71。CI对图像配对重采样，不能代表跨预训练seed不确定性。相对裁剪几何源图数5000、VOC val1449。',[EP/'comparison.json',EP/'manifest.json',EP/'available_arms_completed.json'])

# Original page 7 -> 8, latest observed validation curves and final values.
s=original[6]
settext(s.shapes[3],'07 · 世界模型进展')
settext(s.shapes[4],'LeWM3D：+S3Hard 已完成 100ep，动作预测优于沿用原特征',21)
settext(s.shapes[5],'最终动作预测 MSE 0.03289 vs 沿用原特征 0.09438；训练验证与正式下游结果分开汇报。')
settext(s.shapes[15], '▪ 相机输出 SIGReg(c/σ)：约束相机输出分布，用作防止相机坍缩的设计。\n▪ 编码器潜状态 SIGReg(z)：对无 LayerNorm 的潜投影施加分布正则，旨在缓解维度坍塌；避免直接约束高斯坐标。\n▪ 相机动作预测器 P(zA, aA→B)：以双裁剪几何变换为动作，用 AdaLN-Zero 残差 MLP 对称预测另一视角潜状态。\n▪ 保留交叉渲染 detach-gaussians；新增相机 / 特征正则并移除原相机锚定，独立贡献需要匹配消融。',9.5)
settext(s.shapes[18],'100ep 终点：机制信号与未决问题')
settext(s.shapes[19],'▪ +S3Hard 最终 pred / 沿用特征对照为 0.03289 / 0.09438（下降 65.2%）；动作打乱额外误差 +0.12339。\n▪ 最终 masked MSE 0.017404；best 为 ep99 的 0.017329。训练内潜变量有效秩 23.73。\n▪ z 最小维 std 0.122；潜变量秩与 Encoder CLS / Mean 的秩不同，不能互相替代。',9.5)
if (AS/'lewm_latest_curves.png').exists():replace_pic(s,11,AS/'lewm_latest_curves.png')

# New page 9: matched LeWM ablation and remaining boundaries.
wm=newslide('08 · 新增 LeWM 正式评测','加 LeWM：重建与部分下游改善，尚未形成全面语义优势','同为 100ep 的 S1Fix + S3Hard Head；冻结编码器；以下指标均有对应阶段完成回执。')
rows=[['Cached LP / Mean+CLS Top-1 ↑','46.204%','46.554%','+0.350pp'],['k-NN / Mean+CLS Top-1 ↑','12.562%','13.382%','+0.820pp'],['50K m0 MSE ↓','0.011754','0.010620','−9.65%'],['50K rFID ↓','95.87','87.64','−8.23'],['VOC L16 二值前景 IoU ↑','32.14%','33.64%','+1.50pp'],['BSDS L64 ODS ↑','0.3334','0.3618','+0.0284'],['锁均值相机 MSE 增量','+0.04164','+0.03911','仍有相机依赖'],['Encoder 有效秩：CLS / Mean','7.50 / 38.03','11.84 / 31.33','不同 readout 方向不同']]
table(wm,.55,1.53,[4.5,2.5,2.5,2.73],['指标 / 口径','无 LeWM','加 LeWM','变化'],rows,rowh=.49,sz=11.5)
box(wm,.55,6.13,12.23,.65,'light')
tx(wm,.74,6.21,11.86,.48,'LP / k-NN 仍未超过相应 Fixed 基准；LeWM 的 VOC21 / 配对 CI 待补。相机与特征正则同时调整，预测任务独立贡献待消融。',11.5,'ink',True)
note(wm,'同轮主干：无WM取原训练best.pt，best epoch100；WM用exact final epoch100（并非epoch99 best）。VOC L16为逐图binary foreground mean_image_iou，不是VOC21 mIoU；BSDS为depth layer edges ODS，不证明真实深度。比较为单主干seed44描述性差值，尚无LeWM配对CI或多主干seed验证。',[AN/'manifest.json',P0/'manifest.json',P0/'summary_comparison.json',P0/'results/lewm3d_s1fix_s3hard_head_100ep/evaluation/cached_probe/completion.json',P0/'results/lewm3d_s1fix_s3hard_head_100ep/evaluation/voc/completion.json'])

# Original page 8 -> 10 is filled from live status, when available.
s=original[7]
settext(s.shapes[3],'09 · 训练状态')
settext(s.shapes[4],'ImageNet 训练状态：完成、运行与等待恢复分别列出',21)
settext(s.shapes[5],'2026-12-11 05:05 UTC 快照：原 7 条路线中 2 条完成、3 条运行、2 条抢占后等待恢复；新增 Fixed 延长线另列。')
clear(s.shapes[10])
statuspath=OUT/'source_status.json'
if statuspath.exists():
 status=read(statuspath)
 # Rows populated below from an audited compact handoff.
rows=[['LeWM + S3Hard Head','已完成','100 / 100','0.017404','pred 0.03289 / null 0.09438','正式下游已完成'],['LeWM S1Fix Head','运行中','待快照','—','—','100ep 后正式评测'],['LeWM S1Fix Token','运行中','待快照','—','—','100ep 后正式评测'],['S1Fix Token','运行中','待快照','—','—','100ep 后正式评测'],['Exp3：S1Fix + S2 Head','已完成','100 / 100','0.017180','best 0.017172','该组合正式下游待补'],['S3 Relay：Hard Fixed','等待恢复','189 / 200','—','旧 job STOPPED','续跑 operation 处理中'],['S2 → S23Hard','等待恢复','274 / 400','—','旧 job STOPPED','续跑 operation 处理中']]
compact=OUT/'status_rows.json'
if compact.exists():rows=read(compact)['rows']
table(s,.55,1.52,[2.5,1.15,1.25,1.4,3,2.93],['路线 / 当前阶段','状态','轮次','最新 Val MSE','关键指标 / 说明','下游与后续阶段'],rows,rowh=.56,sz=10.4)
settext(s.shapes[12], '状态以平台 job 与模型回执交叉核对；主干完成不等于全部评测完成。新增 S1Fix Fixed 100→200ep 正在运行。恢复请求尚未返回新 job 时不计作训练已恢复，不沿用旧 ETA。',10)

# Original page 9 -> 11: replace already-completed next steps with actual gaps.
s=original[8]
settext(s.shapes[3],'10 · 更新后结论')
settext(s.shapes[4],'下一步：先验证收益来源，再决定延长哪条路线',22)
settext(s.shapes[5],'同轮锚点与首个 LeWM 组合已完成；当前主要缺口是 LeWM 的语义 / 几何成套评测与独立复现。')
settext(s.shapes[13],'P0 · 继续补齐已规划证据')
settext(s.shapes[14],'补齐 LeWM 与 S1Fix+S2 的评测')
settext(s.shapes[15],'▪ LeWM + S3Hard：已有重建、相机干预、前景 / 边缘、k-NN、Cached LP；下一步补 VOC21、裁剪几何与配对 CI。\n▪ LeWM Head / Token、S1Fix Token：主干达到 100ep 后沿用同协议评测。\n▪ S1Fix + S2 已完成主干；完成后的统一下游结果需单列，不能继续写“即将完训”。',10.5)
settext(s.shapes[19],'P1 · 重点对照与归因')
settext(s.shapes[20],'保留 S1Fix Fixed 分类基准')
settext(s.shapes[21],'▪ Fixed ep100 的 cLP 为 49.282%，当前强于所有新 Head 组合；100→200ep 延长线已启动，等待结果。\n▪ 双裁剪每图使用两视图，并改变增强与坐标范围；收益目前属于联合设置，不能归于相机单因素。\n▪ 用多主干 seed 复现 +0.350pp 的 LeWM 增益；将语义、重建与几何分别设为判据。',10.5)
settext(s.shapes[25],'P2 · 汇报与论文结论')
settext(s.shapes[26],'保留四阶段叙事，收紧因果主张')
settext(s.shapes[27],'▪ 配方对齐：最终 Online LP 61.336%，是联合配方结果。\n▪ S1Fix：裁剪等变更准，但同轮 Head 的语义指标下降。\n▪ LeWM 同时改变相机与特征正则；当前收益属于整套方案，预测任务的独立贡献需匹配消融。\n▪ 相机反事实依赖、二值前景 IoU、VOC21 语义 mIoU 各自回答不同问题。',10.5)
settext(s.shapes[29],'当前证据支持：S1Fix Fixed 是强缓存分类对照；S1Fix Head 改善裁剪几何；LeWM 带来小幅分类及重建收益。真实相机恢复与普适语义增益仍待验证。',11)

# Arrange all 11 pages, update footers and attach sources.
sequence=original[:6]+[exact,original[6],wm,original[7],original[8]]
ids={id(sl):entry for sl,entry in zip(list(prs.slides),list(prs.slides._sldIdLst))}
for entry in list(prs.slides._sldIdLst):prs.slides._sldIdLst.remove(entry)
for sl in sequence:prs.slides._sldIdLst.append(ids[id(sl)])
for i,s in enumerate(prs.slides,1):
 for sh in s.shapes:
  if sh.has_text_frame:
   if 'Gaussian MAE · ImageNet-1K 改进实验阶段性分析' in sh.text:settext(sh,'Gaussian MAE · ImageNet-1K 改进实验阶段性分析（更新 2026-12-11）')
   if sh.top>Inches(7) and ' / ' in sh.text and len(sh.text)<12:settext(sh,f'{i} / 11')
 if not s.notes_slide.notes_text_frame.text.strip():
  note(s,'本页更新：统一最终与best口径；依据原始回执修正实时进度和结论。Cached LP为90轮头末值，Online LP为90轮在线探针末值。主干seed44。历史best检查点在表中单独标注，不能视作精确ep100结果。',[EP/'comparison.json',AN/'manifest.json',P0/'manifest.json',P0/'summary_comparison.json'])
note(original[7], '状态快照截至2026-12-11 05:05 UTC。平台状态和模型progress/completion交叉核对。训练epoch可尚未完成，表内Val标明最近完整验证epoch。部分100/200ep阶段仍使用cosine400ep日程。', [statuspath, OUT/'status_rows.json'])
for sl in list(prs.slides)[1:]:
 for sh in sl.shapes:
  if sh.has_text_frame and len(sh.text)>95 and sh.height>Inches(.65):
   for p in sh.text_frame.paragraphs:
    for r in p.runs:r.font.bold=False;r.font.color.rgb=col('ink')
read(OUT/'latest_evidence.json')
prs.core_properties.title='GMAE ImageNet-1K 实验分析（2026-12-11 更新）'
prs.save(OUT/(NAME+'.pptx'))
(OUT/'source_manifest.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
(OUT/'slide_text.json').write_text(json.dumps([{'page':i,'text':[sh.text for sh in s.shapes if sh.has_text_frame],'tables':[[[c.text for c in r.cells] for r in sh.table.rows] for sh in s.shapes if sh.has_table]} for i,s in enumerate(prs.slides,1)],ensure_ascii=False,indent=2))
print(OUT/(NAME+'.pptx'))

from theme_base import *
import shutil

def visual(sl,name,caption='',note='',height=4.48,y=2.02):
    image(sl,VIS/(name+'.png'),.62,y,12.05,height)
    if caption:callout(sl,caption,y=6.59,h=.28,size=11)
    if note:sl.notes_slide.notes_text_frame.text+='\n图像说明：'+note

def flow(sl,items,y=2.55,width=2.65,gap=.42,height=1.35):
    x=.65
    for i,(title,detail,color) in enumerate(items):
        rect(sl,x,y,width,height,LIGHT,radius=True)
        text(sl,title,x+.16,y+.18,width-.32,.48,20,color,True)
        text(sl,detail,x+.16,y+.78,width-.32,height-.85,15,INK)
        if i<len(items)-1:text(sl,'→',x+width+.05,y+.4,gap-.1,.5,25,MUTED,True)
        x+=width+gap

# 01 — begin with tasks, not a leaderboard.
s=new('GMAE 下游任务：从任务到真实预测','任务详解与结果可视化  /  2026年11月13日',dark=True,source='report',note='本版按用户要求重构讲述顺序：先讲任务输入、输出、标签与评价，再看真实图像预测和总体结果。真实案例直接读取已完成实验的预测，不重新训练或推理。正文以图像和图表为主，完整数字表放在附录。')
text(s,'一张人脸图像，\n模型究竟需要完成什么？',.84,2.35,8.6,1.55,32,WHITE,True)
text(s,'识别属性  →  找到五点位置  →  从图库找回原图',.88,4.35,11.4,.65,23,'BED4E5')
image(s,VIS/'task_sample.png',10.25,2.18,2.25,2.65)
text(s,'真实测试图：182638.jpg',9.75,5.02,3.0,.3,11,'BED4E5',align=PP_ALIGN.CENTER)
rect(s,.84,5.67,11.65,.69,'203D57',radius=True)
text(s,'先看任务与目标，再看预测示例、总体表现和失败原因。',1.05,5.86,11.2,.4,21,WHITE)

# 02
s=new('三个任务，要求模型输出三种不同的答案','先把任务讲清楚','都使用CelebA图像，但监督标签、输出形式和评价方法不同。',source='protocol',note='属性识别是40个独立二元标签，不是40选1。五点定位是10个连续坐标。检索是不训练分类头、直接用特征相似度从图库找回同一文件原图，不能当作跨照片身份识别。')
image(s,VIS/'task_sample.png',.82,2.46,2.10,2.5)
text(s,'同一张图',.92,5.16,1.9,.4,18,MUTED,align=PP_ALIGN.CENTER)
for y,c,t,o,e in [(2.18,BLUE,'任务① 属性识别','输出：微笑 / 眼镜 / 帽子…各自有或没有','评价：40项属性的平均AP'),(3.66,TEAL,'任务② 五点定位','输出：双眼、鼻尖、两嘴角的坐标','评价：预测点离真实点有多远'),(5.14,ORANGE,'任务③ 同图检索','输出：图库中最相似图像的排序','评价：正确原图是否排在前1 / 5 / 10')]:
    text(s,'→',3.1,y+.38,.6,.5,25,c,True)
    rect(s,3.85,y,8.8,1.26,LIGHT,radius=True)
    text(s,t,4.08,y+.12,8.3,.35,21,c,True)
    text(s,o,4.08,y+.56,8.3,.3,17,INK)
    text(s,e,4.08,y+.93,8.3,.25,13,MUTED)

# 03
s=new('下游评价：看预训练表征能否支持新任务','共同的实验方式','GMAE已经预训练；这次固定encoder，只训练任务头或直接检索。',source='protocol',note='预训练重建质量不等于下游任务质量。冻结encoder提供特征；属性和定位头通过标签训练，检索不训练头。Gaussian渲染器、动态数量策略和S3不走本次下游推理路径，所以不能据此评价完整方法的全部收益。')
flow(s,[('真实图像','完整 / 部分patch可见',BLUE),('冻结 encoder','参数保持固定',NAVY),('图像特征','属性384维 / 定位6144维',TEAL),('任务输出','40项标签 / 10坐标 / 排名',ORANGE)],width=2.65,gap=.47,height=1.75)
rect(s,6.88,4.65,5.62,1.4,'EDF6F3',radius=True)
text(s,'属性 / 定位：训练一个任务头',7.1,4.87,5.13,.4,21,TEAL,True)
text(s,'线性层，或带非线性的MLP；只更新这里。',7.1,5.47,5.05,.4,17,INK)
text(s,'同图检索：直接比较两个特征的相似度。',.92,5.10,5.45,.86,20,BLUE,True)
callout(s,'本次评估的是encoder表征，不是重建图像是否好看，也没有测试S3追加控制器。',y=6.49,size=14)

# 04
s=new('任务① 属性识别：一张图可以同时有多个标签','输入、标签与目标','40个属性分别判断；下图只选5项说明，不是只训练5个类别。',source='protocol',note='图中属性来自官方CelebA标注，不是人工猜测。正例为标签1，负例为标签0。模型输出40个sigmoid概率，每个属性使用自己在验证集上选出的阈值。不同属性不是互斥类别。示例按官方顺序第一个指定属性阳性选取，与模型优劣无关。')
visual(s,'attr_task_example','真实测试图与官方标签；多标签问题，不是40选1。')

# 05
s=new('属性预测怎么变成一个可以评价的结果？','属性任务的训练与测试','训练时学习标签；测试时先产生概率，再按固定规则统计表现。',source='protocol',note='BCE训练40个二元输出。概率阈值来自所选checkpoint的干净验证集，各属性各模型可以不同，不是统一0.5。AP使用概率排序，无需二值阈值；F1需要二值判断。PR曲线和AP的含义下一页说明。')
flow(s,[('训练图片＋40个标签','教任务头学会判断',BLUE),('每属性一个概率','例如“有眼镜”的分数',TEAL),('两个评价角度','排序质量 / 二元判断',ORANGE)],width=3.7,gap=.40,height=1.55)
rect(s,.82,4.64,5.64,1.36,'EDF3FB',radius=True);rect(s,6.75,4.64,5.64,1.36,'EDF6F3',radius=True)
text(s,'AP：有属性的图，能否排在前面？',1.02,4.88,5.20,.47,20,BLUE,True)
text(s,'不需要先选一个“有 / 无”阈值。',1.02,5.5,5.2,.34,16,INK)
text(s,'F1：最后判断“有 / 无”是否准确？',6.95,4.88,5.20,.47,20,TEAL,True)
text(s,'阈值仅由验证集确定，测试时固定。',6.95,5.5,5.2,.34,16,INK)
callout(s,'不能把macro AP称为“属性准确率”，两者衡量的对象不同。',y=6.49,size=14)

# 06
s=new('AP看的是：正例是否集中排在前面','用一个小例子理解指标','下面是6张图的排序示意；不是本实验的实际测试分数。',source='protocol',note='排序A正例位置1/2/4，对应precision1/1/.75，AP为91.7%；B位置1/3/5，对应1/.667/.6，AP约75.6%。这些数字仅用于解释AP，不是正式结果。实际每属性有19962个测试样本，最终macro AP是40项AP的等权平均。')
for y,label,order in [(2.35,'排序 A：正例更靠前',[1,1,0,1,0,0]),(4.03,'排序 B：正负交错',[1,0,1,0,1,0])]:
    text(s,label,.85,y,11.6,.45,20,NAVY,True)
    for j,pos in enumerate(order):
        x=.86+j*1.97;rect(s,x,y+.64,1.72,.70,'DDEFE8' if pos else 'E9EDF2',radius=True)
        text(s,'有眼镜' if pos else '无眼镜',x+.12,y+.82,1.48,.4,18,TEAL if pos else MUTED,True,align=PP_ALIGN.CENTER)
        text(s,str(j+1),x+.10,y+.46,1.5,.22,10,MUTED,align=PP_ALIGN.CENTER)
text(s,'实际评价：每项属性计算AP  →  40项等权平均  →  macro AP',1.0,6.0,11.4,.5,21,BLUE,True)
callout(s,'AP越高，说明模型越能把真正具有该属性的图排到前面。',y=6.62,h=.28,size=12)

# 07
s=new('任务② 五点定位：预测的是位置，不是类别','输入、目标与误差','五个目标点：左眼、右眼、鼻尖、左嘴角、右嘴角。',source='protocol',note='所有坐标先按原CelebA aligned中心裁剪偏移(1,5)修正，再用宽176和高208归一化。评价时还原像素坐标。NME等于五点平均欧氏距离除以该图真实双眼间距，再对图像平均。失败率统计单张图NME超过10%的比例，不是1减NME。')
visual(s,'landmark_task_explanation','NME越低越好；NME=3%不能换算成“97%定位准确率”。')

# 08
s=new('任务③ 同图检索：遮住一部分，还能找回原图吗？','查询图、候选库与正确答案','正确答案是同一张原图，不是同一个人的另一张照片。',source='protocol',note='真实gallery为完整测试集19962图，query为这些图各自的遮挡版本，每query仅一个正确原图。图中只展示少量候选以说明任务。检索用L2归一化384维特征及余弦相似度，不训练分类头。')
visual(s,'retrieval_task','示意候选只用于解释任务；实际每次在19,962张图中检索。')

# 09
s=new('检索指标：正确原图排第几？','如何读懂检索结果','Recall@K统计“正确原图进入前K名”的查询比例。',source='protocol',note='R@1只看第一名是否正确，R@5看前五是否包含正确原图。MRR平均正确原图排名的倒数，对靠前排名给更高得分。中位排名可能隐藏少量严重失败，故需要看rank区间分布。检索没有三个任务头种子的维度。')
for y,label,rank in [(2.5,'例A：原图排第1名',1),(4.17,'例B：原图排第4名',4)]:
    text(s,label,.85,y,4.8,.4,20,NAVY,True)
    for j in range(5):
        x=5.17+j*1.43;rect(s,x,y-.04,1.16,.83,'DDEFE8' if j+1==rank else LIGHT,radius=True)
        text(s,'原图' if j+1==rank else '候选',x+.08,y+.17,1.0,.4,17,TEAL if j+1==rank else MUTED,True,align=PP_ALIGN.CENTER)
        text(s,'第'+str(j+1)+'名',x+.06,y+.91,1.04,.3,12,MUTED,align=PP_ALIGN.CENTER)
text(s,'例A：R@1成功，R@5成功',.86,3.18,4.1,.4,18,TEAL)
text(s,'例B：R@1失败，R@5成功',.86,4.85,4.1,.4,18,ORANGE)
callout(s,'真实结果还将展示排名分布：第1 / 第2–5 / 第6–10 / 第10名以后。',y=6.37,size=15)

# 10
s=new('遮挡实验：模型真正看到哪些图像块？','把实验条件可视化','patch大小8×8；灰色区域仅用于展示，隐藏patch实际上不进入encoder。',source='protocol',note='每张208x176图分为26x22=572个patch。clean/25/50/75/90的可见数分别572/429/286/143/58。遮挡严格来自封存encoder.py的文件名SHA256、PCG64、seed1044。遮挡集合跨模型相同并嵌套，训练mask缓存固定不每轮采样。')
visual(s,'mask_protocol','同一图像、同一遮挡，三个模型公平比较；这模拟随机patch缺失，不等同真实物体遮挡。')

# 11
s=new('哪些因素会变，哪些规则保持一致？','实验设置','分别考察标签量、任务头容量、缺失输入；encoder在下游阶段保持冻结。',source='protocol',note='六设置为linear clean100/10/1、MLP clean100、linear mask50/mask75 with100。标签比例只限制下游训练标签，不是预训练数据比例。三个种子为17/44/203，子集一致，标准化仅从训练子集拟合。所有头用干净验证选优。')
for x,c,t,large,small in [(.65,BLUE,'标签多少','100% / 10% / 1%','162,770 / 16,277 / 1,627张'),(4.72,TEAL,'任务头多复杂','线性 / MLP','MLP：hidden256＋GELU＋dropout'),(8.79,ORANGE,'训练时看多少','完整 / 遮挡50% / 75%','遮挡训练只对全量标签线性头')]:
    rect(s,x,2.28,3.88,3.45,LIGHT,radius=True)
    text(s,t,x+.22,2.54,3.42,.46,19,MUTED)
    text(s,large,x+.22,3.38,3.42,1.05,24,c,True)
    text(s,small,x+.22,4.80,3.42,.74,16,INK)
callout(s,'扩展轮统一测试：完整、遮挡25%、50%、75%、90%；每个任务头经历相同的5种条件。',y=6.32,size=13)

# 12
s=new('三套预训练权重，都接同样的下游任务','模型比较的范围','这里比较现有权重，不能把结果直接当作纯结构消融。',source='protocol',note='三者预算分别200、140、父50加自身50，预训练seed均44。S2父模型是另一条余弦S1支线而非当前S1_140；没有多预训练seed和匹配配方。结论范围是现有权重的encoder质量。')
for y,c,t,detail in [(2.26,BLUE,'原版 GMAE','200轮；从头训练，warmup＋余弦'),(3.62,ORANGE,'空间 S1','140轮；固定学习率，50＋90轮续训'),(4.98,TEAL,'空间 S2','另一条S1 50轮 → S2 50轮')]:
    rect(s,.72,y,6.2,1.05,LIGHT,radius=True);text(s,t,.94,y+.14,5.75,.4,22,c,True);text(s,detail,.94,y+.64,5.75,.3,16,INK)
    text(s,'→',7.16,y+.27,.60,.5,25,c,True)
rect(s,8.05,2.8,4.49,2.72,'EDF3FB',radius=True)
text(s,'同一套任务与评价',8.30,3.10,4.0,.5,23,BLUE,True)
text(s,'属性标签\n五点坐标\n同图检索',8.32,3.89,3.9,1.24,21,INK)
callout(s,'S2的父模型不是本次S1_140；预算和配方差异必须与结果一起说明。',y=6.42,color=RED,size=14)

# 13
s=new('训练、验证、测试各负责不同的事','结果如何产生','先完成全部任务头的验证选优，再计算测试结果。',source='protocol',note='train162770用于训练头与标准化；val19867用于checkpoint和属性阈值；test19962用于最终指标。初轮36头108评价，扩展108头540评价12检索，均正式完成。扩展在查看初轮表现后调整，因此复用test只支持发展性比较，不是未触碰独立确认。')
flow(s,[('训练集','162,770张：学习任务头',BLUE),('验证集','19,867张：选最优 / 阈值',TEAL),('测试集','19,962张：冻结后评价',ORANGE)],width=3.7,gap=.42,height=1.65)
text(s,'已完成：144个任务头，648项测试评价，12项同图检索。',.92,4.65,11.6,.62,23,NAVY,True)
text(s,'属性 / 定位总体指标取3个下游种子均值；其图像案例固定seed44。检索无需任务头。',.92,5.56,11.5,.65,18,INK)
callout(s,'图片示例帮助理解行为；模型整体优劣仍由完整测试集统计判断。',y=6.49,size=14)

# 14
s=new('开始看结果：先看模型实际输出了什么','结果与可视化','示例由固定规则选取，并同时保留成功、困难和失败情况。',dark=True,source='report',note='接下来的每个结果块都先看真实图片与预测，再看完整测试集的统计。属性例图按官方顺序第一个指定标签阳性选，不依赖模型性能。定位选三模型平均误差中位和90分位；检索选普通首个三者成功及平均rank95分位。属性/定位示例仅用seed44，不能代替三种子汇总；检索无任务头种子。')
text(s,'看得出哪些属性？\n关键点落在什么位置？\n遮住之后还能找回原图吗？',.84,2.54,11.5,2.6,30,WHITE,True)
text(s,'真实输出  →  总体图表  →  失败与解释',.90,5.75,11.3,.65,24,'BDD1E2')

# 15
s=new('属性结果：逐张图看哪些判断正确、哪些出错','真实预测示例','全量标签MLP，seed44；每模型使用自己保存的验证阈值。',note='选例规则为官方排序首个Eyeglasses、Smiling、Wearing_Hat阳性样本，不依赖预测优劣。图中用颜色或标记表示预测对错，概率只作为辅助。这不是对少量图片平均得到的总体指标。')
visual(s,'attr_prediction_case_3','例图也保留原版误判；下页主结果来自全部19,962张测试图、3个下游种子。')

# 16
s=new('属性总体结果：原版在少标签和MLP下均领先','完整测试集统计','macro AP越高越好；误差线为3个下游种子的样本SD。',note='原版linear100 AP68.396，S1 59.318，S2 59.705。MLP70.529/63.461/64.830。原版10%AP65.552超过空间模型全量线性。3seed SD不包含预训练差异。')
chart(s,'attr_clean_bars',['原版10%标签，超过空间模型100%标签线性头。','MLP提升三个模型，但没有改变原版领先。','全部30组属性设置，原版均值均最高。'])
callout(s,'这是当前权重比较；不能据此排除预训练预算与配方差异的影响。',y=6.49,size=14)

# 17
s=new('为什么AP有差距？看两个属性的PR曲线','从预测排序理解结果','眼镜与微笑仅作解释案例；曲线来自完整测试集，固定seed44的MLP。',note='Precision表示预测为该属性的候选中正例比例，Recall表示所有该属性正例中找回比例。曲线越靠右上越好。随机排序基线为该属性在测试集的阳性比例。图中选定两项只是帮助理解，正式macro指标平均40项，不能用两个属性代替全部。')
visual(s,'attr_pr_example','两项属性用于解释排序差异；正式macro AP对40项属性等权平均。')

# 18
s=new('定位结果：真实点与预测点究竟相差多远？','真实预测叠加','全量标签MLP、seed44；先看三模型平均误差位于中位数附近的真实图。',note='样本依据三模型clean MLP平均NME，选距离50%分位最近的图；90%分位困难图放附录。此典型图S2优于原版，确保不是专挑原版更好。图上实心/空心或×区分真实与预测，并用线连接误差。完整图坐标按真实crop geometry恢复，逐图NME由NPZ重算并校验。')
visual(s,'landmark_clean_typical','这张图S2的误差更低，说明总体领先不等于每一张图都领先；困难样本见附录。')

# 19
s=new('定位总体结果：原版MLP误差最低','完整测试集统计','NME越低越好；虚线是不读图像的训练均值常数预测器。',note='扩展clean所有设置均优于常数NME8.7107，原版MLP3.199，S1 3.784，S2 3.834。原版MLP失败率0.9184。S2在1%标签定位优于S1，但其他多数clean设置S1更好。')
chart(s,'landmark_clean_bars',['MLP的完整图定位比线性头更准确。','完整图的所有设置都超过常数基线。','S1与S2没有统一排序；1%标签时S2更好。'])
callout(s,'NME是归一化几何误差；失败率另按每图NME>10%统计。',y=6.49,size=14)

# 20
s=new('遮挡之后，预测点会偏到哪里？','真实失败案例','同一图像、相同90%遮挡、相同任务头；对比三个模型的实际输出。',note='遮挡展示严格复现文件名和seed1044的官方协议，灰块仅占位显示。预测是保存NPZ里的mask90真实坐标，未从完整图伪造。样本沿用clean选定的中位与困难例，不重新挑选有利于某模型的遮挡图。')
visual(s,'landmark_mask_failure','90%遮挡预测仍沿用同一图与同一模型；用真实GT与预测点观察偏移。')

# 21
s=new('平均误差之外，还要看多少图真正失败','定位误差分布','累计曲线表示“误差低于某阈值”的图像比例；竖线为10%失败阈值。',note='经验CDF由seed44每图NME直接计算。曲线在NME10处的高度为成功率，1减该高度为失败率。clean与mask90使用同一类MLP头；极端遮挡下三模型均不理想。示例分布是seed44，与正式三seed平均失败率略有不同，避免混用。')
visual(s,'landmark_ced','本页分布固定seed44；正文三种子平均失败率与完整CSV另列。')

# 22
s=new('完整图上更好的MLP，重遮挡时不一定更好','任务头与鲁棒性','同样全量标签、完整图训练；比较线性与MLP定位。',note='原版mask90 linear8.050 versus MLP10.750；S2 linear9.549 versusMLP13.686。S1仅在MLP mask75/mask90两组比原版更好，但mask90也比常数基线差。没有挑掉S1的两项胜出。')
image(s,CHARTS/'mlp_vs_linear_occlusion.png',.62,2.10,12.05,4.12)
callout(s,'S1领先的两组是MLP＋75% / 90%遮挡；三模型MLP在90%遮挡都差于常数基线。',y=6.49,size=13)

# 23
s=new('用遮挡训练任务头，真实预测是否更稳？','同图、同遮挡的直接对照','原版GMAE、seed44；比较完整图训练头与75%遮挡训练头。',note='同一中位样本、同一mask90输入，读取linear_clean100及linear_mask75_100头保存预测。即使个例未改善也不换图。此页只说明一种实际输出对照，整体收益下一页以全测试集统计。')
visual(s,'landmark_mask_training_example','固定同一张图作前后对照；总体是否受益，仍以下页完整测试集结果为准。')

# 24
s=new('遮挡训练改善缺失输入，完整图性能略有代价','完整测试集统计','原版GMAE，全量线性头；三条线表示不同任务头训练输入。',note='固定mask75训练把mask90AP47.695提高到57.794，NME8.050降5.855。clean AP68.396降66.807，NME3.989升4.239。仅头输入与训练改变，encoder没更新。各头仍按clean验证选优。')
image(s,CHARTS/'mask_training_tradeoff.png',.62,2.1,12.05,4.18)
callout(s,'任务场景决定取舍：普通完整图与极端缺失输入，需要分别验证。',y=6.49,size=14)

# 25
s=new('检索结果：模型实际返回了哪一张图？','真实Top1检索示例','90%遮挡query；放大观察困难样本中的正确找回与错图。',note='困难图按三模型平均rank最接近95分位选取。只对选定样本CPU重算cosine Top1，验证与保存ranks一致，不重新全量推理。182870.jpg的原图rank为原版1/S1 1/S2 18。另一普通样本182638三模型rank1，展示于附录。')
visual(s,'retrieval_hard_example','原图排名来自完整19,962张图库；S2这次返回了另一张图，正确原图排第18。')

# 26
s=new('检索整体表现：失败集中在哪些排名区间？','完整测试集统计','把成功与尾部失败画出来，比只报一个接近100%的数字更直观。',note='分布从保存ranks.npz统计，排名段为1、2-5、6-10、>10。每图一个正确原图。原版mask90R1约99.619，S1 91.143，S2 77.813。中位rank三者都为1，因此应看完整分布。')
visual(s,'retrieval_rank_distribution','同图检索只反映同一图片遮挡前后的特征稳定性，不代表跨照片身份识别。')

# 27
s=new('首轮定位失败，图像上是什么样子？','保留负结果与修正过程','同一测试图：首轮线性头与扩展轮线性头的真实预测。',source='initial',note='首轮所有18定位聚合条件都差于常数基线，不应隐藏。这里使用同一个baseline seed44、同一典型图，绘制两个套件真实预测。改变LR/初始化/预算同时发生，不能称单因素证明。')
visual(s,'landmark_repair','同图前后对照不改变预训练encoder；变化来自下游任务头训练协议。')

# 28
s=new('修正的不只是轮数，而是定位头的训练方式','如何解释首轮到扩展轮的变化','图像案例与总体结果一致：首轮优化失败，扩展后完整图定位有效。',source='report',note='旧定位lr1e-3、随机初始化，最长50/patience10；新lr1e-4、输出末层零权重和训练均值bias，最长200/patience30。54定位均earlystop，多数全量线性best1或2轮，未证明充分最优。首轮异常不能被误归因预训练encoder无定位信息。')
for x,c,t,old,newval in [(.65,BLUE,'学习率','1e−3','1e−4'),(4.72,TEAL,'输出初始化','随机坐标','从训练均值学残差'),(8.79,ORANGE,'训练预算','最多50轮','最多200轮')]:
    rect(s,x,2.28,3.88,3.55,LIGHT,radius=True)
    text(s,t,x+.22,2.52,3.42,.42,21,c,True)
    text(s,old,x+.22,3.33,3.42,.72,24,MUTED,True)
    text(s,'↓',x+.22,4.14,3.42,.48,27,c,True)
    text(s,newval,x+.22,4.96,3.42,.68,22,c,True)
callout(s,'仍有优化空间：多数全量线性定位头很早取得验证最优；正式完成不等于充分收敛。',y=6.43,size=13)

# 29
s=new('现在能回答的三个问题','把任务与结果连起来','结论针对当前三套权重与当前冻结encoder协议。',source='report',note='按task回答而不是罗列指标：属性原版学习的特征对标签更可分；定位原版MLP完整图最好，但遮挡失败必须保留；同图检索原版对缺失更稳定。这些都是现有权重观察，不等于结构因果。')
for y,c,q,a in [(2.25,BLUE,'哪些属性能识别出来？','原版在全部属性设置领先；MLP改善读出，空间模型仍未追平。'),(3.7,TEAL,'关键点能否找准？','完整图有效，原版MLP最好；严重遮挡下三模型都有明显失败。'),(5.15,ORANGE,'遮住后还能找回原图吗？','原版更稳定；90%遮挡揭示S1/S2的尾部检索失败。')]:
    rect(s,.7,y,11.95,1.14,LIGHT,radius=True)
    text(s,q,.95,y+.13,11.4,.4,21,c,True)
    text(s,a,.95,y+.68,11.4,.35,17,INK)

# 30
s=new('下一步：把表征效果与结构收益分开验证','结论边界与后续实验','本次已回答现有权重如何表现；结构因果仍需更公平的实验。',source='report',note='三项重点边界是不同预算/配方/谱系、预训练单种子、扩展复用测试集。未来统一预训练协议，多预训练seed，新保留集；分别做decoder和S3完整链路任务。没有新训练已启动。')
table(s,['当前限制','需要怎样的实验'],[['预算、学习率、模型谱系不同','统一预训练成本与配方，再比较结构'],['3个下游种子，预训练均seed44','补多个预训练种子，区分两种不确定性'],['扩展方案看过首轮后复用测试集','在新保留评估集确认发展性发现'],['本次只测试冻结encoder','另外评价Gaussian解码器与S3完整链路']],y=2.25,h=3.7,widths=[5.4,6.6],size=18)
callout(s,'所有真实案例的文件名、选择规则、预测来源与校验信息保存在visuals目录的manifest中。',y=6.43,size=13)

# 31 — detailed tables remain available, but no longer carry the main story.
s=new('附录：完整结果与追溯材料','数字留给查阅，正文用于解释',dark=True,source='audit',note='保留旧版完整科学结果，避免因强调可视化而选择性删掉负面结果。附录列出216组主指标、12检索、辅助指标、训练诊断及逐种子结果；正文图像示例不能替代这些统计。')
text(s,'完整指标矩阵\n逐种子结果与训练诊断\n真实案例来源与选择规则',.84,2.5,11.7,2.45,30,WHITE,True)
text(s,'648项测试评价 · 216个汇总组 · 12项检索 · 逐页讲稿',.88,5.64,11.5,.6,21,'BED4E5')

# Appendices contain the full numerical record from the first deck.
s=new('补充属性案例：同一规则下的成功与错误','附录 / 真实案例','官方顺序首个眼镜 / 微笑 / 帽子阳性样本；不根据预测优劣选图。',source='report',note='三张例图的整体拼图。全部seed44全量MLP，二值判断使用每模型验证阈值。绿色正确红色错误，数值概率和竖线阈值仅辅助。')
visual(s,'attr_prediction_examples','三张示例均来自同一预先确定的选例规则；正式指标使用全部测试集。')
s=new('补充定位案例：三模型平均误差的90分位','附录 / 困难样本','完整输入、全量MLP、seed44；保留与典型样本不同的困难情况。',source='report',note='185445.jpg是三模型平均cleanNME接近90分位的图。只按分位选择，不按某模型输赢选择。原版4.53%，S1 5.26%，S2 6.14%，这是单图NME，不是三种子平均。')
visual(s,'landmark_clean_hard','按三模型平均误差选取困难样本；不能用单图NME替代整体结果。')
s=new('补充检索案例：普通成功与困难错图','附录 / 真实检索','同样90%遮挡；展示两个固定规则选出的query。',source='report',note='普通样本为官方顺序首个三模型均rank1的182638；困难样本按三模型平均rank最接近95分位选择182870。完整两组输出保留，不隐藏三模型共同成功的情况。')
visual(s,'retrieval_actual_examples','样本文件名、原图排名和实际Top1均可追溯；检索没有下游任务头种子维度。')
appendix=json.loads((ROOT/'ppt_assets'/'appendix_data.json').read_text())
for a in appendix:
    s=new(a['title'],'附录 / 完整结果',a.get('subtitle',''),note=a.get('notes',''),source='report')
    rows,headers=a['rows'],a['headers'];n=len(headers)
    if n>=7:sz=12.5 if len(rows)>10 else 13; widths=[2,1.2]+[1.76]*(n-2)
    elif n==6:sz=14;widths=[2.2,1.1,2.2,2.2,2.2,2.1]
    else:sz=15;widths=None
    footer='比例指标均×100；±为3个下游种子的样本SD。完整CSV保留原始数值。'
    if '训练与选优诊断' in a['title']:sz=13;widths=[1,3.8,1.2,1.2,2.4,2.4];footer='轮数从1开始；计数与轮数保留原值，早停属于协议允许的正式完成。'
    elif '同图检索' in a['title']:footer='Recall与MRR均×100；中位排名保留原值；没有任务头种子维度。'
    table(s,headers,rows,y=2.18,h=min(4.24,.4*(len(rows)+1)),widths=widths,size=sz,first_col=False)
    callout(s,footer,y=6.56,h=.29,size=11)

s=new('真实可视化是如何选例与生成的','附录 / 示例可追溯性','均来自正式测试产物；属性/定位示例固定seed44，检索无需训练任务头。',source='audit',note='属性按官方顺序首个指定标签阳性选择；定位按三个模型平均cleanNME最接近50/90分位选择；检索普通例为首个三者rank1，困难例为平均rank95分位。所有脚本、图像和manifest均保留。读取现有NPZ、labels/features，只CPU处理，不修改训练源、权重、run产物。')
table(s,['可视化','选例 / 统计规则','证据'],[['属性图片','官方顺序首个眼镜 / 微笑 / 帽子阳性','原始标签＋保存概率与阈值'],['定位图片','三模型平均误差的中位 / 90分位样本','真实坐标＋保存预测坐标'],['检索图片','普通首个三者成功；困难平均rank95分位','存储排名＋所选query的CPU Top1核对'],['PR / CDF / 排名分布','完整19,962张测试图','已保存预测 / ranks直接统计']],y=2.26,h=3.78,widths=[2.3,5.1,4.6],size=16)
callout(s,'灰色遮挡块是展示占位；真实缺失patch没有送入encoder。',y=6.45,size=14)

output=ROOT/'GMAE_任务详解与可视化汇报_v2_20261113.pptx'
prs.core_properties.title='GMAE 下游任务详解与真实预测可视化'
prs.save(output)
md=['GMAE 下游任务详解与结果可视化：逐页讲稿\n','先讲输入、输出和评价，再讲真实案例与总体结果。属性/定位个例及PR、CDF固定seed44，正式汇总使用三下游种子；检索没有任务头种子维度。\n']
for rec in notes_records:md.extend([f"第{rec['slide']:02d}页｜{rec['title']}\n",rec['notes']+'\n'])
(ROOT/'GMAE_任务详解与可视化汇报_v2_讲稿.md').write_text('\n'.join(md),encoding='utf-8')
outside=[]
for i,sl in enumerate(prs.slides,1):
    for sh in sl.shapes:
        if sh.left<0 or sh.top<0 or sh.left+sh.width>prs.slide_width+100 or sh.top+sh.height>prs.slide_height+100:outside.append((i,sh.name))
assert not outside,outside
prov={'slides':len(prs.slides),'main_content_slides':30,'appendix_starts':31,'all_have_notes':all(sl.notes_slide.notes_text_frame.text for sl in prs.slides),'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'source_report':str(ROOT/'REPORT_ZH.md'),'visual_manifests':[str(p) for p in VIS.glob('*manifest*.json')],'changes':'Task definitions precede results. Real images, labels, saved predictions, landmark overlays, PR/CDF/rank distributions and true retrieval examples added. Numeric matrices preserved in appendix.'}
(HERE/'provenance.json').write_text(json.dumps(prov,ensure_ascii=False,indent=2))
print(json.dumps({'pptx':str(output),'slides':len(prs.slides),'outside':outside},ensure_ascii=False))

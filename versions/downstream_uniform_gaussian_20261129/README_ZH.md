# Uniform 三模型原生高斯下游评估

覆盖 Dynamic best89、Fixed512 best112、Fixed1024 best75；预训练分别停止于99、122、85 epoch。三份原始完整best.pt及其登记源码均独立复制并记录SHA256，严格构造 SpatialIntensityGMAE，保持 allocation_mode=uniform 和原生动态／固定高斯数量。评估不训练主干或下游头。

统一mask75、seed1044、FP32、batch1、禁用TF32、固定原生正交相机。L=4/8/16/32/64，主结果L=16；完整保留原生深度排序、随机分组对照、相反前景极性敏感性及RGB边缘对照。按每图实际K分层，不把动态K换成固定预算。该高斯原生mask协议与已有decoder套件匹配；与冻结probe的filename-addressed NumPy mask算法不是同一实现。

数据：CelebA官方test19962张重建（MSE、masked/visible MSE、PSNR、SSIM），固定hash选择64张层次可视化；BSDS500 test200张边缘（ODS/OIS/AP），VOC2012 segmentation val1449张前景（IoU/Dice）。外部图白色letterbox；指标恢复原图几何，标签不缩放，VOC255忽略。每模型4次推理+2次评分，共12推理、6评分，0训练。

入口 `bash launch_1gpu.sh --prepare-cpu` / `--check-only` 为CPU准备/核查；`--validate-and-seal` 首次在独占空闲GPU上做原生参数重渲染、隐藏目标扰动、同mask、外部图smoke检查，通过后封存。默认入口正式前台运行，`--status` 读取状态。GPU绑定、共享UUID锁和二次空闲检查避免与当前probe竞争；由外部队列等待probe正式完成并释放GPU后顺序启动。本套件不提供释放GPU锁的后台快捷入口，应由持久父进程监督前台launcher。

输出为run/results_summary.json、results_long.csv、report.md、decoder_evaluation.pdf及report_verification.json。只有12/6全部完成和校验通过才写run/completion.json。IoU/Dice先逐图求值再平均，像素汇总另列；PSNR逐图求值再平均。BSDS ODS/OIS使用标准匹配计数汇总，mean_per_image_best_f1另列。单个预训练seed44、不同训练时长和原生K预算，不据此声称纯分配策略或纯decoder因果优势。

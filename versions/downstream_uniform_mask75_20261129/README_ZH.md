# Uniform 三模型固定 mask75 下游评估

使用已完成训练的验证集 best.pt：Dynamic count_cost=0（best89，停止99）、Fixed512（best112，停止122）、Fixed1024（best75，停止85）。三者 allocation_mode=uniform，预训练 seed44。完整 checkpoint 原样复制并记录 SHA256，直接通过已有 FrozenEncoder 的 spatial/joint 加载路径提取共同 encoder；不转换为 Camera 模型。

固定遮挡75%输入，训练/验证/query seed1044，gallery seed2044；冻结encoder，仅训练全标签MLP。属性mean/CLS/mean+CLS，关键点另加spatial；head seeds17/44/203，共63个MLP训练、63项测试评估、9项同图跨遮挡检索。先完成全部验证选模，再开放测试。最多200 epoch、patience30、hidden256、dropout0.1、batch1024；与Camera mask75套件科学worker逐字节一致。原始每epoch训练/验证记录随各头保存在run/probes/。

Mean和CLS为384维，Mean+CLS768维，Spatial6144维。每个种子独立算测试指标后汇总均值与样本SD；不平均预测。仅一个预训练种子、训练终止epoch不同、测试集已复用，结果用于描述性比较。检索是同图不同mask，不是身份识别。

独立suite入口支持 `bash launch_1gpu.sh --check-only`、`--status`、`--background`。默认选择一张空闲可见GPU并取得锁；存在其他GPU训练时拒绝共享。未指定GPU序号。

准备源码位于 `/personal_fast_storage/GMAE/versions/downstream_uniform_mask75_20261129/prepare_suite.py`。准备脚本不启动GPU任务；执行入口位于独立planned_tasks suite根目录。

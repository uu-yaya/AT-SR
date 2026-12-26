# NBA 72 帧实验协议 v1

**已冻结 · 2026-12-26（上海）**　协议编号 `atsr-nba-native72-20261226-v1`。本次固定 18 个输入条件、214 个识别版本和 122 组配对比较。冻结不启动训练、正式推理或评分。以下数字均来自输入与工程核验，不代表识别性能。

[运行配置](experiment.yaml) · [冻结协议与逐项比较](frozen/protocol.json) · [划分指纹](frozen/split.json) · [工程核验回执](frozen/verification.json) · [回执 SHA-256](frozen/verification.sha256)

## 数据与用途

沿用 MP-GCN 的 NBA 人体、篮球和篮网观测，不使用 RGB 或 Volleyball 的模型权重。以比赛为划分单位，保留官方测试集。原始姿态坐标是人工扰动前的比较参照，未标注人体真值。

| 划分 | 比赛 | 片段 | 用途 |
| --- | ---: | ---: | --- |
| 训练 | 121 | 6,096 | 估计抽样权重、标定 PAD、训练 NBA 专用 MP-GCN |
| 验证 | 30 | 1,528 | 参数比较、无标签输入核验、后续逐轮独立选模 |
| 官方测试 | 30 | 1,548 | 参数和模型确定后统一评价，禁止据此调参或选模 |

官方训练集共 151 场。既有划分使用官方训练标注，种子 20261226，比较 20,000 种按比赛划分的方案。先最小化各类验证比例相对 20% 的最大绝对偏差，再比较验证集总量偏差、类别绝对偏差之和及比赛 ID。冻结协议记录了官方训练比赛 ID 按字符串排序后的验证位置（从 0 起）。241 个未列入标注的片段不参与实验。本次冻结未读取真实活动标签或官方测试片段。

## 条件和可比范围

每段保留原生 72 帧、12 个人物槽位、17 个关节、篮球与篮网。沿用 MP-GCN 人物顺序，不根据跟踪 ID 拼接轨迹。槽位内可能换人，结果只解释为对原生输入的处理表现。人工缺失将 x、y、v 置零，偏移只改变 x、y。成功恢复时 v 与坐标共用端点及时间权重，单侧复制，未恢复处保持零。ITRC 最大跨度 6 帧只约束偏移候选，SCG 接受阈值为 0.18359375。保留无结构证据时的直接写回。

| 条件 | 本轮核验 |
| --- | --- |
| C0–C7 | C0 每片段一次，其余各三轮。原输入、掩码、偏移清单及修复回放保持一致 |
| C8–C12 | 0.5、0.75、1.25、1.5、1.75 倍参考躯干尺度。与 C3、C4 共用落点和方向，用于幅度诊断 |
| C4、C13、NBA-VB | NBA 加权、位置均匀、Volleyball 权重迁移。候选池、计划点数及 2L 相同，独立抽取位置和方向 |
| NBA-S1、NBA-S2 | 共用新的连续 18 帧遮挡。S2 另加 NBA 加权 2L 偏移。原 5 帧条件 C2、C6 继续保留 |
| C14 | 部位整窗 72 帧缺失，单独核对有无 RMFM 的差异 |

在 18 帧遮挡条件下，每个 72 帧片段若有 n 个非空槽位，就从 5n 个槽位与部位组合中无放回抽取 n 个。各组合独立选择第 0–54 帧起点。S2 独立排除随机缺失及 18 帧遮挡位置，不改变原有 5 帧候选池。C6 和 S2 只能按片段与轮次配对。三轮共 64,271,472 个原始有效观测，5 帧与 18 帧分别新增 894,949 个（1.3925%）和 3,240,311 个（5.0416%）缺失点。比较时须同时报告遮挡长度和实际缺失率，不能单独归因于时长。

连续遮挡均按原生槽位及部位抽样。C1 为有效观测独立随机缺失 10%，C2 为 5 帧部位遮挡。C3、C4 分别为 1L、2L 加权偏移。C5、C7 分别在 C1 上叠加 2L、1L 偏移，C6 在 C2 上叠加 2L 偏移。偏移候选中心取从 0 起的第 2–69 帧，要求原有观测且参考躯干尺度 L 至少为 5 像素。先按候选总数 E 确定偏移数 `(E + 10) // 20`，再排除缺失位置，同一槽位同一关节不得相邻帧重复注入。

NBA 抽样采用训练集原生槽位时序偏离量的 P99.9，阈值为 30.6200568464。该档超阈记录均伴随同槽位跟踪 ID 变化。相对频率只用于构造非均匀扰动，不解释为定位错误概率。PAD 的目标报警比例与该分位数分别确定。

## 评价与消融

- 检测比较报告 Cov、Rec、Prec 和 UAR。不可判定的人工偏移仍计入 Rec 分母。C0、C3、C4、C5、C6 的 MedSub、ScaleNorm、PeakFilter 消融共用完整 PAD 的可判定范围，各自重新标定。
- 偏移修复躯干归一化平均误差涵盖全部人工偏移点。缺失填补率以全窗人工缺失点为分母，缺失填补躯干归一化平均误差的配对差取双方共同填补成功且可评价的位置。未扰动点修改率按全窗坐标欧氏距离超过 10⁻⁶ 像素计。分母为零时记为未定义。
- 修复收益以 G0 全部有效候选写回为参照，T50 与零阈值只保留在验证对照及敏感性分析。可见度统一采用方案 B。保持零值和使用隐藏原始可见度只用于既有验证诊断。
- 识别对照以冻结矩阵为准。C5、C6 比较去除 ITRC 和更换 OFMR 端点来源，C4、C5、C6 比较去除 SCG，C14 只比较有无 RMFM。C7 的局部处理对照为 Miss-Only。C8–C12 只做局部诊断。
- 多类准确率 MCA 按片段等权，MPCA 按九类各自正确率等权。差值统一为 B 减 A，逐轮报告正翻转数、负翻转数与百分点差。C0 一次，其余各三轮，报告等权均值和样本标准差。仅对 MCA 差值按比赛配对重采样 10,000 次，各轮共用抽样，区间取 2.5% 和 97.5% 分位数。三态顺序为原始、受扰、处理后，C0 与 C14 不补造三态。

## 训练集与验证集核验

- 训练集 121 场、6,096 段。按 79,715,856 个共同可判定位置独立标定，四种方法各报警 1,514,602 次。目标比例 1.9% 适用于原始训练集。标定回执保留全精度和单位。
- 验证集 30 场、1,528 段。共核对 79,456 份输入，含 C0–C7 回放 33,616 份、扩展条件 41,256 份和 C14 4,584 份。19,864 份对照窗口逐一核对 PAD 三项消融的可判定范围。原始与扩展清单另外按所存角度独立重建。
- C14 中若一次抽样会清空原非空槽位，整组重抽，含首次抽取在内最多尝试 512 次。三轮共重抽 7 次。全部 4,584 份输入都跳过偏移检测，仍完成 OFMR 和特征构建。整窗无端点的关节不填补，其他可恢复缺口共写回 2,418,995 点。
- 表 D13 只计非空槽位的有效特征位置，J、B 取 72 帧，V、M 取前 70 帧。依赖剩余缺失的分量与数值实际改变的分量分别计数。表 D14 只比较依赖未恢复人工缺失、原始参照有效且三种特征均有限的同一批分量。保留数值未变的分量，空分母不报零。像素、可见度和弧度分别统计，主项为相对关节坐标和骨向量的二维分量。
- 识别输入抽查按每场首个验证片段构建全部 214 个版本，共 6,420 个四路张量。九类评分使用合成预测和标签，核对 122 组比较、346 个配对轮次和 168 组三态预测正误计数。未用真实识别准确率选参数。

| 训练集标定方法 | 阈值（展示值） | 分数单位 |
| --- | ---: | --- |
| 完整 PAD | 0.9103958833 | 躯干尺度归一化 |
| 去除 MedSub | 15.9117105282 | 躯干尺度归一化 |
| 去除 ScaleNorm | 57.9035219637 | 像素 |
| 去除 PeakFilter | 1.1083670925 | 躯干尺度归一化 |

## 复核命令

在新检出中执行以下命令即可用 Python 标准库核对冻结记录，无需数据或权重。尚未安装的 MP-GCN 作者文件按[上游清单](../../models/mpgcn/upstream.json)核对安装指纹，输出中的 `upstream_by_manifest_only` 报告其数量。正式入口必须逐文件核对实际安装的源码。

```sh
python3 -B -m utils.experiment.nba.freeze
```

运行单元测试前按[上游接入说明](../../models/mpgcn/INTEGRATION.md)准备固定版本的代码，再执行 `uv sync --locked`。运行本地全量核验还需原始 NBA 文件、此前的训练轨迹和独立名册等资料。名册位于 `experiments/nba/workdir/nba-0.2-0.3-20261226/split`。本次工程核验原件保存在 `workdir/nba-ready-20261226`，冻结复核保存在 `workdir/nba-freeze-v1-20261226`。仓库只保留汇总和指纹。


以下命令从仓库根目录运行。原始数据、已有训练分数、划分及决策回执保留在本地。各命令拒绝覆盖已有输出。完整复跑时将第一行改为新的目录。仅复核本次验收时，以现有目录为 evidence，另指定全新的输出目录。

```sh
O=experiments/nba/workdir/nba-recheck-$(date +%Y%m%d-%H%M%S)
uv run --locked python -B -m utils.experiment.nba.calibration --output "$O/calibration"
uv run --locked python -B -m utils.experiment.nba.perturb_verify --output "$O/paired" --jobs 4
uv run --locked python -B -m utils.experiment.nba.verify_c14 --output "$O/c14-final" --workers 4
uv run --locked python -B -m utils.experiment.nba.replay --calibration "$O/calibration" --output "$O/replay-final" --workers 5
uv run --locked python -B -m utils.experiment.nba.check_matrix --c14 "$O/c14-final" --output "$O/matrix" --workers 3
uv run --locked python -B -m utils.experiment.nba.training preflight --output "$O/recognition-verified"
uv run --locked python -B -m utils.experiment.nba verify --evidence "$O" --output "$O/verify"
uv run --locked python -B -m unittest discover -v -s tests -p 'test_nba*.py'
uv run --locked python -B -m unittest -v tests.test_missing_manifests tests.test_pad_calibration tests.test_pad_components tests.test_msfe tests.test_rmfm tests.test_rmfm_bias tests.test_recognition_ablation tests.test_recognition_states tests.test_recognition_c14
```

冻结复核通过 56 项 NBA 测试和 56 项相关回归。重新生成的 6,420 份输入张量指纹与冻结前逐项一致。重跑回执写入独立目录，不覆盖冻结记录。

## 后续独立入口

[入口](../../utils/experiment/nba/__main__.py)按阶段独立运行。可用 `uv run --locked python -m utils.experiment.nba --help` 查看子命令。识别矩阵已冻结。V 沿用 Volleyball 阈值，R 在 NBA 训练集按 0.5% 重新标定，N 使用已选 NBA 全局 1.9%。对应朴素修复使用同组 PAD。NBA-VB 指扰动权重迁移，与检测阈值迁移分开。

1. `train` 只用独立训练集更新参数，每轮封存验证预测，按验证集判对数最高且并列最早选择权重。按[训练配置](../../config/nba/mpgcn.yaml)从头训练，种子 1，批量 16，SGD 初始学习率 0.1，5 轮预热后余弦衰减，共 65 轮，每轮 381 个训练批次。保留每轮检查点和验证分数。
2. `predict` 核对已验收实现、训练记录和最佳模型，按片段生成配对输入，封存九类分数、特征指纹、完全相同标志及超过 10⁻⁶ 的特征变化标志。此阶段不读取测试活动标签。
3. `score` 在验封后读取活动标签。报告九类混淆矩阵、MCA、MPCA、PF、NF 和识别准确率变化，按比赛配对重采样 10,000 次。对具有原始、受扰、处理后三份预测的版本另报八种正误状态。相同输入预测不同会在读标签前拦截。

以上三个阶段均要求指定冻结回执 `--verification experiments/nba/frozen/verification.json` 和各阶段的执行开关。改动协议或核心实现时另立版本、重新核验。本次没有启用。

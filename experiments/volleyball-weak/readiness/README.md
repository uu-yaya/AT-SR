# 弱监督 Volleyball 训练与评价方案核验

**2026-12-27 · 本页保留冻结前的 Verify 核验范围。** 当日已另行签发[完整协议 v1](../frozen/protocol.json)和[冻结回执](../frozen/verification.json)。 已核对原生 41 帧的扰动配对、参数迁移、组件消融、识别输入、验证集选模和评分入口。共同 20 帧只做局部修复对照。此次没有读取真实活动标签、训练正式模型或打开正式测试样本。

[方案与逐条件方法表](protocol.yaml) · [核验总回执](../results/ws-readiness-20261227/receipt.json) · [回执校验值](../results/ws-readiness-20261227/SHA256SUMS) · [实验主页](../README.md)

## 核验覆盖了哪些数据

| 检查 | 实际覆盖范围 | 核验结果 |
| --- | --- | --- |
| [WS-41 检测标定](../results/ws-components-20261227/calibration.json) | 训练集 31 个视频、2,720 段 | 完整 PAD 与三种消融各自按全局 0.4% 标定，分母均为 16,333,546 个中心，各报警 65,335 次 |
| [WS-41 扰动配对](../results/ws-pairing-20261227/receipt.json) | 验证集 8 个视频、773 段，每段 52 个输入版本 | 40,196 个版本通过检查。其中 6,957 份原有偏移清单和 19,325 个既有恢复输入复现一致 |
| [修复与检测回放](../results/ws-replay-20261227/receipt.json) | 773 段的 C0–C7、C14，共 19,325 个版本 | 写回、校正坐标、最终坐标、有效状态、剩余缺失及屏蔽前后四路特征与 WS-6 一致。另核对 10,049 个窗口的四组检测输出 |
| [WS-41 识别输入](../results/ws-matrix-20261227/receipt.json) | 每个验证视频首段，共 8 段 | 每段 218 个方法与轮次组合，共 1,744 组四路特征。核对 125 项配对定义，展开轮次共 351 项。未运行真实识别推理 |
| [共同 20 帧](../common20/README.md) | 训练集 2,720 段标定，验证集 8 对同片段抽检 | 两种姿态来源共 352 个输入版本，1,408 份方法输出摘要。尚无全量方法比较 |
| [训练](../../../utils/experiment/volleyball_weak/runner/training.py)与[评分](../../../utils/experiment/volleyball_weak/runner/recognition.py) | 名册、配置及合成数据 | CPU 核对原网络前向、反向与检查点恢复。合成测试覆盖选模、封存、八类计分、翻转计数和视频重抽样。GPU 续训待实机核验 |

上述版本数按同一片段在不同条件、轮次或方法下反复计算。验证集仍为 773 段。2,626 个窗口触发了跳过偏移检测的规则，其中 C14 占 2,319 个。所有窗口均保留在后续处理中。当前证据能核对流程及输入，不能据此判断识别收益。

## 训练和选模

原生 WS-41 使用弱监督排球原始姿态和球轨迹。沿用上游的 41 帧分槽，跟踪编号仅用于诊断。人体取二维坐标，12 个槽位、每人 17 个关节。关节、运动、骨段和骨段运动四路含球特征的单片段形状为 `(4, 4, 41, 216, 1)`。训练和选模阶段均使用未经人工扰动和修复的输入。

| 分区 | 视频数 | 片段数 | 用途 |
| --- | ---: | ---: | --- |
| 训练 | 31 | 2,720 | 从头训练一个含球 MP-GCN。每轮 170 批，每批 16 段 |
| 验证 | 8 | 773 | 每轮预测全部片段，48 个满批和最后 5 段。按判对数最多选模，并列取最早轮 |
| 测试 | 16 | 1,337 | 本轮只核对名册。模型确定后，所有方法共用同一组参数，预测封存并核验后才读取类别评分 |

沿用[上游配置](../../../config/volleyball-weak/mpgcn.yaml)，种子 1，65 轮，前 5 轮预热，余弦调度，共 11,050 步。SGD 初始学习率 0.1、动量 0.9、Nesterov 开启、权重衰减 0.0002。按人物分区，`reduct_ratio=1`。配置写有单数 `dilation=[2,3]`，时间模块实际读取复数 `dilations`，采用默认的 `[1,2]`。入口按实例化后的实际值核对，保留原网络行为。

每轮保存验证预测、模型和优化器状态、调度位置及随机状态。恢复时核对输入、设备、版本和历史摘要。训练完成后再从入选轮导出权重，逐项比对。训练、预测和评分分别核对冻结回执及各自的授权开关。当前 Verify 回执不能开启这三个阶段。

## 如何区分抽样和参数迁移

主组按弱监督训练集 P99.9 估计的关节权重抽取偏移位置。C13 按位置均匀抽样，WS-FS 换用全监督训练集 P99.9 权重。三者在 2L 下比较抽样分布。V、R、W 改变检测阈值，比较时共享同一份受扰输入。

| 组别 | 阈值来源 | 全局 PAD 阈值 |
| --- | --- | ---: |
| V | 全监督排球直接迁移 | 1.330834063894972 |
| R | WS-41 训练集按 0.5% 重新标定 | 0.766192800052835 |
| W | WS-41 训练集按 0.4% 重新标定，作为主组 | 0.8524561386391806 |

V 与 R 比较同一目标报警比例下更换标定数据的影响，R 与 W 比较改变目标报警比例的影响。ITRC 最大参考跨度为 6 帧。有结构证据时，骨长偏差减少量须严格超过 0.18359375。无结构证据时直接接受有效候选，候选无效时保留输入观测。

共同 20 帧先完成原生分槽，再截取索引 10 至 29。按视频、锚点和相对帧配对，各来源独立构造均匀扰动。FS-20 用 V，WS-20 分别用 V 和[本窗口独立标定的 0.5% 阈值](../results/ws-common20-20261227/calibration.json) 0.746136236718743。比较各来源内部的修复变化，不假定同槽同人，不另训识别模型。全监督与弱监督的姿态估计、人物框和跟踪流程同时变化，不能把差异单独归因于 HRNet 或 YOLO。

## 扰动、消融与计分

C0 只计一次。其余 17 个条件各计三轮，种子为 656422696、1670989958、1479325634。[逐轮统计](../results/ws-pairing-20261227/versions.csv)列出人工缺失与偏移点数。C8–C12 用于局部幅度分析，其余 13 个条件进入识别矩阵。

- C0 保留原生缺失。比较 Clean-Ref、Miss-Only 和 AT-SR-W，分别检查原生缺口填补与进一步处理偏移的影响。
- C2、C6 保留 5 帧缺失。WS-S1、WS-S2 另用同一份 10 帧缺失清单，后者再加 2L 偏移。验证集三轮的人工缺失点合计分别为每个 5 帧条件 365,301 个、每个 10 帧条件 735,797 个。比较时需同时说明遮挡长度和实际缺失量的变化。
- 检测消融在 C0、C3、C4、C5、C6 上比较。移除 MedSub、ScaleNorm、PeakFilter 时分别按训练集重标阈值 14.912292、31.852877 像素、1.013049。执行使用回执全精度。相同报警数量不代表报警位置相同。

| 识别消融 | 条件 | 与 AT-SR-W 之间唯一改变的环节 |
| --- | --- | --- |
| w/o ITRC | C5、C6 | 使用直接邻帧候选，保留结构门控 |
| w/o SCG | C4、C5、C6 | 全部有效候选写回 |
| w/o OFMR | C5、C6、WS-S2 | 保存相同的偏移校正结果，填补时从受扰坐标读取端点 |
| w/o RMFM | C14 | 整窗 41 帧缺口无端点，固定同一副骨架，只切换剩余缺失特征屏蔽 |

按八类报告 MCA、MPCA 和混淆矩阵。每个比较按 B 减 A 计算 MCA 变化，单位为百分点。分别统计错转对、对转错、错转另一错误类别。具有原始、受扰和修复三种预测的组另报八种正误状态，C0 和 C14 不作该分解。

三轮等权汇总均值与样本标准差。C0 只有一次观测，不计算轮间标准差。对 MCA 差值按整段视频配对重抽样 10,000 次，各方法和轮次共用同一批视频重数，按 2.5% 和 97.5% 分位给出 95% 区间。工程实现沿用 NBA 的重抽样种子 20261226。区间反映视频抽样变化，未覆盖重新训练带来的波动。

## 复核与后续

在 AT-SR 根目录使用项目现有 uv 环境。第一组命令核对名册、配置、代码和六份证据，检查总回执。第二组复算需要本地原件及 WS-0、WS-2、WS-3、WS-6 的工作目录。

```bash
ws=experiments/volleyball-weak
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/models"
uv run --locked --no-sync python -B -m utils.experiment.volleyball_weak.runner.training preflight
uv run --locked --no-sync python -B -m utils.experiment.volleyball_weak.runner.protocol
```

```bash
uv run --locked --no-sync python -B "$ws/common20/calibrate.py" --verify
uv run --locked --no-sync python -B "$ws/common20/check.py" --verify
export PYTHONPATH="$PWD:$PWD/models:$PWD/$ws/pad:$PWD/$ws/validation:$PWD/$ws/writeback:$PWD/$ws/scg:$PWD/$ws/recovery"
uv run --locked --no-sync python -B "$ws/readiness/calibrate.py" --verify
uv run --locked --no-sync python -B -m utils.experiment.volleyball_weak.runner.perturb_verify
uv run --locked --no-sync python -B "$ws/readiness/replay.py" --verify
uv run --locked --no-sync python -B -m utils.experiment.volleyball_weak.runner.check_matrix --verify
uv run --locked --no-sync python -B -m unittest discover -s tests -p 'test_volleyball_weak*.py'
```

协议已冻结。局部修复与消融需补齐全量执行、逐轮评分和汇总。共同 20 帧核验脚本目前限于抽检。识别线需在目标设备核验训练和恢复，完成正式训练及独立验证集选模，再分开执行测试预测封存与评分。

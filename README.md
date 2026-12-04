# AT-SR · Volleyball 群体活动识别

这个项目用 AT-SR 修复人体姿态，再识别群体活动。Volleyball 全监督配置使用连续 20 帧修复人体关节。含球 MP-GCN 读取这 20 帧，COMPOSER 读取中间 10 帧和对应的人物框。两个模型都能在同一份原始或受扰坐标及其修复结果上识别八类活动。单片段命令默认使用 MP-GCN。

| 想做什么 | 入口 |
|---|---|
| 第一次打开项目，了解各文件夹和模块的分工 | [项目目录导览](#项目目录导览) · [模块的输入与输出](#代码位置) |
| 对同一片段比较原始 MP-GCN 和修复后的识别结果 | [单片段识别](#先运行一个片段) |
| 用一份配置选择数据、修复版本、识别器和实验条件 | [第一次运行](#四层配置与跨模型运行) · [每个 YAML 字段怎么填](experiments/volleyball_cross_model/README.md#实验配置) |
| 取得修复后的坐标，检查哪些关节位置发生了变化 | [只修复关节](#只修复关节) |
| 从干净骨架生成扰动，一直运行到预测和评分 | [运行 F1 鲁棒性评测](#鲁棒性评测) |
| 改变扰动条件或比较方法，开展自己的实验 | [设计新实验](#设计自己的实验) |
| 查论文中的 F1 结果，或用封存预测复算指标 | [正式结果与复核](#正式结果与复核) |

**源码与数据入口**　[自研修复](atsr/) · [识别适配器](atsr/recognizers/) · [MP-GCN 网络](models/mpgcn/INTEGRATION.md) · [COMPOSER 网络](models/composer/INTEGRATION.md) · [识别器配置](config/recognizers/) · [权重](weights/README.md) · [完整数据准备](data/README.md) · [目录迁移验收](results/volleyball/group/layout_migration/README.md)

## 项目目录导览

第一次打开项目，可以先顺着一段骨架的去向看。`atsr/` 决定哪些人体坐标需要改、改成什么。修复结果和原始球轨迹在 `models/mpgcn/dataset/atsr_feeders/` 汇合，构建四路特征。`models/mpgcn/model/` 将特征转换成八类活动的分数。选择 `Full` 时走完整条路径，选择 `U` 时，输入骨架直接进入四路特征构建。需要人为加入缺失或偏移、比较识别结果时，由 `experiments/f1/` 组织整套实验，从 `evaluation/` 调用缺失、偏移和指标计算等可复用函数。

```text
AT-SR/
├── atsr/                   自研姿态修复、剩余缺失屏蔽与识别适配器
│   ├── pad/                姿态异常检测
│   ├── sor/                偏移点候选生成与选择性写回
│   ├── ofmr/               偏移优先缺失恢复
│   ├── msfe/               剩余缺失特征屏蔽
│   └── recognizers/        按模型对齐轨迹、构建输入并调用识别网络
├── models/                 下游识别网络源码
│   ├── mpgcn/              MP-GCN 网络、构图、数据准备和训练入口
│   └── composer/           COMPOSER 作者固定版本的获取入口
├── evaluation/             实验共用的指标、文件读写与基础扰动
│   ├── paired/             加载四层配置，按帧号和人物编号对齐观测，预测并独立评分
│   └── perturbations/      随机关节缺失、部位缺失、偏移位置和方向抽样
├── experiments/            每项实验有自己的入口、流程和协议
│   ├── volleyball_cross_model/  双模型开发样本配置及独立验收程序
│   └── f1/                 Volleyball F1 的方法对照、无标签预测、评分与历史复算
│       └── protocol/       F1 的冻结条件表、抽样参数和官方输入指纹
├── config/                 数据集和 MP-GCN 官方运行配置
│   ├── recognizers/        MP-GCN 与 COMPOSER 的识别配置
│   └── datasets/           声明姿态与物体文件、坐标单位、帧号、跟踪槽位和划分
├── data/                   大型数据文件的准备说明及本机存放位置
├── examples/               可直接运行的小样本、原球轨迹及评分标签
├── weights/                识别网络的权重及其来源
├── scripts/                命令行入口脚本、安装与迁移核验脚本
├── tests/                  自动检查算法、特征、配置和数据访问约束
├── assets/                 README 使用的项目架构图
├── workdir/                本机每次运行的输入、中间结果、预测和日志
└── results/                已核验的预测、统计表、正式报告和验收记录
```

根目录的 `main.py` 启动 MP-GCN 官方流程。`pyproject.toml` 登记 `atsr-repair`、`atsr-predict`、`atsr-evaluate` 等命令，`.python-version` 和 `uv.lock` 分别指定 Python 版本和依赖版本。`SOURCES.md` 说明哪些代码来自官方 MP-GCN、哪些来自已冻结的 AT-SR 和 F1。[命令入口](pyproject.toml) · [迁移来源](SOURCES.md)

**按目录查细节**　[姿态修复](#姿态修复模块) · [MP-GCN](#mp-gcn-数据与识别模块) · [输入与配置](#输入与配置目录) · [实验与评分](#实验与评分模块) · [运行与归档](#运行目录与结果归档) · [脚本、测试与本机目录](#脚本测试与本机工具)


## 代码位置

### 姿态修复模块

下表按 `Full` 处理一段人体骨架的顺序排列。源码里的“报警”指检测器标记某个已有观测为疑似偏移，“写回”指用选中的候选坐标替换该观测。

| 目录 | 输入、处理和输出 | 从哪里看实现 |
|---|---|---|
| [atsr/](atsr/) → [atsr/](atsr/) | `repair_window()` 接收 20 帧人体坐标，依次调用 PAD、SOR 和 OFMR，返回修复坐标、有效状态及剩余缺失掩码。`predict_window()` 再把它们和球轨迹交给识别部分。 | [修复流程](atsr/pipeline.py) · [识别入口](atsr/recognition.py) |
| [pad/](atsr/pad/)　姿态异常检测 | 先区分有效观测、空人物槽和显式缺失，记录缺口原本的左右端点。在副本中临时补齐轨迹后，根据相邻帧的变化给原有观测打分，标出可疑的球员、关节和帧。输出报警、可判定状态和端点索引。 | [观测状态](atsr/pad/missing_state_parser.py) · [临时填补与端点](atsr/pad/gap_endpoint_indexer.py) · [偏移检测](atsr/pad/temporal_offset_detector.py) |
| [sor/](atsr/sor/)　选择性偏移修复 | 对报警位置，在同一球员、同一关节的轨迹上寻找前后两侧未报警的原始观测，生成候选坐标。两端都有参考但相距超过 6 帧时，可回退到临时检测骨架上的相邻帧均值。缺少一侧原始参考时保留输入坐标。对可用候选，先看修正是否缓解四肢骨段过度伸长。缺少四肢证据时参考头肩距离，两类证据都缺少时接受可用候选。 | [候选与跨度回退](atsr/sor/independent_temporal_reference_construction.py) · [骨长证据](atsr/sor/bone_length_consistency_evaluation.py) · [写回决定](atsr/sor/selective_candidate_gate.py) |
| [ofmr/](atsr/ofmr/)　缺失关节恢复 | 沿用 PAD 记录的端点**帧号**，从处理完偏移的骨架中读取端点**坐标**。双侧有参考时按时间线性插值，边缘缺口只有一侧时复制该端点。输出正式修复坐标和仍然缺失的位置。 | [读取修正后的端点](atsr/ofmr/post_offset_endpoint_sampler.py) · [插值](atsr/ofmr/boundary_aware_linear_interpolator.py) · [剩余缺失](atsr/ofmr/residual_missing_tagger.py) |
| [msfe/](atsr/msfe/)　剩余缺失特征屏蔽 | MP-GCN 构建四路特征后，这里用剩余缺失掩码屏蔽受影响的特征分量。例如计算关节位移的两帧中还有一帧缺失，对应的运动分量就会被屏蔽。这个步骤也处理依赖缺失人体关节的人球特征。 | [四路特征屏蔽](atsr/msfe/residual_missing_feature_masking.py) |
| [resources/](atsr/resources/) → [volleyball/](atsr/resources/volleyball/) | 随 Python 包一起安装的冻结资源。`atsr_1.0.0.yaml` 记录修复顺序和门限。`parameters.json` 保存 PAD 参数。程序按 `effective_train_mps.yaml` 调用官方代码构图，再与 `graph.json` 逐项核对 216 个节点的中心及父节点。`provenance.json` 记录来源与文件指纹。 | [完整修复配置](atsr/resources/volleyball/atsr_1.0.0.yaml) · [检测参数](atsr/resources/volleyball/parameters.json) |

例如，一个缺口左端的坐标如果也被标记为偏移，`sor/` 先决定是否修正它。随后 `ofmr/` 仍取同一帧作左端点，但此时会读到写回后的值。这样可以看出 PAD 为了检测所做的临时填补，与最后交给识别网络的正式修复各发生在哪里。

### MP-GCN 数据与识别模块

| 目录 | 它在流程中的职责 | 从哪里看实现 |
|---|---|---|
| [models/mpgcn/](models/mpgcn/) | 官方命令的总入口。`cli.py` 读取参数并分派任务，`generator.py` 调数据准备模块，`initializer.py` 创建数据加载器和模型，`processor.py` 执行训练或带标签评测。 | [命令分派](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/main.py) · [初始化](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/initializer.py) · [训练与评测](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/processor.py) |
| [reader/](https://github.com/mgiant/MP-GCN/tree/341740a1572fa608862799112d921d6e5979af5d/src/reader) | **准备数据时用。** 按数据集读取原始姿态、物体或标签记录并生成数据文件。目录中有 Volleyball、弱监督 Volleyball、NBA 和 Kinetics 的读取器，`pose_reassign.py` 提供按跟踪信息分配人物槽位的函数。 | [各数据集读取器](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/reader/__init__.py) |
| [dataset/](https://github.com/mgiant/MP-GCN/tree/341740a1572fa608862799112d921d6e5979af5d/src/dataset) | **给模型取一个样本时用。** 各 `*_feeder.py` 根据任务取帧窗、球员或个体，`graphs.py` 定义节点及连接关系，`utils.py` 排列全景图、计算四路特征。J 记录坐标和相对中心的位置，V 记录关节跨一帧、两帧的位移，B 记录骨段向量和方向，M 记录骨段向量随时间的变化。 | [数据集选择](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/dataset/__init__.py) · [图结构](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/dataset/graphs.py) · [四路特征](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/dataset/utils.py) |
| [dataset/atsr_feeders/](models/mpgcn/dataset/atsr_feeders/) | **AT-SR 和官方模型的接合处。** 已接通的 `volleyball.py` 把同一条原始球轨迹分别配到 12 名球员的 17 个关节旁，共形成 216 个图节点。调用官方函数生成四路特征后，将剩余缺失掩码交给 `msfe/` 处理。 | [Volleyball 适配与 build_features](models/mpgcn/dataset/atsr_feeders/volleyball.py) |
| [model/](https://github.com/mgiant/MP-GCN/tree/341740a1572fa608862799112d921d6e5979af5d/src/model) → [MPGCN/](https://github.com/mgiant/MP-GCN/tree/341740a1572fa608862799112d921d6e5979af5d/src/model/MPGCN) | 前者按模型名创建网络。后者的 `blocks.py` 定义空间图卷积、时间卷积和注意力，`nets.py` 组合输入分支、融合特征并输出类别分数。 | [网络组件](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/model/MPGCN/blocks.py) · [完整网络](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/model/MPGCN/nets.py) |
| [scheduler/](https://github.com/mgiant/MP-GCN/tree/341740a1572fa608862799112d921d6e5979af5d/src/scheduler) | 在训练时按步数调整优化器的学习率，提供阶梯与余弦调度。使用冻结的 Epoch 50 做预测时，直接加载网络权重。 | [学习率调度](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/scheduler/lr_schedulers.py) |

![AT-SR 修复姿态后，通过人球全景图构建四路特征，再由 MP-GCN 识别群体活动](assets/architecture.png)

`main.py` 和 `mpgcn --help` 是官方入口。在锁定的 PyTorch 2.11 环境里，官方 `main.py --evaluate` 直接读取带 NumPy 训练记录的历史检查点时会报加载错误。做原始 MP-GCN 单片段识别可使用 `atsr-predict --method U`，它会核验并加载同一套 Epoch 50 权重。[官方加载实现](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/utils.py) · [单片段权重加载](atsr/recognition.py)

### 输入与配置目录

| 目录 | 里面放什么，什么时候打开 |
|---|---|
| [config/](config/) | MP-GCN 的运行配置。根目录的四个 `*_gendata.yaml` 分别控制各数据集的数据准备。子目录选择数据集、群体或个体任务、图结构、特征和训练参数。 |
| [config/volleyball/](config/volleyball/) | 全监督群体识别用 `mpgcn.yaml`（原始输入）或 `atsr_mpgcn.yaml`（启用姿态修复），两者都使用 `coco_ball-12`，由 `dataset_args.pose_preprocessing` 选择输入处理方式。个体动作入口是 `mpgcn-individual.yaml`。另存的 `baseline.yaml` 使用 `coco_ball`，`12.yaml` 使用无球的 `coco-12`。[原始群体识别配置](config/volleyball/mpgcn.yaml) · [启用修复的配置](config/volleyball/atsr_mpgcn.yaml) |
| [config/volleyball-weak/](config/volleyball-weak/) | 弱监督排球群体识别的官方配置。它读取弱监督数据，窗口设置有别于已验收的 20 帧全监督路径。 |
| [config/nba/](config/nba/) | NBA 篮球群体识别的官方配置，图包含球员、篮球和篮网。 |
| [config/kinetics/](config/kinetics/) | Kinetics-400 动作识别的官方配置。`mpgcn.yaml` 使用四路输入，文件名带 `-J`、`-V`、`-B`、`-M` 的配置分别使用对应的单路特征。 |
| [data/](data/) | 准备完整数据集时从这里看文件来源、数组形状和本机存放约定。Volleyball 官方准备流程从 `data/volleyball/raw/` 读取，向 `data/volleyball/derived/mpgcn/` 写入批量数据。这两个子目录随本机准备数据而出现。 |
| [examples/](examples/) → [volleyball/](examples/volleyball/) | 开箱样例。`human.npy` 和 `ball.npy` 是同一个已受扰片段，供单片段识别。`development_clean.npy`、`development_ball.npy` 和样本清单供从头生成扰动。`provenance.json` 记录来源与参考输出。 |
| [examples/volleyball/evaluation_only/](examples/volleyball/evaluation_only/) | 两个开发样例的活动标签，供预测封存后判断分类是否正确。单片段预测只需人体和球文件。 |
| [weights/](weights/) → `weights/mpgcn/` | 上层说明权重来源和校验值，本机的子目录存放 `volleyball_epoch50.pth.tar`。它是训练好的识别网络参数。要查关节修复规则与阈值，请看上面的 `atsr/resources/volleyball/`。 |

### 实验与评分模块

做新实验时，从 `evaluation/` 取已有工具，在 `experiments/<实验名>/` 写这次特有的比较条件和流程。要运行或复核论文里的 F1，入口是 `experiments/f1/`。例如，生成缺失点的函数能给别的实验用。规定 P1 和 P5 哪些位置共享同一次抽样，是 F1 自己的设计。

| 目录 | 负责什么 | 关键文件 |
|---|---|---|
| [evaluation/](evaluation/) | 传入真实类别与预测，可计算 Top-1、各类准确率的平均值、混淆矩阵或配对预测翻转。传入点误差，可汇总均值和分位数。`io.py` 负责数组、表格及文件校验。 | [指标函数](evaluation/metrics.py) · [读写与校验](evaluation/io.py) |
| [evaluation/perturbations/](evaluation/perturbations/) | 生成随机关节缺失或连续部位缺失，抽取偏移位置和方向。这些函数接受调用方指定的种子、身体部位或关节权重，适用于当前 20 帧 COCO-17 骨架实验。 | [缺失](evaluation/perturbations/missing.py) · [偏移](evaluation/perturbations/offset.py) |
| [experiments/](experiments/) → [f1/](experiments/f1/) | F1 把工具连起来。`generate_inputs.py` 与 `sampling.py` 生成各方法共享的 22 个输入版本，`methods.py` 定义对照与消融，`coordinates.py` 产生各方法的修复坐标，`predict.py` 运行 MP-GCN 并封存预测。 | [运行入口](experiments/f1/cli.py) · [配对抽样](experiments/f1/sampling.py) · [对照方法](experiments/f1/methods.py) · [修复坐标](experiments/f1/coordinates.py) · [预测](experiments/f1/predict.py) |
| [experiments/f1/protocol/](experiments/f1/protocol/) | `protocol.yaml` 定义划分和评分口径，`matrix.csv` 列出条件、重复和方法，`perturbations.json` 保存抽样参数，`official_input_identity.json` 核对官方输入。 | [F1 协议](experiments/f1/protocol/protocol.yaml) · [条件矩阵](experiments/f1/protocol/matrix.csv) |

F1 的 `score.py` 在预测封存后才连接活动标签和注入记录。`coordinate_score.py` 计算关节恢复误差、覆盖率和背景修改，`recognition_score.py` 计算识别表现和翻转。`bootstrap.py` 按 F1 的规则重抽样视频，`replay.py` 用于从封存预测复算。`atsr-evaluate` 和旧入口 `python -m evaluation.cli` 都启动这套 F1 流程。[坐标评分](experiments/f1/coordinate_score.py) · [识别评分](experiments/f1/recognition_score.py) · [按视频重抽样](experiments/f1/bootstrap.py) · [历史复算](experiments/f1/replay.py)


### 运行目录与结果归档

**运行一次实验，先看 `workdir/`。** 本机的 `workdir/volleyball/group/<运行名>/` 依次表示数据集、识别任务和某次运行。一次完整的 `atsr-evaluate run` 会生成下列六个子目录。

| 运行子目录 | 打开后能查到什么 |
|---|---|
| `inputs/` | 所有比较方法共用的受扰人体坐标、球轨迹和样本顺序。例如 `P5_s1.npy` 是 P5 第一次抽样的输入。 |
| `evaluation_only/` | 干净参考坐标和人工注入记录。计算修复误差时才读取这些信息。 |
| `coordinates/<版本>/` | 各修复方法的坐标文件和掩码。例如 `P5_s1/Full.npy` 是完整修复后的骨架，`remain.npy` 标明仍然缺失的位置。 |
| `predictions/<版本>/<方法>/` | `logits.npy` 是每个样本的八个分类分数，`pred.npy` 是预测类别，`valid.npy` 标记该条预测是否有效。上一层的 `READY.json` 和 `predictions/` 下的封存清单供评分前校验。 |
| `scores/` | 评分表。查识别准确率打开 `recognition_condition.csv`，查恢复误差、覆盖和背景修改打开 `coordinate_condition.csv`。 |
| `receipts/` | 记录输入、修复坐标和评分文件的指纹，供核对某张结果表使用了哪一次运行的数据。 |

**查正式结果，从 [results/](results/) → [volleyball/](results/volleyball/) → [group/](results/volleyball/group/) 进入。** 下面三个目录分别对应正式运行、独立复算和迁移核验。

| 归档目录 | 保存内容与用途 |
|---|---|
| [F1-V1.0.1/](results/volleyball/group/F1-V1.0.1/) | 正式评价的交付版本。根目录的 `authorization.json` 登记执行授权，`executed_source.zip` 保存当时执行的代码。 |
| [F1-V1.0.1/inputs/](results/volleyball/group/F1-V1.0.1/inputs/) | 仓库随附原球轨迹和有序样本清单。需要完整受扰骨架、修复坐标和注入记录时，按[迁移验收](results/volleyball/group/migration/迁移验收.md)定位原运行目录。 |
| [F1-V1.0.1/predictions/](results/volleyball/group/F1-V1.0.1/predictions/) | 已封存的逐样本预测。可沿“版本 → 方法”找到每个样本的分数，也可用这里的文件复算识别指标。 |
| [F1-V1.0.1/scores/](results/volleyball/group/F1-V1.0.1/scores/) | 正式统计表。想比较两种方法的预测翻转看 `paired_condition.csv`，想查哪两类活动容易混淆看 `confusion.csv`。 |
| [F1-V1.0.1/reports/](results/volleyball/group/F1-V1.0.1/reports/) | 面向读者的正式实验报告、结果解读和论文图。 |
| [F1-V1.0.1/receipts/](results/volleyball/group/F1-V1.0.1/receipts/) | 正式运行的输入、坐标封存及独立核对记录。总验收见 `delivery_validation.json`。 |
| [f1_recomputed/](results/volleyball/group/f1_recomputed/) | 迁移后重新计算的交付物。[scores/](results/volleyball/group/f1_recomputed/scores/) 存重算表，[receipts/](results/volleyball/group/f1_recomputed/receipts/) 存与正式交付逐项比对的回执。 |
| [migration/](results/volleyball/group/migration/) | 正式项目与原研究工程的核验记录，包括开发样例的输入、预测分数、安装检查和测试日志。 |

**读懂预测目录名。** 例如 [P5_s1/Full/](results/volleyball/group/F1-V1.0.1/predictions/P5_s1/Full/) 是“随机缺失加 2 倍躯干长偏移、第一次抽样、完整修复”的预测。同级 [P5_s1/U/](results/volleyball/group/F1-V1.0.1/predictions/P5_s1/U/) 是相同受扰样本直接识别的结果。第一层共有 22 个版本，按矩阵展开后共有 164 个“版本与方法”组合。[逐版本方法清单](experiments/f1/protocol/matrix.csv)

| 目录名 | 含义 |
|---|---|
| `P0`，`P1_s1` 至 `P7_s3` | P0 是原始输入。P1、P2 分别只有随机关节缺失、连续部位缺失。P3、P4 分别只有 1、2 倍躯干长的偏移。P5、P6 在 P1、P2 的缺失基础上加入 2 倍偏移。P7 在随机缺失基础上加入 1 倍偏移。`s1` 至 `s3` 表示三次抽样。 |
| `P0_Ref`、`U`、`Mask` | 依次为原始姿态参考、按当前条件直接识别、仅屏蔽依赖缺失关节的特征。 |
| `Basic-Frozen`、`M0-only`、`Full` | `Basic-Frozen` 分别生成缺失插值和偏移邻帧均值候选，再写回。`M0-only` 只插补缺失，出现在 P5、P6、P7。`Full` 使用完整 AT-SR。 |
| `wo_independent_reference` | 偏移候选改用相邻帧均值，其余步骤沿用完整方法。 |
| `wo_selective_gate` | 将所有可用的偏移候选写回，用来衡量选择性写回的作用。 |
| `wo_missing_coordination` | 补缺时采用原始端点坐标，用来衡量先修正偏移端点对缺失恢复的影响。 |

### 脚本、测试与本机工具

| 目录 | 什么时候需要它 |
|---|---|
| [scripts/](scripts/) | `run_repair.py`、`run_predict.py`、`run_robustness_eval.py` 分别启动修复、单片段预测和整套评测。`verify_parity.py` 核对修复与历史冻结结果的一致性，`verify_recognition.py` 核对开发样例的输入与识别分数，`verify_installation.py` 检查安装包在项目目录外能否运行。 |
| [tests/](tests/) | 修改后可运行 `uv run --locked python -m unittest discover -v`。`test_pipeline.py` 查修复流程，`test_feeders.py` 和 `test_msfe.py` 查输入特征，`test_perturbations.py` 查扰动，`test_evaluation.py` 查共用工具的独立导入与指标计算，`test_configuration.py` 和 `test_permissions.py` 查冻结配置与评分数据的访问约束。 |
| [assets/](assets/) | 存放上方的[项目架构图](assets/architecture.png)。调整 README 里的流程图时打开这里。 |

<details>
<summary>在本机文件树里看到的工作副本、缓存和工具目录</summary>

| 本机目录 | 来源与作用 |
|---|---|
| `workdir/distributions/` | 本机构建的 `.whl` 安装包，用于核验干净环境中的安装。日常修改代码从 `atsr/` 或 `models/` 进入。 |
| `workdir/volleyball/group/development_smoke/`、`migration_final/`、`release_validation/` | 三次不同的验证运行，各自保存输入、坐标、预测和回执，目录结构与上文相同。`f1_local_scores/` 存本机复算的 `scores/` 和 `receipts/`。 |
| `workdir/volleyball/group/runtime-check-*/` | 本机运行检查。`end_to_end/` 存小样本从扰动到评分的结果。`official_driver/` 下的 `development/`、`model/` 和 `tensor_only/` 是官方入口核验用的数据与模型运行目录，`temp/` 存相应运行日志。 |
| `.idea/` | PyCharm 的项目设置，`inspectionProfiles/` 保存编辑器的代码检查规则。 |
| `.venv/` | 本项目的 Python 环境。`bin/` 里是 Python 和已安装的命令，`lib/` 是依赖包，`share/` 是依赖附带的资源。 |
| `.git/` | Git 的内部记录。`objects/` 保存版本内容，`refs/` 记录分支等引用，`logs/` 记录引用变动，`hooks/` 和 `info/` 存本地辅助配置。 |
| `__pycache__/`、`build/`、`*.egg-info/` | Python 运行或打包时可能出现。`__pycache__/` 存字节码缓存。`build/lib/` 存打包时的文件副本。`atsr_mpgcn.egg-info/` 记录包名、版本、依赖和命令入口。想改 `pipeline.py` 时打开 [atsr/pipeline.py](atsr/pipeline.py)。 |

</details>

## 四层配置与跨模型运行

**从 [experiment.yaml](experiments/volleyball_cross_model/experiment.yaml) 开始。** 这一份实验配置已经选好了排球数据、修复方法和两个识别模型。片段 `3-25020` 的真实动作是左侧传球。给部分关节加入缺失和偏移后，先让 MP-GCN 和 COMPOSER 各认一次，再用 AT-SR 修复关节，让两个模型各认一次。想先看结果，可以直接看下面的预测对照表。

### 第一次运行这个例子

在终端进入正式项目。下面的准备命令会检查 COMPOSER 的权重、人物框和示例数据，缺少时从作者公开资源下载。MP-GCN 使用项目的 `weights/mpgcn/volleyball_epoch50.pth.tar`。[MP-GCN 权重说明](weights/README.md)

```bash
cd "$HOME/Desktop/毕业设计/Experiments/formal-experiment/AT-SR"
python3 scripts/prepare_mpgcn_source.py
uv run --locked python scripts/prepare_composer_assets.py
```

用默认配置运行两个模型。程序会新建 `workdir/my_comparison` 保存结果。再次运行时，换一个新的目录名。

```bash
uv run --locked atsr-predict \
  --experiment experiments/volleyball_cross_model/experiment.yaml \
  --run-dir workdir/my_comparison
```

程序会读同一片段的两份输入。`P0` 是姿态估计器给出的原始坐标，`P5_s1` 是该片段第一次抽样得到的、含人工缺失和偏移的坐标。每份输入只修复一次，两个模型共用修复前后的坐标。MP-GCN 看全部 20 帧，COMPOSER 看中间 10 帧，同时读取这些帧里对应球员的人物框。球轨迹按各自的帧号一并取出。

### 去哪里看结果

打开 `workdir/my_comparison/predictions.json`，在 `rows` 里找 `version` 为 `P5_s1` 的记录。对同一个模型，`method` 为 `input` 表示直接识别受扰坐标，`repaired` 表示识别修复后的坐标。看两行的 `prediction` 就能比较预测类别。这个数字是文件开头 `classes` 列表里从 0 开始的编号。

| 模型 | 直接识别受扰坐标（`input`） | 识别修复后的坐标（`repaired`） |
|---|---|---|
| MP-GCN | 2 · 右侧扣球 | 5 · 左侧传球 |
| COMPOSER | 3 · 左侧扣球 | 5 · 左侧传球 |

这张表是片段 `3-25020` 的实测结果。两行都从扣球变为该片段的真实类别左侧传球。MP-GCN 还多一条 `repaired_rmfm` 记录，用来单独观察“修复后仍有缺失时，屏蔽受影响的输入特征”这一步。[直接查看已保存的预测](results/volleyball/group/cross_model_dev/paired_run/predictions.json) · [逐项核对记录](results/volleyball/group/cross_model_dev/README.md)

如果还想看程序统计的“由错变对有几次”，运行下面的评分命令。这里填上一步的结果目录。评分程序会核对已保存的预测，再读取真实活动标签，把统计写入 `scores/metrics.json`。示例只有一个片段，覆盖八类活动的平均准确率（MPCA）显示为 `null`。

```bash
uv run --locked python -m evaluation.paired.score workdir/my_comparison \
  --labels examples/volleyball/evaluation_only/development_labels.csv
```

### 下次做实验，该改哪个配置

**要自己填一份配置，可以直接复制[带中文注释的完整 YAML](experiments/volleyball_cross_model/README.md#实验配置)。** 例子只跑 COMPOSER，用同一片段比较修复前后的预测。每个字段旁边都写了它选什么，后面列有其他可选值。

| 配置 | 它管什么 | 这个例子里看哪里 |
|---|---|---|
| 实验配置 | 这次跑什么、比什么 | 换片段改 `samples`，选模型改 `recognizers`，换扰动改 `perturbations`。`methods` 和 `metrics` 分别选对照方法和评价指标。[experiment.yaml](experiments/volleyball_cross_model/experiment.yaml) |
| 数据集配置 | 去哪里读数据，怎样对上帧号和球员编号 | 实验的 `dataset` 指向人体坐标、球轨迹和人物框的读取设置。换片段时要先备好相应输入。[排球数据集配置](config/datasets/volleyball_group.yaml) |
| AT-SR 配置 | 怎样修复关节 | 实验的 `repair` 选用冻结的 1.0.0 版，每次用连续 20 帧修复。两个识别模型共用这一份结果。[AT-SR 配置](atsr/resources/volleyball/atsr_1.0.0.yaml) |
| 识别模型配置 | 模型看哪些帧、用哪些特征和权重 | 每个模型各有一份配置。这个例子里 MP-GCN 看 20 帧，COMPOSER 看中间 10 帧。[MP-GCN 配置](config/recognizers/mpgcn_epoch50.yaml) · [COMPOSER 配置](config/recognizers/composer_original.yaml) |

逐字段说明见[怎样填扰动和抽样次数](experiments/volleyball_cross_model/README.md#扰动配置) · [数据路径、球员和帧号](experiments/volleyball_cross_model/README.md#数据集配置) · [AT-SR 的检测和修复阈值](experiments/volleyball_cross_model/README.md#at-sr-修复配置) · [识别器的取帧、权重和设备](experiments/volleyball_cross_model/README.md#识别模型配置)

**例如，下次只想跑 COMPOSER**，在 `experiment.yaml` 里找到 `recognizers`，把这一小段改成下面这样，然后用新的结果目录运行同一条预测命令。

```yaml
recognizers:
  - ../../config/recognizers/composer_original.yaml
```

<details>
<summary>临时选模型、使用已有数据或生成新的扰动</summary>

- 临时只跑一个模型，可以在预测命令末尾加 `--recognizer composer_original` 或 `--recognizer mpgcn_epoch50`。
- 已有完整排球数据时，可用 `ATSR_VOLLEYBALL_RAW` 指定原始数据目录。实验 YAML 中的配置文件路径相对于该 YAML，数据和权重的默认路径相对于 `project_root`。
- 加入新片段时，`source: frozen` 需要为它提供已保存的受扰坐标和文件校验值。若要按已有的开发集抽样规则生成扰动，可选 `source: generated` 和已登记的 P1–P7 版本，例如 `P5_s1`。同一次抽样的配对条件共享抽样结果。
- `run.json` 记录实际使用的配置、权重和坐标校验值，便于复查两种模型读到的输入。接入新识别网络还需要在 `atsr/recognizers/` 增加对应的输入转换及预测代码。

</details>

## 先运行一个片段

在正式项目根目录执行以下命令。首次使用时，用 `uv` 安装锁定的 Python 3.11 环境和依赖。本机项目路径如下，其他机器可换成自己的项目目录。

```sh
cd "$HOME/Desktop/毕业设计/Experiments/formal-experiment/AT-SR"
python3 scripts/prepare_mpgcn_source.py
uv sync --locked
```

识别默认从 `weights/mpgcn/volleyball_epoch50.pth.tar` 读取冻结的含球模型。换机器时需另行准备这个权重文件。若放在其他路径，可给 `atsr-predict` 加 `--weights` 或设置 `ATSR_WEIGHTS`。权重来源、对应配置和 SHA-256 见[权重说明](weights/README.md)。

下面两条命令读取同一个开发片段 `3-25020`。示例人体坐标已经包含 P5 第一次抽样的随机缺失和偏移，两次预测使用相同的球轨迹和模型权重。

```sh
uv run --locked atsr-predict examples/volleyball/human.npy examples/volleyball/ball.npy --method U
uv run --locked atsr-predict examples/volleyball/human.npy examples/volleyball/ball.npy --method Full
```

| 方法 | 如何处理人体骨架 | 该片段的示例输出 |
|---|---|---|
| `U` | 直接用输入坐标构建四路特征，交给原始 MP-GCN | `class_id=2`，`r_spike`（右侧扣球） |
| `Full`（默认） | 先修复关节，再用修复骨架与原球构建四路特征，屏蔽受剩余缺失影响的特征分量 | `class_id=5`，`l_pass`（左侧传球） |

终端输出 JSON。`activity` 是预测类别，`logits` 是按 `class_order` 排列的八个分类分数，最高分对应预测结果。冻结样例中 `Full` 的左侧传球得分约为 9.751372。若要保存，先用 `mkdir -p workdir` 建好输出目录，再给命令加 `--output workdir/clip_full.npz`，文件名须为新的。[样例来源和参考分数](examples/volleyball/provenance.json)

### 换成自己的片段

把上述命令的前两个文件换成自己准备的 NumPy 数组。人体文件的形状为 `(20, 12, 17, 2)`，依次为帧、球员槽位、COCO-17 关节和像素坐标 `(x, y)`。同一球员在连续帧中使用同一槽位。球文件的形状为 `(20, 2)`，每一行与人体的同一帧对齐。单片段识别只需这些观测和权重。

如果数据中另有观测状态记录，`Full` 可以读入两个布尔数组。`--observed` 的形状为 `(20, 12, 17)`，标明每帧哪些关节有观测。`--occupied` 的形状为 `(12,)`，标明哪些球员槽位有人。[数据准备与输入格式](data/README.md)

## 只修复关节

`atsr-repair` 只需要人体坐标，适合查看每个关节的修复情况。它支持形状 `(20, 球员数, 17, 2)`。运行时指定一个新的输出文件名。

```sh
mkdir -p workdir
uv run --locked atsr-repair examples/volleyball/human.npy workdir/repaired.npz
```

用 `numpy.load` 打开 `repaired.npz`。`coordinates` 是修复后的坐标，`post_valid` 标记修复后有效的位置，`M_remain` 标记仍然缺失的位置。`missing_recovered` 标记已恢复的缺失点，`offset_accepted` 标记被接受的偏移修复候选，`offset_changed` 标记坐标实际发生变化的原始观测。该样例恢复 412 个缺失位置，改写 156 个已有观测的位置。每个位置对应一帧中一名球员的一个关节。

在 Python 中可直接调用 `atsr.repair_window(human, observed=..., occupied=...)`。只查看检测状态时，可调用 `atsr.pad.detect_window(human, profile="PAD-G")`。输出文件中的 `pad_state`、`pad_reject` 分别记录检测状态和整窗拒绝情况。[修复接口](atsr/pipeline.py)

## 鲁棒性评测

F1 是 AT-SR 1.0.0 冻结后开展的正式评价实验。要按这套方案检验人工缺失和偏移对识别的影响，使用 `atsr-evaluate run`。下面用两个开发片段演示，输入人体坐标尚未加人工扰动。`--run` 指定本次运行的新目录。

```sh
uv run --locked atsr-evaluate run --run workdir/volleyball/group/my_dev_run \
  --human examples/volleyball/development_clean.npy --ball examples/volleyball/development_ball.npy \
  --roster examples/volleyball/development_roster.json --profile development \
  --weights weights/mpgcn/volleyball_epoch50.pth.tar \
  --labels examples/volleyball/evaluation_only/development_labels.csv
```

| 阶段 | 执行内容 | 在本次运行目录里查看 |
|---|---|---|
| `generate` | 依照 P0–P7 生成输入。同一次抽样按协议共享缺失掩码、偏移位置和方向。所有方法使用同一份受扰人体与原球 | `inputs/` 存推理输入，`evaluation_only/` 存扰动前坐标和注入记录 |
| `predict` | 各方法处理关节，将人体和原球构建为四路特征，再由 MP-GCN 预测 | `coordinates/` 存处理后的坐标和掩码。以 `predictions/P5_s1/Full/` 为例，`logits.npy` 存分类分数，`pred.npy` 存预测类别。`predictions/predictions_frozen.json` 登记封存结果 |
| `score` | 预测封存后，才连接活动标签和人工注入记录，计算识别与坐标指标 | `scores/recognition_condition.csv` 看识别准确率，`scores/coordinate_condition.csv` 看坐标指标，`receipts/scores_frozen.json` 可核对评分文件 |

这三个阶段也可单独调用，例如用 `uv run --locked atsr-evaluate generate --help` 查看生成阶段的参数。`--labels` 只传给评分阶段。两片段示例覆盖 F1 的 22 个输入版本、六种主方法和三项消融，各方法按适用条件组合，共 164 个版本与方法组合、328 条逐样本预测。`development` 使用已登记的开发视频，`official` 需要匹配已登记的全部 1,337 个官方测试片段及输入指纹。[F1 条件矩阵](experiments/f1/protocol/matrix.csv)

## 设计自己的实验

在本机，`Experiments/pre-experiment/PAD-Pilot/` 和 `Experiments/pre-experiment/AT-SR/` 保存了检测与修复方法的历次筛选依据。正式工程的 `atsr/` 和 `models/` 提供选定的算法。已经验收的 F1 有自己的协议、封存预测和结果，日常修复和识别可以独立运行。[迁移来源](SOURCES.md) · [F1 归档](results/volleyball/group/README.md)

如果沿用 F1 的研究问题和条件，可直接查看或复算下一节的结果。当前 `atsr-evaluate run` 固定校验 22 个版本和 164 个组合。`--profile` 选择样本范围和抽样种子，`--run` 指定输出位置。研究新的条件时，在 `experiments/` 下与 `f1/` 并列建立自己的实验目录，例如 `experiments/gap_length/`。由它的脚本读取自己的条件表，从 `evaluation/` 导入所需工具。例如 `evaluation.metrics.paired(y, before, after)` 可直接统计同一批样本修复前后的预测翻转。[F1 协议读取与校验](experiments/f1/config.py)

例如，F1 的部位缺失持续 5 帧。若想检验缺口持续时间对识别的影响，可以这样组织一个新实验。

1. **定义比较。** 在同一批开发片段上比较连续缺失 2、5、10 帧。若要单独考察时长，应匹配各组的缺失部位分布和缺失点总数。仅延长同一批缺口也会增加遮掉的关节位置数。
2. **复用算法。** 每个条件、每次抽样生成一份受扰坐标，供 `U` 与 `Full` 共同使用。两组使用相同的球轨迹和 Epoch 50 权重。实验脚本可以直接调用现有的缺失掩码生成、关节修复和识别函数。[缺失生成](evaluation/perturbations/missing.py) · [识别接口](atsr/recognition.py)
3. **保存并评分。** 把本次的配置、样本顺序、种子、权重版本及预测放到新的 `workdir/volleyball/group/<运行名>/`。冻结预测后再读取标签和注入记录，比较识别准确率，同时统计修复方法的缺失恢复覆盖率和坐标误差。核验后的表格和报告可按新实验名归入 `results/`。

下面演示如何在自己的 Python 脚本里只加载一次模型，再对同一批输入运行两种方法。示例使用随项目提供的两个开发片段。接入新条件时，将 `poses` 换成该条件生成的坐标，并保持 `balls` 的样本顺序一致。

```python
import numpy as np
from atsr.recognition import CLASSES, load_model, predict_window

model, device = load_model("weights/mpgcn/volleyball_epoch50.pth.tar")
poses = np.load("examples/volleyball/development_clean.npy")
balls = np.load("examples/volleyball/development_ball.npy")
for row, (pose, ball) in enumerate(zip(poses, balls, strict=True)):
    for method in ("U", "Full"):
        logits = predict_window(pose, ball, model, device, method=method)
        print(row, method, CLASSES[logits.argmax()])
```

## 正式结果与复核

历史 F1 使用官方 39 个训练视频及 16 个测试视频，测试集共 1,337 个片段。Top-1 表示所有片段中预测正确的比例，MPCA 对八类活动各自的识别准确率取等权平均。Epoch 50 检查点的历史选择参考过官方测试 Top-1，以下结果按同一权重下的配对比较解释。

| 条件 | 直接识别 Top-1 | 完整 AT-SR Top-1 |
|---|---:|---:|
| P0 原始姿态 | 95.363% | 95.288% |
| P3 1 倍躯干长偏移，5% 错点 | 94.739% | 94.914% |
| P4 2 倍躯干长偏移，5% 错点 | 93.069% | 95.188% |
| P5 随机缺失与 2 倍偏移 | 15.782% | 95.113% |
| P6 部位缺失与 2 倍偏移 | 70.057% | 94.989% |

项目内保留了完整封存预测和评分时使用的样本清单。以下命令在新的输出目录重算 Top-1、MPCA、混淆矩阵、翻转和视频级 Bootstrap，并和原始交付逐项比较。无需权重或原始视频。

```sh
uv run --locked atsr-evaluate replay-predictions \
  --run results/volleyball/group/F1-V1.0.1 --output workdir/volleyball/group/my_f1_replay
```

若还要核对坐标误差、缺失恢复和背景修改，请用 `atsr-evaluate replay-f1` 读取包含封存坐标和注入记录的原运行目录。本机路径和完整命令见[迁移验收](results/volleyball/group/migration/迁移验收.md)，已核对的 23 项评分产物见[完整复算回执](results/volleyball/group/f1_recomputed/receipts/f1_replay.json)。

[正式实验报告](results/volleyball/group/F1-V1.0.1/reports/F1官方评价实验报告.md) · [迁移验收](results/volleyball/group/migration/迁移验收.md) · [来源与版本](SOURCES.md)

## 数据集支持

| 设置 | 官方入口 | AT-SR 状态 |
|---|---|---|
| Volleyball 全监督群体识别 | [含球 MP-GCN](config/volleyball/mpgcn.yaml) · [COMPOSER](config/recognizers/composer_original.yaml) | AT-SR 修复 20 帧。两种识别器分别取 20 帧、10 帧，均已完成开发样本对齐。 |
| Volleyball 弱监督群体识别 | [弱监督配置](config/volleyball-weak/mpgcn.yaml) | 保留官方基线，41 帧和跟踪连续性待适配。 |
| Volleyball 个体动作 | [个体配置](config/volleyball/mpgcn-individual.yaml) | 保留官方单人图、类别注册和专用特征。 |
| NBA 群体识别 | [NBA 配置](config/nba/mpgcn.yaml) | 保留官方 72 帧、人、球、篮网输入。 |
| Kinetics-400 动作识别 | [四路及各单路配置](config/kinetics/) | 保留官方基线，长序列与跨帧人物对应待验证。 |

# 配置、运行与复现 AT-SR 实验

要看缺失和偏移的关节恢复得怎样，比较修复前后的坐标即可。要看修复能否帮助模型认对群体活动，还需要在同一批片段上比较修复前后的预测。选择哪一个问题，决定了是否需要识别模型和活动标签。

## 按实验协议查阅

- [Volleyball 弱监督](volleyball-weak/README.md)使用自动检测与跟踪得到的骨架，已接入原生 41 帧和共同 20 帧。已完成原生 41 帧验证集上的 [PAD 参数比较](volleyball-weak/results/ws-validation-20261226/README.md)和 [SOR 写回比较](volleyball-weak/results/ws-writeback-20261227/README.md)。已确认全局 PAD 目标报警比例 0.4%，完成[无结构证据写回比较与 SCG 标定](volleyball-weak/results/ws-scg-20261227/README.md)。[写回规则](volleyball-weak/scg/selection.yaml)沿用全监督 Volleyball 与 NBA 的设置，骨长偏差接受阈值为 0.18359375。已完成[原生 41 帧缺失恢复与特征屏蔽核验](volleyball-weak/results/ws-recovery-20261227/README.md)和[训练与评价方案核验](volleyball-weak/readiness/README.md)。[完整实验协议 v1](volleyball-weak/frozen/protocol.json) 已于 2026-12-27 冻结。[冻结回执](volleyball-weak/frozen/verification.json)记录本次文件版本。已完成[正式局部修复与组件消融](volleyball-weak/results/ws41-local-v1/README.md)、[整窗缺失与特征屏蔽](volleyball-weak/results/ws-c14-local-v1/README.md)和[共同 20 帧对照](volleyball-weak/results/ws-common20-local-v1/README.md)。[弱监督 MP-GCN 训练、识别评价与组件消融](volleyball-weak/results/ws41-recognition-v1/README.md)已完成，原始输入的测试集多类准确率为 91.174%。[补充对照](volleyball-weak/results/ws41-supplement-v1/README.md)列出全部 13 个条件的直接识别、朴素修复与 AT-SR 结果。

## 我的数据能回答哪个问题？

| 想知道什么 | 至少需要什么 | 在实验配置中选什么 |
|---|---|---|
| 临时填补如何改变判定资格和报警位置？各方案的四项指标是多少？ | 已通过独立回放的 P0 Verify 批次 | [PAD 单方案、逐点配对与逐轮报告](guides/pad-verify.md)，两方案各自从受限输入独立检测并封存 |
| 修复后离扰动前的姿态有多远？ | 片段姿态、扰动前参考和注入记录。由工程生成扰动时，准备阶段会保存后两者。冻结修复使用连续 20 帧、COCO 17 个关节和像素坐标 | `recognizers: []`，`metrics: [coordinates]`，比较 `input` 和 `repaired` |
| 修复后模型有没有改变预测？ | 姿态、所选识别器的配套输入及权重 | 选择识别器和一对方法，指标用 `prediction_changed`。无需活动标签 |
| 改变预测后，认对的片段有没有增加？ | 上一行的材料，加上能按片段 ID 连接的活动标签 | 选择 `top1`、`mpca`、`confusion` 或 `paired_flips`，在预测封存后评分 |

**先定样本范围。** 单片段适合检查数据流。指定子集可在实验 YAML 写 `samples: [3-25020, 3-81940]`，所有条件和模型都按此顺序运行。整划分则省略 `samples`，建模板时仅传 `--split official_train`。Volleyball 按划分中的视频顺序、各视频内的片段号数值排序，先核对无标签片段清单及所需文件。仅坐标评价可用于以上三种范围。[数据准备与划分](../data/README.md)

## 一个实验目录里，哪些选择由我填写？

**条件**决定输入发生什么变化，例如“连续遮挡 4 帧，再注入偏移”。**方法**决定如何处理这份输入，例如“保留受扰坐标”或“运行 AT-SR 修复”。**预测对照**指定在同一条件、同一模型下拿哪两个方法相比。一个条件生成一份共享输入，增加方法无需给它另抽一批错误点。

| 配置 | 什么时候改 | 影响什么 |
|---|---|---|
| [数据集配置](../config/datasets/volleyball_group.yaml) | 更换数据来源、划分、原始字段或关节映射时 | 决定读哪些片段、帧、人物和关节，怎样解释坐标单位及类别编号 |
| [修复配置](../atsr/resources/volleyball/atsr_1.0.0.yaml) | 在实验中选择已登记的修复版本时 | 当前 1.0.0 固定了 PAD-G 检测、偏移候选与写回规则、缺失恢复顺序。加载时校验文件指纹 |
| [识别器配置](../config/recognizers/) | 增减模型时 | 每个识别器声明必需输入、原生帧窗、特征、权重及类别顺序 |
| 实验目录的 `experiment.yaml` | 每次提出新的研究问题时 | 引用上述配置，选择 `split/samples`、`conditions`、`methods`、预测对照和 `metrics` |

`project_root` 和配置文件的引用相对 `experiment.yaml` 解析，数据与模型资料按项目根及相应配置定位。以下命令均从 **AT-SR 仓库根目录**运行。实验自己的 `README.md` 用来记录研究问题、比较对象和统计分母。名为 `first` 的运行会写入以下目录。

```text
experiments/mixed-check/
├── README.md
├── experiment.yaml
├── workdir/
│   ├── inputs/                  # 按条件发布的共享输入、版本清单与评分专用数组
│   └── first/                   # 生效配置、各片段坐标、预测与封存回执
└── results/first.json           # 封存后独立评分的结果
```

## 怎样用一个片段检查坐标修复？

取视频 3 中以第 25020 帧为中心的窗口。我们想知道缺失的位置能补回多少，以及其他观测有多少被改动。一个“位置”指**一帧里一名球员的一个关节**。首次使用项目时，先按安装说明准备作者源码、执行 `uv sync --locked`，并备好该片段的 HRNet 姿态。这个例子无需识别权重或活动标签。[环境安装](../models/mpgcn/INTEGRATION.md) · [Volleyball 数据路径](../data/README.md)

### 1. 建立实验，替换五个字段

在同一终端执行下列命令，目标实验目录应尚未创建。

```bash
EXP=experiments/mixed-check
uv run --locked python -m utils.experiment.new_experiment "$EXP" --sample 3-25020 --split official_train
```

目录中应出现 `README.md` 和 `experiment.yaml`。模板默认在原样条件 `original` 下运行两个识别器。用下列**局部 YAML**替换模板的五个同名顶层字段，保留已经生成的路径、划分和样本列表。

```yaml
conditions:
  - id: mixed
    seed: 42
    operations:
      missing: {mode: part, percent: 20, length: 4}
      offset: {percent: 5, torso_lengths: 2, sampling: uniform, min_gap: 2, frame_range: [2, 18]}
methods: [input, repaired]
recognizers: []
model_controls: {}
metrics: [coordinates]
```

这里先抽取“球员 × 身体部位”组合，连续遮挡 4 帧，再在窗口索引 2 至 17 内，从仍有观测且躯干尺度可用的位置均匀抽取 5%，将坐标移开该球员躯干长的 2 倍。同一球员的同一关节，两次选中的帧索引至少相差 2。[更换扰动或让多个条件共用偏移点](guides/perturbations.md)

### 2. 生成共享输入，修复并封存

```bash
uv run --locked atsr-inputs --experiment "$EXP/experiment.yaml"
uv run --locked atsr-predict --experiment "$EXP/experiment.yaml" --run-name first
```

第一条命令应报告 1 个片段，打印 `workdir/inputs/mixed-<摘要>/`。其中片段文件保存受扰观测，`manifest.json` 记录输入身份和抽样分母。扰动前参考及注入标记单独保存在 `evaluation_only/`。

第二条命令读取相同的受扰观测。姿态异常检测器（PAD）先在副本上临时填补，用前后帧判断原有观测是否疑似偏移。偏移修复只写回被门控接受的候选。随后，缺失恢复按原来的端点帧号，从偏移修复后的骨架取坐标填补缺口。终点文件 `workdir/first/3-25020/mixed/coordinates.npz` 中的 `input`、`repaired` 和 `remaining` 分别是受扰坐标、正式修复坐标和剩余缺失掩码。

出现 `workdir/first/predictions_frozen.json`，且其中登记了这份坐标文件，即表示本步完成。纯坐标实验选择了零个识别器，因此封存中有 **0 行类别预测**。

### 3. 评分并核对三个分母

论文表 2-3 的分母、单位及历史封存复算命令见[坐标评分指南](coordinate-metrics.md)。

```bash
uv run --locked atsr-score "$EXP/workdir/first"
```

打开 `$EXP/results/first.json`，在 `rows` 中找到 `version` 为 `mixed` 的记录，比较 `coordinates.input` 和 `coordinates.repaired`。下表取自该训练片段的坐标评分，输入计数也可与已有回执中的独立混合条件核对。[扰动计数与数组指纹](../docs/migration/issue-17/acceptance.json)

| 问题 | 本例实测值 | 分母或参考 |
|---|---:|---|
| 设定遮挡 20%，实际缺了多少坐标？ | 168 / 4,080 = **4.12%** | 20% 用于从 12 人 × 5 部位中选出 12 个组合。实测缺失率用原始有效关节位置数 4,080 作分母 |
| 设定偏移 5%，实际移了多少点？ | **156** 个 | 缺失后在指定帧段有 3,114 个合格位置。3,114 × 5% 四舍五入为 156 |
| 注入点是否更接近原观测？ | 平均误差从 **60.48 px 降至 7.35 px** | 两次平均都覆盖上述 156 个点，包含漏检和未写回的点 |
| 缺失点补得怎样？ | 恢复 **168 / 168**，平均误差 **8.13 px** | 恢复率按全部人工缺失点计算，误差只在已恢复点上计算 |
| 多少其他观测被改变？ | **7 / 3,756 ≈ 0.19%** | 3,756 个位置在受扰后仍有观测且未注入偏移。背景修改率在 JSON 中以 0–1 的比例保存 |

这个片段的对照参考是人工扰动前的 HRNet 观测。它能说明修复后坐标与原观测的距离，也能量出背景改动的代价。要判断修复是否帮助识别，需要在同一批输入上比较活动预测。

## 加入识别器后，应该比较哪两组？

先按所选模型准备文件与权重，再在实验配置的 `recognizers` 中列出模型配置。两个模型使用同一批人体坐标和原球轨迹，各自按原生协议取帧和构造特征。[权重及来源](../weights/README.md)

| 模型 | 以 3-25020 为例，模型实际读取什么？ | 同一模型下可回答的问题 |
|---|---|---|
| [MP-GCN](../config/recognizers/mpgcn_epoch50.yaml) | 第 25010–25029 帧，12 人 COCO17 姿态与球位置，构建关节、关节运动、骨骼、骨骼运动四路特征（J/V/B/M）。使用历史第 50 轮权重 | `input → repaired` 衡量坐标修复。`repaired → repaired_rmfm` 单看剩余缺失特征屏蔽。`input → repaired_rmfm` 衡量两步合计的效果 |
| [COMPOSER](../config/recognizers/composer_original.yaml) | 第 25015–25024 帧，另需关节类型、对齐的人物框和训练统计，构建 `joint_track`、`ball_track`。使用作者第 5 轮权重 | `input → repaired` 衡量坐标修复在这套输入和模型下的效果 |

`repaired` 与 `repaired_rmfm` 使用同一份正式修复坐标。后者还根据 `remaining` 屏蔽受残余缺失影响的 MP-GCN 派生特征，因此两组可以有完全相同的坐标误差和不同的预测。MP-GCN 单窗口接口中的 `U`、`Full` 分别对应批量实验的 `input`、`repaired_rmfm`。[同一片段上两种预测的验收记录](../docs/migration/issue-20/README.md)

**运行识别示例。** 从仓库根为同一片段另建一个实验。保留新模板中的两个模型和指标。要承接上面的混合扰动，把上例的 `conditions` 单独复制过来。具备单个模型资料时，在准备输入前仅保留该模型的配置和适用对照。已有完整共享输入时，可在预测命令加 `--recognizer mpgcn_epoch50` 或 `--recognizer composer_original` 单独运行。

```bash
REC=experiments/clip-recognition
uv run --locked python -m utils.experiment.new_experiment "$REC" --sample 3-25020 --split official_train
# 在此处编辑并保存 experiment.yaml，再执行以下两条命令
uv run --locked atsr-inputs --experiment "$REC/experiment.yaml"
uv run --locked atsr-predict --experiment "$REC/experiment.yaml" --run-name first
```

模板默认给 MP-GCN 启用专属方法 `model_controls.mpgcn_volleyball: [repaired_rmfm]`。要求配对指标且省略 `comparisons` 时，MP-GCN 默认比较 `input → repaired_rmfm`，COMPOSER 默认比较 `input → repaired`。若要分别报告修复和屏蔽的贡献，可按完整示例显式列出四个对照。`comparisons` 的键使用识别器 ID，例如 `mpgcn_epoch50`，每一项的基线和候选都要在该模型启用的方法中。[含三种输入条件、五组预测和四项对照的完整 YAML](examples/paired-volleyball.yaml)

## 怎样知道运行完整，结果又能说明什么？

先看 `workdir/first/run.json` 里的样本、条件、实际模型和输入身份，再查封存回执。每个片段、每个条件、每个启用的“识别器 × 方法”应有一行预测。在上述双模型模板中，每片段每条件是 5 行。封存完成后，按下方评分指南提供与样本 ID 匹配的活动标签。结果中 Top-1 用片段作分母，平均类别准确率（MPCA）对各类等权。只有一种真实类别的单片段实验，MPCA 会是 `null`。

- **读得分、留日志或查失败**，见[评分与排错](guides/results.md)。其中有可直接承接 `clip-recognition` 的标签示例和评分命令。
- **改变缺失、偏移、抽样比例或随机重复**，见[设计扰动与配对](guides/perturbations.md)。
- **复查某次旧结果、复用缓存或导入冻结输入**，见[输入版本与历史回放](guides/replay.md)。
- **接入新的姿态来源、关节布局或数据集**，见[编写数据集读取器](guides/dataset-readers.md)。

完整的历史 F1 报告与复算入口见[实验来源索引](../SOURCES.md)。历史 MP-GCN 的 39 个训练视频包含预实验的 8 个开发视频，选检查点时曾参考官方测试表现。报告识别收益时应注明所用模型、数据划分及权重来源。当前已有 Volleyball 的真实片段核验和开发集扰动回放。其他数据集的识别效果仍需用相应数据验证。

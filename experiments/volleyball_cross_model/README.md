# 排球跨模型实验配置填写指南

第一次配置可以直接用下面的例子。日常选片段、模型和扰动，只编辑实验 YAML。其余三类文件分别说明数据怎样读、关节怎样修、模型怎样识别。

| 要查什么 | 入口 |
|---|---|
| 一份可直接运行的实验 YAML，每行填什么 | [实验配置](#实验配置) |
| 读取已有受扰坐标，或现场生成缺失和偏移 | [扰动配置](#扰动配置) |
| 人体坐标、人物框、球轨迹、帧号与活动类别 | [数据集配置](#数据集配置) |
| 检测阈值、修复阈值、参考帧跨度与缺失恢复 | [AT-SR 修复配置](#at-sr-修复配置) |
| 模型的帧数、输入、权重和运行设备 | [识别模型配置](#识别模型配置) |

## 实验配置

**只跑 COMPOSER 时，可以这样配。** 取视频 3 的片段 `25020`，先看原始输入，再比较相同缺失条件下的两种偏移幅度。把下面整段保存成与 [experiment.yaml](experiment.yaml) 同目录的 `my_run.yaml`。`#` 后面是说明，可以一起复制。

```yaml
schema: atsr.experiment.v1       # 实验文件格式，当前固定用这个值
project_root: ../..              # 从本文件向上两级，到项目根目录
dataset: ../../config/datasets/volleyball_group.yaml        # 选全监督 Volleyball 群体活动数据
repair: ../../atsr/resources/volleyball/atsr_1.0.0.yaml # 选冻结的 AT-SR 1.0.0
recognizers:                     # 每行填一份模型配置的路径，保留几行就运行几个模型
  - ../../config/recognizers/composer_original.yaml
split: development               # 当前跨模型入口登记的开发集
samples: ["3-25020"]             # “视频号-中心帧号”，多个片段用逗号分隔
perturbations:                    # 每行是一种输入，两个方法共享同一份坐标
  - {id: P0, source: clean}       # 使用原始姿态
  - {id: P5_s1, source: generated} # 随机缺失，加 2 倍躯干长偏移，第 1 次抽样
  - {id: P7_s1, source: generated} # 同一抽样的缺失和错点，加 1 倍躯干长偏移
methods: [input, repaired]        # 各识别一次，分别用修复前和修复后的坐标
model_controls: {}               # 本次只比较上述两种输入
metrics: [prediction_changed, top1, mpca, paired_flips] # 要统计哪些结果
keep_features: false             # 保存坐标和预测，省去每组模型输入特征文件
```

从项目根目录运行以下两条命令。第一条固定模型预测，第二条读取真实类别并评分。第一次使用 COMPOSER 时，先按主 README 准备好权重、示例姿态和人物框。每次预测使用新的结果目录。[模型和数据准备](../../README.md#第一次运行这个例子)

```bash
uv run --locked atsr-predict --experiment experiments/volleyball_cross_model/my_run.yaml --run-dir workdir/my_p5_p7
uv run --locked python -m evaluation.paired.score workdir/my_p5_p7 --labels examples/volleyball/evaluation_only/development_labels.csv
```

这个例子会在 `predictions.json` 写入 6 条记录，即 1 个片段 × 3 种输入 × 1 个模型 × 2 种方法。`scores/metrics.json` 会按三种输入分别给出统计。上面 12 个顶层字段里，`model_controls` 和 `keep_features` 可省略，其余十项需要填写。

| 字段 | 可选值、写法及使用条件 |
|---|---|
| `schema`、`project_root` | `schema` 固定填 `atsr.experiment.v1`。`project_root` 填从实验 YAML 到项目根目录的路径。把文件复制到示例旁边时沿用 `../..`。 |
| `dataset`、`repair` | 各填一个 YAML 文件的路径。当前配对实验接入全监督排球和冻结的 AT-SR 1.0.0，路径见上面示例。这两项和 `recognizers` 中的相对路径，都从**实验 YAML 所在目录**算起。 |
| `recognizers` | 至少选一个模型，路径各列一行。在示例列表下增加 `- ../../config/recognizers/mpgcn_epoch50.yaml`，与上一行缩进对齐，就能同时跑两个模型。对于已经列在 YAML 里的模型，也可在命令末尾加 `--recognizer composer_original` 或 `--recognizer mpgcn_epoch50` 临时只选一个。 |
| `split`、`samples` | 开发实验使用 `development`，官方测试的冻结清单独立登记。`samples` 可写 `all` 以遍历所选划分，或写有顺序、无重复的片段列表，ID 格式为 `视频号-中心帧号`。每个片段要有对应的姿态和球轨迹，选 COMPOSER 还需人物框。默认准备脚本提供 `3-25020`。评分标签按片段 ID 关联。 |
| `perturbations` | 至少写一项，各项 `id` 唯一。`source` 选 `clean`、`frozen` 或 `generated`。`frozen` 默认从已登记的划分版本清单取行，也支持显式指定单片段样例。[三种填法和 P0–P7 含义](#扰动配置) |
| `methods` | 可填 `[input]`、`[repaired]` 或 `[input, repaired]`。`input` 用该条件下提供的坐标直接识别，`repaired` 用 AT-SR 修复后的坐标识别。比较修复前后预测变化时两项都要选。 |
| `model_controls` | 可省略，默认 `{}`。如需额外观察残余缺失特征屏蔽，填 `{mpgcn_volleyball: [repaired_rmfm]}`。这里的键是适配器名 `mpgcn_volleyball`。选了 MP-GCN 时会多预测一次，使用修复坐标并屏蔽仍依赖缺失关节的特征。COMPOSER 只运行 `methods` 中的方法。 |
| `metrics` | 至少选下表中的一项。预测阶段保存类别和各类得分，评分阶段按这份列表计算统计结果。 |
| `keep_features` | 填布尔值 `true` 或 `false`，不加引号。`true` 另存每个片段、条件、模型和方法的特征数组，方便核对输入。`false` 更省空间，仍保留坐标、预测及特征校验值。省略时默认 `false`，仓库自带示例显式选了 `true`。 |

| `metrics` 中的名字 | 回答什么问题 | 配置条件 |
|---|---|---|
| `prediction_changed` | 有多少片段在修复前后预测成了不同的类别？ | 同选 `input`、`repaired`。若只选此指标，评分命令可省略 `--labels`。 |
| `top1` | 有多少比例的片段预测正确？ | 评分时提供 `--labels`，单选一种方法也能算。 |
| `mpca` | 先分别算各类准确率，再对八类等权平均，是多少？ | 评分需标签。若有活动类别没有样本，结果记为 `null`。 |
| `paired_flips` | 有几次由错变对、由对变错或仍然预测错误？ | 同选 `input`、`repaired`，评分需标签。 |

例如只看未经修复的识别准确率，把 `methods` 填为 `[input]`、`metrics` 填为 `[top1]`、`model_controls` 填为 `{}`。如果手上只有坐标、想知道修复有没有改变预测，则用 `[input, repaired]` 和 `[prediction_changed]`。标签文件只传给评分命令，CSV 的两列是 `sample,label`，类别编号按数据集配置从 0 开始。

## 从已冻结的批量输入运行

按[完整数据准备步骤](../../data/README.md#准备完整本机数据)安装本机归档后，可以直接运行 [archive_example.yaml](archive_example.yaml)。它与单片段示例使用相同模型和方法，两个条件都从开发版本的批量数组取行。

```bash
uv run --locked atsr-predict --experiment experiments/volleyball_cross_model/archive_example.yaml --run-dir workdir/archive_pair
uv run --locked python -m evaluation.paired.score workdir/archive_pair --labels examples/volleyball/evaluation_only/development_labels.csv
```

在该 YAML 中，`samples: [3-25020]` 只选第一个片段。改为 `samples: all` 按对应划分清单逐行读取。全划分评分需要覆盖全部所选 ID 的标签。每个版本的 SHA-256 在第一次取行时核验，缺失或错配会终止读取。完整开发取数验收运行了 773 个片段，双模型识别验收运行了其中一个片段。[验收记录](../../results/volleyball/group/layout_migration/README.md)

## 扰动配置

| 想输入什么 | `id` 和 `source` 怎么填 | 还需填什么 |
|---|---|---|
| 原始姿态 | `{id: P0, source: clean}` | 直接用原始人体姿态估计结果。 |
| 已保存的受扰坐标，精确回放 | 例如 `id: P5_s1`、`source: frozen` | 在此项内增加 `samples`，将每个片段 ID 对应到 `path` 和 `sha256`。完整写法见下。 |
| 按登记条件现场生成 | 例如 `{id: P5_s2, source: generated}` | 开发集可用 `P1_s1` 至 `P7_s3`，即 P1–P7 各三次抽样。相同片段、相同 `s1`、`s2` 或 `s3` 会复用对应抽样。已占用人物槽的原始轨迹须完整。 |

每项的 `id` 会出现在预测记录中，可使用字母、数字、下划线和连字符。使用 `generated` 时，按下表的已登记条件拼写。下面这段可以替换实验 YAML 里的整个 `perturbations` 段，用于复用随项目提供的示例坐标。外层 `samples` 选这次要跑的片段，内层 `samples` 为此条件下的每个片段指定一份文件。冻结输入的版本 ID 必须在当前划分的清单中。[随库样例清单](../../atsr/resources/volleyball/portable_inputs.json)有独立的 SHA-256 校验，将文件绑定到开发集 `P5_s1 / 3-25020`，可单独回放。其他单片段文件须与该版本批量数组中的对应行逐字节一致。

```yaml
perturbations:
  - {id: P0, source: clean}
  - id: P5_s1
    source: frozen
    samples:
      "3-25020":
        path: examples/volleyball/human.npy
        sha256: 8a07b0d11f43ac1f18be76e737fc4f7d0f08b91f53961c3e74d9dda268a8335a
```

`path` 从 `project_root` 算起。这里的 `.npy` 放一个片段的有限数值坐标，形状是 `(20, 12, 17, 2)`，依次为帧、原始球员槽位、关节、横纵坐标。球轨迹和人物框仍从原数据集读取。`sha256` 填这份文件实际的 64 位十六进制校验值。在项目根目录运行 `shasum -a 256 examples/volleyball/human.npy`，输出开头的字符串就是示例值。

| 条件 | 人工缺失 | 人工偏移 |
|---|---|---|
| P0 | 无 | 无 |
| P1 / P2 | P1 是随机点缺失 S10，P2 是连续部位缺失 P20 | 无 |
| P3 / P4 | 无 | P3 为 1L，P4 为 2L |
| P5 / P6 | P5 为 S10，P6 为 P20 | 均为 2L |
| P7 | S10 | 1L |

`L` 是该球员的躯干长度。带偏移的条件采用 5% 目标错点比例和加权抽样。S10 对出场球员的各帧各关节以 10% 概率制造缺失。P20 从“球员与身体部位”的组合中抽取约 20%，每个选中部位连续缺失 5 帧。`s2` 表示第 2 次抽样。实验文件通过 `id` 选这些固定条件。要测试其他缺失比例或偏移幅度，需要为新实验登记相应的扰动生成规则。[条件矩阵](../f1/protocol/matrix.csv) · [开发集扰动读取与生成](../../evaluation/paired/perturbations.py)

## 数据集配置

当前读取器使用全监督排球的 HRNet 姿态。平时最常见的改动是把数据放到另一块硬盘，可用 `ATSR_VOLLEYBALL_RAW` 指向含 `joints/` 和 `volleyball_ball_annotation/` 的目录。训练权重和人物框有各自的路径。[volleyball_group.yaml](../../config/datasets/volleyball_group.yaml)

| 字段 | 当前填写方式与含义 |
|---|---|
| `id`、`adapter`、`task` | `volleyball_group` 是配置名，`volleyball_hrnet` 是已实现的读取器，`group_activity` 表示群体活动识别。接新数据集时先实现并登记读取器，再让实验引用新配置。 |
| `layout`、`units` | `COCO17` 指 17 个关节及其顺序，`pixels` 指图像像素坐标。数据、修复方法和识别模型三方要一致。 |
| `fields` | 声明能提供哪些数据。`human_xy` 是人体坐标，`observed` 是已观测关节，`occupied` 是有人槽位，`frame_ids` 是原始帧号，`person_ids` 是球员槽位号。另有 `joint_types` 关节类型编号、`ball_xy` 球坐标和 `boxes` 人物框。所选模型的 `requires` 必须都在其中。 |
| `observation_policy`、`occupancy_policy` | 填 `finite_nonzero_xy` 和 `any_observation_in_window`。坐标要有限且横纵至少一个分量非零才算有观测。一个槽位在整窗中出现过有效关节，就算有人。 |
| `raw_root`、`raw_root_env` | 默认从项目根目录下的 `data/volleyball/raw` 读数据。`raw_root_env` 填环境变量**名称** `ATSR_VOLLEYBALL_RAW`，在终端给该变量设置本机数据目录即可覆盖默认位置。 |
| `pose_file`、`ball_file` | 分别为 `joints/{video}/{clip}.pickle` 和 `volleyball_ball_annotation/{video}/{clip}.txt`，均从 `raw_root` 算起。例如 `3-25020` 会去读 `joints/3/25020.pickle`。 |
| `boxes_file`、`boxes_sha256` | 人物框默认在项目根目录下的 `data/volleyball/raw/tracks_normalized.pkl`。校验值要对应同一份文件。选用需要 `boxes` 的模型时才加载。 |
| `frame_offsets` | `[-10, 10]` 表示从中心帧前 10 帧取到中心帧后 9 帧，右端不包含。中心为 25020 时是 **25010–25029**。这 20 个原始帧号须与姿态文件逐帧相符。 |
| `ball_first_offset`、`ball_frame_count` | 填 `-20`、`41`。原始球轨迹有 41 行，首行是中心帧前 20 帧，读取时按人体的真实帧号取对应行。 |
| `person_ids` | 当前排球模型用 0 至 11 的 12 个球员槽位。人体坐标和人物框须能按相同编号对齐。 |
| `classes` | 依次为 `r_set, l_set, r_spike, l_spike, r_pass, l_pass, r_winpoint, l_winpoint`，对应标签 0 至 7。前缀 `r`、`l` 表示右侧、左侧。例如 `5` 对应 `l_pass`。 |
| `splits`、`splits.development` | `splits` 将划分名映射到视频号列表。当前 `development` 收录 `[2, 3, 6, 30, 32, 40, 52, 54]`。换同一划分里的片段，在实验 YAML 改 `samples`。 |

## AT-SR 修复配置

本实验用已经冻结的 AT-SR 1.0.0。**实验里只填写 `repair` 的文件路径。** 程序会核对整份修复 YAML 的 SHA-256。下表解释这些值怎样决定修复行为。要研究新的修复规则，应使用单独的版本和配置。[atsr_1.0.0.yaml](../../atsr/resources/volleyball/atsr_1.0.0.yaml)

| 字段 | 冻结值及作用 |
|---|---|
| `name`、`version` | `AT-SR`、`"1.0.0"`，共同指定已登记的修复实现。 |
| `layout`、`coordinate_units`、`frames` | `COCO17`、`pixels`、`20`。修复一次需要同一批球员连续 20 帧的二维人体关节。每个识别器之后再选自己需要的帧。 |
| `detector.version`、`detector.profile`、`detector.strategy` | `1.0.0`、`PAD-G`、`TH-G`。所有关节共用一个偏移检测阈值。 |
| `detector.target_percent`、`detector.threshold` | `0.5` 是标定目标百分比，即 0.5%。`1.330834063894972` 是实际分数阈值。可判定的原始观测中心通过局部峰值筛选且分数严格超过此值才报警。 |
| `detector.score_mode`、`detector.temporary_context`、`detector.centres_inclusive` | `scale_filled` 使用临时填补骨架估计运动和躯干尺度。`R2_linear` 为检测临时补坐标。`[2, 17]` 是从 0 计数的可检测中心帧，**两端都包含**。 |
| `offset.method`、`offset.independent_reference`、`offset.reference_exclusion` | `O-FB` 优先用 `O2`，在同一关节的前后寻找原始观测参考，并排除被 `PAD-G` 报警的参考点。 |
| `offset.max_span`、`offset.span` | `6`、`right_frame_minus_left_frame`。右参考帧号减左参考帧号，差值最多 6 帧时使用这对独立参考。 |
| `offset.fallback`、`offset.missing_side` | `O0_if_bilateral_over_span_and_finite` 表示双侧原始参考存在且跨度超过 6 帧时，可改用临时骨架中前后邻帧的均值，候选坐标须有限。参考缺一侧时按 `retain_observation` 保留原观测。 |
| `gate.profile`、`gate.method`、`gate.measure` | `H2`、`G2`、`unilateral_limb_overextension_reduction`。考察把候选写回以后，四肢骨段相对参考长度的过度伸长减少了多少。 |
| `gate.comparison`、`gate.threshold` | `strictly_greater`、`0.18359375`。有可用骨长证据时，改善量须严格大于此值才写回。这个阈值用于决定是否写回，PAD 的阈值用于发现疑似偏移。 |
| `gate.fallback`、`gate.head_shoulder_evidence`、`gate.no_virtual` | `F3`、`true`、`F1`。四肢证据缺失时，对有条件的面部关节检查其到双肩中点的距离。两类证据都不可用时，F1 接受已有且有效的候选。 |
| `gate.high_enabled`、`gate.high_threshold` | `false`、`null`。冻结配置采用 PAD-G 产生的候选。 |
| `missing.method`、`missing.endpoint_indices`、`missing.endpoint_coordinates` | `M-B`、`original_observed`、`after_accepted_offsets`。先处理通过门控的偏移，再按原始观测的端点帧号，读取修正后的端点坐标来补缺口。 |
| `missing.reselect_endpoints_M1`、`missing.residual_mask` | `false` 表示保留原端点编号。`R0` 登记对剩余缺失的特征屏蔽规则，在跨模型实验里由 MP-GCN 的 `repaired_rmfm` 对照使用。 |
| `recognition_interface.streams`、`recognition_interface.players`、`recognition_interface.ball` | `[J, V, B, M]`、`12`、`unchanged`。这是冻结的 MP-GCN 接口，使用 12 个球员槽位和原始球轨迹。COMPOSER 的输入见它自己的模型配置。 |
| `recognition_interface.preprocessing`、`recognition_interface.graph` | `float64` 指 MP-GCN 特征预处理精度。`volleyball_coco_ball` 标识排球含球图，对应当前模型训练配置中的 `coco_ball-12`。 |

## 识别模型配置

想切换现有模型，在实验的 `recognizers` 列表中选文件即可。想把权重放到另一块硬盘，设置表中的环境变量即可。下表的帧数、特征、类别和轮次描述的是这两份已有权重的输入要求。[MP-GCN 配置](../../config/recognizers/mpgcn_epoch50.yaml) · [COMPOSER 配置](../../config/recognizers/composer_original.yaml)

| 字段 | MP-GCN 怎么填 | COMPOSER 怎么填 |
|---|---|---|
| `id`、`adapter` | `mpgcn_epoch50` 是选模型及输出记录用的 ID，`mpgcn_volleyball` 选择实际运行的适配代码。 | `composer_original` 和 `composer_volleyball`。接入新网络需要对应的适配实现。 |
| `layout`、`units` | `COCO17`、`pixels`。 | 同左，两个模型共用人体坐标。 |
| `requires` | `[human_xy, frame_ids, person_ids, ball_xy]`。 | 另需 `joint_types`、`boxes`，分别是关节类型和同帧同人的人物框。 |
| `frame_offsets`、`stride` | `[-10, 10]`、`1`，逐帧使用完整 20 帧。 | `[-5, 5]`、`1`，逐帧使用中间 10 帧。以 25020 为中心时是 **25015–25024**。两者均含左端、不含右端。 |
| `features` | `[J, V, B, M]`，依次为关节、关节运动、骨段、骨段运动。 | `[joint_track, ball_track]`，按作者的表示构造关节轨迹和球轨迹。 |
| `classes` | 填权重原生的八类输出顺序。程序将各类得分与数据集 `classes` 对齐后保存。 | 同左。两份已登记的权重均与当前排球八类对应。 |
| `weight`、`weight_env` | 默认 `weights/mpgcn/volleyball_epoch50.pth.tar`，可用 `ATSR_WEIGHTS` 指定权重文件。 | 默认 `weights/composer/composer_volleyball.pth`，可用 `COMPOSER_WEIGHTS` 指定权重文件。 |
| `weight_sha256`、`epoch` | 权重校验值取本配置登记的完整串，检查点轮次为 `50`。 | 使用本配置登记的校验值，作者检查点轮次为 `5`。 |
| `model_config`、`model_config_sha256` | `effective_train_mps.yaml` 从包内 Volleyball 资源读取，按登记值校验。 | `configs/volleyball_stage_2.yml` 从作者源码目录读取，同样校验。 |
| `device` | 默认 `auto`，本机可用时选 `mps`，否则选 `cpu`。也可显式选 `cpu`。 | 当前已验证的设置为 `cpu`。 |
| `rmfm` | `true`，支持增加 `repaired_rmfm` 对照。具体是否运行由实验的 `model_controls` 选择。 | `false`，使用 COMPOSER 自己的输入特征。 |

| 模型专用字段 | 怎么填、从哪里读 |
|---|---|
| MP-GCN `feature_shape` | `[4, 4, 20, 216, 1]` 依次表示四路特征、每路 4 通道、20 帧、216 节点、1 张人球全景图。 |
| COMPOSER `source`、`source_env`、`commit` | `source` 是作者源码的本地位置，默认为 `models/composer`。环境变量 `COMPOSER_SOURCE` 可指定已有源码目录。`commit` 填配置中锁定的作者提交，准备脚本按它取得源码。 |
| COMPOSER `source_hashes` | 每个键是相对于 `source` 的作者源码或图文件路径，每个值是该文件的 SHA-256。准备和加载时逐项核对。 |
| COMPOSER `stats`、`stats_sha256` | `composer_training_stats.json` 从包内 Volleyball 资源读取，提供关节和球坐标及位移的训练集标准化统计。`stats_sha256` 标识与此模型匹配的统计文件。 |

移动数据或权重时，用同一份文件的实际路径，原有校验值随文件内容保持一致。相对的 `raw_root`、`boxes_file`、`weight` 和 `source` 从 `project_root` 算起。终端的 `--run-dir` 和评分命令的 `--labels` 路径从当前工作目录算起。

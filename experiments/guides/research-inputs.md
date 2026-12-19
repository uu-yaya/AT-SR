# P0 输入核验

从项目根执行。按项目安装说明核对 MP-GCN 作者读取器并安装锁定依赖。将以下 YAML 放在独立实验目录的 `experiment.yaml`，两个相对路径均从配置所在目录解析。

```yaml
schema: atsr.experiment.v2
project_root: ../..
dataset: ../../config/datasets/volleyball_group.yaml
p0:
  mode: Verify
  splits: [train, validation, test]
```

```bash
uv run --locked atsr-inputs --experiment experiments/my-check/experiment.yaml --audit-raw
```

`ATSR_VOLLEYBALL_RAW` 可指向已登记的原包。允许一次只核验一个划分。默认共享目录为项目下的 `artifacts`，可在 `p0.artifacts` 指定绝对路径或相对项目根的路径。命令打印本次实验的 `workdir/inputs/raw/` 回执路径，其中的 `artifact` 和 `sha256` 用于定位并核对共享明细。每次都复核来源，成功退出 0，数据异常时写出明细并退出 2。无法识别的配置或登记版本直接拒绝。Debug 与 Verify 分开存放，两个模式都不发布正式输入。

## 阅读原始核验回执

先查看 `ok`、`status` 和 `coverage`。按划分区分人体、球、标签绑定和配对状态。再查 `issues` 的成员差异、`unassigned` 的未登记视频以及 `records` 的逐片段诊断。未通过的范围只用于排查。恢复同一登记版本后重跑命令，保留旧回执。

- 人体原索引由 `slots` 的位置给出，值为原始观测数。0 表示整窗无观测，340 表示全窗完整。`unavailable` 按窗口帧、原槽位、关节列出有观测槽位中的无效位置。`F` 与 `empty_F` 分列两类槽位中的异常坐标位置数。轨迹次数按无观测、部分观测、全窗完整排列。
- `frames[t]` 对应源球文件零基行 10+t。`missing_ball` 仅记对齐窗口的帧号。评分端的 `ball_dependency_mask` 标记需要排除的 J/V/B/M 分量，不能传入模型或用作 RMFM 掩码。
- `alignment` 比较原始字段、作者训练派生读取器的中间 20 帧和实验读取器。源字段受阻时不以填零后的数组替代。应用工作副本补齐时，`restored` 逐帧记录原行对应的槽位索引。

## 合成原包

用 `p0.fixture` 指向配置旁独立的可信 JSON 登记表，包含 `version`、`reader`（volleyball-raw-v1）、`raw_root`（相对实验目录）、`roster`（划分到视频-标注帧数组）、`hashes`（相对原包路径到 SHA-256）。可选 `observed[片段]` 为 20×12×17 的布尔观测掩码，`slot_ids[片段][真实帧]` 为逐行原槽位编号。仅对受信来源的 pickle 进行核验。合成与原包回执独立，构造方法和预期见 [联合算例及异常测试](../../tests/test_raw_audit.py)。

## 独立核验人工缺失清单

沿用上面的实验配置。另存一份请求文件，将其中的 `p0` 段替换成下方内容。相对的协议与观测清单路径均以实验配置目录为基准。

```yaml
p0:
  mode: Verify
  splits: [validation]
  observations: observations.json
  protocol: protocol.json
  conditions: [C0, C1, C2, C4, C5, C6, C7, C13]
  operation: regenerate
```

```bash
uv run --locked atsr-inputs --experiment experiments/my-check/missing.yaml --missing-manifests
```

`observations.json` 只用于独立合成数据。提供 `version` 和 `roster`，各划分的片段数组每项含整数 `video`、`anchor`、相对实验目录的 `file` 与文件 `sha256`。NPZ 包含 `xy`、`observed`、`occupied`、`persons`、`frames` 和 `ball`。按注册的数据集核验帧号和槽位，按显式观测核验原始占用。视频不能跨划分。若改用合成原包，将 `observations` 换为 `fixture`。两项均省略时核验所选划分的已登记原包。请将上例的条件改为独立缺失或 C0，例如 `conditions: [C0, C1, C2, C15]`。C14 需单独请求。原包核验通过后才生成清单。

`protocol.json` 显式登记 `version`、`generator`（PCG64）、`numpy`（1.26.4）、`derivation`（sha256-le32-v1）和 `seeds`（三轮不同的非负整数）。单跑 C0 只需 `version`，不登记随机协议。验收示例见 [清单测试](../../tests/test_missing_manifests.py)，测试种子仅用于合成数据。没有默认正式种子。

- `regenerate` 重新抽样并对照已登记的清单。`resume` 按原始观测与已登记依赖复取缺失清单，只抽取缺少的部分。回执的 `generation` 记录两类数量。协议或生成实现变化时停止复用，保留旧版。在新的隔离目录核对变动，不能以当前实现重新签署旧清单。
- 随机流按协议、数据、划分、视频、标注帧、轮次、用途、尝试序号和位置派生。普通缺失使用第 1 次尝试。部位顺序为头面部、左臂、右臂、左腿、右腿，各部位内按原槽位升序。起点绑定槽位和部位编号。Rand 按原槽位、关节和窗口帧顺序遍历有观测位置。
- 共享产物中 `originals` 对同片段只记一次，`manifests` 按用途和轮次登记。新增点 `added` 依次表示原槽位、关节、窗口帧。`regions` 含零新增组合。`totals` 用每轮原始观测总数计算新增比例，用有观测槽位数的五倍计算组合抽中比例。分母为零时比例为 null。
- `inputs` 中 C0、C1、C2 和显式请求的 C15 提供相对共享根目录的可观测 NPZ 路径。评分专用数组单列在 `evaluation_only`。C3–C13 仅产生两份筛选掩码及实际应用的缺失清单引用，状态为 `awaiting_offset`，不作为完整偏移输入。C14 的定量输入与验证集专项分别检查。所有产物仅供工程核验。

## 从原始明细复算表 21

用原始核验配置独立执行以下命令。人体和球分别报告状态。球文件失效会阻断球统计和配对，独立通过的人体仍可统计。失败批次退出 2，打开回执中 `artifact` 指向的共享 JSON，检查 `table21[划分].checks`、`table21[划分].videos[视频号].checks`、`issues` 和 `records[].errors`。来源问题数和受阻片段数分列。未归属项只在划分层标出，其他视频的独立统计保留。未执行的划分标为 `not_run`，分母为零时比例为 null，展示为“—”。

```bash
uv run --locked atsr-inputs --experiment experiments/my-check/experiment.yaml --table21
```

- 由回执找到共享 JSON。`table21[划分]` 和其下的 `videos[视频号]` 分别汇总原始片段。人体 `slots` 按无、部分、完整观测排列，`occupancy` 对应每片段有观测槽位数 0–12，`trajectories` 和球 `clips` 按完整、部分、无观测排列。按合并后的计数求比例。
- `records[].population.detail` 相对产物根目录解析，读前核对同条的 `sha256`。NPZ 中的 `observed`、`H`、`T`、`estimate`、`E`、`D` 均按窗口帧、原槽位、关节索引。三档 `bins` 依次为尺度不可用、正且小于 5 px、至少 5 px，空槽标为 −1。各档分别相加得到槽位、中心观测和三帧完整中心的数量。`D` 仅在 `estimate` 为真时有定义，保留零值。只有训练集的这些成员可用于估权。
- `scale` 为原始参考躯干尺度，不可用时记 0，`measured` 给出有效帧。`pairs` 标明相邻帧的有效配对，首轴为起始帧。用这些位置的 `px` 复算像素位移分布。仅对尺度为正的同一批位置同时统计像素位移和除以该槽尺度的归一化位移。每组排除数以该关节每个有观测槽位的 19 对为基数。
- 每个片段单独用 `E` 计数得到 e，按 `(e + 10) // 20` 得到计划数 N 后求和。零计划区分中心全无观测、中心全部因尺度排除和不足半个计划点。此入口不抽点。重复执行会重读原包、核对同一明细的内容并单独留存回执。

## C14 验证集专项

复制缺失清单的配置，限定 `mode: Verify`、`splits: [validation]` 和 `conditions: [C14]`。真实原包省略 `observations` 与 `fixture`。合成夹具也可运行。先读回执的 `artifact`，再打开该路径指向的共享 JSON。只有真实验证集专项成功时，`special.validation_evidence` 才为真。

```bash
uv run --locked atsr-inputs --experiment experiments/my-check/c14.yaml --check-c14
```

合成数据和已登记原包均可在 Verify 下单设 `conditions: [C14]`，用 `--missing-manifests` 独立生成测试集定量输入。此时不运行验证集专项，`special.state` 为 `not_run`，没有 `trace`。

每轮按原始有观测槽位数从全部部位组合抽样，覆盖窗口帧 0–19。任一原有观测槽位丢失全部观测，整组作废并重抽。第 512 次仍可接受，耗尽时仅登记该片段、轮次的失败和逐次失去观测的槽位，其他轮次继续。抽中统计只计最终接受的组合。即使整轮失败也保留计划分母和失败数，`complete` 为假，比例留空。重抽总数包含失败的重抽次数，后者另记为 `failed_retries`。

在 `workdir/inputs/c14/` 的回执中读取共享产物。仅成功的片段与轮次用 `miss_id` 关联原始部位、逐次尝试、最终清单和 `inputs`。其中 `trace.detail` 指向独立的核验文件，保留 PAD 显式缺失、无端点位置、OFMR 的实际写入标志、剩余缺失和四路特征分量屏蔽范围。两个方案共用一次坐标修复和一次四路特征构建，分别记录屏蔽前后摘要。屏蔽值逐项精确核验。实际改变数 `changed` 只计依赖掩码内前后均有限且绝对差严格大于 εf（10⁻⁶）的分量。检测跳过原因见 `reject_reason`。本专项不加载识别权重，也不增加验证集定量输入份数。

## 共同池和有序选点

复制缺失清单配置，请求 C3–C13 中的一个或多个条件。以下命令只准备有序位置，不生成偏移方向、位移或识别结果。

```bash
uv run --locked atsr-inputs --experiment experiments/my-check/offsets.yaml --offset-manifests
```

- C13 可单跑，不需要权重文件。用合成数据核验 C3–C12 时，在 `p0.fixture_weights` 指定夹具 JSON 的相对路径，文件包含 `version` 和按关节原序登记的 17 个非负有限 `weights`，总和为 1。禁止将夹具权重用于真实加权输入，已登记原包的加权核验须提供下文的 `p0.validation_receipt`。
- `originals[].E` 以原槽位、关节、窗口帧排列。每个片段先按全部 E 确定计划，再扣除 `screening` 依次引用的 Rand、Part-5f 新增位置并集。清单可在同一模式的 `missing/manifests/<miss_id>.json` 核对。共同池的成员摘要按槽位、关节、帧三个轴计算。加权组只在正权重位置上选点，均匀组使用整个共同池。
- `selections` 逐组逐轮保存连续段（槽位、关节、起始帧、长度）、上下界、实际尝试及有序输出。计划为零跳过，超过上界直接报告最少缺额。计划位于两界之间且超过下界时可以整单重抽，最多 512 次含首次。保证能抽满却短缺时直接报告异常。`attempts[].conditional` 是该次各步选中位置的条件概率。`totals` 的分布仅计成功清单，不按条件重复计数，不完整批次不报告比例。两组的后续方向和输入核验另行执行。
- T25 仅限 Verify、独立单片段 `observations` 夹具、单个条件。用 `p0.selection_probe` 指向含 `Rand` 和 `Part-5f` 两组新增位置的 JSON。可选的 `attempts` 每次给出一份按位置绑定的均匀数（加权，位置后附数值）或完整排列（均匀）。两组仍经过真实的排序、互斥及重抽流程。回执中 `controlled` 为真，逐步条件概率见各次 `steps`，不登记为随机生成的清单。见[固定输入、穷举和多进程测试](../../tests/test_offset_manifests.py)。

## 仅训练集的六档证据

实验配置沿用原包核验入口。只选择训练集，在 `p0.table21_receipt` 填入 `--table21` 打印的回执文件路径。合成原包使用同一份 `fixture`。示例如下。

```yaml
p0:
  mode: Verify
  splits: [train]
  table21_receipt: workdir/inputs/table21/实际回执文件名.json
```

```bash
uv run --locked atsr-inputs --experiment experiments/my-check/train.yaml --weight-evidence
```

该命令复核已登记的训练人体来源和表 21 明细。只要求训练人体分路通过。若表 21 同时含多个划分，读取已封存的汇总和来源元数据后，仅取训练人体记录，按登记片段核验视频、原路径和帧窗。估权不使用其他划分，不另读球、标签或其他划分的原包和明细。缺记录时先恢复训练明细再重跑。通过 `workdir/inputs/weights/` 回执的 `artifact` 查看结果。每次独立重算全量及留一，保留原产物。状态 `awaiting_confirmation` 表示尚未选档和冻结。

- `training.records` 指向原表 21 的训练明细，路径相对原表 21 的产物根。每档按万分位整数算零基秩和余数，线性插值后只计严格超阈。各关节分别报告分母、频率、归一化权重和超阈构成。分母缺失或总频率为零时整组权重留空。
- `levels[].sources` 提供来源回加与全部并列视频。留一时删除整段来源视频再估计阈值。`leave_one_out` 有每档每视频的有符号差和 TVD。按超阈计数与分母的精确分数计算权重差和 TVD，先判定并列再转为显示数值。有效记录的 `tvd_ratio` 保留分子与分母。无效值留空并注明原因。`stability` 的 TVD 在 0–1 范围，`table24` 按百分数给出统计。`zeroed` 只记录有效留一导致的正权重归零。提示不参与决策。
- 图 14 的 `figure14.detail` 相对此次产物根。NPZ 按升序保存横轴 `x`、严格超阈数 `exceed` 和比例 `rate`。分母为全部合格中心数。对数纵轴略去比例为零的点，原始计数保留。

## C3–C13 配对输入与方向核验

在共同池配置中选 `mode: Verify`。合成数据用 `observations` 或 `fixture` 指定，在 `conditions` 请求 C3–C13 的非空子集。合成 C3–C12 使用 `fixture_weights`。已登记原包省略 `observations`、`fixture` 和 `fixture_weights`。原包 C3–C12 通过验证回执核验真实冻结值，单跑 `conditions: [C13]` 无需提供权重或验证回执。两类输入均沿用三轮登记规则，不接受受控选点参数。

```bash
uv run --locked atsr-inputs --experiment experiments/my-check/paired.yaml --offset-inputs
```

- 查看 `workdir/inputs/paired/` 回执的 `generation` 了解实际生成和复用数。通过 `artifact` 查阅 `coverage`、`selections`、`directions`、`inputs`、`pairs` 和 `failures`。同片段同轮先生成两张筛选清单，再按组复用有序位置。每个方向用该组的随机用途、位置和局部尝试序号独立生成。随机角度范围为 [0, 2π)。每点最多尝试 32 次，重抽时保留其他点。失败只阻断该组相关输入。
- `off_id` 引用有序位置，`direction_id` 引用方向和尝试记录，`screening` 指向 Rand、Part-5f。C5、C6 分别把 Rand、Part-5f 写入 C4，C7 把 Rand 写入 C3。其他条件不写人工缺失。C13 按位置均匀独立抽取，只输出 2L，也须通过全部七档。C4 与 C13 同时请求时逐片段、逐轮核对共同池、计划、实选数和倍数。
- 实施精度采用 P0 §4.4 提案中的双精度路径。参考坐标保留来源类型，计算前转为 binary64。按 `x + ((κ × L) × u)` 分步计算并以 binary64 存储，不累计不同档位的位移。以同一运行环境的 `math.cos`、`math.sin` 逐值复查角度和方向。按实际存储值精确比较平方和与 1，边界允许，非有限值立即报错。以 100 位十进制精度核对实写位移和模长，逐轴传播两次乘法和一次加法的半 ULP，模长另计单位向量舍入。测试另核对 float32 转存的附加舍入和转存后保护区。此精度说明不代表研究者已冻结参数。
- 核验时从两张已登记清单的 `added` 还原共同池，包括权重为零的关节。位置差异按（窗口帧索引、原槽位、关节索引）报告首个不一致值。按记录的角度逐次复算拒绝档，核对末次接受、尝试次数和重抽总数，不重新抽取方向。单跑也按条件独立核对偏移倍数。
- `input_id` 同时绑定生成依据、可观测内容摘要 `observable_id` 和评价内容摘要 `truth_id`，不包含存储路径。修改关节类型会改变可观测内容及配对输入身份。
- Verify 保留原生缺失位置的原始占位值，包括显式标为无效的非零坐标。仅将本条件新增缺失的位置写为零。实际观测以 `observed` 为准，送入模型前须按观测掩码将无效位置置零。
- `observable` 仅含当前输入及可见观测信息。`evaluation_only` 单独存放原始参照、原始观测、人工缺失、人工偏移和方向。生成日志与核验回执仅供输入准备与复核，不能传给预测。恢复时使用 `operation: resume`，缺登记时补算，已有损坏记录保留并拒绝复用。详见[方向与输入验收](../../tests/test_offset_inputs.py)。

## 从六档提示到 B2 人工决定

`--weight-evidence` 同时提供六档 `feasibility`。各档仅从训练原始候选中保留正权重关节，按每条轨迹各连续段长度的一半向上取整后求和。上界小于原计划数记为 `impossible`，其余正计划记为 `not_ruled_out`，仍需在实际筛选后核验。零计划单列，权重无定义时不适用。来源、归零、无效留一等提示均保存在 `levels` 中。每档可确认的全量原值列在 `choices`，顺序与数据集的关节名称一致。所有提示均只供复核。

三个入口分别使用实验目录中的独立 YAML，保留同一数据集、同一原包登记、共享产物根和 `Verify` 模式。各次回执的 `artifact` 指向独立存放的不可覆盖内容，`sha256` 为该内容的文件摘要。

| 命令参数 | `p0.splits` | 在公共配置之外提供的 `p0` 字段 |
| --- | --- | --- |
| `--weight-evidence` | `[train]` | `table21_receipt` 指向训练表 21 回执 |
| `--weight-decision` | `[train]` | 同一训练 `table21_receipt` 和 `weight_receipt`，后者指向上一行的回执。仅已有人工决定时才提供 `decision` 文件 |
| `--weight-validation` | `[validation]` | 验证集的 `table21_receipt`、同一训练 `weight_receipt` 和已确认的 `freeze_receipt`，后者指向决定回执 |

```bash
uv run --locked atsr-inputs --experiment experiments/my-check/decision.yaml --weight-decision
uv run --locked atsr-inputs --experiment experiments/my-check/validation.yaml --weight-validation
```

无决定文件时返回 `awaiting_confirmation`，六档全无定义则返回 `paused_undefined`。有定义的档位只有一项时仍需确认。人工决定使用 JSON，路径相对该实验配置。文件必须包含 `action`、与证据一致的布尔值 `synthetic`、训练证据产物的 `evidence_sha256`、确认人 `reviewer`、含时区的 ISO 8601 时间 `time` 和留一及提示的复核结论 `review`。

- `pause` 另列受影响的视频编号数组 `videos` 和关节编号数组 `joints`，两项都不能为空。暂停及待确认均不生成可用的冻结值。
- `confirm` 另填主要备选 `alternatives`、是否保留 P99.9 及理由 `priority`、极端程度和稳定性的取舍 `tradeoff`、局限 `limitations`。高于 P99.9 的档位还须说明 `research_value`。将研究者选定的那一项 `choices` 完整复制为 `choice`，保留阈值、关节名、计数、频率、权重及摘要的原始精度。不得使用留一估计或表格舍入值。
- 决定入口按训练记录复算，一次读取并保存决定原文及其摘要。缺项、读取器版本变化或数值错序会阻断登记。验证前对照回执中的决定文件摘要复核原文与所选档。验证复核只沿用已冻结的数值阈值。独立结果中的 `table25a` 分列总体超阈率、各关节超阈频率、超阈点构成及相对训练频率的百分点变化。无分母记为空。此操作不更改训练权重、PAD、ITRC 或 SCG 参数。

见[人工决定验收样例](../../tests/test_weight_review.py)。合成决定仅用于工程验收。

### 在 Verify 中使用已冻结的真实权重

原包加权请求将下例的路径替换成 `--weight-validation` 实际打印的 JSON 回执路径。沿用原包核验配置的顶层字段。为新实现单独指定共享目录，同一划分各次生成和核验共用该目录及同版协议。

```yaml
p0:
  mode: Verify
  splits: [validation]
  artifacts: artifacts/my-check/b2-validation
  protocol: protocol.json
  conditions: [C3, C4]
  operation: resume
  validation_receipt: /path/to/workdir/inputs/validation/<回执标识>.json
```

```bash
cfg=experiments/my-check/weighted.yaml
gen=$(uv run --locked atsr-inputs --experiment "$cfg" --offset-inputs)
uv run --locked atsr-inputs --experiment "$cfg" --reuse "$gen"
```

[Volleyball 登记文件](../../config/volleyball/b2-verify.json)绑定已复核的训练与决定版本、历史实现摘要及验证回执摘要。读取器校验登记文件，[冻结核对入口](../../utils/experiment/inputs/b2.py)逐级检查验证、决定和训练回执、配置、源明细及固定阈值统计。训练原件保留生成时的状态，后续决定另存。选档只取决定中的全量估计，并与原始计数复算结果逐项核对。每个候选位置按所属关节取相对抽样权重，互斥与筛选会影响实选比例。

核验 B2 时，[Volleyball 读取器](../../utils/readers/volleyball_b2.py)按源视频检查划分是否互斥，并分别核对训练、验证两个人体名册、登记的文件清单和实际人体文件。多出、缺少或重复的片段都将阻止加权输入使用该版本。球轨迹和活动标签不参与估权，生成输入时仍按本次请求独立核对适用的源数据。

保留回执原始字节、原件和被引用的配置路径。若冻结来源失效，先恢复同版可信原件。更换来源须重新核对依赖并另行登记。不得把舍入表、备选档、合成权重或旧版缓存当作替代。单独请求 C13 或独立缺失不核验 B2。即使从混合回执单取 C13，也只核对均匀组适用的依赖。

## 独立回放、复用和固定种子重生成

独立回放和复用先核对生成登记保存的回执摘要，再核对封存内容及本次请求。即使重新计算文件名和摘要，修改条件的回执也不能替代原件。迁移时保留回执字节和登记关系。

使用同一份 YAML 和首次生成回执。`--replay` 和 `--reuse` 可核验合成 Verify 及已登记原包的独立缺失、C0、C13、C14 专项及持有同版验证回执的加权输入。原包须省略 `observations`、`fixture`、`fixture_weights`。`--regenerate` 与下节 `--recover` 只用于合成 Verify。以下以合成配对输入为例。

```bash
cfg=experiments/my-check/paired.yaml
gen=$(uv run --locked atsr-inputs --experiment "$cfg" --offset-inputs)
replay=$(uv run --locked atsr-inputs --experiment "$cfg" --replay "$gen")
uv run --locked atsr-inputs --experiment "$cfg" --reuse "$gen"
uv run --locked atsr-inputs --experiment "$cfg" --regenerate "$gen"
```

首次生成时按来源和条件登记独立基准，回执中 `acceptance.path` 指向共享根目录下的 `Verify/accepted/`。同目录的 `.ref` 文件绑定该次范围和版本。基准保留原始帧与槽位、各档成员、标签关联键、清单原序、零新增组合、抽样尝试、方向及输入内容摘要。核验版本包含 `reconstruction.py`。先复读来源与稀疏清单，逐片段重建并核对全部已写入的记录，再发布基准。生成回执中的 `independent_checks` 是实际核验条数。仅生成缺失清单时，若 C1 已写入而 C5 等待偏移，回放只导出 C1。回执的 `pending` 保留 C5 及对应的筛选清单引用。没有任何已完成输入时不会签发交接票据。

| 操作 | 核验步骤 | 交付 |
| --- | --- | --- |
| `--replay` | 不抽样、不读原受扰缓存。按来源、协议和独立基准核对位置、顺序与方向，复算七档保护并逐点核对可观测内容和评价内容 | 独立目录下的回放回执 |
| `--reuse` | 除独立重建外，再核对原缓存内每个数组的字段、类型、形状、值及文件摘要 | 复用核验回执 |
| `--regenerate` | 在 Verify 重新抽样，按片段、条件和轮次比对旧基准，清单内的顺序保持不变 | 新生成回执。通过 `generation` 核对生成数和复用数，仍可使用原配置回放 |

基准损坏或缺件会阻断核验。失败时检查 `workdir/inputs/<操作>/<本次目录>/failure.json` 中的 `difference`。首次核验失败则查看生成阶段 `ok=false` 的回执。保留原文件和差异，定位失败的来源、清单或数组，不能据待验内容更新基准。参见[稀疏回放测试](../../tests/test_research_replay.py)。

## Verify 故障定位与按需恢复

本入口仅接受有独立验收记录的合成 Verify 输入。使用首次生成的回执，主回执放在第一位，后续回执须来自同一个共享目录。实验配置提供当前的来源、协议与共享目录位置。配置和文件可以迁移，输入身份由版本、划分、成员、观测内容和协议决定。原包入口保留补槽登记与来源摘要，合成观测入口始终检查同一视频是否跨划分。

```bash
# 严格复用检查发现问题后，先保留失败回执，再按原登记恢复。
uv run --locked atsr-inputs --experiment "$cfg" --recover "$gen"
# 共享清单的直接使用方及只用来筛选的批次应一并提供。
uv run --locked atsr-inputs --experiment "$cfg" --recover "$gen" "$missing_gen" "$uniform_gen"
uv run --locked atsr-inputs --experiment "$cfg" --reuse "$gen"
```

`Verify/accepted/consumers.json` 记录使用方及换权前后的承接关系，供核对本目录已验收的输入。恢复依靠原生成回执、独立基准、登记的原始来源与协议。缺少关联回执时按 `missing_receipts[].binding` 对应的 `acceptance.binding` 补齐。缺少基准或其引用时须找回同版可信原件。索引只用来定位依赖，不能补签基准。缺失等待偏移的记录仍然不能用于预测。

每次调用在实验的 `workdir/inputs/recover/<时间戳>/` 下输出独立 JSON 回执。按以下字段复查处置范围。

| 字段 | 含义 |
| --- | --- |
| `differences`、`status` | 按划分核对来源，记录差异、期望和实得。替换的旧文件保存在本次目录的 `before/` 下 |
| `blocked`、`reused` | 受阻输入和经核验仍可独立使用的输入。失败回执退出码为 2，不能凭其中的成功子集发布整批 |
| `rechecked`、`rebuilt` | 受影响且已复核的输入与实际恢复的文件。损坏一份共享清单可能需要复核多条输入 |
| `regenerated`、`pairs` | 换权后新生成的加权输入及重新核对的 C4、C13 比较 |
| `state`、`ok` | 无需替换时为 `reused`，同版恢复后为 `restored`，批准的合成换权完成后为 `upgraded`，失败为 `blocked` |

恢复时先由原始观测和封存清单重建预期内容，不抽样。仅替换失配的工作文件，重新核验完整成员、计数、配对及摘要。准备、复用、回放与恢复命令在同一 Verify 根目录使用同一把文件锁。末次复验失败时，在释放锁前回滚。该保护适用于这些入口之间的并发访问，直接打开工作文件的外部程序不参与锁定。

### 合成权重更新

仅当权重是唯一变更项时执行。将 YAML 的 `fixture_weights` 指向已批准且版本不同的合成权重文件，保留原权重文件。主回执应包含需更新的加权条件。若 C13 在另一批次登记，命令末尾一并提供其回执。下例中的 `approved_sha256` 是新文件已核对的 SHA-256。

```bash
uv run --locked atsr-inputs --experiment "$cfg" --recover "$gen" "$uniform_gen" --approved-weights "$approved_sha256"
```

检查 `new_generation` 指向的回执和 `upgrade.pairs`。只重新生成本次加权组的选点、方向和输入，保留原 C13 清单、缓存及身份，复验同片段同轮的配对。旧回执和基准保留。若只需 C13，可将主配置的 `conditions` 设为 `[C13]` 并省略权重路径，在混合回执上执行 `--reuse`、`--replay` 或 `--recover`。固定种子重生成仍须提供原完整条件。此操作仅核验工程行为，不批准真实 B2 决定，也不登记 Formal 输入。

## 按实验范围登记 Verify 批次

使用与生成阶段相同的来源、共享目录和协议，一次只选一个划分。按[表 29 配置](../../config/volleyball/p0-batches.yaml)展开请求，核对矩阵版本、摘要和生成器的实际尝试上限。批次验收不会抽样、选档或启动识别。成功登记只供 Verify 使用。

| 划分 | 可请求的范围 | 计数与限制 |
| --- | --- | --- |
| validation | `1.3A`、`2.3A2` 或单独的 C0、C3、C4、C5 | 1.3A 的 7 份全部包含在 2.3A2 的 10 份内。Part-5f 只筛选，不增列 C2、C6。C14 专项另附 |
| test | 单项实验、配置中的子实验、`local` 或 C0–C15 的单独条件 | `local` 的九项分别需 16、13、13、27、9、16、16、15、10 份。取并集得 40 份，再加 C13 得 43 份，再加可选 C15 得 46 份 |

每片段 C0 只占一份，其余条件各三轮。`plan.expected_records` 按本次名册计算，`plan.protocol_records` 按协议全量名册计算。两项都是计划数。`actual` 在实测前为 null。各档为累计范围，不相加。识别推理次数 `recognition_runs` 未执行。包含真实加权输入时，规划、核验和恢复汇总都使用同一份验证回执。独立缺失和 C13 可分别生成，再在批次请求中与加权回执一起提交。

### 从生成回执到验收回执

下例单独核验测试集 C13。沿用原包核验 YAML 顶层字段，文件存为 `experiments/my-check/uniform.yaml`。将 `p0` 替换为下列内容，提供本次已登记的 Verify 协议。使用合成数据时另加 `observations` 或 `fixture` 其中一项。共享目录相对项目根，协议相对 YAML 目录。

```yaml
p0:
  mode: Verify
  splits: [test]
  artifacts: artifacts/my-check
  protocol: protocol.json
  conditions: [C13]
  operation: resume
```

```bash
cfg=experiments/my-check/uniform.yaml
req=experiments/my-check/uniform.json
gen=$(uv run --locked atsr-inputs --experiment "$cfg" --offset-inputs)
uv run --locked python -c 'import json,sys,pathlib; print(json.dumps(dict(experiments=["C13"], receipts=[str(pathlib.Path(sys.argv[1]).resolve())])))' "$gen" > "$req"
uv run --locked atsr-inputs --experiment "$cfg" --plan-batch "$req"
uv run --locked atsr-inputs --experiment "$cfg" --verify-batch "$req"
```

仅规划时请求只需 `experiments`。验收另需 `receipts`，填写上游生成命令打印的回执路径，保留文件名与原始字节。不得填写共享产物或回放回执。请求 JSON 中的相对路径从请求文件目录解析。原包的独立缺失也能按此流程验收，用 `--missing-manifests` 生成并把请求改为相应条件。单独申请 C0 只核协议版本。独立 C13 不需要权重，混合回执中的加权依赖更新也不会改变未变动的 C13 批次身份。

下例展示验证集请求的结构。将示意路径替换为实际生成回执。`special` 和 `evidence` 均可省略。`special` 只接收同一验证集的 `--check-c14` 回执，使用专项自己的完整协议，不计入定量版本。测试集的 C14 定量输入则由 `--missing-manifests` 单独生成，列入 `receipts`。

```json
{
  "experiments": ["1.3A", "2.3A2"],
  "receipts": ["clean/<C0回执摘要>.json", "paired/<C3至C5回执摘要>.json"],
  "special": "c14/<专项回执摘要>.json",
  "evidence": "evidence.json"
}
```

`evidence` 指向含 `items` 数组的 JSON。每项必须提供 `case`、`scope`、`path`、`sha256`、`locator`。编号见[验收项目](../../utils/experiment/inputs/batch_evidence.py)中的 `CASES`。来源范围可选 `synthetic-Verify`、`real-verification`、`validation-special`。`path` 相对索引文件，`locator` 是 UTF-8 原文中能直接检索的字串。索引只核文件摘要和原文定位，不能替代本批核验。

### 如何读结果和恢复汇总

命令打印 `workdir/inputs/batch/` 下的回执路径。`scope` 记录合成 `synthetic-Verify`、登记原包 `registered-Verify` 或尚无法判断的 `unverified`。来源标记本身不表示核验成功。已进入批次入口的原包加权请求受阻时，可核对 `request`、`request_sha256`、`config_sha256` 与 `gates.real_b2`。三个批次入口遇到 YAML 语法错误、缺少 `p0` 或 `p0` 不是映射时，均以退出码 2 返回 `blocked` 回执，`scope` 为 `unverified`，`actual` 为 null。回执保留命令、可读请求、可计算的摘要和首处差异。此时只记录实验侧失败，不访问共享产物。正常核验与恢复在共享目录锁内完成。

- `upstream` 保留上游回执与独立验收基准。先核对来源、划分、生成登记、实现及协议，再逐点重建、复核可观测和评价数组。等待偏移的占位不计为成品。按划分、视频、标注帧、条件和轮次核实名册，重复成员不能抵销缺件。C4 与 C13 同时请求时核对每个片段每轮的配对。
- `actual.experiments` 中的 `members` 为实测输入身份。`reused` 按本次请求顺序计算此前已出现的成员，`2.3A2` 的 `reused_from_1.3A` 固定计算从 1.3A 复用的交集。`batch.path` 指向共享目录 `Verify/batches/<id>.json`。`revalidated` 表示本次是否复核已有登记。
- 汇总的 `originals`、`inputs`、`audit`、`bindings` 提供表 30 与附录表 C1 的输入侧依据。按片段核对槽位和中心数，按清单核对零新增、计划、实选、上下界、短缺和重试。测试集图 16 使用 `distribution`，每组每轮每片段只计一次，取实选点总数作分母。17 类分别报告计数、比例与三轮平均。加权组报告三轮 TVD、均值和样本标准差。均匀组的 1/17 只作参照。无实选点时保留原因，不以零填比例。
- 原包加权请求通过 B2 核验时，`gates.real_b2` 和 `gates.real_validation` 分别为 `frozen` 和 `checked`。缺少指定回执、尚未核实和核验失败分别记为 `not_provided`、`not_verified`、`verification_failed`。独立缺失与 C13 为 `not_applicable`。规划回执可核对决定、冻结和固定阈值复核三项依赖，生成和逐点验收仍须查实测回执。

- `evidence.cases` 中 `verified` 只覆盖 `check` 所述本次核验，`indexed` 表示只查到历史依据，`not_run` 表示未执行。`gates.verify_gaps` 是本次工程核验缺口。`real_raw` 与 `real_special` 分别记录本次原包和专项核对。`formal_gaps`、`formal_allowed=false` 单列正式限制。真实加权请求检查 `gates.real_b2` 和 `b2` 的来源摘要。通过冻结核对或通过计划均不代表已生成输入。仅当已登记测试原包的 C4 与 C13 各有三轮完整名册、逐片段配对和两组分布均通过时，才使用 `checks.complete_figure16=true` 的已验收批次出图。合成回归、工程种子和数值精度提案均不授权 Formal。
- 失败时查 `first_difference` 和 `scan` 中的 `checked`、`blocked`、`not_checked`。后续可读记录仍会扫描，整批不能靠通过的子集登记。仅批次汇总丢失或损坏时，保留原始失败回执，用相同配置和请求执行下列命令。完整复核上游后，只有重建结果与独立 `.ref` 一致才恢复。已有坏文件另存，位置见 `recovery.backup`。指针、基准或上游不可信时仍然拦截。

```bash
uv run --locked atsr-inputs --experiment "$cfg" --restore-batch "$req"
uv run --locked atsr-inputs --experiment "$cfg" --verify-batch "$req"
```

可核对[批次回归测试](../../tests/test_input_batches.py)中的同数替换、篡改回执、跨划分、缺权重与故障恢复样例。

## 用三个独立入口核验预测与评分交接

以下交接只使用合成 Verify 数据。从 `--replay` 的私有回放回执中只取出 `public` 路径传给预测。准备一份独立的合成 `labels.json`，键为本批片段的 `label_key`，值为登记类别顺序中从 0 起算的整数索引。评分进程在预测封存后才读取这份文件。

```bash
ticket=$(uv run --locked python -c 'import json,sys; print(json.load(open(sys.argv[1]))["public"])' "$replay")
run=$(uv run --locked atsr-predict --verify-handoff "$ticket" --run-name blind-check)
uv run --locked atsr-score "$run" --verify-handoff "$replay" --labels experiments/my-check/labels.json
```

公开票据只列不透明的输入标识和可观测文件摘要。探针按当前观测掩码屏蔽原生无效占位，用是否存在有效观测产生二值输出，不加载识别权重，不报告识别性能。Verify 在独立预测进程中串行执行。读取票据或运行探针期间，Python 审计钩子只允许打开当前指定的公开文件，工作线程也受约束。离开作用域后解除限制。覆盖范围为 Python 的打开文件和列目录事件，不提供操作系统级隔离。

`runs/<运行名>/predictions_frozen.json` 绑定公开票据与预测文件。评分入口先检查封存，再按完整输入身份、类别顺序、预测端从实际数组计算的 `observable_id` 以及评价端重算的 `truth_id` 与基准核对，最后关联标签。输出在 `scores/handoff.json`。参见[盲预测和封存评分测试](../../tests/test_verify_handoff.py)。本入口不登记正式批次。

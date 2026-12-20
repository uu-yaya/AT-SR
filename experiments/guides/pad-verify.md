# PAD 单方案与逐点配对核验

实验 1.1 在姿态异常检测后停止。可以[单独评分](https://github.com/uu-yaya/AT-SR/issues/40)，也可以[逐点核对两种方案](https://github.com/uu-yaya/AT-SR/issues/41)。两条路径均限工程 Verify。输入来自[已验收的 P0 批次](research-inputs.md)。无需准备活动标签、识别器配置、模型权重或修复结果。

## 选择已有成员

在独立实验目录保存 `pad.yaml`。`batch_receipt` 填 `atsr-inputs --verify-batch` 或 `--restore-batch` 成功返回的回执路径，支持相对于本 YAML 的路径。`batch_sha256` 填该文件的完整 SHA-256，可用 `shasum -a 256` 核对。回执文件名中的 ID 是内容身份，计算方式和文件字节摘要不同。

```yaml
schema: atsr.pad.verify.v1
mode: Verify
scope: registered-Verify
split: validation
conditions: [C5]
batch_receipt: /path/to/verified-receipt.json
batch_sha256: "<已核对的 64 位文件摘要>"
```

真实来源仅接受已登记的验证集，在本批条件与[表 29 实验 1.1](../../config/volleyball/p0-batches.yaml) 的交集中选取。可单取 C5 或合取 C0、C4、C5。合成夹具使用 `scope: synthetic-Verify`，按其已登记的划分和条件选择。合成的 `test` 夹具支持 C0、C1、C2、C4、C5、C6。C0 无轮次和种子，其他条件分别取三轮。本入口不接受真实测试集、Formal、待补齐的筛选记录或方法参数覆盖。

## 分别调用三个入口

在已按仓库说明配置的源码工作树运行。每次准备新建 `workdir/pad/Verify/<ID>/`。可分别保存命令打印的路径，在另一个进程接续。

```sh
set -e
ticket=$(uv run --locked atsr-inputs --experiment /path/to/pad.yaml --prepare-pad)
base=$(dirname "$(dirname "$ticket")")
run=$(uv run --locked atsr-predict --pad "$ticket" --run-name full-pad)
uv run --locked atsr-score "$run" --pad "$base/private.json"
uv run --locked atsr-score "$run" --pad "$base/private.json" --rescore
```

1. 准备阶段只读 P0 批次、同版独立验收记录和现行登记。核对成员、轮次、实际输入身份与文件摘要。`private.json` 保留请求、来源及成员绑定，`prepared.json` 记录其摘要。单取条件直接选取原有成员。
2. 预测只传 `public/` 下的票据。该目录只含不透明成员编号、文件摘要和受限数组。`xy` 屏蔽无观测位置的有限占位，保留非有限值供跳过检查。`observed` 是输入观测，`occupied` 使用扰动前的槽位分类。`frames`、`persons`、`anchor` 保留真实帧、原槽位和标注帧。沿用 P0 的 Python 文件访问审计，读取票据及处理单个成员时限制文件访问，覆盖同进程普通工作线程。这个检查不提供操作系统级隔离。
3. 预测产生 `runs/<运行名>/`，内有逐成员 NPZ、`predictions.json` 和 `predictions_frozen.json`。`seals/<运行名>.ref` 在运行目录外登记封存摘要。请保留整个目录结构。评分先核对全部成员的封存、输入和定位信息，再打开评价数组。每次单方案评分在 `scores/<运行名>/` 下另存 JSON，`--rescore` 标记复算且不重跑检测。核验失败时查看对应阶段的 `failure-*.json`，按记录定位输入和首个错误。不要手工重签回执。

## 独立重跑与配对

上例省略 `--pad-scheme` 时仍运行完整 PAD（B）。接续同一票据和已封存的 B，只补跑 PAD w/o MCTI（A）即可。也可以另取运行名，显式传入 `--pad-scheme B` 重跑 B。

```sh
a=$(uv run --locked atsr-predict --pad "$ticket" --run-name no-mcti --pad-scheme A)
uv run --locked atsr-score "$a" --pad "$base/private.json"
uv run --locked atsr-score "$a" --pad "$base/private.json" --pair-with "$run"
uv run --locked atsr-score "$a" --pad "$base/private.json" --pair-with "$run" --rescore
```

配对的第一个目录属于 A，`--pad` 指向 A 的私有绑定。`--pair-with` 指向 B 的运行目录，评分端从该目录对应的准备记录读取 B 的私有绑定。允许分别准备同一批输入，条件列表可换序。两个请求都须合法，条件不得重复、增删，其余配置、批次、公开票据与逐项成员均须相同。两端全部通过验封及输入核对后，评分端才读取评价数组。仅复算时加 `--rescore`，另写回执。

**版本与参数。** 两份封存中的 `detector.parameters.mode` 均为冻结参数包原值 `scale_filled`。实际方案看 `detector.scheme` 和 `detector.method`，逐球员核对 `scale_valid_frames` 与 `scale`。两方案共用 PAD-G 全局阈值和峰值规则，各自构建判定所需的上下文。表 33 中 H1 比较整套缺失上下文处理策略的差异。即使目标关节五帧连续可见，其他关节的缺失也可能改变同帧参考向量或躯干尺度。

[#40 原版](https://github.com/uu-yaya/AT-SR/commit/7e189ea1bf272bef6fbe9d44a0f33874afa11fec) 的封存没有本版方案和关节轴字段。保留原件，用原提交复查。新配对须从同一已核验 P0 输入在当前版本分别生成 A、B 封存。可以沿用原来的 B 命令，不得给旧封存补字段或重签。

## 从分数查回报警和计数

由 `private.json` 的 `members` 按划分、视频、标注帧、条件、轮次和 `input_id` 定位 `token`，再看 `runs/<运行名>/<token>.npz`。位置轴为窗口帧、槽位、关节，窗口帧从 0 开始。源帧与原槽位分别查 `source_frames` 和 `persons`，COCO-17 关节编号查 `joints`。

| 数组 | 核对方法 |
| --- | --- |
| `raw`、`observed`、`occupied`、`temporary` | 两方案均保留受限输入。只有 B 记录临时检测骨架 `temporary`。`filled`、`gap_length`、`left_frame`、`right_frame` 给出填补和端点，缺侧为 −1。`gap_kind` 的 1、2、3、4 依次表示仅左、仅右、双侧、无端点 |
| `pre_score`、`score_valid`、`score_reason` | 对应 `score_frames` 的 1–18 帧。对窗口中心 `t` 读取 `pre_score[t-2:t+1]`。有效零分参与比较，无效值记 NaN。原因码见封存的 `score_reasons` |
| `reference_vector`、`scale`、`scale_valid_frames` | A 只取同一球员连续三帧均有效的关节，B 在通过整窗检查的临时检测骨架上取 17 个关节。按分量取二阶差分中位数，偶数项取中间两值的平均。各自在对应骨架上，用双肩、双髋均有效且中点距离有限为正的帧估计尺度中位数 |
| `detection_domain`、`state`、`reject` | 全窗掩码与状态。`reject` 为 0 表示通过，1 表示临时骨架仍不完整，3 表示输入含非有限值。跳过时保留检测域 |
| `score`、`reason`、`primary_reason`、`can`、`peak`、`alarm` | 对应 `frames` 的 2–17 帧，窗口帧 `t` 用行 `t-2`。峰值须高于前帧且不低于后帧，严格超过冻结的全局报警阈值才报警。原缺失中心没有报警资格 |

评分回执 `members` 保留逐片段计数，`rounds` 按条件和轮次累加整数分子、分母后计算覆盖率、召回率、精确率及未扰动点报警率。`value` 用 0–1 表示，分母为零时为 `null`，原因记在 `undefined`。整窗跳过仍计入适用分母。单方案不输出配对差。参见[四项指标实现](../../utils/experiment/scoring/detection.py)和[冻结 PAD](../../atsr/pad/temporal_offset_detector.py)。

A 的 `reference_count` 和 `reference_valid` 分别记录参与同帧参考向量计算的关节数与参考向量是否有效。中心位置可判定还要求 `five_frame_observed` 五帧均有效。对检测域内的位置，A 的 `reason` 从低位起第 0–5 位依次表示中心分数无效、邻帧分数无效、局部五帧不全、尺度无效、参考向量无效、整窗跳过。多项可同时成立。`primary_reason` 按整窗、五帧、参考、尺度、中心分数、邻帧分数的优先级取首项，记为位号加一，无失效项时为 0。B 沿用冻结算法的原因字段，先看 `reject`，再查对应帧的原因。

## 查看配对明细

在 A 的准备目录下打开 `pairs/<ID>/pairs.json`。由 `runs` 找回两端封存，由 `members` 的 `token` 与 `predictions` 找回同一片段、同一条件及轮次的两个 NPZ 和文件摘要。`details` 指向本次配对的逐点文件，按原槽位、窗口帧、源帧和关节核对。每个成员的 `counts` 按下表前四项的顺序计数。

| `eligibility` | 同一中心的判定资格 |
| --- | --- |
| 0 | 均不可判定 |
| 1 | 仅 A 可判定 |
| 2 | 仅 B 可判定 |
| 3 | 均可判定 |
| 255 | 检测域外，不参加四组计数 |

`alarm_a`、`alarm_b` 为报警掩码，`hit_a`、`hit_b` 为各自报警与人工偏移的交集。需要查无效原因、峰值或三帧分数时回看对应封存。

`coverage` 按条件、轮次、分组和核对状态计片段数。C0、C4 取扰动前同一片段的人体观测计数。至少一个槽位有观测、每个有观测的槽位均有 340 个观测且人体输入通过非有限值检查，才归为 `complete`。空槽和缺失的球坐标不影响分组。完整窗口在各自条件内逐点核对判定、分数、峰值、报警及命中位置。发现差异即停止发布本次配对，在失败回执的 `difference` 中查首个差异。原生缺失窗口单列为 `native_missing`。全空、没有共同可判定中心、输入含非有限值分别标记 `no_original_observations`、`no_comparable_centres`、`nonfinite_input`，都不计为一致性通过。其他条件只记录配对，完整窗口核对标记为 `not_applicable`。

手算与故障回归使用合成数据，可执行 `uv run --locked python -m unittest tests.test_pad_trace tests.test_pad_verify tests.test_detection_scoring tests.test_pad_baseline tests.test_pad_pair -v`。

## 从同一对封存导出逐轮报告

在前面的配对命令中加 `--pad-report` 选择报告。可重复此参数选择不同报告。每次核完两端全部封存及成员，才读取对应评价数组并导出本次结果。评分不重新运行检测。入口文件属于检测版本指纹，#41 的原始封存保留给原提交复查。本版配对使用同一已核验 P0 输入重新准备和封存 A、B，禁止手改指纹。

```sh
uv run --locked atsr-score "$a" --pad "$base/private.json" --pair-with "$run" \
  --pad-report metrics --display-digits 3
```

命令返回 `pairs.json` 路径。`reports` 列出同目录各份报告的文件名和 SHA-256。各轮 `tokens` 对应 `members` 的逐片段记录，再按 `details` 与两端预测文件核对位置。`--display-digits` 可选 0–9，只舍入单独的 `display.json` 展示副本。聚合复算须使用未舍入报告和原始整数计数。

`metrics.json` 的 `rounds` 保留 A、B 的四项整数分子分母、0–1 比率、当轮差值和零分母所在侧。`eligibility` 列四类点数，`net` 等于仅 B 减仅 A，`changed_on_both` 分别计共同可判定位置上分数、峰值、报警的变化。`neither_reasons` 分列两侧整窗跳过码或首个无效原因，`skipped` 为各方案跳过窗口数。整窗跳过仍保留适用分母。

- `table_a` 列 C0、C1、C2 的 Cov、UAR，`table_b` 列 C4、C5、C6 的 Cov、Rec、Prec、UAR。`figure_a`、`figure_b` 对应两幅配对点图，纵轴为 0%–100%。以条件查回逐轮记录和同一轮的成员。
- 每列按有效轮次等权，A、B 用百分数。差值只取双方都有定义的轮次，按未舍入比率算 100 × (B−A)，单位为百分点。`valid` 是有效次数，`sd` 为该列的样本标准差。至少两次才给误差线，只有一次时 `mean` 存单值，C0 仅有一次。
- 正分母、零分子报告 0。零分母比率记 `null`，无有效次数标记 `undefined`。未请求条件标记 `not_run`。已请求却有重复、缺轮或错配时停止发布本次报告，查看失败回执的 `report_state`、`error` 与可定位的成员或轮次。

### 实际填补端点与九格转移

将报告选项设为 `--pad-report transitions` 可单独生成 `transitions.json`。与四指标同时导出时用 `--pad-report metrics --pad-report transitions`。只统计同条件、同一轮次配对的 C5 和 C6。表 D1(c) 以 A 为行、B 为列，两轴依次为不可判定、可判定但未检出、检出。

- `rounds` 的 `counts` 给出九格点数，`percent` 的分母为该轮全部人工偏移点。`endpoint` 与 `non_endpoint` 按位置区分，逐格相加还原总体。`recovered_missed` 是第一行第二列，指恢复判定后仍漏检。新增漏检 `loss` 只计第三行的前两列。
- 用每轮 `tokens` 回到 `pairs.json` 中的 `members[].analysis.transitions`，按 `positions` 的列名读取窗口帧、源帧、原槽位、关节、两侧状态编号及端点身份。端点由 B 实际填补的左右端点回查，纳入原生缺失，跳过缺侧 −1，同一位置被多个缺失帧使用也只计一次。端点只能出现在第一行。
- 图 D1(c)、(d) 使用 `figure_c` 和 `figure_d`。两图共用百分数色标，按各有效轮比例等权取均值，格内另列合计点次。保留所有轮次的分母，某轮没有人工偏移时比例无定义。

### 未扰动点的报警变化

`--pad-report alarms` 独立导出 `alarms.json`，不读取九格转移报告。表 D1(d) 按条件和轮次给出 `strata` 及合计行 `total`，按 `group_order` 展示。分母包括中心区全部未扰动点，即第 2–17 帧原有观测中扣除人工缺失与人工偏移的位置。不可判定点也在分母中。`structural_zeros` 标出判定规则排除的报警状态。未扰动点报警不能直接认定为真实误报。

由每轮 `tokens` 查 `members[].analysis.alarms`。`cells` 的行列按 `cell_rows`、`cell_columns` 读取。`changes` 的每条记录给出一次新增或消失的报警、原槽位、关节、部位、窗口帧及源帧。`nearest` 列出同一球员、同一关节在完整 20 帧内距该中心最近的全部缺失帧及来源，`native` 为原生缺失，`injected` 为人工缺失。等距保留所有来源，中心只计一次。`gap=no_gap` 表示同轨迹无缺口。距离只用于回查，不改变 UAR 分母。

验封后，评分端按已核输入的有效槽位、有限坐标和观测掩码逐点复原显式缺失。空槽与非有限位置不计入缺口。评分端分别核对 A、B，再用未扰动点上两方案报警不同的位置核对全部变动记录、原槽位、部位、源帧和等距来源。即使总数相同，位置或来源失配也会停止发布。

同一对封存一次导出三项报告和展示副本的命令如下。

```sh
uv run --locked atsr-score "$a" --pad "$base/private.json" --pair-with "$run" \
  --pad-report metrics --pad-report transitions --pad-report alarms \
  --display-digits 3 --rescore
uv run --locked python -m unittest tests.test_pad_metrics tests.test_pad_transitions tests.test_pad_alarms -v
```

### 图 D1(e) 的轨迹案例

以同一对已封存的 A、B 为输入。单独请求 `cases` 时，评分端一并从同一批成员核算 `transitions` 和 `alarms`，无需事先生成报告。加 `--pad-report metrics` 可同时核对四项指标。以下命令只导出工程复验数据。

```sh
uv run --locked atsr-score "$a" --pad "$base/private.json" --pair-with "$run" \
  --pad-report cases --rescore
uv run --locked python -m unittest tests.test_pad_cases -v
```

先看 `cases.json` 的 `scope`、`batch_id` 和 `conditions`。真实验证只在已登记的 C0、C4、C5 范围内核对，六条件用独立的合成夹具核对。`rule` 保存冻结阈值、分组、次序及评分实现摘要，`rule_id` 与 `pairs.json` 中的值对应。报告依次记录每类各批的适用条件、轮次、点数、各组及原因数、首个非空批次和入选位置。批次只决定先后，各表仍按条件与轮次统计。

| `classes` 键 | 候选来源 | 组内点数相同时的优先顺序 |
| --- | --- | --- |
| `recovered_hit` | D1(c) 恢复判定并检出 | 报警 |
| `recovered_missed` | D1(c) 恢复判定后仍漏检 | 非峰值、峰值未超阈 |
| `loss` | D1(c) 原先检出后漏检 | 不可判定、非峰值、峰值未超阈 |
| `added` | D1(d) 未扰动点新增报警 | 报警 |

前三类各自合并同轮的 C5、C6。第四类首批合并 C0 单次及 C1、C2、C4、C5、C6 的第 1 轮，后两批只取后五项条件的对应轮次。C0 的轮次和种子始终为空。每类在首个有候选的批次内选点数最多的组。不可判定组再取点数最多的主要原因，并列按窗口、球员尺度、三个分数排序。其余组取 B 中心分数与阈值的绝对差，选最接近组内中位数的位置。报警组的差即超阈幅度。按封存值精确比较，偶数项的中间两值及所有同值点同等参与。无可比分数或距离并列时，按视频编号、片段标注帧、原槽位、关节、窗口帧、条件编号升序取首项。`median_exact` 保存精确值，无可比分数时为空。

用 `chosen.token` 定位 `pairs.json` 的成员。`analysis.cases` 每行按 `candidate_fields` 解释，`source_index` 和 `chosen.index` 均从 0 起，对应该成员的 `analysis.transitions` 或 `analysis.alarms.changes`。对照 `source` 和 `member` 可回查原位置、轮次、种子与两端预测摘要。`case.panels` 给出同一原槽位 20 帧的原始观测、受扰输入和临时检测骨架，三者共用 `source_frames` 和 `limits`，空坐标断开。`trajectory` 逐帧注明目标关节的缺失来源、填补、左右端点和缺口。`A`、`B` 分别记录相邻三帧的分数及有效性、峰值、阈值和判定原因。

`selected` 表示已选中。已请求的适用数据齐备但三批均无候选时记 `no_case`，范围中没有适用条件时记 `not_run`。缺件、错轮、候选索引或入选身份错位、目标轨迹与同帧面板或封存数组不符时，整次报告停止发布，失败回执记 `input_error`。

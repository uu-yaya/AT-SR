# P3 选择性偏移修复与工程验收

本页对应 [P3 总规格 #59](https://github.com/uu-yaya/AT-SR/issues/59) 的工程 Verify。在仓库根目录运行，先用 `uv sync --locked` 同步命令入口。工作目录按 YAML 所在目录创建，每次准备都会分配独立的 `workdir/sor/Verify/<ID>/`。可分别保存三个入口输出的绝对路径，在不同进程接续。

## 独立查询实验计划

无需 PAD 封存。以下命令按[表 29 的批次配置](../../config/volleyball/p0-batches.yaml)生成计划，不读取测试集观测。

```sh
dir=workdir/sor-check
mkdir -p "$dir"
cat > "$dir/plan.yaml" <<'YAML'
schema: atsr.sor.plan.v1
mode: Verify
adapter: volleyball_hrnet
YAML
plan=$(uv run --locked atsr-inputs --prepare-sor --experiment "$dir/plan.yaml")
cat "$plan"
```

`plans` 分列各子实验和每个划分的去重计划。`overlap` 列出与 P2 计划的交集，验证集按实验 1.3 A 计算。计划文件不能用作预测票据。

## 选择已封存的 PAD 来源

将环境变量 `PAD_RUN` 设为[完整 PAD 基线](pad-baseline.md)预测命令返回的绝对目录 `…/runs/<运行名>`，使用实际路径，保留其所在的整个 Verify 目录和上游 P0 批次。仅接收 `atsr.pad.baseline.v1` 的完整 PAD-G 方案 B，须有匹配的冻结参数、实现指纹、准备登记 `baseline.ref` 和预测封存。P1 旧票据、方案 A、组件消融及派生报警均不能代用。

| 上游 P2 输入 | P3 可复核范围 |
| --- | --- |
| 验证集 `purpose: P2-check` | 实验 2.3 A2 的 C0、C3、C4、C5，可按已有封存取子集 |
| 验证集 `purpose: 1.3A` | 仅 C0、C3、C4。如需 C5，另用 `P2-check` 准备和封存 |
| 合成 `test` 夹具 | 仅限相应 P3 子实验与上游实际封存的交集，使用 `scope: synthetic-Verify` |

真实来源只开放已登记的验证集。C7 列入 P3 测试计划，当前 P2 基线没有该条件的完整封存，不能通过重命名、复制其他轮次或替换偏移幅度补齐。

## 准备输入、封存预测、独立复核

以下示例要求上游已完整封存所选条件与轮次。单独运行本节时也可直接指定已有的 `PAD_RUN`。

```sh
set -eu
: "${PAD_RUN:?请先设置完整 PAD 方案 B 的运行目录}"
dir=workdir/sor-check
mkdir -p "$dir"
cat > "$dir/verify.yaml" <<YAML
schema: atsr.sor.verify.v1
mode: Verify
scope: registered-Verify
split: validation
purpose: "2.3A2"
conditions: [C0, C3, C4, C5]
pad_run: "$PAD_RUN"
YAML

ticket=$(uv run --locked atsr-inputs --prepare-sor --experiment "$dir/verify.yaml")
base=$(dirname "$(dirname "$ticket")")
run=$(uv run --locked atsr-predict --sor "$ticket" --run-name alarm-check)
report=$(uv run --locked atsr-score --score-sor "$run" --binding "$base/private.json")
cat "$report"
```

只取 C4 第一轮时，将 `conditions` 改为 `[C4]`，另加同级字段 `draws: [1]`。可选轮次为不重复的整数 1–3，省略时取全部三轮。C0 只有一个版本，无轮次和种子。单取 C0 时省略 `draws`。

准备端核对 P0、权重登记及旧 PAD 封存，按条件和轮次分组，按视频号和锚帧号排序。预测端只接收公开票据，在 `runs/<运行名>/` 封存逐片段索引 `predictions.json` 和 `predictions_frozen.json`，保留零报警片段。评分端先验封，再凭本次准备的 `private.json` 重建分组并逐件核对。再次执行同一评分命令会新增 `scores/<ID>/verification.json`，不重跑检测。复核关注 `ok`、`actual`、`rounds` 和来源绑定，不生成修复指标或识别结果。

## 下游复用与排错

下游预测用 `utils.experiment.predict.sor.public_groups(ticket)` 读取匿名组、登记摘要和登记信息，按 `position` 遍历成员。`window(ticket.parent, member, threshold)` 使用登记中 `detector.parameters.threshold`，返回只读完整轨迹与全窗报警掩码。`raw` 为受扰输入，`temporary` 为临时检测骨架。`alarm`、`can`、`peak`、`score` 对应从零计数的中心帧 2–17，全窗报警掩码在其余帧为假。评分侧用 `utils.experiment.scoring.sor.verify(run, private)` 复核来源，私有映射不传给预测端。

| 提示 | 处理 |
| --- | --- |
| `Wrong P3 purpose or split`、`Invalid P3 conditions`、`Invalid P3 draws` | 按计划核对划分、子实验、条件和轮次。实验 2.1 的用途须写成字符串 `"2.1"` |
| `Incomplete P3 group` | 核对原封存是否覆盖该条件、该轮全部片段，缺失时从上游重新准备 |
| 文件缺失、摘要或检测器不符 | 核对原 P0 回执、权重登记、P2 目录及代码版本，恢复原文件或重新封存，勿改签旧回执 |
| 运行目录已存在 | 同一票据再次预测时更换 `--run-name` |
| `Wrong SOR run or private binding` | 确认 `runs/<运行名>` 和 `private.json` 属于同一准备目录 |

## 2.1 三种方案独立封存与复评分

本节只使用已验收的合成测试夹具。沿用上面的输入配置，将 `scope` 设为 `synthetic-Verify`、`split` 设为 `test`、`purpose` 设为字符串 `"2.1"`，条件为 `[C4, C5, C6]` 或其非空子集。上游选用同一 P2 实验 1.2 完整 PAD 封存。准备端按用途登记权限摘要，预测只读公开轨迹、索引及登记摘要。

```sh
ticket=$(uv run --locked atsr-inputs --prepare-sor --experiment "$dir/offsets.yaml")
base=$(dirname "$(dirname "$ticket")")
for method in O0 O2 O-FB; do
    uv run --locked atsr-predict --sor "$ticket" --method "$method" --run-name "$method"
done
uv run --locked atsr-score --score-sor "$base/runs/O2" --binding "$base/private.json" --stage offsets
uv run --locked atsr-score --score-sor "$base/runs/O0" --binding "$base/private.json" --stage offsets --pair "$base/runs/O2" "$base/runs/O-FB"
```

单方案仅汇总该方案的 D6。三方比较要求同一次准备、三个不同方法，顺序任意。验封失败时可独立复评完好分支。重跑受损方案须另取运行名。三者都跳过 BLCE、SCG 和缺失恢复。每个成员文件的 `idx` 依次为窗口内固定编号 0、帧、槽位、关节，`after_offsets`、`accepted`、`changed` 保留全窗。

复评分输出 `verification.json`。按 `details` 与 `details_sha256` 回查逐片段清单。D5(a) 为 O2 减 O0，D5(b) 和 D6 回退差为 O-FB 减 O2。`fallback_ratio` 是小数，`percent` 是百分数。无定义值使用 null，有效轮数为 1 时标准差为 null。图 D5 的柱高、样本标准差、各轮计数与按中位数选取的轨迹见 `report.figure_D5`。无可评价位置保留空组。全部数据只供工程复核。

验封时每个方案各自按完整 PAD 轨迹核对中心位置、相邻帧可用性、双侧查找、跨度、状态、实际参考坐标、端点依赖及回退原因。检查独立于另两个方案。预测版本由该阶段实际依赖的源码和配置决定，评分回执另存验封及统计模块的摘要。单独变更命令分派或下游评分不需要重签 Xoff。

## 2.2 A 骨长证据与独立复评分

[实验 2.2 A 的 V06 核验](https://github.com/uu-yaya/AT-SR/issues/63) 使用完整 ITRC，止于 PAD、单侧骨长偏差减少量和双向骨长偏差减少量。以下均为合成 Verify。变量 `dir` 指向可写的配置目录，`receipt` 为已验收的合成 P0 批次回执绝对路径，`prior` 为该批次 C3–C6 的 P2 实验 1.2 完整 PAD-G 封存目录。五个条件合跑时，先在同一合成批次登记 C3–C7。

C7 属于 P3 新增条件。两个补充命令只接受已登记的合成 C7，先核 P0 原始成员、协议、三轮清单和独立登记，再以公开观测调用冻结的完整 PAD-G。P2 的实验用途与入口保持原约束。

```sh
digest=$(shasum -a 256 "$receipt" | cut -d ' ' -f 1)
cat > "$dir/extra.yaml" <<YAML
schema: atsr.sor.extra.v1
mode: Verify
scope: synthetic-Verify
purpose: "2.2A"
split: test
conditions: [C7]
batch_receipt: "$receipt"
batch_sha256: "$digest"
YAML
extra=$(uv run --locked atsr-inputs --prepare-sor-c7 --experiment "$dir/extra.yaml")
c7=$(uv run --locked atsr-predict --sor-c7 "$extra" --run-name B)
cat > "$dir/blce.yaml" <<YAML
schema: atsr.sor.verify.v1
mode: Verify
scope: synthetic-Verify
purpose: "2.2A"
split: test
conditions: [C3, C4, C5, C6, C7]
pad_run: "$prior"
c7_run: "$c7"
YAML
ticket=$(uv run --locked atsr-inputs --prepare-sor --experiment "$dir/blce.yaml")
base=$(dirname "$(dirname "$ticket")")
run=$(uv run --locked atsr-predict --sor "$ticket" --method BLCE --run-name evidence)
uv run --locked atsr-score --score-sor "$run" --stage blce --binding "$base/private.json"
```

单取 C7 时在第二份配置里保留 `c7_run`，去掉 `pad_run`。仅取 C3–C6 中的条件时保留 `pad_run`，去掉 `c7_run`，可跳过补充命令。可用 `draws: [1]` 只查一轮。合跑要求批次登记、矩阵和权重依据相同。只读复评分重用最后一条命令，保留原始 P0、PAD 和当前封存。原件损坏时核对失败记录，恢复同版原件后再验。

每份成员 NPZ 按 `idx` 定位报警。中心分数读取 `score[t-2]`，肩部报警读取映射到全窗的第 t 帧。`history` 和 `reference_lengths` 保留逐段参考帧及其正有限长度，前两列为四肢骨段，末列为头肩虚拟骨段。`segment_reason`、`used` 标记实际选用情况。无候选和无证据分别记为 `no_candidate`、`no_evidence`，分数为空。有限零分计入 `finite`。数值异常阻断封存。此阶段不写回坐标。

`score`、`ext`、`abs` 分别保留三种原始分数。后两项先按同一组有效骨段分别求前后均值再相减。`alt_ext` 与 `alt_abs` 只用于检查逐段先作差的浮点影响。`clips.json` 的 `affected` 给出受影响的报警行号。回执 `report.rounds` 列出同一轮内并列对数、严格超阈数及其变化。这里的 N 和 K 仅为浮点顺序诊断，分母为该轮全部有证据的有效候选，双向分数的阈值比较也只用于诊断。实验 2.2 A 的下游评价需另按人工偏移和共同有限集合筛选。

## 逐点检查与登记恢复

2.1 和 2.2 A 在封存前按实际来源核对每个有效候选的参考帧与坐标。相邻帧取临时检测骨架的均值，独立参考按左右帧时间差插值，回退仍取相邻帧。即使错误坐标与邻点的距离相同，坐标不一致也会中止预测。评分阶段只查已有结果，不再构造候选。

准备及复评分会按请求覆盖的条件和轮次检查 P0 选点、方向、实际缺失与共同池筛选清单，包括各自的 `bindings`。单独准备 C7 的公开观测覆盖三轮，BLCE 可单取一轮。若有清单正文却缺登记，按失败回执定位文件，先经 P0 恢复同版登记。准备受阻时重新申请票据，复评分受阻时沿用原封存复评。检查逻辑变更以前签发的旧版 Xoff 或 BLCE 不得改签。

## 2.2 A 候选排序与图 D6(a)

上面的 BLCE 封存可直接用于独立评分。该入口先检查全部成员、分数、参考与版本，再关联 P0 登记及真值。

```sh
uv run --locked atsr-score --score-sor "$run" --stage ranking --binding "$base/private.json"
```

`clips.json` 按片段列出人工偏移总数、未报警数、无候选数、无证据数和三项分数共同有限的候选明细。每条明细的 `token` 和 `alarm_index` 可回查封存。`key` 依次为来源视频、标注帧、原槽位、关节、窗内帧，索引从 0 起。G 等于输入误差减候选误差，两个误差各自除以原始躯干尺度。

`verification.json` 中的 `report.rounds` 保留各轮分母和 AUC。G 在闭区间 [−10⁻⁶, 10⁻⁶] 内时只计数和进入分布。高分预测有益，正负例同分计半，缺类轮次的三项 AUC 和差值均为 null。`D7` 累加点数，对共同有效轮等权计算均值与样本标准差，单轮不报标准差。`delta` 为单侧减 PAD，`abs` 为双向。H6a 分别统计单侧超过 0.5 和差值为正的轮数，`both` 仅计同轮同时满足的次数。

`figure_D6a` 为分条件点图数据。`density` 优先取有共同样本的 C5，含缺类轮次的全部合格样本，按单侧分数与 G 存储。案例按类别取首个有例轮次中最接近 G 中位数的一条，等距按五元键升序。两者均为工程核验数据。

## 2.2 B 和 2.3 A1 共用完整写回

这两项只在合成 Verify 测试夹具上运行。以下 `prior` 为同一已验收 P0 批次、覆盖 C0 和 C4–C6 的 P2 完整 PAD-G 封存目录。每次使用新的空运行目录 `dir`。

```sh
for purpose in 2.2B 2.3A1
do
  cat > "$dir/$purpose.yaml" <<YAML
schema: atsr.sor.verify.v1
mode: Verify
scope: synthetic-Verify
split: test
purpose: "$purpose"
conditions: [C0, C4, C5, C6]
pad_run: "$prior"
YAML
done
tb=$(uv run --locked atsr-inputs --prepare-sor --experiment "$dir/2.2B.yaml")
ta=$(uv run --locked atsr-inputs --prepare-sor --experiment "$dir/2.3A1.yaml")
limb=$(uv run --locked atsr-predict --sor "$tb" --method limb --run-name limb)
full=$(uv run --locked atsr-predict --sor "$tb" --method full --run-name full)
full_d8=$full
full_d9=$(uv run --locked atsr-predict --sor "$ta" --method full --run-name full-a1)
retain=$(uv run --locked atsr-predict --sor "$ta" --method retain --run-name retain)
uv run --locked atsr-score --score-sor "$limb" --stage gate --pair "$full" --binding "$(dirname "$(dirname "$tb")")/private.json"
uv run --locked atsr-score --score-sor "$retain" --stage gate --pair "$full" --binding "$(dirname "$(dirname "$ta")")/private.json"
```

不带 `--pair` 可单独复核一个封存，输出 `single`。2.3 A1 也可用自己的票据独立生成 `full`。跨用途复用时由当前比较的对照方案发起，`--pair` 指向已封存的 `full`。先验两侧全部成员，再按 P0 批次、PAD 封存、分组和逐成员内容核对。按视频号与标注帧数值升序核定组内位置。完整封存可有额外组，主请求的任一组缺件都会阻断，恢复后仅需重新评分。

| 子实验 | 预测参数 | 使用的证据与无证据时的决定 |
|---|---|---|
| 2.2 B 对照 | `limb` | G2/F1，仅四肢。无证据时写回 |
| 两项共同方案 | `full` | G2/F3，补充头肩，无证据时按 F1 写回 |
| 2.3 A1 对照 | `retain` | G2/F3，补充头肩，无证据时按 F2 保留输入 |

封存的 `method` 记录共同的 O-FB 候选算法。`version.scheme`、`version.rule` 与逐件 `scheme` 指明写回方案。三者保留同一份完整结构证据，`has_evidence` 表示该方案实际采用的证据范围。有限零分有证据。只有单侧减少量严格大于冻结阈值 0.18359375 才通过有证据的判定。无有效候选时不写回。

`branch`、`decision` 按报警行保存，`accepted` 和 `changed` 按 20 帧全窗保存。固定决定后一次生成 `after_offsets`，仅当欧氏距离大于 10⁻⁶ 像素才记实际修改。下游按已验封的组与成员取用 Xoff、`observed` 和 `occupied`，保留原槽位，不恢复缺失。评分明细的 `full_id` 绑定成员、公开 PAD 及逐点结果，可核对复用或独立生成的一致性。

`report.rounds` 和 `clips.json` 可回查各轮分母、候选及位置。D8 分列新增证据、由写回转拒和实际避免的未扰动点修改，D9 列无证据数及直接写回实际修改的未扰动点数。`restoration` 以全部人工偏移数为分母，分别以转拒处 G 之和及无证据处 G 之和的相反数还原完整方案减对照的误差差。C0 仅一次，无偏移误差。SEC 以全部有效候选为分母，UMR 以全窗未扰动点为分母。百分数的差值均用百分点。`figure_D6b` 保留每轮 SEC、配对差值及有效轮汇总。空分母在该轮列明原因，单轮标准差为空。

D8 条件行的 `rejected` 统计全部转拒，含未扰动点。`avoided` 仅统计实际避免修改的未扰动点。`rejected_offsets` 仅统计新增拒绝的人工偏移候选，等于 `rejected_offset_categories` 中有益、误差近似不变、有害三类点次之和。C4、C5、C6 各自按轮核对后累计，同一位置跨轮分别计数。C0 的三类和总数均为零，NMEoff 仍无定义。未舍入的 G 及其位置见逐片段 `affected`。

## 2.3 A2 冻结阈值核验

仅使用同一已登记验证集的 C0 一份与 C3、C4、C5 各三轮。以下 `prior` 指向完整的 P2-check 验证基线。合成验证将 `scope` 设为 `synthetic-Verify`。准备入口可按旧协议查询子集，只有十组齐全的 2.3 A2 票据能生成阈值封存。

```sh
cat > "$dir/a2.yaml" <<YAML
schema: atsr.sor.verify.v1
mode: Verify
scope: registered-Verify
split: validation
purpose: "2.3A2"
conditions: [C0, C3, C4, C5]
pad_run: "$prior"
YAML
ticket=$(uv run --locked atsr-inputs --prepare-sor --experiment "$dir/a2.yaml")
base=$(dirname "$(dirname "$ticket")")
run=$(uv run --locked atsr-predict --sor "$ticket" --method sweep --run-name a2)
uv run --locked atsr-score --score-sor "$run" --stage sweep --binding "$base/private.json"
```

每个片段共用同一份 O-FB 候选及骨长证据。六行按冻结阈值的 0、0.5、1、1.5、2 倍及独立全写 G0 排列。前五行按 G2/F3、后备 F1 严格大于阈值判定。零档仍拒绝有证据的零分和负分。各档的 `decision` 与 `branch` 按报警行保存，`accepted`、`changed`、`after_offsets` 保留全窗。原观测和占用掩码共用。高档接受集合允许与低档相等。

复评只需最后一条命令。在输出目录中按 `clips.json` 的令牌和摘要查 `errors/<token>.npz`，`idx` 为帧、槽位、关节，`slots` 为原槽位，`scale` 为参考躯干尺度，`errors` 六行对应各方案全部人工偏移点的归一化误差。`report.rounds` 保留未扰动点、人工偏移点、有效候选、接受和修改计数、误差和及各轮指标。`D7_1` 按有效轮等权计算，单次不报标准差。`figure_D7` 将 G0 单列，冻结值标在 1 倍。C0 只列 UMR。用途限核验，不按误差结果重选阈值。

## 2.3 B 全部写回与完整 SCG

本节仅运行合成 Verify。复用同一 P0 批次上 P2 的完整 PAD-G 和前文单独封存的 C7。只请求 C7 时省去 `pad_run`，只请求其余条件时省去 `c7_run`。可用 `draws` 选择偏移轮次。C0 始终只计一次。

```sh
cat > "$dir/b.yaml" <<YAML
schema: atsr.sor.verify.v1
mode: Verify
scope: synthetic-Verify
split: test
purpose: "2.3B"
conditions: [C0, C3, C4, C5, C6, C7]
pad_run: "$prior"
c7_run: "$c7"
YAML
ticket=$(uv run --locked atsr-inputs --prepare-sor --experiment "$dir/b.yaml")
base=$(dirname "$(dirname "$ticket")")
run=$(uv run --locked atsr-predict --sor "$ticket" --method writeback --run-name comparison)
uv run --locked atsr-score --score-sor "$run" --stage writeback --binding "$base/private.json"
uv run --locked atsr-score --score-sor "$run" --stage writeback --binding "$base/private.json" --pair "$full_d8" "$full_d9"
```

最后一条命令另核 D8、D9 的完整方案，可仅提供其中一个。全部预测通过验封后才接入私有材料。按 B 请求的 C0、C4–C6 组核对批次、封存、数值排序和完整成员。任一对应组缺项均拒绝联合评分，保留独立评分能力。`reused_members` 按提供的封存顺序计数。对每个成员核对完整方案的候选、决定、坐标与掩码摘要 `full_id`，再比对有效和接受数、未扰动点修改位置、误差和及分母。

后续按匿名组及 `position` 定位 `predictions.json` 的成员，验封后按 `token` 取 NPZ。两方案共用 `idx`、`candidate_xy` 与证据。完整 SCG 保留 `has_evidence`、`decision`、`branch` 和全窗 `accepted`、`changed`、`after_offsets`。G0 对所有 `available` 为真的候选写回，三项全窗数组带 `all_` 前缀。两者沿用原 `observed`、`occupied` 和公开 PAD 槽位，均停在偏移修复。N 为有证据的有效候选数，K 为其中完整 SCG 接受数，M 为无证据的有效候选数，三项均覆盖未扰动点与人工偏移点。

- `D10a` 和 `rounds` 分别给出条件汇总和逐轮明细。UMR 的分母覆盖全窗未扰动点。两方案分别在实际移动超过 10⁻⁶ 像素的未扰动点内按 (n−1)p 线性插值求 P50、P95，再对有定义的轮等权汇总。零修改时距离留空，分母非空时 UMR 为零。单轮无样本标准差。每轮按视频和标注帧去重。`modified_point_occurrences` 为跨轮修改点次，`modified_clip_occurrences` 为各轮去重后相加的片段次，`distinct_clips` 为跨轮并集的片段数。
- `D10b` 的 `umr` 为完整方案减全部写回的百分点差，`nmeoff` 为同方向偏移误差差，`all_input` 和 `full_input` 分别为两方案减受扰输入。C0 只有 UMR 可比。`H7a.lower_umr_vs_all_and_lower_nmeoff_vs_input` 统计同轮内完整方案相对全部写回减少未扰动点修改、且相对受扰输入降低偏移误差的次数。`vs_all_` 各项的两个指标均相对全部写回。
- `clips.json` 中 `methods` 逐例给出未扰动点修改距离和原位置，`points` 在全部人工偏移点上记录原槽位、关节、帧、报警行号、无证据直接写回标记、实际 G 和三个误差。`state_order` 给出九态优先级。每一终态的残余误差和除以本轮全部偏移数，九项相加还原完整方案 NMEoff。总残差为零时保留零贡献，距离占比留空。被拒绝点按未舍入 G 求和再除以全部偏移数，还原完整方案减全部写回的差。C3–C7 按轮留存，`figure_D7_1` 仅给 C5 和 C6 的作图数据。

选择 `conditions: [C0, C7]` 且指定 `draws: [1]` 时，准备入口先核对整个请求，C0 单次且不带轮次，C7 只取第一轮。只请求 C0 时不可指定轮次。C7 使用 `--sor-c7` 返回的运行目录。

修正前在 8852040 已封存的合法 B 结果可只读核验。兼容检查限定于这次改动前后的两份输入准备源码摘要。完整预测版本的其他字段、原权限、逐件文件和按配置重建的组仍需全部一致。旧准备尚未预测的请求及原先失败的组合须在新目录从准备开始。上游 P0、PAD-G、候选计算及门控算法保持不变。

## 实验 2.3 C　按组匹配完整 SCG 的写回数（V12）

本项只用合成 Verify。先按上节取得 2.3 B 的完整决定封存。下例的 `run` 是 `--method writeback` 返回的目录，需覆盖请求的全部条件和轮次。准备入口会核验整个 B 封存和登记，再按完整组授权。C 不会重跑检测、生成候选或重新定阈。

```sh
cat > "$dir/c.yaml" <<YAML
schema: atsr.sor.verify.v1
mode: Verify
scope: synthetic-Verify
split: test
purpose: "2.3C"
conditions: [C0, C3, C4, C5, C6, C7]
writeback_run: "$run"
YAML
ticket_c=$(uv run --locked atsr-inputs --prepare-sor --experiment "$dir/c.yaml")
base_c=$(dirname "$(dirname "$ticket_c")")
forward=$(uv run --locked atsr-predict --sor "$ticket_c" --method topk --run-name forward)
reverse=$(uv run --locked atsr-predict --sor "$ticket_c" --method topk --run-name reverse --reverse-members --block-size 31)
for prediction in "$forward" "$reverse"; do
  uv run --locked atsr-score --score-sor "$prediction" --stage topk --binding "$base_c/private.json"
done
```

同一用途下，原有的 `pad_run` 配置只核验 PAD 交接。选前 K 必须使用 `writeback_run`，两种来源不能混填。

可单取组，例如 `conditions: [C0, C7]` 配 `draws: [1]`。C0 只出现一次，轮次与种子均为空。预测按匿名组内位置核对全部成员，分块大小和读取顺序只影响汇集过程。每次预测使用新运行名。独立复评分可只重复最后一条评分命令，保留原 B 目录、P0 登记、C 的准备与封存。

每组对应一个条件和一次扰动轮次。N 覆盖有结构证据的全部有效候选，包括未扰动点。K 取 B 完整 SCG 接受其中的数量。将这 N 个候选按 PAD 原始分数降序排列，同分按视频号、标注帧号、原槽位、窗口帧、关节编号数值升序。前两项由准备端编码为组内位置，验封后重新核对。无证据的 M 个有效候选固定写回。两方案都接受 K+M 个位置，实际改动数分别按坐标距离严格大于 10⁻⁶ 像素计算，可少于接受数。

- 各成员的 `rank` 与 B 报警行对齐。有证据的候选从 1 起排名，0 同时用于无证据候选和不可用行，区分时查 B 的 `available`。输出另存 `decision`、`accepted`、`changed`、`after_offsets` 和观测、槽位掩码。
- 评分先用 B 掩码、证据与 PAD 原分数独立复算全部名次及逐点坐标，验封通过后再关联私有登记。`verification.json` 的 `report.rounds` 记录组内成员数、N、K、M、排序摘要、接受数及两种方案的实际改动数。`clips.json` 的 `full_id` 可与 B 的逐片段明细核对。`fallback` 列出无证据固定写回的报警行，`full_rows` 与 `topk_rows` 均为从 0 开始的行号。
- 本入口只核验按 PAD 排序的方案和 B 的配对预算。随机方案期望及后续研究指标另行处理。

## 实验 2.3 C　等量写回与均匀随机选择的精确期望（V13–14）

从上节的前 K 方案运行目录独立评分。命令中的 `forward` 也可换成已验封的 `reverse`。无需指定 B 配对目录或事先运行 V12 评分。评分会先重验 C 及其绑定的 B 全部封存，再关联 P0 私有登记、原始观测与人工扰动。

```sh
report=$(uv run --locked atsr-score --score-sor "$forward" --stage matched \
  --binding "$base_c/private.json" --output-root "$dir/matched")
echo "$report"
```

复用历史封存时指定新的 `--output-root`，结果存入该目录的 `Verify/scores/<ID>/`。省略时沿用当前准备目录下的 `scores/<ID>/`。每次评分新建目录。旧的 `--stage topk` 仍可独立使用。两种评分均不重跑预测。

### 逐点与逐轮回查

`verification.json` 的 `details` 指向 `clips.json`。每段保留 B、C 及 P0 的成员身份。以令牌和从 0 开始的报警行号 `alarm_index` 连接有效候选 `candidates` 和全部人工偏移 `offsets`。位置 `key` 依次为原槽位、关节、窗口帧。`candidates.modified` 表示该候选若写回，坐标是否实际改变。与 `full` 或 `topk` 的接受标记相交可得相应方案的实际修改点。`poffsel` 给出三个方案共同评价的报警行号，含接受和拒绝的有证据、可评价的人工偏移候选。`offsets.quality` 用候选的误差减少量分类，`offsets.state` 记录完整方案的处理终态。两者用途不同。

`report.rounds` 按条件与轮次记录 N、K、M 和各方案分子分母。每轮的 `fixed` 只写回无证据的有效候选，`all` 写回全部有效候选。对有固定分母的指标，均匀无放回抽取 K 项的期望等于固定项加上 K/N 乘以全写与固定项之差。N 为零时只保留固定项。计算使用位置贡献，不生成随机骨架、选择索引或种子。三种方法键为 `random`、`topk`、`full`，分别代表均匀随机选择的数学期望、按 PAD 分数选择、完整 SCG。

| 字段 | 对应内容与统计单位 |
|---|---|
| `D10c` | 逐条件累计 K、K+M（`accepted`）和全体有效候选的实际修改点次。UMR 用全窗未扰动点作分母，NMEoff 覆盖全部偏移。 |
| `D10d` | 完整 SCG 减各对照的逐轮配对差再汇总。UMR 差用百分点，NMEoff 差保留原单位。 |
| `D10e` | 有益、有害候选数 B、H 及写回的有益数 b、拒绝的有害数 r 按轮累计。两项比例分别在 B、H 非零的轮次等权计算，含无选择空间的轮次。 |
| `figure_D7_2` | 子图 a 和 b 分别使用表 D10(e) 的有益保留率与有害拒绝率。`series` 为原表统计，`eligible_draws` 与 `eligible_delta_pp` 单列可判断轮次及配对差。 |
| `H7b` | `random` 与 `topk` 分开。各项 `single` 还须满足 0 < K < N。`joint` 只用两项共同可判断轮次，重新计算两个百分点差均值。 |

零分母的比例为 `null`，原因见逐轮 `undefined`。近似不变、无证据、不可评价、未生成候选和漏检单列。C0 仅有总体修改统计。各项 `n`、`draws` 对应实际有效轮次。`sd` 为至少两轮时的样本标准差，随机组按各轮期望计算。方向用有理数判断，分数见 `exact` 和 `mean_exact`。共同轮次不足两轮时 `both_means_higher` 为 `null`。至少两轮且两个共同轮均值严格大于零时该字段才为真。另以 `both_positive / n` 报告同一轮两项都提高的次数与共同轮数。合成数据仅用于程序核验。

## V15　只读复评与下游交接

[工单 #70](https://github.com/uu-yaya/AT-SR/issues/70) 覆盖基础报警和上述各项 `--stage`。独立复评只运行 `atsr-score`。先核对每个预测封存、版本、匿名成员和公开数组，随后核对准备登记、实际引用的 P0 稀疏清单与绑定。验封时按已有参考帧和坐标核对候选的浮点运算顺序，按同一组有效骨段核对证据。全程不重新检测、选点、生成候选或写回。

### 在新目录复评

以下以 2.3 A2 为例。将 `A2_RUN` 设为已有的 `…/Verify/<ID>/runs/<运行名>` 绝对路径，将 `REVIEW_ROOT` 设为独立可写目录。移动预测时应保留对应准备目录中的公开票据、数组、私有绑定、权限、封存登记和运行文件。复制时保留原运行名。原配置中指向的上游登记仍须可核验。

```sh
base=$(dirname "$(dirname "$A2_RUN")")
first=$(uv run --locked atsr-score --score-sor "$A2_RUN" --stage sweep \
  --binding "$base/private.json" --output-root "$REVIEW_ROOT")
uv run --locked atsr-score --score-sor "$A2_RUN" --stage sweep \
  --binding "$base/private.json" --output-root "$REVIEW_ROOT" --compare-score "$first"
```

- 每次复评另建 `Verify/scores/<ID>/`。成功回执为 `verification.json`，对应登记为 `Verify/score-seals/<ID>.ref`。省略 `--output-root` 时沿用准备目录中的 `scores` 和 `score-seals`。保留原预测或旧回执只读时，应指定新输出根目录。
- `--compare-score` 对照已登记回执及同目录的 `clips.json`，A2 还逐件核对 `errors/<token>.npz` 及其完整名单。保留相同的阶段、方法及配对参数。验封后只在封存定位字段中忽略 `runs` 上层目录，包括 B 引用的对照和 C 引用的 B。保留运行名、摘要、真实配置、来源、成员、端点、轮次和统计的检查。核对成功后 `compared_sha256` 指向原回执摘要。
- 旧评分缺少登记时，另传 `--score-sha256 "$RECORDED_SHA256"`，值须取自先前独立保存的索引。没有可信摘要时只重算并另存，不能用待验文件现算摘要证明自身正确。旧评分缺少分层版本记录时，仍按当前代码从已验封预测完整复算。
- 补充 C7 的实现只绑定使用这条来源的封存。前 K 选择独立绑定准备和预测，复用时每次核对上游 B。评分代码变化不会单独触发重做选择。只读兼容范围见[版本对照](../../utils/experiment/scoring/sor_legacy.py)，逐一核对原版本及对应现行版本的完整摘要。旧版 B 另须满足既有准备版本和写回权限检查。兼容关系不为旧票据签发新预测。

### 失效与恢复

| 首个差异 | 受影响范围及恢复 |
| --- | --- |
| 公开成员、原始输入、条件、配置或稀疏登记不符 | 暂停引用该来源的步骤。按原始登记恢复缺件并重新核验。输入发生有效变化时从准备开始另建版本。 |
| 候选、骨段、阈值、写回或排序不符 | 停用该封存及依赖它的分支。恢复原件后复评。无法恢复时从通过核验的上一级另行封存。仅排序损坏时可保留 B。 |
| 评分私有真值或配对错位 | 阻断对应评价。恢复同版绑定和真值后单独复评，预测端不取用真值。 |
| 评分版本、报告、明细或 A2 误差文件不符 | 旧评分不可复用。核对失败回执中的首差，恢复后重做比对，或从通过核验的预测独立复评。 |

### 只读获取偏移校正骨架

输入准备侧可从实验 2.3 B 完整 SCG 封存取出尚未恢复缺失的骨架。以下读取已登记的 Verify 工程样例。仅将返回的匿名窗口交给下游，私有绑定留在准备端。

```python
from pathlib import Path
from utils.experiment.inputs.sor_handoff import read_xoff

for window in read_xoff(Path(writeback_run)):
    assert window.xoff.shape == (*window.observed.shape, 2)
    assert not (window.changed & ~window.accepted).any()
```

读取首个窗口前核验整批成员与来源。按 `group`、`position`、`token` 回查匿名成员，`full_id` 与 B 的完整写回明细一致。`anchor`、`source_frames` 和 `persons` 保留标注帧、20 帧映射与原槽位。`occupied` 记录槽位占用，`observed` 界定输入已有观测。`accepted` 记录接受写回，`changed` 仅记录实际移动超过 10⁻⁶ 像素的位置。两种掩码分别读取。此处只校验交接，不调用 OFMR。

## V16　统一版本总验收

在同一干净提交上执行 [#71](https://github.com/uu-yaya/AT-SR/issues/71)。先依仓库说明准备上游源码和锁定环境。离线复验要求本地依赖已齐。保留实际提交号、命令、版本、配置和输入摘要，按阶段另存输出路径、状态、首差和恢复结果。不要覆写旧登记。

```sh
git rev-parse HEAD
git status --short
uv sync --locked --offline
uv run --locked --offline python -m unittest discover -v -s tests -t . -p 'test_sor*.py'
uv run --locked --offline python -m unittest discover -v
```

### 核对分母和来源

1. 运行页首独立计划。测试计划按 C0 一份、C3–C7 各三轮共 16 份，用已登记 JSON 名册核对每份 1,337 段，共 21,392 条身份。只查计划和清单，不读取真实测试数组或预测。
2. 真实验证只接续 2.3 A2。将 `prior` 设为 P2 验证封存 `d2full`，按 A2 小节依次准备、封存和评分，核对每份 773 段，共 10 份、7,730 条。取评分来源中的 PAD 摘要与下方 `direct` 对照。六种写回决定共用一套输入。复评分和重复运行不累加成员数。
3. 1.3 A 的独立基线是五档扫描对应的 `D3full`。其 C0、C3、C4 共七份，须与上述十份中的 5,411 条逐一匹配。C5 三轮另有 2,319 条。A2 的直接依赖是整份 `d2full`。共同轨迹与第三档报警相同，只能证明七份内容可复用，不能由此推断曾直接引用 `D3full` 或仅计算了 C5。
4. 将 `D2_RUN`、`D3_RUN`、`D3_SWEEP3` 分别设为上述两份验证预测目录和 1.3 A 第三档决定目录的绝对路径。使用封存原有顺序索引报警，按条件、轮次、视频和锚帧配对。下面的脚本先验封，再校验匿名成员、逐件摘要、帧映射和严格超阈结果。使用默认 Python 断言模式。

```sh
uv run --locked --offline python - "$D2_RUN" "$D3_RUN" "$D3_SWEEP3" <<'PY'
"""验证集 P2-check 与 1.3 A 共用轨迹核验。仅打开已登记的验证集封存。"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from utils.experiment.inputs.build import fingerprint
from utils.experiment.pad_contract import arrays, checked_bytes, checked_json, checked_ref, detector
from utils.experiment.predict.pad_decisions import source
from utils.experiment.scoring.pad import unseal

if not __debug__:
    raise RuntimeError("Enable assertions")

def baseline(run, purpose, conditions):
    base = run.parents[1]
    origin, _, rows = source(run)
    prepared, _, preds = unseal(run, base / "private.json", {})
    cfg = prepared["config"]
    assert cfg["split"] == "validation" and cfg["scope"] == "registered-Verify"
    assert cfg["purpose"] == purpose and set(cfg["conditions"]) == set(conditions)
    assert preds == rows
    by_key, tokens = {}, set()
    for pos, (m, r) in enumerate(zip(prepared["members"], rows, strict=True)):
        label = m["condition"], m["draw"]
        key = (*label, m["video"], m["anchor"])
        assert m["split"] == "validation" and (m["seed"] is None) == (label[0] == "C0")
        assert m["token"] == r["token"] and r["token"] not in tokens and key not in by_key
        tokens.add(r["token"])
        by_key[key] = (pos, m, r)
    wanted = {(c, d): 773 for c in conditions for d in ([None] if c == "C0" else [1, 2, 3])}
    assert Counter(k[:2] for k in by_key) == wanted
    return origin, prepared["batch"], by_key

d2, d3, decision = map(Path, sys.argv[1:])
a, batch, all_rows = baseline(d2, "P2-check", ("C0", "C3", "C4", "C5"))
b, other, common = baseline(d3, "1.3A", ("C0", "C3", "C4"))
assert batch == other and set(common) == {k for k in all_rows if k[0] != "C5"}
assert decision.parent == d3.parents[1] / "decisions"
ref = checked_ref(decision.parents[1] / "decision_seals" / (decision.name + ".ref"))
doc = checked_json(decision / "decision.json", ref)
assert doc["mode"] == "Verify" and doc["ok"] and doc["origin"] == b
assert doc["entry"] == "atsr-predict" and doc["name"] == decision.name
assert doc["actual"] == doc["expected"] == len(common)
p = doc["policy"]
threshold = detector("B")["parameters"]["threshold"]
assert p["threshold"] == p["full_threshold"] == threshold and p["peak"] is True
assert doc["rule"] == p["rule"] == "sweep-3" and p["status"] == "verified"
assert p["scope"] == "registered-Verify" and p["alpha"] == p["preset"] == 0.005
sealed = arrays(decision / "alarm.npz", doc["sha256"])["alarm"]
assert sealed.dtype == bool and len(sealed) == len(common)
counts = Counter()
index = []
for k in sorted(common):
    i, m, row = common[k]
    _, other_m, other_row = all_rows[k]
    assert (m, row) == (other_m, other_row), k
    name = row["token"] + ".npz"
    z = arrays(d3 / name, row["sha256"])
    # 另一份须以相同摘要通过文件校验。两份完全相同才可共用。
    checked_bytes(d2 / name, row["sha256"])
    assert z["token"].item() == row["token"] and z["restricted_id"].item() == m["restricted_id"]
    assert np.array_equal(z["frames"], np.arange(2, 18))
    assert np.array_equal(z["source_frames"], k[-1] + np.arange(-10, 10))
    expected = z["peak"] & (z["score"] > threshold)
    assert np.array_equal(expected, z["alarm"]) and np.array_equal(sealed[i], expected), k
    counts[k[:2]] += int(expected.sum())
    index.append([k, m["input_id"], m["observable_id"], row["token"], row["sha256"]])
assert sum(counts.values()) == doc["alarms"]
print(json.dumps(dict(direct=a, compared=b, decision=ref, threshold=threshold,
    members=len(all_rows), same=len(common), c5=len(all_rows)-len(common),
    same_id=fingerprint(index), alarms=doc["alarms"],
    by_group=[[c, d, n] for (c,d),n in counts.items()]), indent=2))
PY
```

### 复核合成矩阵和故障恢复

另开空目录，使用同一合成 P0 登记。将 `prior` 重新设为合成测试 C0、C3–C6 的完整 PAD-G 封存，按 2.2 A 的专用入口另备 C7。按本页各节准备票据并分别封存。2.3 C 读取 B 的完整决定。每次验封后再从成员明细和评价侧输入按组复算。合成验证 A2 另用验证划分的夹具。

| 核验范围 | 独立复算与拦截依据 |
| --- | --- |
| V01–02 | 对齐 P0 身份、匿名组和组内数字顺序。更换同数成员、用途或来源应失败。 |
| V03–05 | D5、D6 及图 D5 按实际参考帧、跨度、回退状态和各自误差分母复算。对 C5 端点、C6 回退各取首次非空轮，复算最靠近差值中位数的样本。并列按视频、片段、槽位、关节、帧排序，再核对两侧参考与轨迹。 |
| V06–08 | 逐骨段核对前后偏差与冻结运算顺序。由有益、有害候选逐对核对 D7、密度数据和图 D6(a)，同分贡献一半，缺类时保留空值。 |
| V09–11 | 从决定、实际位移和未扰动掩码还原 D8、D9、D10(a/b)、分组附表与图 D6(b)、D7、D7-1。核对跨用途完整决定、九态、轮内片段去重、距离分位数和逐轮统计。 |
| V12–14 | 在完整组上重排前 K，核对正逆序、分块、同分与退化组。由逐点类别和采纳概率复算 D10(c–e) 与图 D7-2。随机方案只取精确期望。分别核对原表有效轮和两指标共同轮。 |
| V15–16 | 用独立保存的摘要按 V15 在新目录复评。对隔离副本分别移走一侧封存或实际引用的绑定、等量替换成员、调换输出明细。要求报告首差并停止受影响比较。恢复同版原件后只重跑受影响阶段，再核原摘要及完整成员。 |

逐轮保留分子、分母、未舍入值和状态。分母为正且无事件时记零，分母为零时记无定义并记录原因。未执行项另列，不能填零。工程输出与图源仅供复核，不据此判定研究假设。

### P4 交接范围

| 交接项 | 可核验内容 | 使用边界 |
| --- | --- | --- |
| 批次与协议 | 核对 P0 批次、实际清单绑定、完整 PAD-G、冻结版本及 2.3 B 登记。按条件和轮次取交集。 | C5、C6、C7 的合成窗口可验证接口。缺组或真实下游运行须另行准备。 |
| 身份与时间 | 用上节 `read_xoff` 验封，按 `group / position / token` 逐件核对 `full_id`、原槽位与锚帧前 10 至后 9 帧。 | 私有映射留在准备端。下游只接匿名窗口。 |
| 坐标与观测 | 取完整 SCG 的 `xoff`、`observed`、`occupied` 和 `accepted`，另保留 `changed`。 | 已接受的极小位移可没有实际改动。缺失仍由观测掩码表示。P3 只验交接，OFMR、RMFM 与识别均未执行。 |

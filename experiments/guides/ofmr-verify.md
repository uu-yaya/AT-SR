# P4 工程核验 · 缺口、端点与特征分量

本页覆盖 [P4 规格](https://github.com/uu-yaya/AT-SR/issues/72) 中的上游交接、恢复封存、表 D11–D14、表 57、消融输入交接与单窗检查。仓库根目录运行 `uv sync --locked` 后，三个命令可在不同进程调用。定量检查入口仅处理已登记的合成 Verify，可从完整 SOR 继续封存 M-A 或 M-B 的最终骨架。单窗检查使用冻结的缺失恢复与特征构建函数，不启动识别器。

## 查询范围

```sh
dir=$(mktemp -d)
cat > "$dir/plan.yaml" <<'YAML'
schema: atsr.ofmr.plan.v1
adapter: volleyball_hrnet
mode: Verify
YAML
.venv/bin/atsr-inputs --prepare-ofmr --experiment "$dir/plan.yaml"
```

查询依据[表 29 的版本矩阵](../../config/volleyball/p0-batches.yaml)，输出的 `plan.requests` 按条件和轮次排列。3.1 共 15 份，3.2 共 10 份，C2、C6 各重合三轮，去重共 19 份。每份计划包含 1,337 个片段，共 25,403 条。与 2.3 重合的 10 份为 C0、C5、C6、C7。其余 9 份为 C1、C2、C14。上述计数仅说明计划。验证集 C14 另列在 `special`，三轮各 773 个片段，计入定量的份数为零。计划查询不会执行该专项。

## 准备、封存、复核

从[已独立回放的 P0 批次](research-inputs.md)取得合成批次回执及独立记录的文件摘要。以下示例使用已设置的绝对路径 `batch_receipt` 与对应的 `batch_sha256`。按需在 YAML 加入选择项。

```sh
cat > "$dir/verify.yaml" <<YAML
schema: atsr.ofmr.verify.v1
adapter: volleyball_hrnet
mode: Verify
scope: synthetic-Verify
split: test
batch_receipt: "$batch_receipt"
batch_sha256: "$batch_sha256"
YAML
ticket=$(.venv/bin/atsr-inputs --prepare-ofmr --experiment "$dir/verify.yaml")
run=$(.venv/bin/atsr-predict --ofmr "$ticket" --run-name complete)
binding="$(dirname "$(dirname "$ticket")")/private.json"
.venv/bin/atsr-score --score-ofmr "$run" --binding "$binding" --output-root "$dir/review"
```

- 两种 YAML 都可指定 `experiments: ["3.1"]`、`conditions: [C2, C6]` 或 `draws: [1, 3]`。条件须属于请求的实验，缺省按实验并集展开。C0 单次，轮次和种子为空。单取 C0 时省略 `draws`。合取时轮次仅限制受扰条件。
- 若已有同一 P0 批次的 [2.3 B 完整写回](sor-verify.md)，在 verify.yaml 指定 `writeback_run` 为该次 `runs/<名称>` 的绝对路径。准备端通过 `read_xoff` 检查整批，再按各匿名成员的标识投影请求交集。旧件损坏、批次不同、无交集或用途不符时停止。未提供旧件或请求还包含旧件未覆盖的组时，只为未复用的成员从观测生成 PAD-G 与完整 SOR。
- 在 YAML 同目录的 `workdir/ofmr/Verify/<ID>` 中，`public` 保存匿名票据和窗口。每组成员按视频与标注帧的数字顺序排列，保留原槽位、源帧和同件球轨迹。`prepared.json` 绑定票据、私有登记和实现版本。预测读取本次登记，核实冻结配置和 216 节点图，再在单件读取限制内逐件计算。`private.json` 仅供准备和复核。读取约束依赖 Python 审计事件。
- `runs/<名称>/predictions_frozen.json` 绑定公开成员清单、输出文件和版本。每次预测使用新名称。复评分只需重复最后一条命令。评分端先验封全部公开成员，再重查私有绑定、当前 P0 登记、选中的稀疏清单及实际用到的旧件。它不重做检测、候选构造或写回决策。复核成功后 `verification.json` 中 `plan.expected_records` 是计划，顶层 `expected`、`actual` 和 `reused` 分别是本次请求、实核和复用的成员数。
- 若读取失败，查看本次目录的 `failure-*.json` 和当前成员。恢复可信的原登记或对应文件后可另开复核目录重试。预测未封存时换运行名，准备失败时重新准备。版本或用途变动需要重新核对来源和准备，不改旧件摘要。

## 分别封存 M-A 和 M-B

以下命令承接上文的完整上游。也可将 `run` 和 `binding` 指向此前已登记的同版完整 SOR 运行目录及对应私有文件，并将 `dir` 设为新的工作目录。准备端重新核对登记，把原样输入、Xoff、接受掩码、PAD 记录、槽位、帧映射及球轨迹投影到本次匿名窗口。两方案只改变端点坐标的读取来源。

```sh
window=$(.venv/bin/atsr-inputs --prepare-recovery "$run" --binding "$binding" --output-root "$dir")
private="$(dirname "$(dirname "$window")")/private.json"
b=$(.venv/bin/atsr-predict --recover-ofmr "$window" --method M-B --run-name complete)
.venv/bin/atsr-score --score-recovery "$b" --binding "$private" --output-root "$dir/check-b"
```

3.2 单跑时在上游 YAML 指定 `experiments: ["3.2"]`，到此可取得 C0、C2、C6、C14 的完整恢复输出。3.1 单跑时指定 `experiments: ["3.1"]`，还需执行下方两行。两实验合跑时 M-A 只处理 3.1 组，M-B 处理两者并集，C2、C6 同轮各保留一份 B。单跑与合跑按 `token` 核对 `group`、`window_id` 及 `methods.M-B.result_id`。

```sh
a=$(.venv/bin/atsr-predict --recover-ofmr "$window" --method M-A --run-name original)
.venv/bin/atsr-score --score-recovery "$a" "$b" --binding "$private" --output-root "$dir/pair"
```

恢复票据位于 `workdir/recovery/Verify/<ID>/public`。每个运行目录的 `predictions.json` 按匿名组及成员顺序登记 NPZ 文件与内容摘要。逐件读取前先复核相应封存。文件中的 `idx` 依次为单窗批内序号、窗口帧、槽位下标和关节。用同一匿名窗口的 `source_frames` 和 `persons` 回查原帧、原槽。连续缺口 `gap` 含首尾。两侧 `endpoints`、`endpoint_xy`、`weights` 依次为帧号、读数和权重。`filled` 与 `temporary` 来自临时填补。`reason` 的 0、1、3、4 分别表示成功、无端点、整条轨迹有非有限值及插值非有限。`written` 对应逐缺失点决定，`write` 为全窗掩码。最终骨架、有效掩码和剩余缺失分别读取 `coordinates`、`post_valid`、`M_remain`。

复评分只重复评分命令。先验封所有请求的方案，逐件核实端点、权重、写回原因、坐标及终态掩码，再重查上游与评价登记。`verification.json` 的 `actual` 和 `paired` 是成员并集数及配对数。`rounds` 保留分子、分母和同轮核对结果。GFR 的分母是全部人工缺失点，UMR 的分母是全窗未扰动观测，NMEoff 使用全部人工偏移点。比例按 0–1 保存。空分母对应 `null`，没有成功填补的人工缺失点时填补误差无定义。配对遇到同数异位时查看失败回执中的 `current` 和 `differences`，禁止截成共同成功子集。仅 A 的封存故障时可按上方第一段单验 B。公共上游损坏时须先恢复可信原件。

## 3.1 同轮复评 D11

```sh
.venv/bin/atsr-score --score-recovery "$a" "$b" --binding "$private" --d11 --output-root "$dir/d11"
```

M-A 和 M-B 必须同票据。合跑时先验封所有提交的成员，再只取本实验的组。回执的 `sealed` 记验封并集，`actual` 记参与本次统计的片段次。按 `members[].token` 查公开窗口和两套结果，`points[].index` 对应同一成员的恢复轨迹行。点表只列人工缺失，含未填补者。两方案成功填补掩码须逐点一致。

- D11(a) 的 `nme_a`、`nme_b` 各按该方案填补且参考尺度严格为正有限的点计算。`delta` 取共同可评价点的 B 减 A。按原槽比对原始参考复算尺度与 P0 登记尺度，保留低于 5 像素的正值。双方均无效时只排除该点误差。两侧不一致时查看 `conflicts`，保留计数与占比，暂停相关误差、分类与判据。
- D11(b) 的 `modified` 计至少使用一处实际修改端点的共同填补点，`share` 除以全部共同填补点，含无效尺度。两侧改动抵消也计入。`changed` 另计填补坐标实际改变。两项改动均以欧氏距离严格超过 10⁻⁶ 像素为准。`local_delta` 与 `classes` 只看前述使用已修改端点且可评价的点。归一化误差差值在闭区间 [−10⁻⁶, 10⁻⁶] 内记为近似不变。
- `D11` 按条件累计点次，各指标按自身有效轮等权汇总。H8 只看 C7、C5、C6 各自的 D11(a) 未舍入差值均值。`lower`、`equal`、`higher`、`undefined` 分别表示降低、持平、增大、无法判断。C1、C2 不给 H8 判断。合成方向仅供核验计算。

## 从上游单独复核 D12

使用包含 3.1 复合条件的完整 SOR 封存和它的上游绑定。该命令不读取 M-A、M-B 的预测或填补误差。

```sh
.venv/bin/atsr-score --score-ofmr "$run" --binding "$binding" --d12 --output-root "$dir/d12"
```

`D12` 依次列请求的 C7、C5、C6。每轮按片段、原槽位、帧和关节去重。`members[].missing` 包含全部人工缺失位置，含无端点和未成功填补者。`offset_indices` 指向该片段 P0 偏移清单中的零基序号，与 `endpoints[].index` 对应。`endpoints[].links` 反向指向本片段的 `missing` 行。`frame` 为原帧，`t`、`left` 和 `right` 为窗口帧。接受但坐标未实际改变的端点归入检出未修改。检出率、修改率和修复前后两项 NME 使用同一批端点。点数按轮累加，比例与 NME 按各自有效轮等权汇总。零端点轮仍保留计数及无定义原因。

C5、C6 从同轮已封存 PAD 记录按 1.4 B 的实际临时填补定义重建 `pad_endpoints`。这一步不要求 C4 或已有 D4 表格。`comparison` 的 `shared`、`pad_only`、`d12_only` 在片段内保留偏移序号，逐轮汇总时记录点数，`pad_n` 和 `d12_n` 分别保留两个分母。C7 不做该比较。

## 3.2 单独运行与复评分

以下只需已验封 M-B 和对应恢复私有登记。单跑需准备 3.2 票据，合跑可直接用两实验并集的 M-B。两种情况均无需 M-A、D11、D12 或既有评分。

```sh
.venv/bin/atsr-score --score-recovery "$b" --binding "$private" --d13a --output-root "$dir/d13a"
features=$(.venv/bin/atsr-inputs --prepare-rmfm "$b" --binding "$private" --output-root "$dir")
feature_binding="$(dirname "$(dirname "$features")")/private.json"
pair=$(.venv/bin/atsr-predict --rmfm "$features" --run-name paired)
.venv/bin/atsr-score --score-rmfm "$pair" --binding "$feature_binding" --output-root "$dir/d13b"
```

D13(a) 与 D13(b) 可分别复评。前者只重复首行，后者只重复末行。`D13a` 中 `remaining` 含原生和人工剩余缺失，`artificial_remaining` 单列人工部分。轮内去重片段后，以实际片段数为分母。跨轮累计点次，涉及片段数与占比按轮等权汇总。C0 仅一次，轮次与种子均为空。

`workdir/rmfm/Verify/<ID>/public` 保存匿名终态和原球轨迹。每个成员保留原样 Xrep，另按掩码转换模型坐标。球轨迹保留原文件类型，构建时使用双精度。每个 `runs/<名称>/<token>.npz` 含模型坐标 `human`、有限非零占位转零掩码 `converted` 和同源双精度 `pre`、`post`。用 `members[].features` 的 `sha256` 和 `result` 分别核对公开输入及封存文件。`utils.experiment.scoring.rmfm_stage.unseal` 在公开验封阶段核对身份和张量，`rebind` 再核私有来源。D13(b) 独立复评不调用预测、构建或屏蔽函数。

- D13(b) 的 `rounds[].groups` 先以路、通道、帧、节点去重，记录八组的有定义、依赖、实际变化数和依赖占比。每路先合计两组分子分母。跨轮按分量次求和、占比按有效轮等权汇总。无剩余缺失仍核对全部有定义分量。C2、C6 通过 `pairs` 核对同一片段、轮次、缺失清单和观测。两者端点可用性与写回相同时再核对剩余掩码及依赖。
- `members[].audit` 中 `dependent_bits` 和 `remaining_bits` 分别为 [4,4,20,216] 与 [20,12,17] 的布尔掩码，按 C 顺序展平，低位优先打包后编码为 Base64。逐分量追溯使用下方 `trace`。表 57 分别记录非依赖、依赖角度与依赖像素的检查结果。`nonfinite` 按前、后、并集列实际索引。前值非有限时仍可检查依赖项的后值。异常分量保留依赖计数，排除变化。失败回执保留 `faults`、逐项检查和独立通过的条件，先恢复对应可信封存再复评。若上游完整而构建有误，使用新运行名重新封存。

## 从同一对特征复算 D14 与图 19(b)

只需上节的特征运行目录 `pair` 和对应 `feature_binding`，无需已有 D13 回执。以下三项评分各自生成新的 `verification.json`，可单独重放。

```sh
d14=$(.venv/bin/atsr-score --score-rmfm "$pair" --binding "$feature_binding" --d14 --output-root "$dir/d14")
```

先检查全部匿名成员与表 57，再核对 M-B 及 P0 登记。评分阶段只构建扰动前原始观测的双精度 Fclean。Fpre、Fpost 始终来自同一封存。原生剩余缺失可使特征被屏蔽。评价还要求该分量依赖至少一个未恢复人工缺失点，所需原始人体与球坐标有效且三个读数都有限。只检查实际使用的球帧。屏蔽前后数值相同的可评价分量仍计入。

- 按 `members[].bias` 查阅可评价掩码 `eligible_bits` 和未恢复人工缺失掩码 `artificial_remaining_bits`，分别沿用表 57 的两种掩码布局。由 `reference_id` 核对参照张量。片段内的 `groups` 记录每组共同分量数和两项绝对误差和。
- `bias_rounds` 先在同一轮合计各片段的分子与分母，分别计算 MAE，再取开启减关闭。D14 累计分量次，各均值及差值按各自有效轮等权汇总。`delta.draws` 给出有效轮次。单轮不报标准差，空分母用 null 和原因表示。骨方向角为弧度，其余为像素。
- `D14` 对请求的 C14 固定列八组。C2、C6 各有任意组可评价才单独追加八组，全空时保存在 `D14_notes`。未请求的条件标为 `not_requested`。C0 仅计 D13。`H9` 分别记录相对位置、骨向量的方向与 `common_draws`，交集为空时不能解释为同轮改善。
- 图 19(b) 从本次已请求、已核验的 C14 轮次选例。`figure19b.candidates` 按轮次、视频、标注帧排序。首例的 `selected.point` 依次是原槽位、关节、窗口帧。相对位置、相邻帧关节差分、相邻帧骨向量差分优先，缺组按表 13 补齐。组内按节点、起始帧、通道取首项。每个 `components` 项保留依赖及坐标、窗口帧 `window_frames`、真实帧 `source_frames`、三态读数与两次绝对误差。未找到案例时检查 `reason`。

## 表 62(b) 消融输入交接

恢复分支需含 C5 或 C6 的同源 M-A、M-B，特征分支需含 C14。两条命令彼此独立。可只提供对应实验单跑的封存，也可以使用两个实验合跑的封存。命令仅复核局部处理，不加载识别器。

```sh
skeleton=$(.venv/bin/atsr-score --score-recovery "$a" "$b" --binding "$private" --p6 --output-root "$dir/p6-ofmr")
feature=$(.venv/bin/atsr-score --score-rmfm "$pair" --binding "$feature_binding" --p6 --output-root "$dir/p6-rmfm")
```

1. w/o OFMR 使用 M-A，完整方法使用 M-B。由 `seals[方案].run` 与 `members[].p6.file` 定位每份 NPZ，通过 `methods[方案].result` 查文件摘要，通过 `p6.tensors` 查 `coordinates`、`write`、`post_valid` 和 `M_remain`。在同一运行的上两级目录下，`public/<token>.npz` 提供显式缺失、槽位与球。索引顺序为窗口帧、槽位下标、关节，按 `source_frames` 与 `persons` 回到原位置。
2. 两方案比较全窗显式缺失，包含原生缺失。填补状态不同或共同填补坐标欧氏距离严格大于 10⁻⁶ 像素的位置进入 `affected`。两份封存的填补掩码不一致时，前置验封会记录差异并暂停交接。按轮读取 `rounds[].local_tokens`，同一片段只计一次。D11(b) 使用已修改端点的计数不参与这项计算。
3. w/o RMFM 取 `pre`，完整方法取 `post`。按 C14 成员的 `p6.file` 在 `run` 读取同一 NPZ，文件摘要见 `features.result`。对应公开件含 `xrep`、`valid`、`remaining`、`occupied` 与 `ball`，摘要见 `features.sha256`。两侧分别保留原始 float64 和转为 float32 后的张量类型、形状与内容摘要。逐态检查有限性，在各精度的已存值上比较绝对差是否严格大于 10⁻⁶。非有限值保留索引并阻止放行。
4. 成员的 `p6.only_float64`、`p6.only_float32` 是分量差集，`crossings` 给出两种精度的四个读数。顶层 `p6.rounds` 保存按片段去重后的双向差集。即使片段集合一致，分量集合也可能不同。`local_tokens` 取 float32 的变化片段。后续 P6 须单独读取实际送入模型的四路特征，再逐轮核对片段集合。当前 `model_input` 为 `not_run`。

出现摘要、版本、登记或成员差异时先检查失败回执及对应的源文件。恢复同版可信原件后仅重放相应评分命令。若上游输出本身需要修正，应另建运行并重新封存。故障轮不可视作空分母删除。

## V15 从封存独立复评分

已有运行可在新进程直接复评。沿用上文的绝对路径，`run` 与 `binding` 指向完整偏移校正，`a`、`b` 与 `private` 指向恢复封存，`pair` 与 `feature_binding` 指向成对特征。只复评 3.1 时运行前三条评分命令。只复评 3.2 时运行后四条。每一条都从自己的封存与有效上游登记开始，不依赖旧评分文件。

```sh
fresh=$(mktemp -d)
.venv/bin/atsr-score --score-recovery "$b" "$a" --d11 --binding "$private" --output-root "$fresh/d11"
.venv/bin/atsr-score --score-ofmr "$run" --d12 --binding "$binding" --output-root "$fresh/d12"
.venv/bin/atsr-score --score-recovery "$a" "$b" --p6 --binding "$private" --output-root "$fresh/skeleton"
.venv/bin/atsr-score --score-recovery "$b" --d13a --binding "$private" --output-root "$fresh/d13a"
.venv/bin/atsr-score --score-rmfm "$pair" --binding "$feature_binding" --output-root "$fresh/d13b"
.venv/bin/atsr-score --score-rmfm "$pair" --d14 --binding "$feature_binding" --output-root "$fresh/d14"
.venv/bin/atsr-score --score-rmfm "$pair" --p6 --binding "$feature_binding" --output-root "$fresh/features"
```

没有旧封存时，在已按 [仓库说明](../../README.md) 备妥本地依赖的干净工作树运行下列检查。测试用临时合成数据完成登记和封存。进入复评后，`no_predictions` 禁用准备和预测入口、检测、候选构造、写回、缺失恢复及成对特征生成。允许独立核对端点与已存坐标，以及按评分协议构建 Fclean。

```sh
uv run --locked python -m unittest -v tests.test_ofmr_replay tests.test_ofmr_verify tests.test_ofmr_recovery tests.test_rmfm_stage
```

`test_scoring_only_recovery_after_withdrawal` 用一个片段、首轮和无轮次的 C0，分别检查 D11、D12、D13(a)、D13(b)、D14、骨架和特征消融入口。依次撤销夹具内的 M-A 封存登记和 P0 批次登记，每次只撤销一项。恢复登记、清空配置和图缓存后逆序复评，对照逐件记录、汇总、图 19(b) 案例与交接索引。合跑与单跑比较时按同一条件、轮次和成员对照，不能将两次复核的成员相加。

评分先验封，随后回到对应的 P0 登记，核对内外层用途、成员、遮挡清单、抽取轮次和实际人工缺失位置。C14 另核对整组重抽记录。预测端不读取评分绑定。失败时命令退出 2，查看输出路径中的 `error` 和可用的 `current`、`conflicts` 或 `faults`，保留原件与失败回执。恢复可信同版来源后换新输出目录重试，禁止重签损坏文件。

| 首处异常 | 暂停范围 | 仍可核对 |
| --- | --- | --- |
| P0 登记撤销、用途或轮次不符 | 依赖该登记的评分和交接 | 独立登记且已验封的其他请求 |
| 仅 M-A 缺件、换件或端点不符 | D11 及骨架消融 | 上游 D12、单独 M-B 和完好的 3.2 分支 |
| D11 两侧参考尺度不一致 | 涉及条件的归一化误差、变化分类及 H8 | 端点修改计数、比例与其余无冲突条件 |
| 特征摘要不符 | 该对特征的评分和交接，须先恢复可信文件 | M-B 的 D13(a) 及上游 |
| 表 57 局部分量无法核验 | 该条件的对应结果与交接，整份复评不签发成功 | 失败回执中的依赖计数、非有限索引与通过检查的其他条件 |

只有验封、来源及计算均通过后，空分母才可记为无定义。正分母下分子为零保留 0。故障轮不能作为合法空轮删去。交接仅定位局部处理结果，实际模型输入仍待 P6 核对。

## 单列验证集 C14 专项

将 `validation_batch` 设为含专项的已登记 P0 验证批次回执 JSON 的绝对路径。该入口只读，不能用于合成定量批次。

```sh
.venv/bin/atsr-score --check-recovery-c14 "$validation_batch" --output-root "$dir/validation"
```

核对验证划分、专项独立协议、生成登记、唯一有效专项与按视频、标注帧、轮次排列的完整清单。每轮 773 个片段，三轮 2,319 条，计入定量的份数为 0。回查每次整组重抽，只统计最终抽中的组合。零新增组合保留，空槽不入池。逐件检查遮挡、PAD 跳过、无端点轨迹、OFMR 决定和屏蔽依赖。遇到错版、缺件或顺序异常，恢复同版可信登记后另建回执。专项不替代合成检查。

## 单窗算例与冻结实现对照

以下调用用于另做单窗对照。重复评分已有恢复封存时只用上面的 `atsr-score`。

对已核验的同一成员，按 `verification.json` 的 `members` 取 `token`，分别用 `utils.experiment.pad_contract.arrays` 按 `sha256` 和 `result` 加载 `public/<token>.npz` 与 `runs/<名称>/<token>.npz`。下例的 `data` 和 `result` 是这两个已验数组字典。

```python
from utils.experiment.ofmr_contract import recovery_args
from utils.experiment.predict.ofmr import recover, compare_recovery
from utils.experiment.predict.rmfm import features
from utils.experiment.scoring.rmfm import audit, trace

z, xoff, accepted = recovery_args(data, result)
a = recover(z, xoff, accepted, "M-A")
b = recover(z, xoff, accepted, "M-B")
paired = compare_recovery(a, b)
f = features(b["coordinates"], b["post_valid"], b["M_remain"],
             z["occupied"], data["ball"])
table57 = audit(f["pre"], f["post"], f["remaining"], f["occupied"])
ball_motion = trace("M", 2, 0, 17)
```

`data["xy"]` 保留原样 Xin，`result["pad_raw"]` 是检测时的观测投影。`converted` 记录被置零的有限非零占位。`sor_accepted` 和 `sor_changed` 分别表示接受与实际改动。以接受掩码在原样输入上还原 `xoff`，未接受位置保持原值。PAD 的 16 个中心对应窗口帧 2–17，`alarm` 已映射到全窗。缺侧端点帧为 −1、权重为零、坐标无定义。两侧均使用修改端点时，填补坐标变化可能相互抵消。

单独复核 3.2 可只调用 M-B。Fpre 和 Fpost 保持 float64，J、V、B、M 顺序固定。表 57 的异常索引依次为路、通道、起始帧、节点，均从零开始。V 和 M 的末两帧结构零单列，排除整窗空槽。球节点的两帧骨向量差分依赖对应两帧的球与本槽右腕，隔帧时不取中间帧。表 57 检查覆盖全部有定义分量。偏差能否评价还取决于原始观测及所需球帧的有效性。

```sh
.venv/bin/python -m unittest -v tests.test_ofmr_verify tests.test_ofmr tests.test_ofmr_recovery tests.test_ofmr_endpoints tests.test_ofmr_fill tests.test_ofmr_remaining tests.test_rmfm tests.test_rmfm_stage tests.test_rmfm_bias tests.test_ofmr_handoff
```

## V16 总验收与下游交接

在同一提交和锁定环境下运行以下两条命令。第一条从一个临时合成片段生成 19 份输入，打乱轮次的请求顺序。两阶段分别封存恢复结果和成对特征后，测试禁用预测，逐条关联表格、骨架索引、特征索引和图 19(b) 案例。第二条覆盖前序实验及其余边界用例。此处不需要真实测试数组。

```sh
uv run --locked python -m unittest -v tests.test_ofmr_replay.Replay.test_complete_matrix_handoffs
uv run --locked python -m unittest discover -v
```

总验收另按上文的三个入口生成独立运行记录。在每个运行目录外保留命令、提交、环境、配置、输入与回执摘要，按条件和轮次核对计划与实得。分开记录以下三种覆盖。

| 来源 | 检查范围 | 可计入的结果 |
| --- | --- | --- |
| 合成 Verify | 3.1 的 15 份与 3.2 的 10 份，共用 C2、C6 各三轮。用实际片段数核定各轮分母 | 整体合成批次共 19 份。单跑、逆序及再次复评只作对照，不能累计 |
| 验证集 C14 专项 | 只读专项入口复核 8 个视频，每轮 773 个片段，三轮 2,319 条 | 单列专项，定量份数为 0 |
| 真实测试计划和清单 | 只核对已登记的 JSON 名册。每份 16 个视频、1,337 个片段，逐件核对来源、条件、种子及轮次 | 计划 25,403 条。与 2.3 计划重合 10 份，其余 9 份。实际预测和评分均待测 |

下表给出从记录复核的顺序。每一项先核对全部成员，再检查有效轮次。空分母须保留原因。单个有效轮只报单值，多轮用各轮未舍入值等权求均值与样本标准差。配对差的标准差直接由轮差计算。

| 用例 | 复查依据 |
| --- | --- |
| V01–02 | 核对 P0 批次、条件与轮次，按匿名 token 对照原槽位、真实帧、球与输入摘要，检查禁读私有记录 |
| V03–04 | 从原观测复查端点及写回，逐点比较 W、最终有效和剩余缺失掩码。相同填补率不能排除位置错配 |
| V05–07 | 从 D11 的逐点记录区分端点修改、坐标变化及误差分类，核对共同分母、参考尺度和三类累计数 |
| V08 | D12 以片段、原槽位、帧和关节去重端点，另按关联缺失点去重，再与 1.4 B 的实际临时端点对照 |
| V09–10 | D13(a) 核对原生及人工剩余点、去重片段和重抽记录。区分保留原值的骨架与模型用坐标 |
| V11–12 | D13(b) 与表 57 按图连接和实际读取的起止帧逐标量复查依赖、变化、有限性和屏蔽值 |
| V13 | D14 从成员的误差和与共同分量数复算轮差。保留数值不变的可评价项，核对两组各自及共同的有效轮 |
| V14 | 核对两套消融索引与原始封存的逐件关系、两种精度的分量差集与片段集合 |
| V15–16 | 冷启动复评、局部故障、恢复及前序回归。保留失败记录，并用新目录独立复核恢复结果 |

**交给 P6** 时附上两份 `--p6` 回执、上游封存版本及其位置。对同一 token，核对 D11 与骨架交接的两侧 `methods`、D13(a) 与 D11 重合成员的 M-B、D13(b) 与 D14 及特征交接的 `features` 摘要。只交接输入索引，`model_input` 仍为 `not_run`。

**交给 P7** 时附上 D14 回执与同版特征封存。核对 `figure19b.candidates` 的顺序，再由 `selected.token` 找回 `members[].bias.candidate`，逐项检查所选缺失点、依赖、三态读数和两次绝对误差。合成案例只验证选例规则。

# 群体活动识别与消融的合成核验

本页覆盖 P6 的 #98–113，仅运行合成 Verify。分别核对调度、P5 合成准入、四路实际入网值与复评分、表 59–60 配对与状态、表 62 四项消融及视频级聚类自助法。调度探针和十维选模 Probe 各有独立用途。未加载真实片段、活动标注或历史检查点，未执行训练、真实测试预测或正式区间估计。

## 环境与入口

按 [MP-GCN 集成说明](../../models/mpgcn/INTEGRATION.md) 核对作者源码和离线缓存，在仓库根目录的同一 Bash 会话执行。每次启动创建新的输出目录，各命令返回回执路径。失败时查看本次 `failure.json`。只在本次合成登记中传递路径和摘要，不从待验副本替换原摘要。

```bash
set -eu
uv sync --locked --offline
export PATH="$PWD/.venv/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
out="$(mktemp -d)"
echo "$out"
recognition_field() {
    python -IB -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"
}
recognition_initial_digest() {
    python -IB -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"
}
```

## V01–02　请求、成员和复用

[合成名册与矩阵](../../config/volleyball/recognition-verify.yaml) 使用数值升序的视频号和标注帧。每份有 1,337 个片段，轮次为 1–3。C0 只有一份对应方法的预测，轮次和扰动种子均为空。其 Unrepaired 引用 Clean-Ref。合成计划按轮次分配输入身份，不生成扰动。每个成员都能从 `plan.json` 的 `members` 与 `pieces` 还原划分、视频号、标注帧、方法、条件、轮次六项键。`ordered` 指定预测份顺序，`references` 列各请求需要的份。原始参照跨条件共用。

| 请求 | 从空目录开始的份数 | 内容 |
| --- | ---: | --- |
| `4.4` | 72 | 表 58 六种方案及其各自条件 |
| `62` | 36 | 表 62(a)(b) 的 24 份消融、12 份完整 |
| `18b` | 19 | C5、C6 两侧各六份及七份原始与受扰参照 |
| `4.5` | 43 | 表 62 加上图 18(b) 所需的 Clean-Ref 一份与 C5、C6 Unrepaired 六份 |
| `all` | 99 | 两节共用 16 份，全部 132,363 条键 |
| `intervals` | 48 | 表 59(b) 四项及表 62(a) 八项所需并集 |

单项示例有 `59a/C0`、`59b/C5/Miss-Only`、`62/C5/ITRC`、`18b/C6`、`C0/Naive-Rep`、`C1/Mask-Only`、`C4-C13` 及 `AT-SR:C14`。也可按 `59a`、`59b`、`60`、`17`、`18a` 查询。省略 `--request` 默认全矩阵，重复指定表示取并集。先核对计划中缺件、可复用和受阻各项，再运行探针。

```bash
recognition_schedule() {
    atsr-predict --recognition-probe "$(recognition_field "$1" plan)" \
        --plan-sha256 "$(recognition_field "$1" plan_sha256)" --output-root "$out"
}
a="$(atsr-inputs --recognition-plan --request 4.4 --output-root "$out")"
one="$(recognition_schedule "$a")"
b="$(atsr-inputs --recognition-plan --request 4.5 \
    --previous "$(recognition_field "$one" index)" \
    --previous-sha256 "$(recognition_field "$one" index_sha256)" --output-root "$out")"
two="$(recognition_schedule "$b")"
index="$(recognition_field "$two" index)"
index_pin="$(recognition_field "$two" index_sha256)"
rev="$(atsr-inputs --recognition-plan --request 4.5 --request 4.4 \
    --previous "$index" --previous-sha256 "$index_pin" --output-root "$out")"
hit="$(recognition_schedule "$rev")"
recognition_field "$one" counts
recognition_field "$two" counts
recognition_field "$hit" counts
```

首节新增 72 份，后节只补 24 份消融和 C14 三份完整。反向从空目录开始依次新增 43、56 份。联合内容完整后重复请求新增零份。`index.json` 承接前一批并逐份引用，未请求的条目不计入本轮已核验数。`calls.json` 逐次列出实际合成调用及按序匿名成员，探针一份调用一次。核对各份摘要、次序、身份和全部八个分量，复用和评分不调用前向。`--recheck` 仅复验完整批次，独立调用单列。遇到缺件或损坏，先用原索引和独立摘要重新查询，查看 `blocked`、`affected` 与 `can_continue`。仅对可再现的探针输出给预测命令加 `--rebuild`，与原摘要一致才登记新件。原索引失效、版本变动或内容不符时停止复用，另开合成批次。原件始终保留。

## V03　受控核对选模与只读交接

本节与上述预测矩阵独立。使用 [P5 合成入口](mpgcn-verify.md) 创建一个新的 `first50` 示例。受控端在初次接收复核与冻结回执时登记摘要。下面的 `pins` 文件是本地演练的独立保管位置，复验须沿用原值。不可对待验身份文件或模型现场求摘要充当核准依据。

```bash
sample="$(atsr-inputs --mpgcn-synthetic --output-root "$out")"
binding="$(recognition_field "$sample" binding)"
issued="$(atsr-predict --mpgcn-series "$(recognition_field "$sample" public)" \
    --scenario first50 --output-root "$out")"
series="$(recognition_field "$issued" series)"
sid="$(recognition_field "$issued" series_sha256)"
roster="$(atsr-inputs --recognition-lineage "$series" --series-sha256 "$sid" --output-root "$out")"
scored="$(atsr-score --score-mpgcn-series "$series" --series-sha256 "$sid" \
    --binding "$binding" --output-root "$out")"
ledger="$(recognition_field "$scored" ledger)"
lid="$(recognition_field "$scored" ledger_sha256)"
review="$(atsr-score --review-mpgcn "$ledger" --ledger-sha256 "$lid" \
    --series "$series" --series-sha256 "$sid" --binding "$binding" --output-root "$out")"
rid="$(recognition_initial_digest "$review")"
frozen="$(atsr-score --freeze-mpgcn "$review" --review-sha256 "$rid" \
    --ledger "$ledger" --ledger-sha256 "$lid" --series "$series" \
    --series-sha256 "$sid" --binding "$binding" --output-root "$out")"
identity="$(recognition_field "$frozen" identity)"
lineage="$(recognition_field "$roster" lineage)"
umask 077
printf '%s %s %s\n' "$(recognition_initial_digest "$frozen")" \
    "$(recognition_field "$frozen" identity_sha256)" \
    "$(recognition_field "$roster" lineage_sha256)" > "$out/pins"
chmod 400 "$out/pins"
read -r fid identity_pin lineage_pin < "$out/pins"
gate="$(atsr-score --admit-recognition "$frozen" --freeze-sha256 "$fid" \
    --identity-sha256 "$identity_pin" --lineage "$lineage" --lineage-sha256 "$lineage_pin" \
    --series "$series" --review "$review" --ledger "$ledger" \
    --binding "$binding" --output-root "$out")"
recognition_field "$gate" epoch
atsr-predict --recognition-model "$identity" --identity-sha256 "$identity_pin" --output-root "$out"
```

训练名册 31 个视频共 2,720 个合成键，验证名册 8 个视频共 773 个键。逐轮关联到同一验证名册。先验封全部 65 轮预测与状态，再关联合成标签，逐件复算 50,245 个判对指示。按整数判对数第一次达到最大值的轮次核对冻结、模型参数及缓冲、图、特征与类别顺序。该例选第 50 轮。同轮次历史替身、换序、缺轮、混合运行、错误用途、来源和命令不符、身份或模型仍有写权限均拒绝。冻结回执须保留在初次登记位置。只在受控核验成功后交接只读 `identity.json`、`model.json` 及受控端发给接收方的 `identity_pin`。不用私有名册、标签、账本和复核回执调用预测。两个准入命令加 `--require-formal` 都应在读取前拒绝，不能由合成结果放行正式推理。

## V03–04、V12　直识别的合成前向与复评分

沿用上节首次签发的 `gate`、`identity` 和受控端保留的 `identity_pin`。在受控端取得准入回执的首次摘要，下列命令只在初次登记时执行。复评始终用初次留存的摘要。禁止对待验副本重新求摘要作为批准依据。`--prepare-recognition` 核对合成准入及只读身份。#95 的十维 Probe 仅用于核对选模来源。实际前向用相同配置、固定初始化、未经训练的含球 MP-GCN，单线程 CPU 评估，关闭梯度。它不能用于估计识别性能或放行 Formal。

```bash
recognition_initial_digest "$gate" > "$out/admission.pin"
chmod 400 "$out/admission.pin"
read -r gate_pin < "$out/admission.pin"

recognition_direct() {
    local dir prep grant gid pred sealed seal_pin private report
    dir="$out/$1"
    mkdir "$dir"
    prep="$(atsr-inputs --prepare-recognition "$gate" --admission-sha256 "$gate_pin" \
        --identity "$identity" --identity-sha256 "$identity_pin" \
        --method "$2" --variant "$3" --output-root "$dir")"
    grant="$(recognition_field "$prep" grant)"
    gid="$(recognition_field "$prep" grant_sha256)"
    private="$(recognition_field "$prep" binding)"
    pred="$(atsr-predict --blind-recognition "$grant" --grant-sha256 "$gid" \
        --output-root "$dir")"
    sealed="$(recognition_field "$pred" seal)"
    seal_pin="$(recognition_field "$pred" seal_sha256)"
    printf '%s\n' "$prep" "$pred" "$sealed" "$private" "$gid" "$seal_pin" > "$dir/control"
    chmod 400 "$dir/control"
    report="$(atsr-score --score-recognition "$sealed" --seal-sha256 "$seal_pin" \
        --grant-sha256 "$gid" --binding "$private" --output-root "$dir")"
    recognition_field "$report" report_sha256 > "$dir/scoring.pin"
    chmod 400 "$dir/scoring.pin"
    recognition_field "$report" report
}

recognition_direct clean Clean-Ref base
recognition_direct raw Unrepaired base
recognition_direct relabel Unrepaired labels
recognition_direct replace Unrepaired truth
```

每次从独立空目录启动。四组共享 21 个合成片段键，按视频号、标注帧数值升序取首视频 16 个及次视频 5 个，两个视频存在同号帧。每组实际调用网络两次，末批复制末件补足 11 项，封存只保留 21 项。该夹具单独验证接口，不计入 99 份调度探针，也不代表完整扰动条件或轮次。

- `clean` 直接处理合成原始骨架。`raw` 在一个原生缺口之外增加一处人工缺失。`relabel` 仅切换活动标签，`replace` 在两个缺失位置之间交换原生与人工来源。三份 Unrepaired 的公开票据、入网值、八类原始得分和预测应逐项相同，受控绑定各自独立。不同来源假设只用于检验隔离。
- 预测命令只接收 `grant.json` 和独立摘要。登记引用 `public/ticket.json`、`public/windows.npz`，并以摘要绑定上游准入和含随机标识的私有评价材料。预测不传 `binding.json`、选模账本、标签、缺失来源或其他方案预测。公开票据按顺序绑定匿名身份、20 帧人体观测、12 个原槽位、原球轨迹、模型和协议。
- 初始化只读经核对的源码与配置。批次编排和数值计算禁止文件读取。Python 审计覆盖本进程和普通工作线程，禁止访问其他缓存、启动子进程及调用受限调试接口。此检查的范围限于 Python 审计事件，不提供操作系统级隔离。
- 每批调用前、实际入网前钩子和调用后检查评估状态、梯度、参数与缓冲的对象身份、版本计数和内容。按 J/V/B/M 顺序保存实际 `float32` 张量，单片段形状为 `4 × 4 × 20 × 216 × 1`。每槽 17 个关节及一个球节点。无效非零占位保留在原窗口，入网时按掩码置零。合成原球 41 帧全部核对，其中第 10–29 项按零基索引对齐人体窗口。
- `seal.json` 登记模型状态、上游摘要、批次、类别顺序和逐件结果。与同目录 `windows.npz` 和 `forward.npz` 一起保留。评分先复核原始摘要、版本、全部匿名成员、实际输入和得分，按原窗口逐分量复算特征。全部通过才打开私有绑定，按身份关联逆序记录。`scored.json` 的 `correct` 根据实际预测判定。`competitor` 为得分最高的非真实类，并列取类别序在前者。`margin` 为真实类得分减去该竞争类得分。最高分并列时，分差为零也须按预测类别判对错。

### 只读重放与异常恢复

从已登记的三文件副本复评，可在新进程运行。另需保留原私有绑定及首次登记的 `control`、`scoring.pin`，不能混用三份 Unrepaired 的绑定。下面的 `out` 指向上述首次运行目录。

```bash
control="$out/raw/control"
sealed="$(sed -n '3p' "$control")"
private="$(sed -n '4p' "$control")"
gid="$(sed -n '5p' "$control")"
seal_pin="$(sed -n '6p' "$control")"
copy="$(python -IB -c 'import tempfile,os; print(os.path.realpath(tempfile.mkdtemp()))')"
cp "$sealed" "$(dirname "$sealed")/windows.npz" "$(dirname "$sealed")/forward.npz" "$copy/"
replayed="$(atsr-score --score-recognition "$copy/seal.json" --seal-sha256 "$seal_pin" \
    --grant-sha256 "$gid" --binding "$private" --output-root "$copy")"
recognition_field "$replayed" forward_calls
recognition_field "$replayed" report_sha256
test "$(recognition_field "$replayed" forward_calls)" = 0
test "$(recognition_field "$replayed" report_sha256)" = "$(cat "$out/raw/scoring.pin")"
uv run --locked --offline python -B -m unittest -v tests.test_recognition_blind
```

同版复评新增前向次数应为零，评分报告摘要应与首次评分一致。测试还覆盖真实类得分 2.1、2.6 对竞争类 3.0 的两次误判，分差分别为 −0.9、−0.4。缺件、错球、错序、越权读取、模型中途漂移或配错绑定时停止该份及其依赖，其他独立份可继续。先保留失败回执，再从受控原件恢复同版文件并以首次摘要复验。缺少可信原件则重新登记受影响的输入或预测，旧件保留。只改评分代码时直接复评同版合格封存。当前直识别夹具不包含候选写回、恢复、消融和正式冻结模型。


## V05、V11　表 59(a) 的三种实际处理路径

沿用前两节受控端首次留存的 `gate`、`gate_pin`、`identity`、`identity_pin` 和 `out`。只验合成数据。P5 十维 Probe 用于验明选模来源，V01 的调度分数不进入表格。实际前向沿用 V03–04 的含球作者网络、固定初始化、CPU 单线程、只读参数与缓冲和评估模式。该模型未训练。即使全部预测落入同一类，也要保留零差和八个原始分量。差值的正负方向另用有非零翻转的手算样例核对。

```bash
prep59="$(atsr-inputs --prepare-59a "$gate" --admission-sha256 "$gate_pin" \
    --identity "$identity" --identity-sha256 "$identity_pin" --output-root "$out")"
grant59="$(recognition_field "$prep59" grant)"
gid59="$(recognition_field "$prep59" grant_sha256)"
private59="$(recognition_field "$prep59" binding)"
pred59="$(atsr-predict --predict-59a "$grant59" --grant-sha256 "$gid59" \
    --output-root "$out")"
seal59="$(recognition_field "$pred59" seal)"
pin59="$(recognition_field "$pred59" seal_sha256)"
printf '%s\n' "$gid59" "$pin59" > "$out/table59a.pins"
chmod 400 "$out/table59a.pins"
score59="$(atsr-score --score-59a "$seal59" --seal-sha256 "$pin59" \
    --grant-sha256 "$gid59" --binding "$private59" --output-root "$out")"
recognition_field "$score59" report
recognition_field "$score59" report_sha256 > "$out/table59a.report-pin"
chmod 400 "$out/table59a.report-pin"
```

### 核对输入及调用

- 受控端按[合成配置](../../config/volleyball/recognition-59a.json)和[合成权重](../../config/volleyball/recognition-59a-weights.json)调用 P0 缺失、选点与方向规则。四个原始模板覆盖异常、平稳、无端点和空槽。16 个合成视频内按视频号和标注帧数值排序，序号从零起，除以四取余得到模板号。用成员标注帧减 100 平移模板的人体、球帧号。模板只抽一次供同轮同模板成员共享。三轮共 12 组 C4/C13 模板配对，展开为 4,011 个片段轮次引用。不能据此声称完成了 4,011 次独立随机抽样。
- 完整表有 1 份 Clean-Ref、24 份 Unrepaired 和 25 份 AT-SR，每份绑定 1,337 个匿名成员，共 66,850 条。C0 的轮次与种子为空，受扰列按成员引用原始判定。`ticket.jobs` 用份名摘要索引，`ticket.members` 与 `assignment` 同序，`jobs` 各自绑定四个输入标识及来源摘要。按方法、当前观测内容和抽样依据复用相同计算。`computed`、`reused` 和 `batches` 分别列出新增、命中和实际调用，末批补齐不计成员。逻辑份数、实际输入量和调用次数分列。
- 预测仅接收受控授权及公开输入。Python 审计覆盖编排、读取、计算及写件，写件只开放当前目标，不能读标签、参照或其他方法缓存。这是进程内工程检查。Clean-Ref 与 Unrepaired 直接由当前观测和球构图。AT-SR 将 PAD-G、O-FB、完整选择性写回、M-B 和 RMFM 与冻结入口逐窗比对，保留无报警、跳过检测、零新增和未填补记录。`seal.json` 的 `cases` 连接同目录的 `<标识>.npz`，其中 `trace_*`、`fill_*`、`dependencies`、`pre`、`post`、`features` 和 `logits` 可分别追查完整路径的逐点状态、双精度特征、实收 float32 张量和八类分数。直接路径只存当前窗口、实收张量和分数。
- 先验封全部预测才读 `binding.json`。按匿名键核实来源、成员和类别。`report.json` 中 `records[份名][匿名键].case` 指向封存条目。`proof.displacements` 可逐点复查 C3–C7 共享选点与方向、1L/2L 和缺失互斥。C4 与 C13 逐片段同轮核对共同池、数量、2L 及两边实际位移，允许位置不同。`proof.template_pairs` 与 `proof.pairs` 分别记录模板数和展开引用数。

### 重建统计、复用与恢复

`metrics` 记录各份的整数判对数、八类分母和混淆矩阵，行为真实类别，列为预测类别。MCA 和 MPCA 按 0–1 保存，缺类时 MPCA 无定义并列出缺类编号。按准备回执的 `conditions` 取 `table59a` 的九行。`rounds` 给出受扰减原始、完整减受扰、完整减原始的配对计数和百分点。识别损失为原始减受扰。每轮按 PF 减 NF 还原净判对数，三轮等权汇总且对逐轮差求样本标准差。单轮标准差为 `null`。`sampling_compare` 的方向是 C4 减 C13。由判对数验证修复后差减受扰差等于两条件的修复收益之差。`abs_*` 的逐轮均值与 `abs_mean_*` 的有符号均值取绝对值分开报告。

```bash
# 同版本重新评分。保留原始摘要与完整封存目录，可换输出目录。
gid59="$(sed -n '1p' "$out/table59a.pins")"
pin59="$(sed -n '2p' "$out/table59a.pins")"
again59="$(atsr-score --score-59a "$seal59" --seal-sha256 "$pin59" \
    --grant-sha256 "$gid59" --binding "$private59" --output-root "$out/replay")"
test "$(recognition_field "$again59" report_sha256)" = "$(cat "$out/table59a.report-pin")"
test "$(recognition_field "$again59" forward_calls)" = 0

# 反序请求已覆盖的两个条件。重新核对同版内容，不能再次前向。
part59="$(atsr-inputs --prepare-59a "$gate" --admission-sha256 "$gate_pin" \
    --identity "$identity" --identity-sha256 "$identity_pin" \
    --condition C13 --condition C4 --output-root "$out")"
hit59="$(atsr-predict --predict-59a "$(recognition_field "$part59" grant)" \
    --grant-sha256 "$(recognition_field "$part59" grant_sha256)" \
    --previous "$seal59" --previous-sha256 "$pin59" --output-root "$out")"
test "$(recognition_field "$hit59" calls)" = 0
uv run --locked --offline python -B -m unittest -v tests.test_recognition_59a
```

仅请求 C13 时不提供权重。加权对照可在准备命令用 `--fixture-weights` 指向另一份具名合成权重，复用时核查 C4 相关份失效、C13 不变。用 `--variant labels` 更换合成标签验证盲化。若摘要、来源、成员或方法不符，先查看 `failure.json`。损坏的已匹配封存不能静默重跑。只用受控原件在独立目录恢复并按原摘要重验。无可信原件时，对受影响条件另行登记，独立条件可按需单取。此入口仅负责表 59(a) 三种路径，其余方法和全矩阵实际前向另验。

## V05–12　对照、逐片段关联与四项消融

沿用上文的合成准入及表 59(a) 变量。在同一 Bash 会话执行。每个 `--request` 都可以单取，传多个编号取并集。下表的份数含该请求必需的对照。不同请求共用同一份预测时只计一次。

| 请求 | 单取份数 | 所需对照及输出 |
| --- | ---: | --- |
| `101` | 50 | 原始、受扰与完整。联合时保留表 60 和图 17 需要的三路预测 |
| `102` | 27 | Naive-Rep 七份、Miss-Only 九份，另含原始和完整。输出 `c0` 及表 59(b) 的相应行 |
| `103` | 18 | C1、C2 中 Mask-Only、Unrepaired 和 AT-SR 各六份。输出 `gaps` 和表 59(b) 的相应行 |
| `105` | 72 | §4.4 全部方法。可独立复评表 59(b)、表 60 及图 17 |
| `106` | 13 | C5、C6 的六对受扰和完整预测，另含原始一份，供图 20 复评 |
| `107` | 24 | w/o ITRC 六份、w/o SCG 九份及完整九份。输出表 62 的五行 |
| `108` | 19 | C5、C6 的 w/o OFMR、完整、受扰和原始，含图 18(a)(b) |
| `109` | 6 | C14 中 w/o RMFM 和完整各三份。输出表 62 的一行和图 19(b) 数据 |
| `110` | 36 | 表 62(a)(b) 全八行，包含 24 份消融与 12 份完整预测 |

```bash
comparison_prepare() {
    atsr-inputs --prepare-comparison "$gate" --admission-sha256 "$gate_pin" \
        --identity "$identity" --identity-sha256 "$identity_pin" \
        "$@" --output-root "$out"
}
joint="$(comparison_prepare --request 105 --request 107 --request 108 --request 109)"
grant="$(recognition_field "$joint" grant)"
gid="$(recognition_field "$joint" grant_sha256)"
private="$(recognition_field "$joint" binding)"
pred="$(atsr-predict --predict-comparison "$grant" --grant-sha256 "$gid" \
    --previous "$seal59" --previous-sha256 "$pin59" --output-root "$out")"
seal="$(recognition_field "$pred" seal)"
pin="$(recognition_field "$pred" seal_sha256)"
printf '%s\n' "$gid" "$pin" > "$out/comparison.pins"
chmod 400 "$out/comparison.pins"
compare_score() {
    atsr-score "$1" "$seal" --seal-sha256 "$(sed -n '2p' "$out/comparison.pins")" \
        --grant-sha256 "$(sed -n '1p' "$out/comparison.pins")" \
        --binding "$private" --output-root "$out"
}
scored="$(compare_score --score-comparison)"
states="$(compare_score --score-states)"
recognition_field "$scored" report
recognition_field "$states" report
test "$(recognition_field "$scored" pieces)" = 99
test "$(recognition_field "$states" rows)" = 24
test "$(recognition_field "$scored" forward_calls)" = 0
test "$(recognition_field "$states" forward_calls)" = 0
```

- 联合请求覆盖 §4.4 的 72 份和 §4.5 另需的 27 份，每份 1,337 条，共 132,363 条成员引用。调度矩阵、实际前向与成员展开各自计数。直接从空目录运行时，删除预测命令的两个 `--previous` 相关参数及对应值。再次请求子集时可用 `"$seal"` 和 `"$pin"` 引用联合版。两种入口都验生成器版本、模型、票据和逐件源。旧版表 59(a) 检查其原始生成器，联合版另核扩展生成器。任一失配均拒绝该次复用。
- `--score-states` 也可直接使用上文的 `seal59`、`pin59`、`gid59` 和 `private59`。按 `table60` 每行的 `codes` 和 `counts` 复核 1,337 个三位状态，位序为原始、受扰、完整。PF 为 101 加 001，NF 为 110 加 010。恢复正确用 101 除以 101 加 100 的和，新增错误用 110 除以 110 加 111 的和。分母为零时保留原因。`figure17` 的原始矩阵只算一次，另两幅对 C5 三轮的逐类比例等权平均，绘制时共用 0%–100% 色标。
- 由 `members[i]`、`roster[i]` 和 `assignment[i]` 确定匿名键、片段和模板。`records[份名][i].case` 指向封存目录中的同名 NPZ。每个条目的输入、模型、八类得分和实际批次都可追溯。标签与人工扰动只在验封后用于评价。`--variant labels` 可单独检验标签变化。复评只读已验封数组，不重跑预测、抽样或修复。
- Naive-Rep 对 C0 也用完整 PAD 和临时检测骨架上的 O0，有效候选一次写回，失败点保留输入。填补缺口时端点取自 Xin。Miss-Only 直接从 Xin 填补，两者最后均执行 RMFM。`c0` 分别按全窗原始观测统计修改率、距离、涉及片段和接受后未改变的点，翻转以 Clean-Ref 为参照。表 59(b) 用完整减对照，`gaps` 另报 Mask-Only 减 Unrepaired。
- 图 19(a) 的 `gaps[条件].rounds[].templates[].pairs` 只纳入原始两帧均有效的相邻对。按受扰状态固定为进入、内部、离开和其他四组，`remaining` 另标修复后仍缺失的位置。索引为零基窗口帧、槽位、关节。末对 18→19 只计位移。`motion` 中 V 和 M 的两种步长均从第 0–17 帧起算，`pair` 是共同可比分量，`hit` 是其中依赖人工缺失者。每组保留数量、平方和、偏差和比例。按 Base64 解码 `indices`，用 `np.unpackbits(..., bitorder="little")` 还原为 `2 × 18 × 216`。步长 1 的 `figure19a` 保留横向分量的窗口起点和节点，含其他可比项。
- `table62[].rounds[].indices` 分列局部变化、实收入网变化、预测类别变化、PF 和 NF 的成员下标。w/o ITRC 改用相邻候选，重算 BLCE、SCG 和下游。结构证据有效时减少量恰为 0.18359375 的候选被拒绝，Naive-Rep 接受。局部变化看候选有效性或共同有效坐标的欧氏距离。w/o SCG 保留完整候选与 BLCE，执行全写后比较 Xoff。两种坐标距离均取严格大于 10⁻⁶ 像素。

### 表 59(b) 与图 18、图 20 的独立重放

下列三个评分入口都只读已有预测。沿用上面的 `seal`、`private` 和首次留存的 `comparison.pins`。完整矩阵的预测可以一次封存，也可以先用 `--request 105` 生成 §4.4，再用 `--previous` 和 `--previous-sha256` 引用这次封存，申请四个编号的并集。第二次只新增 27 份。`computed` 与 `reused` 按不同方法和输入内容计数，同一份的 1,337 个合成片段依 `assignment` 引用四套模板。模型实际前向不含调度探针的分数。冷启动和复用验证的成员不能相加。

```bash
paired="$(compare_score --score-59b)"
local_report="$(compare_score --score-association)"
test "$(recognition_field "$paired" pieces)" = 45
test "$(recognition_field "$local_report" pieces)" = 13
test "$(recognition_field "$paired" forward_calls)" = 0
test "$(recognition_field "$local_report" forward_calls)" = 0
recognition_field "$paired" report
recognition_field "$local_report" report

one="$(atsr-score --score-59b "$seal" --row C5/Miss-Only \
    --seal-sha256 "$(sed -n '2p' "$out/comparison.pins")" \
    --grant-sha256 "$(sed -n '1p' "$out/comparison.pins")" \
    --binding "$private" --output-root "$out/one-row")"
test "$(recognition_field "$one" pieces)" = 6
uv run --locked --offline python -B -m unittest -v tests.test_recognition_59b \
    tests.test_recognition_ofmr tests.test_recognition_association
```

**表 59(b)**　`--score-comparison` 验整份联合封存。`--score-59b` 默认只查主表八行和四个补充比较实际依赖的 45 份。可重复指定 `--row`，每行保留全部轮次和成员。主表键为 `C0/Naive-Rep`、`C1/Mask-Only`、`C2/Mask-Only`、`C5/Miss-Only`、`C5/Naive-Rep`、`C6/Miss-Only`、`C6/Naive-Rep` 和 `C7/Miss-Only`。`auxiliary` 的四个键为 `C0/Naive-Rep-vs-clean`、`C0/AT-SR-vs-clean`、`C1/mask-vs-raw`、`C2/mask-vs-raw`。

- `table59b[].rounds` 中 A 为对照，B 为完整。`left`、`right` 是整数判对数，`a_mca`、`b_mca` 是片段等权比例。`net` 等于 PF 减 NF，`changed` 等于 PF、NF 与 `wrong_to_wrong` 之和。逐轮用 `100 × net / n` 得到 `pp`，取轮均值和样本标准差。C0 单次的标准差为空。`videos` 保留每视频的分母与判对数。C5、C6 四行的 `references` 共有 12 × 1,337 条，绑定视频、标注帧、匿名成员及两侧实际件。C7 的 `offsets` 依模板列出人工偏移点、漏检、无候选、拒绝或接受及相对原始参照的残差。
- 选中件故障时先读本次失败回执同目录的 `blocked.json`。`first`、`errors`、`blocked` 和 `retry_separately` 分列首差、逐件影响、受阻和可单独重试的行。共同原始观测可以来自已核验的同输入件，其他方法的类别不能代替缺失预测。若所有同源观测均不可用，`shared` 列出模板和各来源，依赖它的行一起受阻。整份登记、版本或绑定不符时停止该次核验。恢复须取回同版可信原件，按原摘要在新目录复评。不得重签待验件或删除失败轮。

**图 18**　单跑用 `--request 108` 准备，按上文预测后调用 `--score-comparison`。完整、w/o OFMR、受扰各六份，另验一份 Clean-Ref。只取表 62 两侧无法复原图 18(b)。`table62` 中 `module` 为 `OFMR` 的两行各有三轮。

- `rounds[].templates[].figure18a` 的 `endpoints` 与 `missing` 双向引用，点按窗口帧、原槽位、关节定位。`native` 区分原生缺失。固定 Xoff、端点帧号和权重，消融读 Xin，完整读 Xoff。`rounds[].figure18a.counts` 分别统计去重的修改端点、使用这些端点的缺失点及最终填补坐标变化的点，`members` 给出各自去重后的片段下标。两端位移相抵时保留端点关联，填补状态不一致时暂停核对。
- `figure18b.members` 只取原始判对且受扰判错的片段。`matrix` 的行按消融判对、判错排列，列按完整判对、判错排列，列和分别等于表 60 的 101、100。子集 PF、NF 与 `all` 全组、`from_raw` 受扰到完整分开核对。即使四格全为零也保留。

**图 20**　单跑用 `--request 106` 准备并预测，再用 `--score-association`。也可从联合封存读取同一组 13 份。`association` 每个条件三轮，`states` 按原始、受扰、完整给出份键。用成员下标 `i` 查 `records[份键][i]` 的八类得分、实际预测、竞争类和真实类别分差。`roster[i]` 给出片段键，`assignment[i]` 指向本轮 `templates`。模板的 `source_frames` 与 `persons` 保留实际合成输入的帧号与槽位。

- `indices` 的五列分别对全轮去重。`local` 含已观测点位移严格超过 10⁻⁶ 像素或发生填补的片段，包括原生填补。`input` 从实收 float32 值逐项提升为 float64 再求差，任一绝对差严格大于 10⁻⁶ 即计入，不要求原始参照可用。`prediction`、`pf`、`nf` 从受扰和完整的实际预测核对。未超差却改判时须提供下节的独立重放依据。
- `nme_off.points` 依原槽位、关节、窗口帧记录原始、Xin 和 Xrep 坐标。对有效正躯干尺度的同一组人工偏移点逐点归一化，求修复减受扰的平均差。保留未检出、无候选和拒绝写回点。`gfr` 分母为全部人工缺失点，`nme_miss` 仅含填补成功且尺度有效者。`umr` 使用全窗未扰动观测，`modified_indices` 按窗口帧、槽位、关节对应 `modified_distances_px`。
- `bias.groups` 用构建态 float64 记录八组共同可比分量数及两侧绝对误差和与 MAE。原始依赖须有效且三态均有限，保留只受偏移影响及数值未变的分量。角度单位为弧度，其余为像素。`bias.eligible_bits` 和实收入网的 `changed_bits` 分别按 Base64 解码、小端位序展开为 4 × 4 × 20 × 216。
- `figure20.corrected` 收 101 和 001，`still_wrong` 收 100 和 000。每组记录总数、可评价数与 `delta_nme_off` 未舍入且严格为负的数量。无可评价点的差值为空，空组为零。`selected_indices` 是筛后候选片段集合，`local_indices` 为其中已接受、坐标位移与归一化误差降低量分别超过 10⁻⁶ 的关节位置。局部候选为空时仍保留片段，最终由 P7 按 §3.6.4 选例。

### 表 62　按行复评与跨节复用

`--request 110` 从空目录只准备表 62 的 36 份。四项消融共 24 份，完整方案在 C4、C5、C6、C14 各三份。若还要图 18(b)，加 `--request 108`，合计 43 份。单取表时 OFMR 行的 `figure18b.status` 为 `not_requested`。从 §4.4 续做时，保留 72 份的封存和首次独立摘要，再把上文预测命令中的 `--previous` 和 `--previous-sha256` 指向它。联合请求 `105 108 110` 只新增 24 份消融及 C14 三份完整预测。

下面沿用联合封存及首次留存的 `comparison.pins`。`--score-62` 投影表 62，按表 61 的顺序取八行。`--row` 可重复传入不同的行，每行均需三轮，每轮 1,337 个同序成员。只取部分行时，其他行的成功状态不随之更新。图 18(b) 要用含七份额外预测的 `--score-comparison` 重建。

```bash
table62="$(compare_score --score-62)"
test "$(recognition_field "$table62" pieces)" = 36
test "$(recognition_field "$table62" forward_calls)" = 0
row62="$(atsr-score --score-62 "$seal" --row C14/RMFM \
    --seal-sha256 "$(sed -n '2p' "$out/comparison.pins")" \
    --grant-sha256 "$(sed -n '1p' "$out/comparison.pins")" \
    --binding "$private" --output-root "$out")"
test "$(recognition_field "$row62" pieces)" = 6
recognition_field "$table62" report
uv run --locked --offline python -B -m unittest -v \
    tests.test_recognition_62 tests.test_recognition_replay
```

- 行键为 `C5/ITRC`、`C6/ITRC`、`C4/SCG`、`C5/SCG`、`C6/SCG`、`C5/OFMR`、`C6/OFMR`、`C14/RMFM`。`table62[].rounds` 中 A 为消融，B 为完整。`a`、`b` 是两侧份键，`left`、`right` 是整数判对数。`a_mca`、`b_mca` 为比例，展示百分数时乘 100。`pp` 按 100 × (PF − NF) / 1,337 计算，等于完整减消融的 MCA 变化。跨轮等权求均值和样本标准差。`videos` 按视频号保留两侧判对数、分母及净差。`interval.comparison` 为待关联的区间键。`mpca_pp` 只给点估计，缺类时注明原因。
- 五列在全轮分别去重，`indices` 的各下标都指向 `members` 和 `roster`。`local` 对 ITRC 看有效性或共同有效候选的坐标，对 SCG 看 Xoff，对 OFMR 看含原生缺失在内的填补状态和共同填补坐标，状态不符时暂停回查。RMFM 取下节的转换结果。`input` 在实际入网值上判断，`prediction`、`pf`、`nf` 核对预测和标签。预测变化数等于 PF、NF 与 `wrong_to_wrong` 之和。除 C14 的前两列必须逐片段一致外，不能用前一列筛选后一列。
- 用 `table62_sources.pieces[份键]` 查来源、模板与调用，按 `assignment[i]` 对应模板取 `records[份键][i].case`，在封存的同名 NPZ 中复核 `features` 和 `logits`。`reused` 记录复用的模板下标。空槽模板可跨条件共享相同计算，是否新增一份预测须按方法、条件和轮次判定。共享件缺失时，查失败目录 `blocked.json` 的首差和关联行，按 `retry_separately` 单独复核其余行，恢复原件后仍按原摘要整表复验。

### C14 精度与改判复核

完整及 w/o RMFM 仅共享当前 C14 输入的公开上游，核对 Xrep、剩余缺失、检测跳过、球及屏蔽前特征。按 P4 的三态依赖核查 `templates[].figure19b`，保留可评位置与原始参照。对照 `precision` 的构建态、入网态与双向差集。局部列从构建值转换到 float32，入网列从实际接收的四路张量取值。两列都将两个已存 float32 数分别转为 float64 再相减，取绝对差严格大于 10⁻⁶。逐分量和逐片段比较索引。非有限项单列并暂停。原始参照无效时仍可检查实际入网变化。

每次调用从新建的运行目录取得唯一执行编号。封存中的 `execution` 绑定编号、命令与环境摘要及本次完整预测。第二次的独立回执须与其原始受控摘要、执行编号、模型参数和缓冲、批次顺序、补齐数、实际得分逐项相符。两个执行编号必须不同。复制或迁移同一次运行不能证明重跑。旧版 `a9e326c` 的联合封存按原版本和登记摘要只读复评，缺少执行证明，不能用作新预测的缓存或微差重放凭据。若需核实微差，应从本版同一公开授权独立冷启动两次，保留旧件。评分前固定原始封存与授权摘要，重放回执摘要由受控端另行保存。禁止从待验副本重算审批依据。

若模型改判且没有分量超差，先暂停。以下演练对同一授权进行两次独立冷启动，首次取得重放回执时由受控端留存其摘要。复核只用原始摘要。相同输入改判、仅传布尔值、复用同一封存、模型或批次不一致、得分无法复现均阻断。仅当输入存在非零微差且独立复核通过，才在 `sub_tolerance` 留下位置、差值与凭据。两次调用均未改判时，该演练只说明预测可复现。

```bash
special="$(comparison_prepare --request 109)"
g14="$(recognition_field "$special" grant)"
id14="$(recognition_field "$special" grant_sha256)"
cold14() {
    atsr-predict --predict-comparison "$g14" --grant-sha256 "$id14" --output-root "$1"
}
first14="$(cold14 "$out/c14-first")"
repeat14="$(cold14 "$out/c14-repeat")"
printf '%s\n' "$id14" "$(recognition_field "$first14" seal_sha256)" \
    "$(recognition_initial_digest "$repeat14")" > "$out/c14.pins"
chmod 400 "$out/c14.pins"
checked14="$(atsr-score --score-comparison "$(recognition_field "$first14" seal)" \
    --grant-sha256 "$(sed -n '1p' "$out/c14.pins")" \
    --seal-sha256 "$(sed -n '2p' "$out/c14.pins")" \
    --binding "$(recognition_field "$special" binding)" \
    --replay-receipt "$repeat14" --replay-sha256 "$(sed -n '3p' "$out/c14.pins")" \
    --output-root "$out/c14-checked")"
test "$(recognition_field "$checked14" forward_calls)" = 0
uv run --locked --offline python -B -m unittest -v tests.test_recognition_comparison \
    tests.test_recognition_states tests.test_recognition_gaps \
    tests.test_recognition_ablation tests.test_recognition_c14
```

`tests.test_recognition_c14` 用 π/2 两侧的构建值演示加 1.01 × 10⁻⁶ 与减 0.995 × 10⁻⁶ 的反向判定。独立的固定线性层夹具实际计算 0 与 5 × 10⁻⁷ 对应的八类分数，核对微差改判的凭据和拒绝情形。该夹具只检验异常处置，不计入作者网络预测份数。

## V13　视频级聚类自助法

这里单独核验抽样算法，使用合成调度探针的账本。上文真实执行合成前向的配对引用单独交接，未用调度分数代替网络输出。

复用 V01–02 的 `index` 和 `index_pin`。也可从空目录只请求 `intervals`。所需 48 份中任何一份核验失败，都不得关联标签。评分不加载模型。

```bash
interval="$(atsr-score --recognition-intervals "$index" --index-sha256 "$index_pin" \
    --output-root "$out")"
recognition_field "$interval" report
uv run --locked --offline python -B -m unittest -v tests.test_recognition_plan \
    tests.test_recognition_admission tests.test_recognition_intervals
```

- [抽样配置](../../config/volleyball/recognition-bootstrap.yaml) 中的种子只用于合成核验。`intervals.json` 登记版本、PCG64、视频号数值升序、索引及重数摘要、比较与轮次顺序。`indices` 是 10,000 × 16 的零基索引，允许全为零。`counts` 是逐视频重数，每行和为 16，必须与同次索引逐列相等。
- `replicates.npz` 的 `a_correct`、`b_correct` 按视频、比较、轮次排列，`video_size` 为各视频片段数。`round_net` 按抽样、比较、轮次保存整数净判对数，`sample_size` 计入重复抽中视频的全部片段，`missing_class` 标记保留的缺类样本。`clip_net` 与 `weighted_net` 分别从重复片段和视频重数得到三轮净判对合计，逐次数值相同。
- 三轮共用分母，故 `difference_pp` 为三轮整数合计乘 100，除以三倍当次片段数。对 120,000 个差值核对两条路径。独立排序核对 24 个端点，零基第 249、250 项按 1∶39 插值，第 9749、9750 项按 39∶1 插值。先用分数判断端点是否严格同侧，再显示小数。触零记为包含零，不作单向判定。
- `table59b` 单列四项汇总及 12 行逐轮判对数、MCA、MPCA、PF、NF 和差值，`table59b-pairs.json` 关联 16,044 条片段配对。原始比例用 0–1，差值及三轮样本标准差用百分点。所有数字均为合成核验数据。

## V14　从联合封存复核表 59(b) 和表 62(a) 的区间

沿用 V05–12 的 `seal`、`private`、`compare_score` 和首次独立留存的 `comparison.pins`。`--score-comparison-intervals` 读取同一批合成前向的封存，先核对整体登记、执行身份、模型、批次和任务，再逐件核对选中任务的输入、实收张量与八类得分。全部通过后，才按片段键关联这张登记绑定的合成标签。V13 的调度探针及标签只用于独立核算抽样算法。

99 份联合预测中，本节需要 48 份，包括两种对照 12 份、四种消融 24 份和完整方案 12 份。每份覆盖同序的 1,337 个片段。共享的完整预测只取一次。单独的 36 份表 62 封存缺少四项对照。若某个消融在容差内改判，仍须按上文的要求附独立冷启动重放回执及首次留存的回执摘要。

```bash
v14="$(compare_score --score-comparison-intervals)"
test "$(recognition_field "$v14" predictions)" = 48
test "$(recognition_field "$v14" forward_calls)" = 0
test "$(recognition_field "$v14" paired_refs)" = 16044
test "$(recognition_field "$v14" replicates_checked)" = 120000
test "$(recognition_field "$v14" endpoints_checked)" = 24
archive="$(recognition_field "$v14" report)"
recognition_field "$v14" report_sha256 > "$out/intervals.pin"
chmod 400 "$out/intervals.pin"
repeat14="$(atsr-score --score-comparison-intervals "$seal" \
    --seal-sha256 "$(sed -n '2p' "$out/comparison.pins")" \
    --grant-sha256 "$(sed -n '1p' "$out/comparison.pins")" \
    --binding "$private" --compare-intervals "$archive" \
    --intervals-sha256 "$(cat "$out/intervals.pin")" --output-root "$out/recheck")"
test "$(recognition_field "$repeat14" compared_sha256)" = "$(cat "$out/intervals.pin")"
uv run --locked --offline python -B -m unittest -v \
    tests.test_recognition_intervals tests.test_recognition_comparison_intervals
```

**逐项回查**

1. `intervals.json` 的 `comparison_keys` 和 `comparison_order` 按同一列号对齐。前四列依次为 C5、C6 各自的 Miss-Only、Naive-Rep。后八列依次为 ITRC 的 C5、C6，SCG 的 C4、C5、C6，OFMR 的 C5、C6 及 RMFM 的 C14。以表、条件和方法组成的键定位，不能只按条件对齐。
2. `sources.pieces` 用份名索引任务、输入来源、模板、调用、预测类别摘要和八类混淆矩阵。对成员下标 `i`，用 `sources.assignment[i]` 取对应的模板，找到封存中的八类得分。`table59b` 保存四行区间和十二行逐轮明细。按 `reference_start` 从 `table59b-pairs.json` 取该轮的 1,337 条配对，共 16,044 条。`table59b_references_sha256` 与原表同轮引用摘要核对，`references_sha256` 核对含类别和比较键的扩展引用。`table62a` 保留原表八行顺序和 24 行逐轮明细。
3. 每轮 `videos` 列出片段数和两侧判对数，逐项对应 `replicates.npz` 的 `video_size`、`a_correct`、`b_correct`。12 列和三轮共用 V13 的同一份索引。`bounds_exact_pp` 保存精确端点。完整方案减当行对照的 MCA 差下限严格为正时记 `increase`，上限严格为负时记 `decrease`，触零或跨零均记 `includes_zero`。`round_sd_pp` 描述三轮扰动差异，MPCA 只报点估计。
4. `--compare-intervals` 先从原封存重新计算，再用首次回执留存的摘要复核旧归档的每个数组、引用和表项。请保留首次凭据，避免从待验副本取摘要。发生缺件时查看 `failure.json`。逐件核验的 `blocked.json` 列出首差、直接受阻行和 `not_directly_affected`。各行共用抽样索引，恢复后须整体复核 12 项。`--row` 仍可用于 `--score-59b` 和 `--score-62` 单行复评。

合成网络的差值可以全为零。[分类计数测试](../../tests/test_recognition_comparison_intervals.py) 单独覆盖正负差、轮间波动与同数换件。这些算例只用于检查统计和错配拦截，不参与正式区间估计。

## V15–16　从联合封存复评及交接

### 首次登记和逆序复用

先完成本页的合成准入，在同一个 Bash 会话使用 `gate`、`gate_pin`、`identity`、`identity_pin` 和 `comparison_prepare`。以下第一段只在新建合成运行时执行。已有封存从下一段开始。每次预测成功后，受控端立即独立留存 `verification.json` 的摘要、对应准备回执和私有绑定。实际保管应把凭据放在与待检副本隔离的位置。示例的只读文件用于本地演练。

```bash
initial113="$(comparison_prepare --request 105 --request 108 --request 110)"
cold113="$(atsr-predict --predict-comparison "$(recognition_field "$initial113" grant)" \
    --grant-sha256 "$(recognition_field "$initial113" grant_sha256)" --output-root "$out")"
test "$(recognition_field "$cold113" pieces)" = 99
recognition_initial_digest "$cold113" > "$out/initial113.pin"
chmod 400 "$out/initial113.pin"
reverse113="$(comparison_prepare --request 110 --request 108 --request 105)"
hit113="$(atsr-predict --predict-comparison "$(recognition_field "$reverse113" grant)" \
    --grant-sha256 "$(recognition_field "$reverse113" grant_sha256)" \
    --previous "$(recognition_field "$cold113" seal)" \
    --previous-sha256 "$(recognition_field "$cold113" seal_sha256)" --output-root "$out")"
recognition_initial_digest "$hit113" > "$out/hit113.pin"
chmod 400 "$out/hit113.pin"
test "$(recognition_field "$hit113" reused)" = 310
for field in computed calls padding; do
    test "$(recognition_field "$hit113" "$field")" = 0
done
```

六种方案与四种消融共 99 份，每份 1,337 个有序片段。先做 §4.4 的 72 份后新增 27 份。§4.5 单独计算表 62 需 36 份，包含图 18(b) 时需 43 份。本合成夹具按内容共用四个模板，冷启动 310 个唯一任务、25 批、90 个补齐位置。补齐项不计入 132,363 条记录。`calls` 指实际网络批次数。不同独立路径的批次编排可以不同，复用件必须保留自己来源的原始 `call`。

### 只读复核与恢复

`--verify-recognition-chain` 接收本次**预测回执**，按由近到远的次序追加每一代来源的预测回执和原始保管摘要。封存及数组与各自回执同目录。路径可以迁移，不改回执内容。核对结构、用途、实现、命令、模型、登记、位置与实收值，经 `previous`、份键、模板身份、调用摘要回到首次计算的批次和批内位置。只传受控端首次留存的摘要。若受信凭据丢失，不能通过重签待验件证明历史身份。

```bash
origin113="$(cat "$out/initial113.pin")"
hitpin113="$(cat "$out/hit113.pin")"
chain113=(--receipt-sha256 "$hitpin113" --ancestor "$cold113" --ancestor-sha256 "$origin113")
check113="$(atsr-score --verify-recognition-chain "$hit113" "${chain113[@]}" --output-root "$out")"
recognition_field "$check113" chain
matrix113="$(atsr-score --score-recognition-matrix "$hit113" "${chain113[@]}" \
    --binding "$(recognition_field "$reverse113" binding)" --output-root "$out")"
test "$(recognition_field "$matrix113" members)" = 132363
test "$(recognition_field "$matrix113" forward_calls)" = 0
recognition_field "$matrix113" report
recheck113="$(atsr-score --score-recognition-matrix "$hit113" "${chain113[@]}" \
    --binding "$(recognition_field "$reverse113" binding)" --output-root "$out/review")"
test "$(recognition_field "$matrix113" report_sha256)" = "$(recognition_field "$recheck113" report_sha256)"
uv run --locked --offline python -B -m unittest -v \
    tests.test_recognition_chain tests.test_recognition_matrix
```

- 本次为冷启动时，直接用 `"$cold113" --receipt-sha256 "$origin113"`，绑定 `initial113` 对应的 `binding`，省去所有 `--ancestor`。若按 72 → 99 → 36 复用，检查 36 份时依次追加 99、72 两份回执。第一个回执必须是 99 份才可执行联合评分。
- 上一次合法请求与本次零交集时，两个 previous 参数成对留档，`chain.json` 的 `provenance` 记 `no_match` 和尝试摘要，实际来源为空。微差改判另按上节规则提供独立冷启动的 `--replay-receipt` 和 `--replay-sha256`。零命中尝试、缓存命中和复制目录都不能替代该凭据。旧版缺执行标识的比较封存仍按原入口普通复评。
- 只读复评需要预测封存、引用的 NPZ、独立凭据和同批私有绑定，可在没有准备缓存、过程缓存或旧评分目录的环境运行。先核全部实际依赖，再关联标签。`chain.json` 的 `pieces[份名][assignment[i]]` 对应 `members[i]` 的模板。`owners` 给出该任务首次实际计算的层号、批号、批内位置和调用摘要。层号 0 为本次。仅有 `chain.json` 不能证明评分通过，须核对最终成功回执和各输出摘要。
- 先在副本移动或损坏一个共享 NPZ，查看 `failure.json`、`blocked.json`。`impact` 列出受影响的份、引用数、去重片段下标、图表、具备独立复核条件的项目及直接受损的区间。表 59(b) 和表 62 可按上节入口独立复评未受影响行，区间始终整体复验。用受信原件恢复到新目录，保留故障记录，再核对三份摘要。替换模型须重做相应预测及下游。评分实现或抽样规则改变时由已验封结果重建相应统计。显示位数改变时只在展示层重新格式化。

### P7 回查路径

| 交付物 | 核对方法 |
| --- | --- |
| `report.json` | 用 `records[份名][i].case` 对应 `scores_by_case`、`chain.json` 及 `seal.json` 同目录的 `<case>.npz`。表 59(a) 直接取联合封存中的 50 份，另有 `sampling_compare`。无需重跑专用的 `--score-59a`。表 59(b) 八行含逐轮翻转，C5/C6 的十二轮逐件核对有序引用、原表摘要与区间引用摘要。 |
| 表 60–62、图 17–18 | `table60` 有 24 行，`figure17` 有 C5 三组混淆矩阵。`table61` 按模块列出比较条件。`table62` 八行保留逐轮五列独立集合。OFMR 的 `rounds[].figure18a` 和 `figure18b` 分别回查端点关联和四格，后者的列和与同轮 101、100 计数一致。 |
| 图 19(a) | 以 `members[i]`、`assignment[i]` 找 `figure_sources.19a.references` 的轮和模板。`paths` 是从报告根开始的索引，`pairs` 记录 19 对相邻位移，`motion.V_1.figure19a` 和 `motion.M_1.figure19a` 分别提供 18 个有效起点内的可比分量 `index`、横向 `hit` 和三套 `errors`，`last_pair` 为空。`jobs` 给出每份的文件标识与数组名，用 `frames`、`persons`、`xy`、`observed`、`fill_coordinates`、`fill_post_valid` 回查原槽位和坐标。 |
| 图 19(b) | `figure_sources.19b.references` 指向 C14 同轮模板的 `figure19b`、`candidate`、`groups`、`source_frames`、`persons`、可评价及残留掩码和 `precision`。候选可以为空。非空候选从 `components[].index` 查 float64 的 `pre` 和 `post`，再按 `human`、`ball` 回查原始依赖。两侧 float32 的 `features` 用于交叉核对。 |
| 图 20 | `association` 按 C5、C6 和轮次保留三态、真类及竞争类分差来源、逐点误差和候选母集。`figure20_rule` 记录严格负差与点级筛选规则，最终案例由 P7 选择。 |
| 区间 | `intervals.json`、`replicates.npz` 和 `table59b-pairs.json` 遵循 V14，仅投影 48 份。按比较键和逐轮两侧计数连接到主报告，避免相同数值掩盖错行。 |
| 表 64 | `table64.stages` 分列配置与输入、验证集检查、前置统计与处理、结果汇总与案例核验。只验合成链路，真实验证集检查记为未运行。`timing` 记录预测环境、后端和批量。未测的预热、同步、文件读写范围与各阶段耗时保留空值，不能用脚本运行时间代替。 |

本入口只证明合成工程链路。P0–P4 的规则与数据结构在合成窗口核对，P5 的合成选模凭据仅作身份演练。真实冻结模型、真实扰动和测试预测、正式区间、开销测量和论文交付仍需分别验收。

# 群体活动识别与消融的合成核验

本页覆盖 P6 的 #98、#99、#100、#101、#111，仅运行合成 Verify。分别核对调度、P5 合成准入、四路实际入网值与复评分、表 59(a) 逐片段配对、视频级聚类自助法。调度探针和十维选模 Probe 各有独立用途。未加载真实片段、活动标注或历史检查点，未执行训练、真实测试预测或正式区间估计。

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

## V13　视频级聚类自助法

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

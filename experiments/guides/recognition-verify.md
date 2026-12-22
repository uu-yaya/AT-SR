# 群体活动识别与消融的合成核验

本页覆盖 P6 的 #98、#99、#111。仅运行 Verify。三项分别检验预测调度、P5 准入和视频级聚类自助法。调度探针的分数仅用于验证成员与统计运算。P5 交接用的是十维合成 Probe。本页没有加载真实片段、活动标注或检查点，没有执行训练、真实测试预测或正式区间估计。四路实际形状的合成前向在后续工单另验。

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

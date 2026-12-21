# P3 匿名分组与完整 PAD 报警复核

本页对应 [#60](https://github.com/uu-yaya/AT-SR/issues/60) 的工程 Verify。在仓库根目录运行，先用 `uv sync --locked` 同步命令入口。工作目录按 YAML 所在目录创建，每次准备都会分配独立的 `workdir/sor/Verify/<ID>/`。可分别保存三个入口输出的绝对路径，在不同进程接续。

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

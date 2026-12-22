# 剩余缺失点、特征依赖和误差

只读实验 3.2 同版 P4 合成 Verify 归档。每次用一份独立签收的评分回执，摘要取自先前登记。命令中的变量由调用方给出。不要用待验件现算的摘要填入 `pin`。

| 选择一项作为 `query` | `score` 的 schema | 可选深查材料 |
| --- | --- | --- |
| `remaining-points`，D13(a) | `atsr.ofmr.D13a.v1` | M-B 的 `--seal` |
| `dependent-components`，D13(b) | `atsr.ofmr.rmfm.v1` | RMFM 的 `--seal` |
| `residual-error`，D14 | `atsr.rmfm.D14.v1` | RMFM 的 `--seal` 和 M-B 的 `--binding` |

```sh
uv run --locked --offline atsr-score --verify-presentation "$query" \
  --receipt "$score" --receipt-sha256 "$pin" --output-root "$out"
```

该命令仅需相应的 `verification.json`。先核验模式、协议、版本、成员身份、每轮的实际名册、重复项与种子。C0 各片段取一次。C2、C6、C14 各三轮，按合成名册取实际分母。逐片段重算轮次和表内汇总，逐层核对原有签收结果。

- D13(a) 按已签收的逐片段去重点数核对来源分类，轮内统计涉及片段和占比，点数跨轮累计。C0 人工缺失为零。无需特征归档。
- D13(b) 从剩余缺失位图求各标量的依赖并集，排除空槽和 V、M 末两帧。分开统计有定义、依赖与实际变化。变化数来自已签收的逐片段计数。占比按轮计算，分母为空时无定义。
- D14 用已签收的人工剩余缺失和可评价位图及片段误差和，检查依赖和原生缺失排除。开启、关闭使用同一可评价集合。各轮先按分量合算 MAE，差值为开启减关闭，再对有效轮求均值和样本标准差。保留未变值和两侧均为零的分量。无有效轮记为无定义，单轮只列原值。骨方向角用 rad，其余用 px。C14 固定八组。C2、C6 分别检查，有一组一轮可评价就列出该条件的全部八组，其余在表注和 `excluded` 说明。

## 从封存数组复核

在同一命令附加上表参数。`--seal` 和 `--binding` 均传明确的 `runs/<运行名>/predictions_frozen.json` 路径。归档要保留同级 `predictions.json` 和相应成员 NPZ，另保留 `runs` 的同级 `prepared.json` 及 `public/` 下登记单和对应成员 NPZ。通过评分回执内的封存和准备摘要，依次核对登记、名册、文件和数组身份。登记中还有其他实验时，只读取本表涉及的成员数组。不会跟随回执中的命令或历史路径。

- D13(a) 由 M-B 公开观测、缺失、写入、剩余掩码和索引复核点位去重与来源。
- D13(b) 逐分量核对构建态 float64，变化要求两侧有限且绝对差严格大于 1e-6。
- D14 再从 M-B 的 C0 原始观测和球轨迹复核原始参照摘要及有效性。排除无效原始依赖，在相同位置重算关闭和开启后的误差。此表使用构建态精度。

缺件、错版、摘要不符或数值不一致时检查失败。显式要求深查后不会自动退回仅签收模式。补齐材料后用新运行复验。全程不执行填补、屏蔽、预测或上游评分。

## 复查输出

从标准输出给出的回执所在目录进入对应稳定标识目录。`detail.json` 保留来源、成员、分轮全精度结果、表内分组和排除原因。`level=receipt` 仅复核签收明细，未验证逐点位置或每个实际特征值。`level=sealed` 增加 `inspected` 明细。D14 的 `indices` 按路、通道、帧和扁平节点索引，依次对应 `reference`、`pre`、`post`。C0 只供参照。

`table.tex` 为带首引与双语表题的原生表，学校模板需支持 longtable、booktabs 和 array。`caption.json` 保存题注。`cells.json` 每行四个数值字段按表头顺序记录原始轮值、有效轮数、汇总规则和可见读数。程序回读原生表并同逐轮明细核对。模板试排和打印另验。合成演示不能直接写入正式结果。

```sh
uv run --locked --offline python -m unittest -v tests.test_presentation_residual
```

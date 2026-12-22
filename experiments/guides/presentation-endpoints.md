# 图 18　缺口端点更新与片段预测变化

本项按研究设计 §4.5.3 复算合成 Verify。只读已经验收的 P6 联合评分、绑定和预测封存。图中数字用于核对程序，不能作为真实测试结果。

## 单独生成

在仓库根目录运行。先按[图表入口指南](presentation-verify.md)准备项目锁定环境、P6 联合评分的 `verification.json` 和独立验收时保存的 SHA-256。以下 `score`、`pin` 分别指这两个输入。不要以待验件现算摘要代替独立凭据。`school_fonts` 指向含 `SimHei.ttf` 的目录。系统没有 Arial 时另设 `ATSR_ARIAL` 指向其常规体文件。

```bash
export ATSR_FONT_DIR="$school_fonts"
uv run --locked --offline atsr-score --verify-presentation endpoint-predictions \
  --receipt "$score" --receipt-sha256 "$pin" --output-root artifacts/p7
uv run --locked --offline python -m unittest tests.test_presentation_endpoints -v
```

搬迁时可追加 `--seal "$prediction/seal.json" --binding "$inputs/binding.json"`，所需 NPZ 与封存在同一目录。输出目录应与输入运行目录分开。命令打印回执路径，每次新建一次运行。核验失败时查看同目录 `failure.json` 和 `index.json`，从可信副本恢复后沿用独立摘要重放，比较单件文件摘要。

## 两幅子图怎样核对

联合回执先核整批登记，再验所用的 19 份预测。原始参照一次，C5 和 C6 各三轮，每轮各取受扰、w/o OFMR 和完整 AT-SR。缺失原始或受扰数据、只交表 62、未请求图 18(b)、错版或同数换件均不能出图。无需权重、训练、推理、上游评分或重新填补。

进入回执旁的 `endpoint-predictions` 目录。打开 `detail.json`，按 `rows.C5.rounds` 或 `rows.C6.rounds` 找到该轮。每个片段的 `roster[i]`、匿名标识 `members[i]`、真实类 `labels[i]`、模板位置 `assignment[i]` 共用同一下标。轮内按模板的 `case_ids` 回查四种预测原件与 `cases` 中的得分及摘要。同一模板的不同片段分别计数。

- **子图 (a)** 依次列出修改端点数、使用修改端点的共同填补点数、填补坐标实际变化点数、涉及该变化的片段数、入网特征变化片段数、预测类别变化片段数、全组正负翻转数。箭头表示关联，前后单位可能不同。按同一片段内的窗口帧、槽位、关节给端点和缺失点分别去重，人工与原生缺失都保留。查模板的 `figure18a.endpoints` 和 `missing` 双向索引，再按缺失点下标查 `vectors` 中的帧、权重及位移。两方案的端点帧和插值权重相同，消融读取输入坐标，完整方法读取偏移校正坐标。共同填补点的位移等于端点位移的加权和。用过两个修改端点且净变化未超过容差的记录保留为 `cancelled`。本版 P6 保证两侧填补状态一致，状态矛盾时停止核验。
- **子图 (b)** 仅由原始判对且受扰判错确定成员，不要求发生端点、坐标、特征或误差变化。八态第三位固定为完整方法的正误。按消融判对、判错分行，按完整方法判对、判错分列，列和分别核对表 60 中的 101 与 100。按 `figure18b.cells` 回查组内成员，按该轮 `excluded` 和 `table60` 中的三位码回查未入组原因。合法空集保留零计数和 `subset_status=empty`。
- **方向与精度** 两幅都从 w/o OFMR 比较到 AT-SR。错转对计 PF，对转错计 NF，双错异类只计预测变化。子集的 PF 和 NF 不能替代全组计数。坐标比较用欧氏距离，特征比较用实际入网 float32 分量的绝对差，均须严格大于 1e-6。按轮显示整数。五片段测试中四格各 1，子集 PF 与 NF 各 1，全组为 2 与 1。

## 校样与范围

`cells.json` 列出六轮读数和 SVG 标签位置。自动核验回读可编辑 `figure.svg` 的文字与位置。读数区含 84 个单元格，其中每轮两格各显示成对的 PF 和 NF，共 96 个数。`caption.json` 和 `figure.tex` 保留双语题目、首引和图注。在运行目录的学校模板副本中使用 `\input{endpoint-predictions/figure}`，保留矢量 `figure.pdf` 的相对位置，以 147 mm 宽度用 XeLaTeX 编译两次。单独检查编号、文字、箭头、灰度和版心。自动核验不含正式入稿或打印。

登记批查 `all` 会分开处理各项。已有 P6 归档不提供 P4 独立评分凭据，反之亦然。对其他来源项记录缺件并保留成功的单件。需要 P4 表时使用相应的独立回执与摘要，不依赖本图。

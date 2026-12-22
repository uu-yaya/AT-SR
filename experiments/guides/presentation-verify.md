# P7 图表登记与识别结果离线核验

本入口只处理合成 Verify。37 项均已登记。本页说明正文 §4.4.2 表 59(a)、§4.4.3 图 17 和附录八态表的复算。其余已接入的图表按各自使用指南核验。合成读数不能作为识别实测结果。

## 查询登记

从仓库根目录执行。使用项目锁定环境。离线使用前需已缓存依赖。

```bash
out=artifacts/p7
uv run --locked --offline atsr-score --verify-presentation all --output-root "$out"
uv run --locked --offline atsr-score --verify-presentation fill-overall --output-root "$out"
uv run --locked --offline atsr-score --verify-presentation '正文/4.1.3/图/D3' --output-root "$out"
uv run --locked --offline atsr-score --verify-presentation '附录/4.1.3/表/D3' --output-root "$out"
```

按稳定标识或完整的 `位置/小节/类型/工作号` 查询。正文图 D7-1 的标识为 `offset-states`，附表 D7-1 为 `gate-thresholds`。未给归档时只查登记，不读取 P6。成功命令打印新的 `demo/Verify/<运行号>/verification.json` 路径。相邻 `index.json` 中的 `registered` 表示仅登记，`needs_source` 表示需要来源，`checked` 表示已通过本批自动核验。回执中的 `exported` 仅列真正导出的项。

[登记表](../../utils/experiment/presentation_catalog.py)采用 2026-12-22 的 37 项来源清单及研究设计 §4.6。A–F 分别有 3、4、7、12、4、7 项。正文 12 图 10 表，附录 5 图 10 表。每项记录设计稿位置、主题、协议、目标总体、来源阶段、字段、依赖、统计口径、输出类型及引用标签。工作号只用于定位，稳定标识决定输出目录及引用标签。

可用 `--extension extra.json` 独立登记新增项或显示编号。例如 `{"numbers":{"recognition-main":"1"}}` 仅改索引中的显示编号，印刷编号仍由 LaTeX 生成。新增项放在同一文件的 `additions` 数组，采用登记表 `FIELDS` 全部字段，另填 `protocol` 和 `design`（原计划、派生展示或事后探索）。`dependencies` 是非空字符串数组。重复标识、重复定位和缺来源都会拒绝。新增登记只用于查询，须另行实现对应生成与验收步骤。

## 从已验收合成归档复算

支持[专用与联合 P6 归档](recognition-verify.md)中的 `--score-59a` 和 `--score-recognition-matrix`，兼容 #101 的专用旧报告与 #113 的联合回执。设 `score` 指向对应评分回执 `verification.json`，`pin` 为独立验收时留存的该回执 SHA-256。此摘要是信任起点，不能以待核文件现算的摘要替代。输出根目录与输入批次分开。

```bash
uv run --locked --offline atsr-score --verify-presentation recognition-main \
  --receipt "$score" --receipt-sha256 "$pin" --output-root "$out"
```

默认读取同目录的 `report.json`，联合版还读取 `chain.json`。以原命令中的运行目录名在同一 Verify 目录查找 `seal.json`、对应的逐件 NPZ 和合成 `binding.json`。不会按历史绝对路径跨归档取件。独立搬迁封存或绑定后，可显式给出新位置。原件和摘要保持不变。

```bash
uv run --locked --offline atsr-score --verify-presentation recognition-main \
  --receipt "$score" --receipt-sha256 "$pin" \
  --seal "$prediction/seal.json" --binding "$inputs/binding.json" --output-root "$out"
```

核对评分状态、代码和协议版本、封存、授权、模型身份、扰动清单、成员及类别次序。联合归档先核预测链，再取与本表有关的 50 份预测。逐件核实原观测、入网特征摘要和八类得分后，才关联已锁定的合成评价标签。专用报告的预测按匿名键取，联合报告按同序片段与模板取。无需模型权重或外部 MP-GCN 源码，不调用训练、修复、预测或 P6 评分入口，也不补算无关区间。

## 逐格复核

- `recognition-main/detail.json` 保存未舍入来源。取 `order` 中某条件的 `table59a[条件].rounds`，按 `clean/raw/full` 找到对应预测份。第 i 个片段的键和真实类分别为 `roster[i]` 与 `labels[i]`。用 `pieces[份名][assignment[i]]` 找到 `cases` 中的八类得分、预测、原件摘要及调用引用。片段统计按名册中的成员展开，同模板的不同片段分别计数。
- 每轮以判对片段数除以全部 1,337 个片段得到 MCA 比例。按 AT-SR 减 Unrepaired，将正翻转数减负翻转数后乘 100 再除以片段总数，得到百分点差。逐轮差等权汇总，保留样本标准差。原始参照与 C0 各单次，标准差为空。`paired_references` 记录当行配对引用次数，`flip_indices` 回查对应片段。`sampling_compare.paired` 按同轮同片段核对 C4 减 C13。
- `table.tex` 是学校模板可直接引入的原生三线表片段，含首引、双语题目、标签和表注。另存 `caption.json`。各列最终以三位小数显示，百分数与百分点分列。`cells.json` 按整数计数复算并回读 36 个 TeX 数值单元格，保留单位、分母、逐轮值和显示文本。自动核验不代表实际论文编译、字体目检或打印已通过。
- 核验失败时查看该独立运行目录下的 `failure.json`。从已验收原件恢复缺件或错误的绑定，沿用独立摘要另起一次核验，再对照 `index_sha256` 和各文件摘要。无可信原件时保留失败记录，停止相关导出。

可用 `uv run --locked --offline python -m unittest tests.test_presentation -v` 复核登记、身份、八类得分、配对方向、舍入和故障样例。

## 图 17 和附录八态表

图内中文用黑体，英文和数字用 Arial。给出含 `SimHei.ttf` 的目录。未安装 Arial 时另设 `ATSR_ARIAL` 指向其常规体文件。只生成原生表无需设置绘图字体。两项均可使用专用或联合归档，搬迁时仍可附加 `--seal` 与 `--binding`。

```bash
export ATSR_FONT_DIR="$school_fonts"
uv run --locked --offline atsr-score --verify-presentation confusion-c5 \
  --receipt "$score" --receipt-sha256 "$pin" --output-root "$out"
uv run --locked --offline atsr-score --verify-presentation prediction-states \
  --receipt "$score" --receipt-sha256 "$pin" --output-root "$out"
uv run --locked --offline python -m unittest tests.test_presentation tests.test_presentation_states -v
```

两项均先核全批登记、票据和身份，再验所需预测份的 NPZ。来源和片段查法同上。专用版由预测重建图表，联合版另核已有的 `figure17` 或 `table60`，不接受只有汇总的报告。导出目录为 `index.json` 旁的稳定标识子目录。

- `confusion-c5` 只取原始一次、C5 受扰与修复各三轮。以 `detail.json` 中 `counts` 的 56 行核真实类分母和预测类计数。真实类行内归一后逐轮等权平均，MCA 按片段等权，MPCA 为八类对角比例的均值。无成员的类别不补零，该行和 MPCA 显示短横线。图中序号为 `classes` 下标加一，三图共用 0%–100% 色阶。格内按整数百分比标记，非零且不足 1% 标为 <1，超过 99% 且未达 100% 标为 >99。框选受扰时比例最高的误判格，并列按真实类与预测类升序，零误判不框选。`cells.json` 保存 192 格及各面板读数。自动回读可编辑 `figure.svg` 的位置、值、色块和框选。`figure.tex` 从上级运行目录引用 147 mm 矢量 `figure.pdf`，保留这一相对位置。
- `prediction-states` 取原始一次及 C1–C7、C13 受扰与修复各三轮，共 49 份。原生 `table.tex` 用 longtable 按轮分组，`cells.json` 回读 24 行 312 个数值格。按 `detail.json` 中 `table60` 各行的 `codes[i]` 回查同一片段的原始、受扰和修复正误。PF 为 101 与 001 之和，NF 为 110 与 010 之和，两者之差乘 100 除以 1,337 后核对表 59(a) 的同轮变化。恢复和新增分别以 101 加 100、110 加 111 的计数为分母，空分母保留无定义原因。
- 两项均另附 `caption.json`。在使用学校字体的模板副本内从运行目录分别引入 `prediction-states/table.tex` 与 `confusion-c5/figure.tex`，用 XeLaTeX 编译两次，另查中英文自动编号、跨页、灰度和版心。此步骤及纸质检查不含在自动回执中。

## 故障和扩展边界

给定归档的 `all` 会分别尝试已实现项，保留各自成功输出。仍有未接入、缺件、缺字体或失败时，整体返回非零并写 `failure.json`。在 `index.json` 查看各项的 `registered`、`needs_source`、`needs_font`、`failed` 或 `checked` 及原因。按需补齐原件或字体后单独重放。无归档的 `all` 成功只表示完成登记查询。

回执 `code` 记录已安装生成模块及共享入口摘要，`shared_code` 单列共享代码，索引中已尝试项的 `code` 列出该项依赖，键相对 `utils/experiment`，省略 `.py`。新增生成器须在 `presentation.py` 的 `MODULES` 和 `generate` 固定登记标识、显式导入，并在 `dependencies` 或 `EXTRA` 登记实际依赖。外部扩展文件不能指定可执行模块。生成器按 `export(out, query, receipt, receipt_sha256, seal, binding)` 返回单件结果。按所需预测份向 `open_archive` 传 `names`，默认仍取表 59(a)。

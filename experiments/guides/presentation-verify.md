# P7 图表登记与表 59(a) 离线核验

本入口只处理合成 Verify。37 项均已登记，本批能从已有 P6 归档复算并导出的是正文 §4.4.2 的表 59(a)。其余项只返回登记与所需来源。合成读数不能作为识别实测结果。

## 查询登记

从仓库根目录执行。使用项目锁定环境。离线使用前需已缓存依赖。

```bash
out=artifacts/p7
uv run --locked --offline atsr-score --verify-presentation all --output-root "$out"
uv run --locked --offline atsr-score --verify-presentation fill-overall --output-root "$out"
uv run --locked --offline atsr-score --verify-presentation '正文/4.1.3/图/D3' --output-root "$out"
uv run --locked --offline atsr-score --verify-presentation '附录/4.1.3/表/D3' --output-root "$out"
```

按稳定标识或完整的 `位置/小节/类型/工作号` 查询。正文图 D7-1 的标识为 `offset-states`，附表 D7-1 为 `gate-thresholds`。查询局部图表不读取 P6。每次命令打印新的 `demo/Verify/<运行号>/verification.json` 路径。相邻 `index.json` 中的 `registered` 表示仅登记，`needs_source` 表示需要来源，`checked` 表示已通过本批自动核验。回执中的 `exported` 仅列真正导出的项。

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
uv run --locked --offline atsr-score --verify-presentation all \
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

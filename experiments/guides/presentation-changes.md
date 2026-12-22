# 给合成表 60 增加三轮翻转图

`atsr-score` 的 `--verify-presentation` 入口可以先预览变更，再单独生成图。示例只核验合成 Verify。它不证明真实试验的计划时间、结果或正式准入，不启动上游重算。

## 选择表 60 的来源

从已独立核验的 `prediction-states` 运行取 `verification.json`、同目录 `index.json` 和 `prediction-states/detail.json`。三者可以整体搬迁。设置 `ATSR_TABLE60` 指向该签收，`ATSR_TABLE60_SHA256` 取此前另存的签收摘要，不能临时对待验件求摘要当作证明。若手头只有 P6 归档，先按 [表 60 指南](presentation-verify.md) 单独复核表，再复用上述三件。扩展不跟随签收内记录的旧路径。

在工程根目录使用锁定环境和独立输出根。示例中的 `OUT` 在来源目录之外。`ATSR_FONT_DIR` 指向含 SimHei.ttf 的目录，Arial 无法直接解析时另设 `ATSR_ARIAL` 为其字体文件。

```sh
EXT=experiments/examples/presentation-c5-flips.json
OUT=demo-changes
uv run --locked --offline atsr-score --verify-presentation all \
  --extension "$EXT" --output-root "$OUT"
uv run --locked --offline atsr-score --verify-presentation impact --change all \
  --extension "$EXT" --receipt "$ATSR_TABLE60" \
  --receipt-sha256 "$ATSR_TABLE60_SHA256" --output-root "$OUT"
uv run --locked --offline atsr-score --verify-presentation c5-flips \
  --extension "$EXT" --receipt "$ATSR_TABLE60" \
  --receipt-sha256 "$ATSR_TABLE60_SHA256" --output-root "$OUT"
```

第一条只列登记和缺件。第二条预览各项独立修改。第三条导出一张可编辑 SVG、一张 147 mm PDF、逐片段明细、图题、引用和可见读数核对。每次命令打印独立签收或失败单路径。只给表 60 时不需要 `--seal` 或 `--binding`。把 `all` 和一份来源同时提交会要求整批通过，一份来源不足以证明其他各项。

## 调整、替换和撤回

复制 [示例登记](../examples/presentation-c5-flips.json) 后修改副本。登记通过 `base_sha256` 绑定原 37 项。保留 `registration.json` 的基线、顺序、活动登记摘要和完整提案。结果编号改变后仍按稳定标识查找。

| 操作 | 修改副本 | 核验 |
| --- | --- | --- |
| 新增 | 在 `additions` 单独登记来源、统计定义、设计及前身 | 原 37 项不变，示例目录增至 38 项。新标识若未接入导出代码，只能登记 |
| 重排和改号 | 把 `order` 设为优先展示的标识列表，在 `numbers` 以标识为键改显示编号 | `threshold-transfer` 与 `threshold-policies` 都可叫 D3。图、表和引用各自保留。TeX 采用文档自动编号 |
| 改配色或精度 | 修改 `style.pf`、`style.nf` 的十六进制色值，或把 `style.precision` 设为 0 到 6 的整数 | 重绘并重核可见文字、点位和颜色。成员、原值及来源不动 |
| 替换 | 新的展示版本另存登记。研究定义变动须另设标识并指回前身 | 重复标识、同标识换来源、更改原规则或冒称正式结果均拒绝 |
| 撤回 | 在 `disabled` 填入 `"c5-flips"`，重排与编号也要撤回时清空 `order` 和 `numbers` | 原 37 项仍可查，不再能单独导出停用项。省略扩展参数可直接取原目录 |
| 恢复 | 重用先前登记副本、原签收与独立摘要，再运行单项命令 | 新目录的正文、图源和明细可逐件比摘要。失败单不覆盖旧通过件 |

事前指定 C5 用 `selection=fixed-c5`、空 `seen` 和“派生展示”。`analysis` 登记提出时间和时区、原计划、理由、已看过的结果和八条件母集。示例时间仅供演练。看过表 60 后择优时把 `design` 改为“事后探索”，`selection` 改为 `best-net`，`seen` 至少列 `prediction-states`。按同分母三轮净翻转合计比较全部八个条件，保留所有并列者。只有最高组含 C5 才能按本示例展示 C5，图注同时披露事后择优。探索不能补作原验证假设的新证据。变更母集、分组或筛选须另备证明，原冻结声明不能沿用。

## 核对数值和依赖

程序核对签收性质、登记身份、状态计算代码、预测与评分协议、模板和得分。再按固定类别顺序及首个最大得分回看 49 份预测，核实 24 行的标签、八态、轮序及翻转片段与表 59(a) 一致。所读均为表 60 合成明细，P6 逐件验封由原表的独立核验负责。三位依次表示原始、受扰、完整方案是否判对。正翻转 PF 取 101 和 001，负翻转 NF 取 110 和 010。每轮准确率变化为 `100 × (PF − NF) / 1337`，单位为 pp。明细按从零起的序号回指片段与轮次，保留未舍入值。两种符号即使都为零也分别绘出。

`impact.json` 的 `changes` 逐项记录最早步骤、依据、直接和间接路径、条件份名、联动区间、图表和引用。多次指定 `--change` 分别预览各项。`all` 列出全部。以下是预览范围。

| 变更 | 最早需处理的对象 | 可以保留的部分 |
| --- | --- | --- |
| `color`、`precision`、`number` | 重绘、显示或引用 | 原始数据、预测和全部统计 |
| `denominator` | 按逐片段资格复核 C5 净差率及其分母 | 同版预测及原有计数，不能把改过的定义套入原登记 |
| `resampling` | 共同 16 视频的 10,000 次索引及 12 对区间 | 表 59(b) 四项和表 62(a) 八项之外的展示，两个表的非区间统计 |
| `scg` | 决策和写回，沿完整输入追到预测及下游 | 门控前检测、插值和候选证据，全部写回和去掉 SCG 的分支 |
| `model` | 识别模型或权重准入、各份预测及下游 | 局部统计、模型输入、共同抽样索引 |
| `weights` | 关节采样权重、加权侧及 C4 与 C13 的比较 | 共同候选池、计划数与随机源不变时，C13 的三轮输入和预测 |
| `common-input`、`split` | 共同输入或划分、训练统计和冻结依据 | 不得推定 C13 仍独立可用 |
| `grouping`、`filter` | 新分组或筛选证明 | 不直接复用旧冻结证明 |

显示、编号、分母、分组和筛选的预览默认针对表 60，启用扩展时针对 C5 图。未提交签收时只有规则预览。提供表 60 也只证明该表的细节，其他节点是否同版仍须独立核对。可给第二条命令附加 `--compare "$OTHER_TABLE60" --compare-sha256 "$OTHER_PIN"`。两份签收分别核验后，比对来源、锁定的成员和明细。同数异源会在 `comparison.differences` 定位差异并退出失败。若来源缺少字段，先查 `failure.json` 或索引中的错误，补齐经独立核验的来源后在新目录重试。预览不会代为执行训练、修复、预测或评分。

## 复验

```sh
uv run --locked --offline python -m unittest discover -s tests -p 'test_presentation_changes.py' -v
```

手算测试用八个片段覆盖八态，另核非零正负变化、同数调序、错误版本、撤回重排、区间和 C13。设好上述签收、独立摘要与字体三个环境变量后，还会监测纯重绘过程中是否调用上游，撤回改动后比对全部图件摘要，并用破坏的 SVG 检查漏点。

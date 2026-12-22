# 六组 37 项离线重放

该命令面向预先归档并独立核准的合成 Verify 材料。只复算工程图表。不会签收真实案例、识别实测、计时结果、论文入稿或 #26。

## 准备独立清单

按[图表登记指南](presentation-verify.md)准备锁定环境、已核对的上游文件和离线缓存。字体目录由 ATSR_FONT_DIR 指定，需要 SimHei.ttf 和可用的 Arial。可另设 ATSR_ARIAL。逐项材料和可接受的绑定见各模块指南。

使用 UTF-8 JSON 对象。顶层必须恰有基线的 37 个稳定标识，不能重复。分组 A 至 F 分别 3、4、7、12、4、7 项，17 图 20 表。可先导出空登记核对名称。

```sh
uv sync --locked --offline
uv run --locked --offline atsr-score --verify-presentation all --output-root "$REGISTRY"
```

每个值只允许以下字段。签收、封存和绑定均使用实际路径。绝对路径须无符号链接，便携归档优先用清单所在目录内的相对路径，不得经上级目录跳转。

| 字段 | 用途 |
| --- | --- |
| receipt | 该稳定标识单项入口需要的签收或严格来源清单 |
| receipt_sha256 | 先前独立留存的对应签收摘要，小写十六进制 64 位 |
| seal | 仅按对应单项接受的封存或附加核验入口提供 |
| binding | 仅按对应单项接受的绑定提供 |

例如图 17 的记录采用以下结构。此处只示意一个键，实际须提交全部键。占位符需替换为来自独立台账的值。

```json
{
  "confusion-c5": {
    "receipt": "matrix/verification.json",
    "receipt_sha256": "<事先锁定的摘要>",
    "seal": "matrix-input/seal.json",
    "binding": "matrix-input/binding.json"
  }
}
```

保留签收同目录的明细和相对层级。P3 的 interpolation-errors、writeback-effect 建议分别提供原准备记录和 O-FB 封存，以核对坐标。P0 只接受 synthetic-Verify。先由独立复核方核验各项身份与摘要，再封存清单并另存清单本身的 SHA-256。迁移后若清单字节改变，须重新核准清单，同时校验旧版独立来源摘要。禁止用待检查的文件现算摘要为自身背书。

## 正序、逆序与恢复

将 SOURCES 指向清单，PIN 设为独立保存的清单摘要，FIRST 和 SECOND 指向来源目录之外的新位置。第二次可在新工作目录用已安装的 atsr-score 绝对路径调用。

```sh
uv run --locked --offline atsr-score --verify-presentation replay \
  --manifest "$SOURCES" --manifest-sha256 "$PIN" --output-root "$FIRST"
uv run --locked --offline atsr-score --verify-presentation replay \
  --manifest "$SOURCES" --manifest-sha256 "$PIN" --output-root "$SECOND" --reverse
uv run --locked --offline python -B -m unittest -v tests.test_presentation_replay tests.test_presentation
```

入口按登记顺序或其逆序执行，清单键顺序无影响。每次新建 demo/Verify 下的运行目录。成功打印 verification.json，分项或跨项失败打印 failure.json 并返回非零。清单缺键、多键、格式错误、摘要错误或目标与来源重叠会在创建运行目录前拒绝。合法清单中的单个缺件、错误摘要、缺字体或错版会保留该项原因，其余继续。修复来源后在新目录完整重放。每次独立进程使用运行目录内的 cache 作为绘图缓存，校验归档不依赖该目录。只移除自己新建的可再生缓存，保留输入和原输出。

- 先核顶层 index.json 摘要。items 下每项的 status.json 留下检查进度。项内 index.json 记录单项代码和产物摘要。按外层 items 中的 index 路径进入其父目录，再按 result.files 取明细、图表源与题注。比较两版时按稳定标识逐件比文件字节，独立检查原始成员和定义。运行时间、路径与请求顺序单列。
- totals、counts 按实际导出、全项合法省略与失败分列。exceptions 列出案例组中的缺类。部分缺类仍可出图，全空时应既无图又无正文引用。缺件和未运行不能记作空例。图表数量按登记主体清点，不把子图、辅助表、区间、扩展图或表 64 重复加入。
- checks 区分同源核实、异源、空集、缺前置和不一致。unpaired 明列不同来源。整批程序成功仅表明执行和可比检查均完成，异源项不能据此宣称逐成员一致。
- activity 记录逐项生成与交叉核验期间的 Python 调用和被阻止的请求。检查覆盖模型加载、模块调用与训练模式、姿态修复、预测和评分模块导入、运行目录外写入、网络与启动子进程。检测到禁止请求会阻断。进程启动和绘图后端、字体初始化单列在检查范围之外。仍需审核方独立监控调用、原件摘要和写入位置。

## 交叉核对范围

D5 与完整写回按同一批输入、视频、片段、条件、轮、令牌、原槽位、关节和帧比对。C4 至 C6 全部偏移进入检查。有效候选查 O-FB 误差，双侧封存均在时另比坐标，其余位置核对误差未变。完整写回与等量选择再核父封存、成员、全部偏移、接受量和未扰动位置修改数。识别项按名册、标签、模板指派、同名组有序成员、分数与预测交叉核查。

D11 的人工缺失与图 18 包含原生缺失的集合范围不同。使用修改端点、填补坐标确有变化和变化片段分别计数。两端改动可抵消。D14 的全体可评价分量按 float64 构建态核算，图 19b 是同点案例，float32 入网变化由图 19 的归档单项验算。不同 P4 与 P6 合成名册不能按视频号或模板号直接配对。手算反例在 tests/test_presentation_replay.py，覆盖两端抵消、同片段去重、重复坐标、重复标量、实值变化在转换后消失及入网替换。

## 工程总验收另需保留的证据

此入口只对基线登记重放。表 64 的四阶段证据、事件回放见[计时核验](timing-verify.md)，实际计时仍待授权。另按扩展登记与交付核验入口保留新增和撤回、同名定位、显示与分母、换件、模型与门控、重采样与配色、缺类和坏件、字段兼容、演示冒充正式、中断与恢复十类变更记录。独立预期、全量回归、模板实编译、灰度与纸质核对均另列，不由本次回执替代。

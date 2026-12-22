# 图 D4 与附表 D4(b) 离线核验

这两个入口只接受 P2 合成 Verify 的评分签收、成员明细和已封存的 PAD 检测数组。工具读取已存的前、中、后三帧分数，重新判定峰值和报警，不运行检测器、评分或修复。真实数据、登记验证集和 Formal 均不适用。

## 整理独立来源

图 D4 需要两份完整的独立签收。A 为实验 1.4A 的七档合成测试，B 为 1.4B 中含 C4、C5 和 C6 的同版合成测试。附表只需 B。可在独立目录按以下相对位置放置已获准的文件。

~~~text
d4.json
A/report.json
A/members.jsonl
B/report.json
B/members.jsonl
predictions/<token>.npz
~~~

原报告中记录的命令与绝对路径只用于审阅。移动时从已授权合成封存目录按各成员 token 复制对应 NPZ。按签收中的 prediction 验 SHA-256，同一 token 的内容须相同。每份 members.jsonl 由其原报告中的 members_sha256 约束。先从独立交接记录核对原报告摘要，按下列结构建单并另外保存清单摘要。重放不得临时用待验件重算自己的入口摘要。

~~~json
{
  "schema": "atsr.presentation.d4.v1",
  "mode": "Verify",
  "scope": "synthetic-Verify",
  "formal": false,
  "sources": {
    "A": {"path": "A/report.json", "sha256": "<1.4A 已锁定摘要>"},
    "B": {"path": "B/report.json", "sha256": "<1.4B 已锁定摘要>"}
  }
}
~~~

在仓库根目录设置 ATSR_D4_ARCHIVE 为 d4.json 的物理绝对路径、ATSR_D4_PIN 为已保留的清单摘要。图需要 ATSR_FONT_DIR 下的 SimHei.ttf 和系统 Arial，也可指定 ATSR_ARIAL。测试中与历史件相关的断言只针对 #58 的两片段合成样例。无样例时不设置 ATSR_D4_ARCHIVE，仍可执行独立边界测试。

~~~sh
uv sync --locked --offline
export RUN="$(cd "$(mktemp -d)" && pwd -P)"
for q in amplitude-endpoints endpoint-detection; do
  .venv/bin/atsr-score --verify-presentation "$q" \
    --receipt "$ATSR_D4_ARCHIVE" --receipt-sha256 "$ATSR_D4_PIN" \
    --output-root "$RUN"
done
.venv/bin/python -m unittest -v tests.test_presentation_amplitude
~~~

单独复核附表可直接使用原 1.4B 报告，另指定平铺的已锁定 NPZ 目录。B_PIN 为该报告独立摘要。

~~~sh
.venv/bin/atsr-score --verify-presentation endpoint-detection \
  --receipt "$B_REPORT" --receipt-sha256 "$B_PIN" \
  --seal "$PREDICTIONS" --output-root "$RUN"
~~~

## 复算和回查

- 图左侧按 C8、C9、C3、C10、C11、C12、C4 排列，偏移幅度从 0.5 倍躯干尺度递增至 2 倍。仅核验完整七档。按条件、轮次、视频、片段、点次核对参考坐标、偏移角度、尺度与实际落点。前中后三个分数都有效且在检测域内才可判定。中心分数严格高于前帧且不小于后帧才是峰值，严格超过冻结阈值才报警。各轮的四状态以本轮所有偏移点为分母。
- 图右侧和附表按片段、轮次、槽位、关节、帧对齐 C4 的原位置，分别按 C5、C6 自身的全部显式缺口回查端点。一个偏移点关联多个缺口也只计一次。人工缺失另有索引。不可判定点保留在组内召回率分母中。两分支的共同 C4 不累加。
- 中心分数可配对与三个分数均有效分开判定。分数下降按有效中心配对计，跨阈按有效配对中 C4 原超阈点计，检出转漏检按 C4 原命中点计。净变化为同轮复合条件召回率减 C4，以百分点计。取各有效轮等权均值和样本标准差，单轮只列原值，空分母记为无定义。表内下排是累计点次，不用它替代逐轮均值。
- 在 #58 合成样例中，七档共 2,268 点次。右侧 C5 端点组由 68 次命中降至 57 次，C6 端点组由 7 次降至 0 次。组内平均差分别为 −15.83 和 −100.00 个百分点。这些只用于工程回归。

每次生成独立目录，verification.json 和 index.json 记录版本、来源及输出摘要。detail.json 保存逐片段判定、端点索引、逐轮分子分母及未配对原因。visible.json 由实际 SVG 标记坐标和差值文字或原生表读数反查。caption.json 给出首引、双语题注和注释。图附 PDF、SVG、PNG 预览和 figure.tex，表为 table.tex。学校模板中以 147 mm 通栏试排，图路径可定义 ATSRDfourPath。缺件、缺字体、损坏件分别查 needs_source、needs_font 和 failed，按缺失项恢复后从新目录重放。

核验依赖独立锁定的 P2 报告和逐成员预测摘要。程序不访问历史命令里的私有输入、标定目录或原始数据。训练标定和 P0 随机清单的生成过程沿用已签收的结论。模板试排与纸印均须另验。

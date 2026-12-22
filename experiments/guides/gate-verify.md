# P7 合成写回规则与阈值核验

只用已独立锁定的 P3 合成 Verify 签收，不运行检测、修复、识别或上游评分。不读取私有绑定、真实样本或已登记验证集。

| 稳定标识 | 附录工作号 | 回执范围 | 输出 |
| --- | --- | --- | --- |
| no-evidence | 表 D9 | #65 gate，2.3A1，test，C0、C4、C5、C6 | 两种规则与同轮写回减保留 |
| gate-sweep | 图 D7 | #66 sweep，2.3A2，validation，C0、C3、C4、C5 | 双列验证曲线 |
| gate-thresholds | 附表 D7-1 | 同一份 #66 | 五档加独立参照，和图 D7 同序 |

## 只读材料

分别指定对应评分目录的 verification.json 和早先独立记录的 SHA-256。移交目录同时放 clips.json。验证项还需 errors/ 下各成员的逐点误差 NPZ。测试项在 material/ 下分放 retain、full 两个方案目录，验证项只需 O-FB。每个方案保留 prepared.json、runs/ 中相应运行的 predictions_frozen.json、predictions.json 和各成员 NPZ。保留第一方案的 public/ 下各成员 NPZ。两侧名单和公开输入摘要必须一致，第二方案共用第一份公开输入。

若仍为原来分散的归档，测试项命令加 --seal "$RETAIN/prepared.json" --binding "$FULL/prepared.json"，验证项加 --seal "$OFB/prepared.json"。这些路径只指定方案目录，不跟随历史绝对路径。输入使用规范路径，不接受符号链接。摘要只锁定对应快照，不能追认未留证的历史。私有身份、输入和真值标识沿用已签收记录。程序复核成员键、源片段跨组一致、组摘要、预测顺序与版本，并从合成 C0 在公开窗口复查观测、偏移和参考躯干尺度。材料缺失须补给，不能将缺件当成空集。

## 命令

在干净检出和已按项目清单装妥离线上游源码的环境中，把两个回执路径和独立摘要分别赋给下列四个环境变量。仅出表时不需要图内字体。出图设置 ATSR_FONT_DIR 指向含 SimHei.ttf 的目录，Arial 用系统字体或 ATSR_ARIAL 指定的文件。绘图沿用锁定的 Matplotlib。可单独运行任一条导出。

~~~sh
uv sync --locked --offline
export RUN="$(cd "$(mktemp -d)" && pwd -P)"
export MPLCONFIGDIR="$RUN/mpl"
.venv/bin/atsr-score --verify-presentation no-evidence \
  --receipt "$ATSR_GATE_TEST" --receipt-sha256 "$ATSR_GATE_TEST_SHA256" \
  --output-root "$RUN/out"
for query in gate-sweep gate-thresholds; do
  .venv/bin/atsr-score --verify-presentation "$query" \
    --receipt "$ATSR_GATE_VALIDATION" --receipt-sha256 "$ATSR_GATE_VALIDATION_SHA256" \
    --output-root "$RUN/out"
done
.venv/bin/python -m unittest discover -s tests -p 'test_presentation_gate.py' -v
~~~

每次新建 demo/Verify 下的独立目录，返回 verification.json 或 failure.json。index.json 列状态和文件摘要。测试默认运行手算反例，设置上述四个变量再运行两份合成签收回放。故障复验可在副本移去一件 errors 文件，预期 needs_source。改字节或把测试签收交给验证项应 failed。把 ATSR_FONT_DIR 指向空目录出图应 needs_font。补回后在新目录重放，比较同项 files 并检查旧回执不变。

## 按点和轮核对

- detail.json 保留 clips、rounds 及复算表。每个片段的 candidate_index 和 offsets_index 为窗口帧、球员槽、关节的零基索引。clean_bits 按 20 × 12 × 17 行主序展平，每字节低位在先。availability、evidence、reduction 和 decisions 按候选顺序。无证据时无减少量。阈值组最后一行为全部写回。
- 测试两侧候选与结构证据相同。只在无证据的有效候选上，保留输入与直接写回有别。D9 累计有效与无证据数。按同轮实际接受、未扰动点实际修改、偏移点误差减少量分别还原差值。坐标改变量严格大于 0.000001 才计实际修改。
- 每轮 UMR 按全窗未扰动观测点计百分比。偏移 NME 按全部人工偏移点的归一化误差求均值。按有效轮等权计算均值及样本标准差，C0 只有一次 UMR。差值用全精度配对后再显示，修改率及百分点保留两位小数，偏移 NME 保留三位。空分母不补零。
- 验证图表同时核回执中的 rounds、D7_1 与 figure_D7。严格大于 0、0.5、1、1.5、2 各倍数乘 0.18359375 才接受有证据的候选。全部写回单列不连线，排除正文九态图。图上均值按实际倍数，三组误差线在同档左右错开 0.081 倍便于识别，竖虚线标出一倍。visible.json 核 SVG 点位、误差线与折线端点，或逐格核原生表。纯重绘在外部已核验 detail.json 摘要后，调用 presentation_gate_plot.publish(空目录路径对象, 已核记录字典)。
- 分项保留 caption.json、首引和双语题注。学校模板副本在 appendixcontent 中依次引入表、图、表的 table.tex 或 figure.tex，用 ATSRGatePath 宏指定图 PDF。图内中文黑体使用可用常规字重，西文数字 Arial。表和题注按模板小五号。另验彩色、灰度、字体与整页编译，不将自动核查当作入稿、纸质检查或正式结果。

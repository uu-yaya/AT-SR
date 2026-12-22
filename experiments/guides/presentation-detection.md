# 从合成 P1 配对复核覆盖率、召回率、转移和案例

限已验收的六条件合成 Verify。先从独立签收记录取得 P1 的 `pairs.json` 和当时的 SHA-256，分别填入 `pairs` 和 `pin`。保留同级逐点配对 NPZ。只把下列命令所需报告与封存放入复核副本，无需复制原始私有数据。仅从传入的回执、同目录登记的文件及明确提供的两侧封存读取，忽略历史绝对路径。

```sh
export ATSR_FONT_DIR="$fonts"
export ATSR_ARIAL="$arial"
uv run --offline --locked atsr-score --verify-presentation detection-transitions \
  --receipt "$pairs" --receipt-sha256 "$pin" --output-root "$out"
uv run --offline --locked atsr-score --verify-presentation detection-examples \
  --receipt "$pairs" --receipt-sha256 "$pin" --output-root "$out" \
  --seal "$a/predictions_frozen.json" --binding "$b/predictions_frozen.json"
```

`fonts` 是含 SimHei.ttf 的外部字体目录。`arial` 是 Arial 字体文件，系统已能匹配时可不设置 ATSR_ARIAL。字体缺失、错版或替换会中止绘制。合成材料仅供核对流程。

## 统计图

`detection-transitions` 需要同目录已登记的 metrics.json 和 transitions.json。独立核对六条件名册、版本、轮次、成员身份和配对分子。覆盖率按中心检测域内可判定点占比，召回率按检出人工偏移点占比。全部人工偏移数来自 P1 已签收分母，C5、C6 还逐点核对全部位置。单轮只画原值，多轮按有效轮等权，误差线用样本标准差。差值取同轮 B 减 A，再按共同有效轮汇总。

C5、C6 九格按 A 行、B 列，顺序为不可判定、可判定但未检出、检出。分母包括所有人工偏移点。比例逐轮求出再等权，点次跨轮求和。无有效轮以横线和白底表示，累计点次仍显示。覆盖率和召回率保留整数分子分母与配对状态。按 `rounds[].tokens` 回查 `members[].analysis.transitions` 的窗口帧、源帧、原槽位、关节、A 和 B 状态码及端点标记。

## 附图

`detection-examples` 需要同目录 cases.json 及显式指定的 A 和 B 封存。两侧目录要保留 predictions.json 和相应 NPZ。B 用于逐候选核查，A 用于所选主例及其同源 C0 原始坐标。两侧封存、预测登记、逐件数组与 P1 配对签收摘要逐层核对。统计图可独立核对。

按四类分别选首个非空批次，前三类只取 C5、C6。新增报警首批含 C0 单次。依原有分组顺序和主要原因选最大组。可判定组比较分数到阈值的绝对距离与其中位数，全程用二进制原值转成精确分数。同值按视频、标注帧、原槽位、关节、帧号、条件编号取首项。主例的 `chosen.index` 回指成员转移或报警变化列表。合格母集、分组与未观察到的类别在 `candidates` 和 `selection` 中核对。全部无例时省略图和引用。

`examples[].case` 保存三态、实际端点和相邻三帧分数。有效零显示为 0.000，无法计算时留白并列判定原因。轨迹横向按 20 帧排列，缺失处断开，临时填补段用虚线。源帧和窗口帧在 `source_frames` 中对应。合成片段没有原图，使用同例骨架。

`auxiliary.fills` 保存实际补点、参考与尺度参与依据。先筛出确实参与的记录，再按距中心帧的绝对距离、较早帧和较小关节编号排序，保留同距候选。中心帧内的其他关节也可参与。无证据时只标中心，不换主例。没有单点反事实复算，不能声称某个补点改变了中间量或报警。

## 输出和重绘

根据命令返回的回执，在同级稳定标识目录查 detail.json、caption.json、可编辑的 figure.svg、figure.pdf、preview.png、figure.tex 及 visible.json。图源回读核对文字、标记和宽度。模板校样及纸质打印另验。重绘只需验收索引中的明细摘要及字体。

```sh
uv run --locked --offline python - "$dest" "$detail" "$detail_pin" <<'PY'
from pathlib import Path
from sys import argv
from utils.experiment.scoring.presentation_detection_plot import redraw
print(redraw(Path(argv[1]),Path(argv[2]),argv[3]))
PY
uv run --locked --offline python -m unittest -v tests.test_presentation_detection
```

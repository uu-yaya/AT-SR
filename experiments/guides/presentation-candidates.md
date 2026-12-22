# 独立线性插值与回退的复核

仅用于实验 2.1 已验收的合成 Verify。以同版 P3 三方案联评的 `verification.json` 为 `score`。其 `stage` 为 `offsets`，`pin` 取自独立登记。将 `clips.json` 放在回执同目录。运行下列命令前，设置外部黑体文件 SimHei.ttf 所在目录。系统未匹配 Arial 时，还要指定 `ATSR_ARIAL` 字体文件。

```sh
export ATSR_FONT_DIR="$fonts"
uv run --offline --locked atsr-score --verify-presentation interpolation-errors \
  --receipt "$score" --receipt-sha256 "$pin" --output-root "$out"
uv run --offline --locked atsr-score --verify-presentation interpolation-examples \
  --receipt "$score" --receipt-sha256 "$pin" --seal "$archive/prepared.json" --output-root "$out"
```

两项都可单独请求，都支持以下两种检查。

- 仅回执和明细时，核对协议、来源、版本、三方案、片段名册、轮次、各点归属与未舍入误差，重算逐轮汇总。附录另从原始索引复选，依据签收文件内三条轨迹、参考帧和原始尺度，核对入选坐标与误差。此时 `level=receipt`，没有复核所有 PAD 数组与候选文件。
- 追加 `--seal "$archive/prepared.json"` 时，另核对该批的 `public/<token>.npz` 以及 `runs/<运行名>/` 下的 predictions_frozen.json、predictions.json 和逐成员 NPZ。依据评分回执锁定三份封存，再由封存核准备摘要、预测登记、文件和成员。只从显式根目录取运行末级名，不追随历史绝对路径。从三方案名册复算公开登记摘要，逐点检查实际参考帧、端点、候选、回退和未修改位置。此时 `level=sealed`。不读取私有输入，原始观测和逐点误差仍以已签收的评分明细为依据。缺件或错配即失败，不自动退回轻量检查。

## 统计口径

1. 端点组比较双侧参考齐全、跨度至多 6 帧且两方案都成功的已检出人工偏移点。目标是相邻缺失帧实际使用的填补端点，同一点只计一次。B 为 O2 独立插值，A 为 O0 在临时检测骨架上取相邻两帧均值。
2. 回退组只比较双侧齐全、跨度超过 6 帧且成功回退的位置。B 为 O-FB，A 为 O2 保留的输入。缺一侧时保留输入，该点不属于回退。占比分母覆盖本轮所有人工偏移点，含漏检。
3. 逐轮逐点算 B 减 A，再按有效轮等权。回退比例乘局部差需还原同轮总体差。有偏移无回退时比例和总体差为零，局部差无定义。没有偏移时相关比例及差值无定义。单轮只报告原值。图中零误差保留数值，空组保留位置并注明无可评价位置。
4. 附图取 C5 端点、C6 回退各自首次非空轮内最接近组内单点误差差值中位数的点。同值按视频、标注帧、原槽位、关节、窗口帧取首项。原始、受扰和临时填补轨迹使用同一帧号和坐标范围。缺失处断线，临时填补另标。无例时保留实际计数和原因。两组均无例时省略图及首引。

## 回查与重绘

标准输出为回执位置。进入同级稳定标识目录，按 detail.json 的 `rounds[].members` 对照 `clips[].member.token`，逐点索引是 `points[].key` 和 `alarm_index`。深查另有 `inspected`。附录的 `selection` 含候选、同值和各轮入排原因，`examples` 含逐帧轨迹。核对 caption.json、figure.tex、可编辑 figure.svg、figure.pdf、preview.png 及 visible.json 的柱高或坐标变换。学校模板及打印另验。

```sh
uv run --locked --offline python - "$dest" "$detail" "$detail_pin" <<'PY'
from pathlib import Path
from sys import argv
from utils.experiment.scoring.presentation_candidates_plot import redraw
print(redraw(Path(argv[1]),Path(argv[2]),argv[3]))
PY
uv run --locked --offline python -m unittest -v tests.test_presentation_candidates
```

重绘用成功索引中预先登记的明细摘要和新目录。全程不执行检测、修复、预测或上游重新评分。合成演示不能充作论文实测。

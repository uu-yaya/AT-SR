# 图 20 的合成案例复核与重画

稳定标识为 `repair-predictions`。仅接受 P6 联合评分的合成 Verify 回执。专用表 59(a) 归档缺少偏移点关联记录。正式选例规则尚未冻结，导出器拒绝 Formal。此处只演练案例选择，不能据此推断总体识别收益。

## 从已验收的归档复算

在项目根目录运行。`ATSR_CASE_RECEIPT` 指向评分目录的 `verification.json`，`ATSR_CASE_PIN` 是独立保管的该回执 SHA-256。应同时保留同目录 `report.json`、`chain.json` 及同批的预测封存和合成绑定。`ATSR_FONT_DIR` 应含学校字体 `SimHei.ttf`。英文使用系统 Arial，可通过 `ATSR_ARIAL` 指向同一字体文件。输出根目录 `OUT` 应在来源目录外。

```sh
uv run --locked --offline atsr-score --verify-presentation repair-predictions \
  --receipt "$ATSR_CASE_RECEIPT" --receipt-sha256 "$ATSR_CASE_PIN" \
  --output-root "$OUT"
```

搬迁时可追加 `--seal "$SEAL" --binding "$BINDING"`，分别指定 `seal.json` 与 `binding.json`。原始参照共用一份，C5 和 C6 各三轮，每轮分别核对受扰和完整方案，共 13 份。各自所用的 NPZ 须随封存搬迁。归档损坏或缺件会留下失败回执，缺少绘图字体会报 `needs_font`。保留原失败目录，恢复来源后重新运行。每次生成独立目录。

## 核对片段与局部点

在成功回执旁的 `index.json` 查看来源和产物摘要。`repair-predictions/detail.json` 保存版本、规则和摘要。按 `roster` 中的视频与片段查找成员下标，再用 `assignment` 找模板。`rounds` 逐轮列出三态编码、全部候选、排除原因、模板逐点误差及三份来源标识。`selection` 记录首个合格轮次、所选成员和缺组原因。`examples` 保存原始八类得分及同帧骨架。

1. 对每个共同可评价的人工偏移点，用原始躯干尺度归一化坐标误差。漏检、无候选、拒绝和接受均计入。无效尺度单列。将逐点的最终误差减受扰误差用 `fsum` 求和后除以点数，保留未舍入差严格小于零的受扰判错片段。原始、受扰、最终依次编码，101 和 001 转对，100 和 000 仍错。
2. 优先在 C5 配齐两类，其次在 C6 配齐，否则每类分别从 C5、C6 寻找。各类取首个合格轮次，与带符号差中位数距离最近者入选。同距按视频、片段数值升序。允许同一片段在不同轮次入选。
3. 片段内仅保留接受写回、位移大于 0.000001 像素且归一化误差减少量 G 大于 0.000001 的点。取 G 最接近其中位数者，同距按槽位、关节、窗口帧升序。无合格局部点时保留片段和预测。缺一类时省去对应分图和编号。两类均缺时仅输出明细和含原因的 `caption.json`，不生成图或正文引用。
4. 每态显示真实类别得分减其他七类最高分。平分时按类别顺序取首项，零分差仍可判错。所有分差共用对称刻度。合成归档无原帧，左列用原始骨架全景，三态局部共用视野，纵轴向下。有效零坐标保留，缺点处断开。`visible.json` 记录像素变换、标记和可见文字，并与可编辑的 `figure.svg` 核对。

## 独立重画与回归

从已验收索引独立保存 `repair-predictions/detail.json` 的摘要 `DETAIL_PIN`。`DETAIL` 指向明细，`NEW` 是新目录。重画核验选例、分差和目标点，不重复验封。重新检查原始来源请用上面的评分入口。

```sh
uv run --locked --offline python -B - "$DETAIL" "$DETAIL_PIN" "$NEW" <<'PY'
from pathlib import Path
import sys
from utils.experiment.scoring.presentation_case_plot import redraw
redraw(Path(sys.argv[3]), Path(sys.argv[1]), sys.argv[2])
PY

uv run --locked --offline python -B -m unittest -v tests.test_presentation_cases tests.test_presentation
```

测试设置 `ATSR_FONT_DIR` 后会实际绘制双组和单组校样。另导出 `ATSR_CASE_RECEIPT`、`ATSR_CASE_PIN` 可启用原目录结构下的合成归档复核、禁调用探针、封存副本损坏与恢复、重画及逐文件摘要比对。

`preview.png` 用于预览。将 `figure.pdf` 和 `figure.tex` 放入学校模板副本的根目录，在正文使用 `\input{figure.tex}`。也可预定义 `\ATSRCasePath` 设置 PDF 路径。首引与中英文题注跟随模板编号。核对 147 mm 通栏、图内黑体和 Arial、题注宋体和 Times New Roman、小五号及灰度阅读。自动检查不涵盖模板编译、打印或实际研究数据。

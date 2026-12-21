# C4 固定阈值核验

沿用[完整 PAD 输入](pad-baseline.md)。工程验证集的目的设为 `P2-check`，合成测试夹具设为 `1.2`，只取 `conditions: [C4]`。真实测试集只能检查清单。用 P0 同一批次的三轮，C4 的分数、判定资格和全局阈值保持不变。此处不接受移除 PeakFilter 后独立标定的阈值。

```sh
ticket=$(uv run --locked atsr-inputs --prepare-pad --experiment "$C4_YAML")
baseline=$(uv run --locked atsr-predict --pad "$ticket" --run-name full)
off=$(uv run --locked atsr-predict --derive-pad "$baseline" --rule peak-off --run-name off)
on=$(uv run --locked atsr-predict --derive-pad "$baseline" --rule peak-on --run-name on)
private=$(dirname "$(dirname "$ticket")")/private.json
uv run --locked atsr-score --score-pad-decisions "$off" "$on" --pad "$private"
```

`alarm.npz` 按完整 PAD 的 `predictions.json` 成员顺序保存中心区判定。两侧分别登记，先验封每套判定并逐点复核，再读取私有映射和评分真值。只传一侧可独立评分。重评追加 `--rescore` 并另存新回执。原件或登记有差异时先按失败回执核对，保留原登记，不得改签。

逐片段 `detail` 内的 offsets 和 neighbors 对应字段见 `report.columns`，帧号从 0 开始，slot 表示原槽位下标。同轨迹相差 2 帧归 apart2，其余归 isolated。跨两组对共同可判定的未扰动邻帧去重。每轮的整数计数和分母见 `report.rounds`。补充表 C 逐轮计算后等权汇总。关闭减开启为邻域报警率变化，相差 2 组减孤立组为组间差。off_rate、on_rate 为 0–1 比例，loss_pp 和 delta_pp 为百分点，removed_pct 为百分数。缺分母记 null，样本标准差至少需两轮。

# 实验 1.3 A　验证集五档工作点

配置沿用 [验证输入](pad-baseline.md)，指定 `purpose: 1.3A`、`split: validation` 和 `conditions: [C0, C3, C4]`。`FIT` 指向 [训练全局标定](pad-calibration.md) 目录。只有 G 通过复核后才能生成五档判定。各档分别封存，阶段 A 可独立于阶段 B 运行。

```sh
ticket=$(uv run --locked atsr-inputs --prepare-pad --experiment "$YAML")
full=$(uv run --locked atsr-predict --pad "$ticket" --run-name full)
private=$(dirname "$(dirname "$ticket")")/private.json
for level in sweep-1 sweep-2 sweep-3 sweep-4 sweep-5
do
  uv run --locked atsr-predict --derive-pad "$full" --run-name "$level" --rule "$level" --calibration-run "$FIT"
done
p=$(dirname "$private")/decisions
uv run --locked atsr-score --score-pad-decisions "$p/sweep-1" "$p/sweep-2" "$p/sweep-3" "$p/sweep-4" "$p/sweep-5" --pad "$private"
```

单档可单独验封和评分。五档联合评分依次核对训练封存、输入身份、逐点报警及相邻档嵌套。相邻阈值相等时保留两档，新增数为零。每个成员的 detail 按档间顺序列出新报警点、分数与命中标志，位置从零编号。只读复评加 `--rescore`。

完整验证有 7 份输入、35 个判定组合。report.levels 保留标定比例与全精度阈值，figure_D3 记录百分数，log_axis_pct 为对数轴上的原始百分数，preset_pct 标出 0.5%。C0 仅展示 UAR。intervals 保留逐轮新增计数与百分点变化，paired_intervals 逐轮计算 C4 增量减 C3 增量并汇总共同有效轮。

# 实验 1.2 的训练标定

仅在 Verify 中使用 [训练原始观测票据](pad-calibration.md)。一次请求可重复指定不同的 `--component`，各项也可单跑。与完整 PAD 标定使用相同的训练名单，无需逐关节阈值。每次选择新的运行名。

```sh
samples=$(uv run --locked atsr-inputs --prepare-calibration --experiment "$TRAIN_YAML")
run=$(uv run --locked atsr-predict --calibrate-pad "$samples" --run-name component-01 \
    --component MedSub --component ScaleNorm --component PeakFilter \
    --component reference_norm --component reference_scale)
uv run --locked atsr-predict --verify-calibration "$run" --strategy ScaleNorm
```

前三项以移除的组件命名。三者按完整 PAD 的可判定掩码取样，分别标定 0.5% 阈值。移除 MedSub 后从原二阶差分计算归一化分数。移除 ScaleNorm 后仍要求尺度有效，直接用校正模长的一半，单位为像素。两者均以各自的双精度分数筛峰，非峰值仅在标定时置零。移除 PeakFilter 后所有可判定中心均采用真实分数，独立阈值限主消融使用。

后两项仅供分组，单位为像素。reference_norm 每个通过整窗校验的训练片段按占用槽位、中心帧各记一次有限参考向量模长，含零。reference_scale 从输入观测计算每窗每名球员的参考躯干尺度，仅取有限正值。小于中位数归低组或小组，等值归高组或大组。不能分组的情况计入排除原因。

`predictions.json` 按票据顺序索引完整轨迹。每项子目录分别提供 `receipt.json`、`samples.npz` 和可独立复核的 `parameter.json`。样本首轴对应票据顺序。消融的 scores 覆盖第 1–18 帧，can、selected 和 alarm 覆盖第 2–17 帧。selected 表示通过本方案筛选的可判定中心。两项分界的 values 用 NaN 表示排除。ScaleNorm 回执列出双向峰位差异，member 是从零开始的片段下标。用清单中的 token、原槽位和帧映射回查。参数复核只读已登记的标定材料，不重读原始训练片段。分界文件不交给检测端。

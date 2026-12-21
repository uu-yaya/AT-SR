# 实验 1.2 四方案与独立分组

使用 [训练原始观测](pad-components.md) 的同一张训练票据。`FIT` 为已复核的全局标定目录，`PARTS` 为三项消融的标定目录，`CUTS` 为分组分界目录。可让 `CUTS` 与 `PARTS` 指向同一次联合标定，主比较仅验证实际用到的三个组件。每个运行名在同一个工作目录内只写一次。指纹不一致时保留原件，显式重新准备所需版本。

真实 Verify 用 [验证输入](pad-baseline.md) 的 `purpose: P2-check` 和已登记条件 C0、C3、C4、C5。合成 Verify 允许 test、`purpose: 1.2`、C0 及 C3–C6。两者都使用 `atsr.pad.baseline.v1`。不运行真实测试检测。

```sh
ticket=$(uv run --locked atsr-inputs --prepare-pad --experiment "$YAML")
run=$(uv run --locked atsr-predict --pad "$ticket" --run-name full)
private=$(dirname "$(dirname "$ticket")")/private.json
for rule in Full MedSub ScaleNorm PeakFilter
do
  fit="$PARTS"
  if [ "$rule" = Full ]; then fit="$FIT"; fi
  uv run --locked atsr-predict --derive-pad "$run" --run-name "$rule" --rule "$rule" --calibration-run "$fit"
done
p=$(dirname "$private")/decisions
uv run --locked atsr-score --score-pad-decisions "$p/Full" "$p/MedSub" "$p/ScaleNorm" "$p/PeakFilter" --pad "$private"
uv run --locked atsr-score --score-pad-decisions "$p/Full" "$p/MedSub" --group-run "$CUTS" --pad "$private"
uv run --locked atsr-score --score-pad-decisions "$p/Full" "$p/ScaleNorm" --group-run "$CUTS" --pad "$private"
```

前三项消融名均指移除相应组件。Full 用冻结全局阈值。各消融用自己的阈值，关闭筛峰的固定阈值专项另见 [补充表 C](pad-peak-cost.md)。单独评分只传一个判定目录，复评追加 `--rescore`。判定文件的首轴与完整 PAD 封存索引对齐，消融的 derived 逐片段绑定分数、筛选结果和逐点资格摘要。通过同版临时骨架可精确重建。像素分数直接取校正模长的一半。仅一侧成峰的位置和三帧比较值保存在成员 detail。

主比较 report.table_D2 和 figure_D2 用百分数，paired 逐轮以完整方案减消融，单位为百分点。分组只在评分端按适用条件填入 detail.groups。table_A 中位数只取共同可判定的未扰动点，UAR 分母含组内不可判定的未扰动点。table_B 依据扰动前参考躯干尺度分组，小于训练中位数归小组，等值归大组，无效单列。先逐轮计算大小组 Rec 的绝对差，再以完整方案减消融。mean_gap_shrank_with_large_drop 核对共同有效轮上平均差距缩小是否伴随大组召回率下降。C5、C6 仅进入主比较。

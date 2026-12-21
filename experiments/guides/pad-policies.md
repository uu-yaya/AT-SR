# 阶段 B 的全局与逐关节判定

先用 [训练标定入口](pad-calibration.md) 得到同版 G、J 登记，再用[完整 PAD 入口](pad-baseline.md) 准备评分所需的受限输入。工程验证使用已登记的 validation 和 `purpose: P2-check`，最多选 C0、C3、C4、C5。它与只允许 C0、C3、C4 的 1.3 A 分开。合成 Verify 用 test、`purpose: 1.3B` 覆盖 C0、C3–C6，13 份输入对应表 D3 的十行。真实测试集只查清单，不能进行检测。

```sh
train=$(uv run --locked atsr-inputs --prepare-calibration --experiment "$TRAIN_YAML")
fit=$(uv run --locked atsr-predict --calibrate-pad "$train" --run-name train)
ticket=$(uv run --locked atsr-inputs --prepare-pad --experiment "$VERIFY_YAML")
baseline=$(uv run --locked atsr-predict --pad "$ticket" --run-name full)
g=$(uv run --locked atsr-predict --derive-pad "$baseline" --rule G --calibration-run "$fit" --run-name global)
j=$(uv run --locked atsr-predict --derive-pad "$baseline" --rule J --calibration-run "$fit" --run-name joint)
private=$(dirname "$(dirname "$ticket")")/private.json
uv run --locked atsr-score --score-pad-decisions "$g" "$j" --pad "$private"
```

每侧独立登记。复评附加 `--rescore`，也可只传一侧核查该侧指标。使用同一工作树版本，保留原标定目录与封存。原登记失配时不能替换为重新标定的另一侧。G 固定为冻结的全局阈值，真实训练复核须通过。J 的顺序和数值来自标定回执。合成夹具的阈值只验证工程流程，不能替代真实标定。阶段 A 的结果不参与选择。

`alarm.npz` 第一维对应完整 PAD 的 `predictions.json`。两侧验封并逐点重验后，才按私有名册关联真值。每个片段的 detail 记录各关节计数和改变报警的位置，参见 report 的 columns 和 changes。slot 为原槽位下标，frame 从零开始。变化的分数必须大于较小阈值且不超过较大阈值。

- `rounds.reported` 按轮合并整数计数再取比例，C0 仅展示 Cov 和 UAR。表 D3 的 metrics 换算为百分数。by_video 和 by_round 保留整数计数。部位统计按头部、肩髋、肘部、膝部、腕踝汇总。
- `report.differences` 保存每个偏移条件的 G 减 J 和五组贡献，单位为百分点。贡献以当轮全部偏移为分母，无偏移的组贡献为零，组内 Rec 无定义。当全轮无偏移时总体差和全部贡献无定义。
- `report.paired` 按相同视频、片段、轮次、种子、位置及方向核对。采用共同有效轮，C4 减 C3，C5、C6 分别减 C4。先平均有符号差值，再取绝对值。异号才标排序反转。单轮无样本标准差。缺件和错位会阻断配对。

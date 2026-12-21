# 实验 1.4 的偏移点配对核验

## 准备与验封

先用 [完整 PAD 入口](pad-baseline.md) 和 [训练标定入口](pad-calibration.md) 分别生成观测、完整 PAD 预测与同版训练复核。`--runs` 取得 `atsr-predict --pad` 输出的运行目录，`--calibration-run` 取得完整标定的运行目录。真实 Verify 只用已登记验证集，按 `purpose: P2-check` 分别准备 C3、C4、C5。同一 C4 目录可给两项共用。测试划分只在合成夹具用 `purpose: 1.4A` 或 `1.4B` 检测。合成标定只查流程，完整 PAD 始终用冻结 τG。

每项请求可以提供一个或多个运行目录。程序先验全部提交的封存、受限输入及登记，再按请求选取同版记录。检测方案须为完整 PAD，各轮各片段在所选条件中恰有一份。独立提交各条件可使单侧损坏时仍能评分其他用途。重评分加 `--rescore`，每次都写新目录。入口源码变动后保留旧封存，按新版本重新核验训练标定及预测。

## D4(a) 偏移幅度

```sh
uv run --locked atsr-score --score-pad-offsets A --runs "$C3" "$C4" --calibration-run "$FIT"
```

验证回查只给 C3、C4 和 C4 减 C3，`partial` 为真，不计算七档的相邻差。合成全量用七档运行目录替换示例中的两个目录。可复用已有包含 C3、C4 的完整 PAD 封存，补齐 C8、C9、C10、C11、C12。矩阵顺序决定幅度次序。不同档位的临时骨架、尺度和峰位独立计算。

打开返回的 `report.json`，通过 `result.rounds` 查询每轮计数和比例，`result.figure` 给出四条曲线的百分数，`result.increments` 给出后一档减前一档的百分点差。轮间汇总按有效轮等权，至少两轮才给样本标准差。`above_nonpeak` 只计可判定非峰值中严格超过阈值的点。零计数保留，空分母的比例为 null。

同目录 `members.jsonl` 每行是一轮的同一片段。`ordered` 中 `point` 依次为内部槽索引、关节、窗口帧，`person` 和 `frame` 是原槽和源帧。`members` 中各条件的 `points` 与其按下标对应。`state` 为 `result.states` 从零开始的下标。`reasons` 按前、中、后三帧对应回执的 `score_reasons`。逐片段 `token`、`prediction` 可在 `sources` 对应的运行目录回查原始分数、判定及填补记录。

# 表 64 阶段核验与 C5 合成计时演练

仅限合成 Verify。读取 [P6 联合评分的交接记录](recognition-verify.md#p7-回查路径)，不调用识别、姿态修复或重新评分。**实测耗时仍为空**。合成时钟用于检查统计方法，无法估计真实处理速度、实时延迟或引入修复后的额外开销。

## 从归档重建

在工程根目录使用 Bash。将 `matrix` 设为已有 `--score-recognition-matrix` 成功回执 `verification.json` 的路径，`pin` 设为独立保管的该回执 SHA-256。回执同目录需有 `report.json`、`chain.json`、`intervals.json`。三件按回执摘要校验，不跟随里面的历史路径。若仅有本次锁定的快照摘要，只能证明相对该快照的一致性，不能追认历史来源。

```bash
uv sync --locked --offline
out="$(mktemp -d)"
timing_verify() {
    uv run --locked --offline atsr-score --verify-presentation-timing "$matrix" \
        --receipt-sha256 "$pin" --output-root "$out" "$@"
}
timing_field() {
    uv run --locked --offline python -c \
        'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"
}
stages="$(timing_verify)"
timing_field "$stages" report
demo="$(timing_verify --synthetic-clock)"
timing_field "$demo" table
events="$(timing_field "$demo" events)"
timing_field "$demo" events_sha256 > "$out/events.pin"
chmod 400 "$out/events.pin"
replay="$(timing_verify --events "$events" --events-sha256 "$(cat "$out/events.pin")")"
for field in report_sha256 table_sha256 events_sha256; do
    test "$(timing_field "$demo" "$field")" = "$(timing_field "$replay" "$field")"
done
```

每次调用打印新回执的路径。成功回执记录文件路径、摘要、命令与环境，失败写 `failure.json`。演练的事件摘要应另行保管。复核时不能从待验副本生成替代凭据。归档移动后重新传入各文件的实际路径。

- 默认保留 P6 验封结论，`seal_rechecked=false`。本次只核对评分回执、来源引用、归档版本、模型身份、名册及 C5 片段与模板的映射。准入摘要取自 P6，未独立打开预测封存。
- 如需直接核对预测封存登记，在相应命令中追加 `--prediction-seal "$seal"`。`seal` 指向同一批合成 `--predict-comparison` 的 `seal.json`。按 `chain.levels[0].seal_sha256` 确认身份，再核对执行绑定、准入摘要、票据、配置、批量、后端、输入、模型指纹与 C5 任务。通过后 `seal_rechecked=true`。复验使用相同选项。两种模式均不访问私有绑定、样本数组、真实标签或权重，不重做整条 P6 评分。
- `table64.tex` 为学校模板用的原生三线表，宽 147 mm，题注和表文采用小五号。仅在试排副本中先用 `\ref{tab:atsr-stage-verify}` 引用，再 `\input` 表源。示例表号随模板自动编号。

## 回查原有阶段记录

`report.json` 中的 `table64` 完整保留联合评分记录。未运行不计为零。

| 阶段 | P6 提供的证据 | 本轮边界 |
|---|---|---|
| 配置与输入 | 协议、输入证明、封存与成员清单 | 可选择直接核对合成封存登记 |
| 验证集检查 | `not_run` 和所缺检查的条件 | 未运行真实验证 |
| 前置统计与处理 | C0、缺口、点与特征模板、关联记录 | 核对引用，沿用已验收统计 |
| 结果汇总与案例核验 | 表 59–62、区间与图源引用 | 仅核对交接，不作正式选例 |

`table64.timing` 的 `measured` 为 `false`。预热、同步、文件读写与四项时长均为 `null`。不使用脚本墙钟时间或 P6 模板复用次数推算耗时。未请求演练时 `simulation` 也为 `null`。

## 核对计时窗口和分母

`plan` 记录来源摘要、协议、划分、模型、每轮的输入身份与有序成员。`events.json` 中的 `batches` 保留实际片段、补齐数、每个操作的来源标识、同步确认和时钟原始读数。`simulation.policy` 记录虚拟硬件、后端与版本、精度、传输、批量、并发、预热、同步及缓存策略。

| 窗口 | 起点 | 终点 |
|---|---|---|
| `repair_ms` | 内存中的受扰输入 | 最终骨架和剩余缺失掩码 |
| `feature_and_mask_ms` | 最终骨架、掩码和原始球轨迹 | 四路特征完成构建与屏蔽 |
| `inference_ms` | 四路入网特征 | 预测可用 |
| `end_to_end_ms` | 重新准备的内存受扰输入 | 独立执行上述三步后预测可用 |

计时前先同步再读时钟，结束前再同步后读时钟。完整流程只在两端同步，单独取一次起止差。文件读写、评分和出图都在窗口之外。演练只传递合成标识，不计算真实骨架、特征或预测。

按 `simulation.rounds` 回查三轮。每轮 1,337 个合成片段，批量 16，共 84 批。末批 9 个有效位置、7 个补齐位置。每批保留整批开销，轮内将所有批的纳秒差求和，除以 1,337 和 1,000,000 得到每片段平均毫秒数。三轮等权，样本标准差的分母为 2。`per_clip_ms` 保存未舍入均值和标准差，表内保留六位小数。

合成脚本每个位置在第 r 轮依次推进 `10,000 × r`、`20,000 × r`、`30,000 × r` 纳秒。前同步的 1,000 纳秒不计入，末同步的 500 纳秒计入。例如第一轮整批完整流程为 `16 × 60,000 + 500 = 960,500` 纳秒。分段相加多出两次末同步，不能替代独立计时。

## 复核与扩展

```bash
uv run --locked --offline python -B -m unittest -v \
    tests.test_presentation_timing tests.test_recognition_matrix tests.test_recognition_chain
```

[测试](../../tests/test_presentation_timing.py)用不同轮长、可控读数和同步探针核对计算顺序。替换同数片段、错轮、复用结果、漏同步、额外操作、分段相加、把空值改零、伪造验证状态或混入正式记录均应失败。保留失败回执，使用原始证据在新目录复验。检查报告、表源与事件三个摘要是否恢复。

后续获准实测时，可在独立采集端接入 [capture](../../utils/experiment/scoring/timing_events.py)。`prepare(batch, integrated)` 在窗外给出内存输入。`perform(batch, integrated, step, value)` 返回下一步输入和按实际执行位置追踪的来源，包含补齐位置。不能用预期名册替代现场来源。`clock_ns()` 提供单调整数纳秒，`synchronize(batch, metric, side)` 在设备确已同步后返回 `True`。`summarize` 按独立计划复验。实测还需记录真实环境、传输、预热、缓存、来源凭据及执行证据并独立验收。本入口只接收固定版本的合成事件。

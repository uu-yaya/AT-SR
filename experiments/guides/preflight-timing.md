# F13 合成时钟与 C5 四个计时窗口

本项只核对完整 AT-SR 方案在 C5 三轮的计时边界、成员、分批和汇总方法。时钟只读写虚拟刻度。计时阶段不会运行修复、构建真实特征、调用识别器或访问计时设备。所有模拟值都留在 `simulation`，原始事件留在 `events`。实测栏 `measurements` 各字段为空，`measured` 与 `formal_eligible` 均为假。不得据此推断单请求延迟、真实耗时或相对开销。

## 本地复验

在项目根目录运行 `.venv/bin/python -B -m unittest -v tests.test_preflight_timing`。测试只生成一次 [F10 合成夹具](preflight-recognition.md)，仅保留三份 C5 数组和原索引交给计时方。每份包含 1 件实算合成窗口与 1,336 个符号记录。计时阶段对全部成员只使用匿名标识。

已有 F10 封存 `R` 和独立保管的原摘要 `K` 时按下列方式复验，无需调用 F11 或加载评分真值。

```python
from utils.experiment.preflight_timing import simulate_timing, verify_timing

report, pin = simulate_timing(R, K)
verified = verify_timing(report, pin, R, K)
assert not verified["measured"]
assert len(verified["events"]["batches"]) == 252
assert all(value is None for value in verified["measurements"].values())
```

另存首次签收的 `pin`。只读复验先核外部摘要，再从 F10 重新取得三份计时计划，核对同序成员、输入标识、方案及符号身份。复验只检查逐批事件和重算汇总，不重新启动时钟或识别替身。报告可按 JSON 往返。

## 计时边界

P6 的 `timing_events` 为每批提供独立起止读数。每个窗口开始前同步，结束同步完成后停表。批输入准备在窗外。排除文件读写、评分和绘图。虚拟设备、合成后端版本、整数刻度精度、零预热、内存标识传递、同步和禁用跨片段与跨遍缓存的规则保存在 `simulation.policy`。

| 窗口 | 起点 | 终点 |
| --- | --- | --- |
| 修复 | 内存受扰输入 | 最终骨架及剩余掩码 |
| 特征构建与屏蔽 | 最终骨架、掩码与球 | 屏蔽后的四路输入 |
| 推理替身 | 四路输入 | 预测可用 |
| 完整流程 | 重新准备的内存受扰输入 | 预测可用 |

末项用独立一遍的来源标识重走三个步骤。每个结束同步消耗 500 个虚拟刻度，每批分段合计比全程独测多两次结束同步。此差异只用于核对事件脚本。

每轮 1,337 个有序成员，批量 16，共 84 批。末批 9 件另补 7 位。补位参与虚拟计时，分母只计 1,337。逐轮按各窗总刻度除以 1,337 和 1,000,000 得模拟的每片段毫秒数。三轮等权取均值和样本标准差，分母分别为 3 和 2。按 `simulation.rounds` 查各轮，按 `simulation.per_clip_ms` 查汇总。

测试覆盖换件、缺轮、计入补位、丢同步、窗口内读文件、完整流程复用分段输出、用分段和替代独测、混入实测值和改写汇总。来源损坏时停止，恢复同版 F10 和 F13 原件后用原独立摘要重新验封。

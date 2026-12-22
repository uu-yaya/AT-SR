# F08 含球 MP-GCN 的合成分批与完整轮恢复

仅供启动前工程复核。入口只接受 F02 合成训练视图与一次性的 `BatchRecorder`，不接收模型、权重、设备、数据路径或任意执行回调。只读当前静态代码、锁文件与核准配置。训练入口保持关闭。

## 可重复的演练

从工作树根目录使用原项目的本地解释器。以下示例只操作内存对象。

```python
from utils.experiment.preflight_sources import synthetic_view
from utils.experiment.preflight_train_events import (
    BatchRecorder, Interrupted, rehearse, verify_for_selection,
)

view = synthetic_view("train", "train")
run = "fixture-01"
full = BatchRecorder()
receipt, pin = rehearse(view, run_id=run, stub=full)
assert len(full.events) == receipt["planned_events"] == 11050
states = verify_for_selection(receipt, pin, run_id=run)
assert len(states) == 65 and states[-1]["steps"] == 11050

attempt = BatchRecorder(interrupt_after=851)
try:
    rehearse(view, run_id=run, stub=attempt)
except Interrupted as stop:
    prefix, latest_pin = stop.receipt, stop.pin
else:
    raise AssertionError("Expected interruption")
assert prefix["committed_epoch"] == 5
again = BatchRecorder()
restored = rehearse(
    view, run_id=run, stub=again, resume=prefix, resume_pin=latest_pin
)
assert attempt.events[:850] + again.events == full.events
assert attempt.events[850] == again.events[0]
assert restored == (receipt, pin)
```

1. `verify_view` 核对有序的 2,720 个合成成员、原始人体、球及训练监督。核对 41 帧球轨迹的第 10 至 29 个零基位置与人体 20 帧对齐。所有字段的固定摘要来自 F02 同版合成基准。没有测试视图、扰动、修复或历史运行路径。
2. 预检读取训练配置的种子 1、批量 16、65 轮、含球图与四路特征约定。每轮打乱人工成员一次，记录 170 批。记录器只持有匿名成员号、输入摘要、事件位置和符号随机流读数。每批摘要可按 `preflight.digest(event)` 重算。
3. 每轮末尾提交 `boundaries`，保存有序批次摘要、前一状态、符号模型和缓冲、优化器、调度步数、抽样器、加载器和事件随机状态。恢复时先验证外部保存的最新摘要，复算每个已提交边界，再从最后状态继续。请独立保管最新回执的 `pin`，不要用待验件现算摘要。无外部最新登记时，工具无法判断是否还存在更新的完整回执。
4. `interrupt_after` 从本次调用的第一批开始计数。中断发生在该批记录之后、整轮提交之前，首轮未提交时回执与摘要均为空。仅完整的 65 轮可交给 F09。后者通过 `verify_for_selection` 获得每轮的 `epoch`、`steps`、`model`、`buffers` 和 `state_sha256`，复验只重新构造匿名成员号与事件，不读取训练视图、标签或模型。

## 测试与边界

```sh
python -B -m unittest discover -s tests -p 'test_preflight_train*.py' -v
```

故障测试覆盖错运行、半轮、末批未提交、缺采样或随机状态、成员或球更换、后端漂移、额外历史字段和错误摘要。恢复原件后核对连续与重启两条路径的逐批事件及最终凭据。

此处仅核对控制流与输入身份。局部 Python 随机流不代表实际训练的打乱顺序。符号状态只表示演练中的依赖，未创建网络、构建实际特征、优化参数、执行验证、选模或落盘检查点。真实设备、真实进程中断后的恢复、正式凭据和结果仍未验证。

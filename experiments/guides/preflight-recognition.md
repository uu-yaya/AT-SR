# F10 合成识别的逐份封存与复用

本入口只支持内存中的合成预检。调用方必须提供已复核的 [F09 符号身份](preflight-selection.md) 和隔离的 `RecognitionStub`。没有权重读取、真实模型、训练、正式预测或设备执行入口。

## 快速复验

在项目根目录使用本地解释器运行。测试类只构造一次 F02–F09 合成材料。

```sh
.venv/bin/python -B -m unittest discover -s tests -p 'test_preflight_recognition*.py' -v
```

下例演练全矩阵封存和三个离线投影。首次返回的 `pin` 由受控侧独立保管。它绑定元数据和逐份摘要，各投影只读取相应的数组。损坏件不能用自行计算的新摘要替换。

```python
from utils.experiment import preflight_recognition as rec

seal, pin = rec.synthetic_recognition()
verified = rec.verify_recognition(seal, pin)
intervals = rec.verify_recognition(seal, pin, scope="intervals")
timing = rec.timing_plan(seal, pin)
assert len(verified["pieces"]) == 99
assert len(intervals["pieces"]) == 48
assert len(timing["rounds"]) == 3
```

## 使用同批上游

已有 [F05](preflight-pad.md)、[F06](preflight-sor.md)、[F07](preflight-features.md)、F09 时，分别用 `p`、`s`、`f`、`identity` 传入各自的二元组。前三项为封存与独立摘要。F06 须含 9 份补充写回。最后一项为 F09 受控复核返回的身份与独立摘要。只有准备端可以接收 F03 的 `private`。

```python
ticket = rec.prepare_recognition(*p, *s, *f, load_private=lambda: private)

def issue(scope, previous=None):
    stub = rec.RecognitionStub(identity[0])
    return rec.seal_recognition(
        *ticket, *identity, run_id=run, stub=stub, scope=scope, previous=previous
    )

first = issue("4.4")
both = issue("4.5", first)
hit = issue("all", both)
assert [len(pair[0]["new"]) for pair in (first, both, hit)] == [72, 27, 0]
assert hit[0]["calls"] == 0
```

逆序先取 43 份，再新增 56 份。新封存保留全部已验前件的独立副本。前件只要有一处损坏，就在替身接收下一批之前停止。使用原始可信副本及独立摘要恢复后再复核。

集成测试也可一次调用 `seal, pin, context = rec.synthetic_recognition(sample_size=1, with_sources=True)`。仅准备与复核方保管 `context`。它含 `pad`、`sor`、`features`、`private`、`identity`、`run_id` 和 `ticket`。不得将此对象传给预测替身。

## 记录范围与下游读取

- 全量键使用 F02 的 1,337 个有序合成测试成员。每份在 `pieces` 下按方法、条件、轮次命名，例如 `AT-SR:C5:1`。C0 无轮次，原始对照为 `Clean-Ref:C0`。每份 `scores` 是 1,337×8 个 float32 替身分量。`members[i]`、`inputs[i]`、`scores[i]` 对应同一件。
- 每份前 n 件有实际合成窗口，n 可取 1 至 3，默认 1。准备侧核对 F03 的 `source_id` 与匿名 `token`。28 个输入版本中，19 份直接使用 F07，C3、C4 共 6 份接 F06 完整写回后构建特征，C13 三份从 F05 单独补建。下游用 `feature_pin`、`manifest_pin` 及同件 `token` 核查重合来源。
- `cases[i]` 保留原帧、槽位、原球、观测、偏移写回、端点、权重、最终坐标和掩码。`built` 为选定路径的 float64 特征，`features` 为 float32 实参。C14 同时保留 `pre` 和 `post`。替身在接收处核对输入摘要。仅这 n 件支持几何、实际特征变化及端点分析。
- 其余成员分别由输入版本、路径与有序匿名键派生独立符号，未生成片段坐标。默认全矩阵含 99 件实算窗口记录和 132,264 件符号记录。替身只接收匿名张量或符号，八类分量由输入摘要及符号参数、缓冲确定。8,316 次分批调用是替身工作量，不预测真实吞吐或识别表现。
- F11 使用验封结果并在其后独立关联 F02 测试标签。F12 只对照有实际特征的同一成员。F13 使用 `timing_plan` 给出三轮 C5 全部同序成员与输入身份。计时和评分均无需重放 F02–F09 生产过程。

## 方案与停止条件

原始及未处理输入直接构建特征。Mask-Only 只切换屏蔽，Miss-Only 从原始输入填补，Naive-Rep 以相邻候选直接写回并采用原始端点。完整 AT-SR 使用 M-B 和 RMFM。w/o ITRC 重算相邻候选、BLCE 和 SCG，w/o SCG 全写 O-FB 的可用候选，w/o OFMR 只切换端点坐标来源，w/o RMFM 固定最终骨架与掩码，只取屏蔽前特征。

相同实际输入却出现不同得分须停止。非零最大逐项差异不超过 1e−6 且改判时，需对同序两侧各用相同状态独立执行两次 `cold_pair`，另存各自回执摘要。将这两份二元组按 `份名/成员零基下标` 作为 `replays` 传入。复制同一回执、错输入、错输出或同一执行号均会阻断。复验仅覆盖隔离的合成算术替身，不证明真实设备重放或系统级权限隔离。

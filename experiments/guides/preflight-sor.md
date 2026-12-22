# F06 合成偏移修复核验

本入口只支持内存中的 `synthetic-Verify`。F05 的两种划分分别验封。验证取 1 个合成片段，测试取 2 个合成片段。每份计一个条件的一轮，C0 只出现一次。这里不使用真实数据或权重，不产生正式资格或论文结果。

## 复验

在仓库根目录用该仓库的虚拟环境运行。若使用独立工作树，将命令中的 Python 换成原仓库的绝对路径。无需启动实验入口。

```sh
.venv/bin/python -B -m unittest -v tests.test_preflight_sor
```

调用示例中各阶段由同一测试驱动模拟。准备侧保留 `private`。预测侧只接收 F05 封存及独立保存的指纹，评分侧验完两层封存后才调用无参读取器。

```python
from utils.experiment import preflight_pad as pad, preflight_sor as sor

fit, fit_pin = pad.fit.seal_calibration(pad.synthetic_view("calibrate", "train"))
public, private, anchor = pad.prepare_pad("test", sample_size=2)
source, key = pad.seal_pad(public, anchor, fit, fit_pin)
seal, pin = sor.seal_sor(source, key)
sor.verify_sor(seal, pin, source, key)
report = sor.score_sor(seal, pin, source, key, lambda: private)
sor.verify_report(report, seal, pin, source, key, lambda: private)
print(seal["counts"], {k: len(v["rounds"]) for k, v in report["tables"].items()})
```

将准备参数改为 `"validation", sample_size=1` 可查 A2。验证只产出 2.3A2，测试只产出其余六项。F05 已封存完整 PAD-G。测试 16 份中 13 份复用 P2，另 3 份 C7 单列。核验时不重做检测、选点、候选生成或写回。

| 报告键 | 份数 | 核验对象 |
| --- | ---: | --- |
| 2.1 | 9 | D5、D6 的 O0、O2、O-FB 参考帧、候选及实际写回 |
| 2.2A | 15 | D7 在共同有效命中点上比较三个分数，不使用写回后的骨架评分 |
| 2.2B、2.3A1 | 各 10 | D8、D9 的四肢证据、头肩补充、缺证据分支和完整方案 |
| 2.3A2 | 10 | 验证门槛曲线的五档 G2 与独立的 G0 全写 |
| 2.3B、2.3C | 各 16 | D10 的全写、完整方案、等量前 K 和等量随机期望 |

最大参考间隔 6 帧。完整方案在有结构证据时要求分数严格大于 0.18359375。G2 零门槛仍比较分数，G0 接受所有有效候选。实际改变按坐标距离大于 1e-6 计数。偏移误差以全部偏移点为分母，包含未命中点。未扰动修改率只统计原有观测中没有注入偏移或缺失的位置。

每组按同条件、同轮的所有片段汇总。有证据的有效候选共 N 个，完整方案接受其中 K 个。前 K 采用完整 PAD 分数降序，平分按成员顺序、原始人物槽位、帧、关节排序。无证据的有效候选共 M 个，两种等量对照和完整方案均直写，接受数为 K + M。随机对照用精确期望。N 为零、K 为零或 K 等于 N 时，保留描述，排除选择判断。

`report["tables"]["2.3C"]["H7b"][条件][对照]` 分列单项有效轮和共同有效轮。对照为 `topk` 或 `random`。共同轮至少两轮且保留率、拒绝率在共同轮上的平均差均正时，`joint.both_means_higher` 才为真。共同轮不足时为 null。另报 `joint.both_positive` 和对应轮次。

## F07 交接与故障恢复

已有测试封存时可只补 C1、C2、C14 共 9 份。首次即需补齐时可用 `seal_sor(source, key, supplement=True)`。两条路径产生相同内容指纹。

```python
extended, extended_pin = sor.supplement_sor(seal, pin, source, key)
members = sor.sor_handoff(extended, extended_pin, source, key)
```

交接以 F05 token 为键，返回完整 B 轨迹、原始球及完整方案写回的独立副本，字段为 `trace`、`ball`、`full`。25 份中 F07 取 C0、C5、C6、C7 的 10 份及新增 9 份。新增组不进入 F06 评分。验证封存不允许补算和交接。

测试会替换批次、调换同组成员、破坏参考帧、候选、证据、排名及写回坐标，检查读取私有数据之前能否阻断。另改报告分母和 H7b 结论，要求复评拒绝。恢复时取回相同版本的完整原件和原外置指纹，重新执行只读验封与复评。禁止以损坏内容重算指纹代替恢复。该入口未验证跨进程权限、正式规模及文件持久化。

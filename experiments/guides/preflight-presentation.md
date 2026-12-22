# F12 合成图表的来源与离线复验

本入口只用于 `synthetic-Verify`。它记录 17 图、20 表的未舍入读数、筛选和引用关系。输出固定为 `formal_eligible=False`、`rendered=False`、`measured=False`。实际图表绘制、纸质校样、正式来源和正式预登记时点均未验证。

## 在合成预测前登记

在仓库根目录使用项目 Python。先取得独立的登记和摘要，再生成合成测试替身。登记取自 P7 的稳定标识，覆盖母集、排除、分组、轮次、并列、缺例、绘图参数及代码版本。请在验封对象以外保留各次首次摘要。接口可核对登记内容和版本，无法单独证明真实签收时间。

```python
from utils.experiment import preflight_presentation as f
from utils.experiment import preflight_recognition as recognition
from utils.experiment import preflight_scoring as scoring
from utils.experiment import preflight_pad as pad, preflight_sor as sor

rules, rules_pin = f.register_presentation()
R, K, context = recognition.synthetic_recognition(sample_size=1, with_sources=True)
report11, pin11 = scoring.score_recognition(R, K, load_private=lambda: context["private"])

test = context["pad"][0]
public, private, anchor = pad.prepare_pad("validation")
vp = pad.seal_pad(public, anchor, test["calibration_receipt"], test["calibration_pin"])
validation = dict(pad=vp, sor=sor.seal_sor(*vp), private=private)
args = (rules, rules_pin, R, K, report11, pin11)
sources = dict(context=context, validation=validation)
report, pin = f.build_presentation(*args, **sources)
verified = f.verify_presentation(report, pin, *args, **sources)
assert verified["inventory"]["kinds"] == {"图": 17, "表": 20}
```

再次复验时只调用最后的 `verify_presentation`，传入原报告、原摘要、原登记和原封存。它从同批次 F03、F04、F05、F06、F07、F10、F11 重新核算并比对整份记录。禁止通过补件、重新检测、写回、构建特征或重新预测来掩盖损坏。标签及参照只在预测完整封存后的评分侧使用。

## 从读数回查成员

每项按 `items[稳定标识]` 查找。`locator` 定位章节，`values` 保存数值、分母和案例，`value_pin` 绑定内容。`sources.windows` 逐轮列出条件、成员、视频、锚帧、token，`references` 区分仅供参照的窗口，`pieces` 回指顶层同名的 F10 预测份和有序成员摘要。训练统计另有 `training` 标识。`provenance` 分列测试与验证上游。

| 组 | 项数 | 核对范围 |
| --- | ---: | --- |
| A | 3 | F03 冻结权重及 C4/C13 各轮计划和实际入选。图 14 与表 24 使用额外的人工分片 |
| B | 4 | D13、D14 和图 19。C2 双边界均须可比，C14 在同一剩余点取至多三组依赖分量 |
| C | 7 | F05 检测、阈值、转移及案例。D4 七档加 C5、C6 共 27 份，按各自端点逐点回查 C4 |
| D | 12 | F06 插值、证据、门控、等量选择与写回。密度含近似不变点，等于门槛时拒绝 |
| E | 4 | D11、D12 和图 18。分别保留人工缺失、全部显式缺失、可评价点、端点抵消、输入变化及预测片段分母 |
| F | 7 | F10、F11 逐轮预测、表行、预测状态、共享抽样索引及图 20 片段和点例 |

- 图 14、表 24 将 F03 单份合成分布按关节交错切成 31 个**人工分片**，重算六档和 186 次留一统计。记录 `observed_videos=False`。原样本摘要、P99.9 的全精度权重和 F03 来源摘要保持不变。分片不能证明 31 个训练视频的实测稳定性。
- 合成识别保留 99 份、每份 1,337 个替身成员。每份仅前 `sample_size` 个具备实算几何，其余保留符号身份。示例中图 D3 的测试检测样本仅覆盖一个合成视频，其他视频标明未覆盖，16 视频等权值留空。
- 表 59(a) 的 50 份包含 C0 的原始和完整两份。D14 只检查 C2、C6、C14，C0 单列参照。图 18 与 D14 的交集仅含 C6。图 19 逐点核对帧、槽位、边界及实际输入分量。
- 图 20 优先从 C5 配齐两类合格片段，再尝试 C6，最后分别查找。每类取首个合格轮，按带符号差的中位数选片段，再在接受、移动且有益的点中选例。空例保留各轮母集与原因。已声明成员缺失、损坏或换件时停止，须恢复原件后以原摘要重新复验。

## 查看变更影响

先用上述入口通过完整验封。预览只返回影响范围、可复用读数和需重新登记的步骤，不改写报告或自动执行重算。

```python
from utils.io import read
from pathlib import Path

checked = (verified, pin, rules, rules_pin)
token = verified["pieces"]["AT-SR:C5:1"]["tokens"][0]
style = f.preview_change(*checked, "color", item="prediction-states")
population = f.preview_change(*checked, "denominator")
affected = f.preview_change(*checked, "input", token=token)
spec = read(Path("experiments/examples/presentation-c5-flips.json"))
addition = f.preview_change(*checked, "addition", extension=spec)
```

配色复用原读数。更换 C5 翻转分母需另行登记并回到逐件判断。更换实算输入按 token 确定需重核的依赖项。仅接收已登记的 C5 翻转派生展示示例，它复用原三轮 PF、NF 和分母，原 37 项保持不变。

## 定向自验

```sh
python -B -m unittest -v tests.test_preflight_presentation tests.test_preflight_presentation_overlap
```

测试覆盖 JSON 往返、禁调用预测与检测、未登记规则、同数换件、缺例和分箱、双边界、相反端点位移抵消以及非首轮损坏。旧 P7 档案读取器会引入模型依赖，因此此处直接读取已验封的内存记录，用相同网格规则复建合成读数。

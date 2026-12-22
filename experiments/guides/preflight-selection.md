# F09 合成验证封存、选模与下游身份

仅限内存中的合成工程核验。F02 提供有序人球视图和另行保管的合成验证标签。[F08 事件演练](preflight-train-events.md) 提供 65 个符号状态。F09 不读取真实数据、历史权重或训练标签，不加载模型。正式身份和正式执行入口均保持关闭。

## 从合成事件到唯一交接件

从工作树根目录使用项目本地解释器执行示例。控制方独立保管首次生成的各个摘要。下面将交接步骤写在同一示例以便复核，各角色只需接收相应函数列出的参数。

```python
from utils.experiment.preflight_sources import synthetic_view
from utils.experiment.preflight_train_events import BatchRecorder, rehearse
from utils.experiment.preflight_selection import (
    ValidationStub, seal_validation, select, review, verify_identity,
)

run = "fixture-01"
training = rehearse(synthetic_view("train", "train"), run_id=run, stub=BatchRecorder())
series = seal_validation(
    synthetic_view("validate", "validation"), *training,
    run_id=run, stub=ValidationStub(),
)
report, report_pin = select(*series, *training, run_id=run)
assert report["validation_events"] == 50245
assert report["validation_batches"] == 3185
assert report["epoch"] == 3
identity, identity_pin = review(report, report_pin, *series, *training, run_id=run)
handoff = verify_identity(identity, identity_pin, run_id=run)
assert handoff["epoch"] == 3 and handoff["formal_eligible"] is False
```

- 封存端 `seal_validation` 先核对 F08 的运行、成员和所有完整轮，再确认 F02 验证投影。每轮按 48 批各 16 件、末批 5 件封存 773 个有序八类得分及批次摘要。替身每八轮重复类别顺序，得分值随本轮符号状态与输入摘要变化。输出为完整序列和独立摘要。
- 评分端 `select` 先复核 65 轮的全部批次、成员、原始分量、状态和封存摘要，才调用一次 `load_private("validation")`。默认使用 F02 合成标签。每轮按片段累加整数判对数，取首次最高轮。重载同次获选符号状态后复核 773 件得分与全部批次。
- 受控复核端 `review` 使用原始摘要核对报告、序列和事件，重新评分并复核获选状态，返回 `report["identity"]` 与 `report["identity_sha256"]`。两者分开交接。
- F10 只接收交接件、独立保管的身份摘要和运行号，调用 `verify_identity(identity, identity_pin, run_id=run)`。核对 `model`、`buffers`、`epoch`、`state_sha256` 与实际替身一致。此接口不重读训练和验证资料，不能单独证明选模经过，不能用待验件重新生成的摘要替换原凭据。

## 复验与反例

```sh
python -B -m unittest discover -s tests -p 'test_preflight_selection*.py' -v
```

该合成例的第 3、11、19、27、35、43、51、59 轮均判对 170 件，故选第 3 轮。若把 5 件尾批与 16 件整批等权平均，会误选第 7 轮。测试还覆盖丢失最后一轮的末批、混入标签或测试划分、替换成员或得分分量、错运行、重载前更换缓冲、选择较晚并列轮、历史状态或正式用途。出现异常须恢复原件并使用原摘要复核。该演练不证明任何识别性能、真实权重重载能力或正式模型资格。

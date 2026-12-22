# F04 合成 PAD 标定与独立验封

从仓库根目录使用项目本地解释器执行 `python -B -m unittest -v tests.test_preflight_calibration`。只在内存中处理 F02 单域合成训练人体。没有真实标定、模型训练、推理或正式许可。

## 交接方法

```python
from utils.experiment.preflight_sources import synthetic_view
from utils.experiment.preflight_calibration import (
    seal_calibration, verify_calibration, inspect_calibration, parameters,
)

view = synthetic_view("calibrate", "train")
receipt, pin = seal_calibration(view)
del view
summary = verify_calibration(receipt, pin)
report = inspect_calibration(receipt, pin)
choices = parameters(receipt, pin, "1.3B")
```

封存端先验全体有序训练成员、角色及原始人体内容。受控侧独立留存首次返回的 pin。复验仅使用回执、原摘要、当前代码和静态配置。不重新生成训练输入，不执行检测或标定。只有取出的参数交给相应下游。

| 请求 | 提供内容 |
| --- | --- |
| 1.1、1.4、1.2-fixed | 完整 PAD 的冻结全局阈值。固定阈值的峰值分析不读取移除 PeakFilter 后另标定的阈值 |
| 1.2 | 冻结全局阈值与三个消融的合成阈值。ScaleNorm 用像素，其余为躯干长度倍数 |
| 1.3A | 五档合成全局阈值，按 0.1%、0.2%、0.5%、1%、2% 排列，保留并列 |
| 1.3B | 冻结全局阈值和按 COCO 顺序的 17 个合成关节阈值 |
| grouping | 评分分组使用的参考向量模长及参考躯干尺度中位数。等于中位数归高组或大组 |

## 数值与故障检查

冻结协议的目标比例是 0.5%，全局阈值是 1.330834063894972。每项交接的 origin 区分冻结协议与合成计算。F02 的 2,720 个匀速片段有 8,138,240 个可判定中心，25 个合成阈值均为零。这些结果只能检验工程流程，不能验证真实训练分布。独立非零算例中，272 个合格中心筛峰后仅有两个非零值 1 和 2。线性分位位置为 269.645，插值所得阈值约为 0.645。取消筛峰后分位两端都为 1，等于阈值不报警。

索引对每条内容单独取摘要，另由合成基准核对索引和训练来源。外部摘要绑定索引与版本。版本、用途登记或索引不可信时整份拒绝。明细改值使全量复核失败，inspect_calibration 列出具体受损项与关联请求，其他独立参数仍可按原摘要核验。恢复需取回同版可信原件并用原 pin 复验。

# F05 合成 PAD 封存与只读评分

仅限仓库根目录的本地环境。运行 `python -B -m unittest -v tests.test_preflight_pad`。本项只用 F02 至 F04 的合成夹具，未处理真实片段或调用识别模型。每份抽取合成名册前 1 至 3 个成员，默认 1。测试 43 份、验证 10 份共用完整 PAD，超出实验 1.1–1.4 的份只给后续上游留存。各实验计数取 matrix，actual_records 记录实际抽取的记录数。

```python
from utils.experiment.preflight_sources import synthetic_view
from utils.experiment.preflight_calibration import seal_calibration
from utils.experiment.preflight_pad import (
    prepare_pad, seal_pad, verify_full_pad, score_pad, verify_report,
)

receipt, cal_pin = seal_calibration(synthetic_view("calibrate", "train"))
public, private, anchor = prepare_pad("test", sample_size=1)
seal, pin = seal_pad(public, anchor, receipt, cal_pin)
traces = verify_full_pad(seal, pin)
report = score_pad(seal, pin, lambda: private, load_calibration=lambda: receipt)
verify_report(report, seal, pin, lambda: private, load_calibration=lambda: receipt)
```

准备侧单独保管 F03 的 private、初始 anchor 和 F04 的原始摘要。预测接收匿名观测并按用途核验标定参数，不读取扰动清单和评价参照。受控侧另存首次返回的 pin。独立评分前先验全部预测和五帧资格，再读分界与真值。验证分区不取分界。接口在内存中演练交接，不提供操作系统级隔离。摘要与待验副本同时被替换后不提供外部来源保证。

## 复核范围

- 1.1 的 16 份按各自判定资格计算覆盖率、召回率、精确率和未扰动点报警率。空分母保留空值。九格按无临时填补方案为行、完整 PAD 为列，顺序为不可判定、可判定未检出、检出。loss 为第三行前两格之和。recovered_missed 是第一行第二格，persistent_miss 是第二行第二格。
- 1.2 共 13 份。完整方案与三个消融共用判定资格。C4 的 fixed_peak 使用固定阈值比较筛峰前后，分别统计偏移点、超过固定阈值的偏移点与去重邻点。C0 按参考向量模长，C3、C4 按原始参考躯干尺度分组。分界只在评分端读取。
- 1.3 A 在验证 7 份使用五档合成参数，1.3 B 在测试 13 份按冻结全局阈值和同版合成逐关节阈值复算，按五组身体部位登记。F02 匀速样例的合成阈值均为零。完整方案冻结阈值为 1.330834063894972。
- 1.4 的 27 份按成员和轮次核对七档方向及位置，四种互斥结局按不可判定、未成峰、峰值未超阈和命中排列。C4、C5、C6 另核记录的端点、缺失和人工偏移之间的对应。1.2 至 1.4 测试去重为 28 份。

F06 按匿名 token 读取 verify_full_pad 返回的完整轨迹。pad_handoff 另带同件球轨迹。两者均不读取评分真值或补算检测。故障时保留失败材料，恢复同版可信原件后用原摘要重新核验。

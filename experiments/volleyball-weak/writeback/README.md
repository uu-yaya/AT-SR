# WS-4　同一验证输入下的选择性偏移修复

[本批次结果](../results/ws-writeback-20261227/README.md) · [固定设置](protocol.yaml) · [上轮 PAD 比较](../results/ws-validation-20261226/README.md)

## 比较范围

只使用 WS-41 的 773 个验证片段。直接读取上轮封存的全局与逐关节报警阈值，0.4% 来自补充网格，0.5% 来自原定网格。每套方案在每个输入上各自产生报警掩码、独立参考帧和骨段证据，均按同一套 SOR 规则决定是否写回。每段含一个原始输入、三种抽样方式、三轮配对位置与两个偏移倍数，共 19 份输入。保留原有槽位和原生缺失，不按跟踪编号重新关联。临时填补仅用于检测和候选构建。此处在偏移校正骨架上结束，不执行 OFMR、识别训练或测试。

## 运行与核对

从 AT-SR 根目录调用锁定环境。需要保留上轮 `workdir/ws-validation-20261226` 的公开输入、封存预测、受限评分明细，以及 PAD 训练集标定回执。若只需核对结果归档，在 `results/ws-writeback-20261227` 中运行 `shasum -a 256 -c SHA256SUMS`。下列命令使用新的本地批次名，重复运行需换名。

```bash
set -e
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ws=experiments/volleyball-weak
export PYTHONPATH="$PWD:$PWD/models:$PWD/$ws/pad:$PWD/$ws/validation:$PWD/$ws/writeback"
run=ws-writeback-replay-01
for step in seal evaluate stability parity diagnose; do
  nice -n 12 uv run --locked --no-sync python -B -u "$ws/writeback/$step.py" --run "$run"
done
```

1. `seal.py` 复核上游输入、两套不同存储方式的报警位、原始分数与可判定掩码，逐片段保存独立候选坐标、接受决定、证据分支和参考帧。索引顺序为方案、输入版本、帧、人物槽位、关节，均从 0 开始。按槽位拼批时，每个输入的时间轴独立。单段内的所有决定基于写回前的输入。
2. `evaluate.py` 要求整批封存完成，才读取扰动真值、原始尺度与配对清单。逐轮核对上轮目标数、报警数和命中数，按片段累加误差，用分位数的线性插值计算修改距离中位数及 P95。`audit_writeback.py` 用原始和受扰坐标之差重新识别偏移位置，重建整窗输出，独立核对 76 行计数、误差和距离。以 `audit.json` 与 `receipt.json` 同时存在且摘要一致作为评分完成依据。
3. `stability.py` 分别单独保留与逐一去掉每个视频，按有效点数重新汇集分子分母，再按轮等权。该项检查仅评估结果对视频构成的敏感程度。
4. `parity.py` 取每个验证视频名册中的第一段，逐份输入、逐方案调用不拼批的 SOR 参考实现，比较索引、候选、接受决定、参考帧与候选来源。仅调用已有原生窗口修复函数，不加载 NBA 数据。

5. `diagnose.py` 在评分完成后按结构证据分解 C0 的修改距离，并按偏移位置对齐两套全局方案。仅一套写回时，另一套使用该点的实际受扰误差。各组误差差值之和除以当轮全部偏移点数，与原配对差逐轮核对。

本批的封存配置中，`extra_score` 对上轮补充评分回执的摘要转录少了两个字符。此字段不参与生成报警或写回。为保留原始封存证据，评分先校验上轮 `comparison/receipt.json` 的完整 SHA-256，再从该回执读取两份原始评分摘要并复核逐轮表。实际采用的完整摘要与旧记录见[评分校验记录](../results/ws-writeback-20261227/scoring_provenance.json)。重跑本批时保留原配置即可。

## 评分字段

- `G004、J004、G005、J005` 按全局 0.4%、逐关节 0.4%、全局 0.5%、逐关节 0.5% 排列。`C0` 只有一次原始输入，`C3` 和 `C4` 分别是 1L 和 2L。相同抽样组及轮次的两种偏移共用位置和方向。
- `nme_off` 按全部人工偏移点汇集，包括漏检、无法构建候选和门控拒绝。每个点的欧氏距离以扰动前该槽位的参考躯干尺度归一化。`beneficial`、`harmful` 分别统计偏移点写回后归一化误差降低、增加超过 0.000001 的点数。
- `umr` 以全 41 帧原始有效观测中未受人工偏移的点为分母，分子为实际移动超过 0.000001 像素的点数。仅对这些点计算 `median_px、p95_px、mean_px`。辅助量 `background_px_per_1000` 是每千个未扰动点的累计修改距离，便于辨别少修改与小幅修改。整体 UMR 按比例存储，展示为百分数时乘 100。
- `accepted` 包含所有被接受的候选，`modified` 只数实际修改的未扰动点。`no_evidence` 统计无可用结构证据而直接接受的候选。`gate_rejected` 单独计有效候选遭拒，`no_candidate` 计候选不可用。修改片段数按单轮片段去重。
- `paired_rounds.csv` 按方案名中前者减后者，`paired.csv` 报告共同有效轮差值的均值和样本标准差。空单元格表示无定义，原始输入没有偏移修复误差或跨轮标准差。


## 本批检查

```bash
uv run --locked --no-sync python -B -m unittest discover -s tests -p 'test_volleyball_weak*.py'
uv run --locked --no-sync python -B -m unittest tests.test_sor_writeback tests.test_sor_candidates tests.test_sor_blce tests.test_sor_gates tests.test_sor_offsets tests.test_pad_calibration tests.test_pad_metrics tests.test_pad_policies tests.test_pad_transfer tests.test_pad_sweep
```

本次运行名为 `ws-writeback-20261227`，前一组 42 项，后一组 67 项。校验用单线程 CPU，未启动模型训练。原始生成图绑定本批评分记录，见[图件验收单](figure/验收单.md)。

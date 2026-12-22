# F11 封存预测的离线评分

只使用 [F10](preflight-recognition.md) 的合成封存和同批 F03 评分材料。F02 合成名册的 16 个视频共 1,337 个有序成员。沿用 P6 行定义和合成抽样配置，视频号和每个视频的片段数取本轮 F02 名册。所有分数来自算术替身，不能据此判断识别效果或给出正式区间。

## 复验同一批材料

在项目根目录使用项目环境运行 `python -B -m unittest -v tests.test_preflight_scoring`。下例的 `R, K, context` 由 F10 首次创建，K 为外部独立保管的摘要。评分和再验不创建预测、不加载模型，也不重建检测、写回和特征。

```python
from utils.experiment import preflight_scoring as sc

load = lambda: context["private"]
report, pin = sc.score_recognition(R, K, load_private=load)
checked = sc.verify_scoring(report, pin, R, K, load_private=load)
subset, subset_pin = sc.score_intervals(R, K)
assert subset["intervals"] == checked["intervals"]
```

`score_recognition` 先验 99 份预测，随后调用 `load_labels("test")` 和 `load_private()`。默认只读 F02 的独立合成标签。完整复评还要用原 F03 私有包核对实算点。仅供 F12 读签收记录时，`verify_scoring(report, pin, R, K)` 核验原外置摘要与 F10，复算类别统计和区间，局部实算窗读已签收明细。独立区间投影仅验必要的 48 份，不读坐标评分真值。

## 查找比较成员

- 表 59(a) 的 `clean`、`raw`、`full` 是份名。C0 的受扰对照引用原始预测。损失为原始减受扰，收益为完整减受扰。`sampling_compare` 单列 C4 减 C13。
- 表 59(b) 有八行主表及四项 `auxiliary`。表 61 按模块登记比较条件，表 62 有八行消融。每轮 `a` 为对照，`b` 为完整，`pp` 为 100 × (PF − NF) / n。C5、C6 的四项主对照共 16,044 对。`references` 绑定同序成员、输入与八类得分。对任一下标 i，依次查 `members[i]`、`roster[i]`、`labels[i]`、`predictions[份名][i]` 和 F10 同份 `inputs[i]`、`scores[i]`。
- 表 60 的 24 行保留原始、受扰、完整三位正误码。PF 为 101 与 001，NF 为 110 与 010。错到另一错另计。图 17 保留 C5 各轮混淆矩阵及按类归一化后的等权平均。
- 每份前 n 件为实算窗口，n 为 `sample_size`。表 62(b) 的局部变化、数值输入变化只在这 n 件核对。其余为符号摘要，不能据此认定坐标或特征值发生改变。预测变化、PF、NF 各以 1,337 件计。`denominators` 分列。
- 图 18(a) 查 OFMR 行的 `rounds[].cases[].figure18a`，逐缺失点核端点、权重、原生状态与坐标。图 18(b) 查 `figure18b`，仅含原始正确且受扰错误的成员，四格列和对应 101 和 100。图 19 的 C14 三态可按 F10 同件回查 [F07](preflight-features.md)。
- C5、C6 的 `association` 保留原始依赖有效、三态有限的共同分量，包括只受偏移影响及数值未变者。实验 3.2 的人工剩余缺失依赖是另一分母。位图按 Base64、小端位序展开为 4 × 4 × 20 × 216。图 20 的 `corrected` 收 101、001，`still_wrong` 收 100、000。有偏移误差参照且完整减受扰的未舍入均差严格为负才入候选。局部获益还要求已接受、位移和归一化误差降低量都超过 10⁻⁶。

## 视频级区间

四项主对照与八项消融共用 `sampling.indices` 的 10,000 × 16 个视频索引。每次抽样按重数计入重复视频的全部片段。逐片段展开和按视频加权分别复算各轮净判对数。各轮按当次片段数求 MCA 差，再三轮等权平均，单位为百分点。缺类抽样保留。两侧分位数用精确分数线性插值，2.5% 和 97.5% 的端点触零或跨零均记为 `includes_zero`。12 项均为固定替身下的逐项检查，不作同时覆盖保证。

错绑标签、缺件、错轮、重数或方向冲突都会中止相应复核。保留失败副本，恢复同版可信记录和原始外置摘要再复评。只修复独立投影时，其他范围不随之获得通过状态。

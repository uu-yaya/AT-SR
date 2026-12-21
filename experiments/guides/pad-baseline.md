# P2 完整 PAD 冻结基线

本入口只核对 Verify 范围内的输入身份和完整 PAD。沿用 P0 已登记的观测、偏移位置和方向，不重抽。完整 PAD 使用冻结的 PAD-G。这里没有训练标定，也不生成消融、配对或分组结果。

## 查询实验范围

将下面的 YAML 单独保存为 `plan.yaml`，执行 `uv run --locked atsr-inputs --prepare-pad --experiment plan.yaml`。输出路径指向 `plan.json`，只含计划，不打开测试输入。

```yaml
schema: atsr.pad.plan.v1
mode: Verify
adapter: volleyball_hrnet
```

按数据集的 `p0-batches.yaml` 查询 `plans`。1.3 A 的验证集有 7 份共 5,411 条。与 P1 验证回查重合的是 C0 和 C4，共 3,092 条。测试计划中，1.2 和 1.3 B 的 13 份相同。1.4 A、B 分别有 21 和 9 份，合计去重为 27 份。测试并集共 28 份、37,436 条。这些数目不能作为检测结果。

## 单取与合跑

在独立目录保存 `input.yaml`，将路径和 SHA-256 替换为对应 P0 批次的验收回执及其文件摘要。批次须已通过，全部请求成员均须有同版封存和来源。真实 Verify 仅允许验证集 1.3 A 的子集。C5 不在此范围。

```yaml
schema: atsr.pad.baseline.v1
mode: Verify
purpose: 1.3A
scope: registered-Verify
split: validation
conditions: [C3]
batch_receipt: /path/to/accepted-receipt.json
batch_sha256: "<SHA-256>"
```

合跑将 `conditions` 改为 `[C0, C3, C4]`。有扰动时可加 `draws: [2]` 等不重复的 1–3 轮子集。省略时包含全部三轮。C0 只有一份，轮次和种子为空。单取 C0 不接收 `draws`。合成夹具用 `synthetic-Verify`，与登记来源一致时还可按 `split: test` 选取 `purpose: "1.2"`、1.3B、1.4A 或 1.4B 的范围。真实测试集检测始终关闭。

```sh
ticket=$(uv run --locked atsr-inputs --prepare-pad --experiment input.yaml)
run=$(uv run --locked atsr-predict --pad "$ticket" --run-name baseline --pad-scheme B)
private=$(dirname "$(dirname "$ticket")")/private.json
uv run --locked atsr-score "$run" --pad "$private"
uv run --locked atsr-score "$run" --pad "$private" --rescore
```

各入口可用上一步输出的绝对路径分开运行。使用同一输入重做预测时换用新运行名。预测只读公开票据和受限观测，完整 PAD 的临时坐标、缺口端点、参考向量、尺度、资格、失效原因、分数、峰值及报警按成员封存。评分验封后才关联评价数组，核对 `offsets` 中的位置清单、方向和成员身份。复评分只新增评分文件。

按 `rounds[].reported` 读取对外指标，数值为比例。C0 只呈现 Cov 和 UAR，Rec、Prec 展示为“—”。`metrics` 保留可复算的整数分子和分母，含 C0 的报警数。成员错轮、替换、重复、方向失配、损坏或越权读取中止对应运行，故障回执保留首差。

P1 配置 `atsr.pad.verify.v1` 继续使用原有 A/B 定义，不能借用 P2 入口运行 A。不同源码版本的封存按各自产生版本复核，跨版本只比较实际共同成员与逐点内容，不改签旧回执。

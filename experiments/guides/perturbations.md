# 怎样设计扰动，并让不同条件可以比较？

[返回实验指南](../README.md)

先决定比较中要固定什么。想看同一受扰输入经不同方法处理后的差别，把方法列在同一个条件下。想比较“有缺失”和“无缺失”时同一批偏移点的处理效果，则要建立两个条件，并显式配对它们的偏移位置与方向。

## 每一个百分数以什么为单位？

| 要制造的扰动 | 写在 `operations` 中的字段 | 实际抽取什么 |
|---|---|---|
| 随机丢失一些关节 | `missing: {mode: point, percent: 10}` | 每个原有观测位置以 10% 概率被遮挡。单个片段的实际缺失比例会浮动 |
| 连续丢失某个部位 | `missing: {mode: part, percent: 20, length: 4}` | 从窗口内至少有一次观测的球员 × 五个部位中抽组合。每个组合随机选连续 4 帧，只有原先有观测的位置计入人工缺失 |
| 将单帧坐标移开 | `offset: {percent: 5, pixels: 20}` | 在允许的窗口帧段内选关节位置，每点沿随机方向移动 20 像素。也可将 `pixels` 换为 `torso_lengths`，按该球员的躯干长指定距离 |
| 缺失和偏移并存 | 同一 `operations` 下同时写 `missing` 和 `offset` | 最终偏移中心须在缺失后仍有观测的位置。独立条件与配对条件计算偏移目标数的时机见下节 |
| 保留原样 | `operations: {}` | 保留原始姿态观测，用作受扰前对照。原数据自带的缺失仍可存在 |

百分数填写 0 至 100 的整数。五个部位是左臂、右臂、左腿、右腿及头部。部位抽样数按“比例 × 组合数”取最近整数，正比例且有可选球员时至少抽一个组合。`length` 默认 1，部位遮挡可设 1–15 帧且须容纳在窗口内。头部与手臂包含的关节数不同，同样抽 20% 的组合，实际少掉的点数也可能不同。[缺失生成规则](../../utils/experiment/inputs/missing.py)

例如，要比较原样和三种逐点缺失比例，可用这段**局部 YAML**替换实验的 `conditions`。只做坐标评价时，沿用首页的 `methods`、空识别器和坐标指标设置。

```yaml
conditions:
  - {id: original, seed: 42, operations: {}}
  - {id: missing05, seed: 42, operations: {missing: {mode: point, percent: 5}}}
  - {id: missing10, seed: 42, operations: {missing: {mode: point, percent: 10}}}
  - {id: missing20, seed: 42, operations: {missing: {mode: point, percent: 20}}}
```

## 偏移条件应单独生成，还是放入同一配对组？

| 设计选择 | 独立条件 | 跨条件配对 |
|---|---|---|
| 种子放在哪里？ | 每个条件有自己的 `id` 和非负整数 `seed`。程序按片段派生缺失、选点和方向的随机流 | 在 `pair_groups` 中指定组种子。成员写组名、从 1 开始的 `draw` 和位移幅度 `magnitude` |
| 偏移目标数的分母 N | 先排除本条件人工缺失的位置，再计数帧段和尺度合格位置 | 在人工缺失**之前**计数帧段和尺度合格位置，然后在同组同次重复各成员的共同可见位置中抽取 |
| 能固定什么？ | 同一输入版本供全部方法和模型使用。给多个独立条件填同一个种子，不保证偏移点两两匹配 | 同片段、同组、同 `draw` 的各成员共享偏移位置和单位方向。给成员不同 `magnitude` 即可比较距离。改变 `draw` 可产生另一轮重复 |

两种设计都按 `floor(N × percent / 100 + 0.5)` 确定目标数。`frame_range: [2, 18]` 表示窗口内从索引 2 到 17，左闭右开。默认从索引 2 到倒数第三帧（含）。`min_gap` 是同一球员同一关节两次偏移的最小帧索引差，默认 1。`sampling: uniform` 等概率排列候选。`weighted` 要提供每个关节的非负有限权重，COCO17 使用规范顺序的 17 个数。零权重位置可计入目标数的分母，但不能被抽中。帧间距还会进一步减少能选的位置。

以下为**局部 YAML**。同一轮里，`clear` 和 `gap` 都施加 20 像素偏移，只有 `gap` 另加逐点缺失。若需第二轮，在 `conditions` 再加两个名称唯一的成员，都指定 `draw: 2`。两轮分别保留其条件 ID，以便按重复汇总。

```yaml
pair_groups:
  comparison: {seed: 42, unit: pixels, percent: 5, frame_range: [2, 18], min_gap: 2}
conditions:
  - {id: clear, pair_group: comparison, draw: 1, magnitude: 20}
  - id: gap
    pair_group: comparison
    draw: 1
    magnitude: 20
    operations: {missing: {mode: point, percent: 10}}
```

历史 P4/P5/P6 的[完整实验 YAML](../examples/paired-volleyball.yaml)同时配置了加权抽样、三种缺失条件、两个模型和预测对照。它在原目录中使用相对配置路径。需要自己的输出目录时，先用模板建实验，将示例的 `pair_groups`、`conditions`、`comparisons` 等研究设置复制到新 YAML，保留新模板生成的数据、模型和修复配置路径。

## 如何核对尺度、目标数和实际点数？

按躯干长注入时，先在**人工扰动前**找出同一球员左右肩和左右髋均有效的帧，求肩中点到髋中点的欧氏距离，再取跨帧有限正距离的中位数。使用配对组的 `min_scale_px` 时还要满足尺度下限。这个尺度用于生成已知的人工偏移。检测器另从它能看到的骨架估计自身的归一化尺度。[偏移生成器](../../utils/experiment/inputs/offset.py) · [冻结检测配置](../../atsr/resources/volleyball/atsr_1.0.0.yaml)

运行 `atsr-inputs` 后，打开它打印的目录，在 `manifest.json → files → 片段 ID → injection` 核对该片段的抽样记录。

- `target_denominator` 是取目标数用的 N。`available_positions` 及 `available_positions_per_slot` 是应用共同可见性、正权重等限制后、执行帧间距限制前的可选位置数。二者可能不同。
- 需要尺度时，`valid_scale_frames`、`scale_px`、`excluded_scale_slots` 逐球员记录可用尺度帧数、尺度及排除的槽位。按像素指定幅度且未要求尺度时，无需这些字段。
- 若无法选够点，检查报错中的目标数、可选数、帧段、正权重和间距。若提示某球员失去最后一个观测，核查读取器的占用掩码。要保留“在场但整窗不可见”的球员，需提供有来源依据的显式占用状态。[占用与观测的区别](dataset-readers.md)

评分后，从 `results/<运行名>.json` 读取实际缺失及偏移数量。不同重复的条件各占一项。研究报告若要给出跨重复均值，还应说明采用每次重复等权还是按点数汇总。[坐标指标与分母](results.md) · [历史抽样流复现](replay.md)

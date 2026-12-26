# 弱监督 Volleyball 验证集上骨长偏差接受阈值对修复误差与未扰动点修改率的影响

[高清 PNG](ws41-scg-calibration.png) · [矢量 PDF](ws41-scg-calibration.pdf) · [可编辑 SVG](ws41-scg-calibration.svg) · [图中数值](readings.csv) · [验收单](../../../scg/calibration_figure/验收单.md)

在 WS-41 的 773 个验证片段上，PAD 使用全局阈值，训练集目标报警比例为 0.4%。两种回退规则共享 49 个非负骨长偏差接受阈值。有效候选缺少结构证据时，F1 直接接受候选，F2 保留输入观测。曲线连接已评估的阈值，竖点线标出原迁移档 0.18359375，圆点与方块分别标出两种规则在全验证集上的排序首位。

(a)、(b) 为 1L、2L 下的偏移修复躯干归一化平均误差。L 为参考躯干尺度。每轮计算全部人工偏移点的平均误差，先在同一条件下对三轮等权平均，再对同幅度的条件等权平均。1L 包括 Off-1L 及其与离散随机缺失的复合条件。2L 包括 Off-2L 及其分别与离散随机缺失、连续 5 帧局部缺失的复合条件。横向点划线表示误差上限，按两种幅度分别保留全部有效候选直接写回方案（G0）至少 95% 的修复收益。(c) 先逐条件求全窗未扰动点修改率，再对 8 个条件等权平均。原始输入计一次，其余条件各三轮。(d) 逐一排除 8 个验证视频，每次在余下 7 个视频上重新计算门槛和排名。两列分开报告通过两项门槛与在本规则内仍排名第一的次数。

## 怎样看这张图

**首位取决于通过两项门槛后的修改率。** 在非负候选中，两种规则的最低平均偏移误差都出现在零阈值。阈值提高后，写回减少，未扰动点修改率随之降低，同时更多人工偏移被保留。F1 有 42 档、F2 有 41 档通过两项门槛。按未扰动点修改率从低到高分别排序，F1 的首位为 1.1015625，F2 为 0.91796875。与原迁移档相比，两者均减少了修改，也都留下了更高的偏移误差。

**1L 先限制继续提高阈值。** F1、F2 各自首位的下一档分别为 1.27734375 和 1.1015625。对应的 1L 误差升至 0.7633、0.7241，均超过 0.7054 的上限。此时 2L 误差分别为 0.5648、0.5829，仍低于 0.9358 的上限。计算与排序采用未舍入值。

**全验证集的首位对视频构成敏感。** 两个首位档在 8 次留一复核中均有 6 次通过。分别排除视频 2 或视频 40 时，两者均未通过重新计算的 1L 门槛。F1 仍排名第一 5 次，F2 为 2 次。原迁移档在两种规则下均通过 8 次。这些次数描述视频构成对选档的影响，未用于自动冻结阈值。

## Effect of the bone-length deviation acceptance threshold on repair error and changes to unperturbed observations

On 773 WS-41 validation clips, the global PAD threshold targets a 0.4% alarm rate on the training split. At each of 49 shared nonnegative thresholds, F1 directly accepts a valid candidate without structural evidence, while F2 retains the input observation. The vertical dotted line marks the transferred threshold of 0.18359375. The circle and square identify the top-ranked candidates within the two policies.

Panels (a) and (b) show mean offset repair error normalized by reference torso scale L, averaged equally across draws within each condition and then across conditions of the same amplitude. The horizontal lines mark the limits required to retain at least 95% of the gain from accepting every valid candidate. Panel (c) shows the full-window unperturbed-point modification rate averaged equally over eight conditions. Panel (d) reports how often a candidate passed both limits and how often it ranked first after excluding each validation video in turn. Ranking prioritizes lower modification rates among qualifying candidates. Both leading thresholds passed in six of eight checks.

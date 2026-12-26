# 弱监督 Volleyball 验证集上四种 PAD 阈值方案的偏移修复误差与未扰动点修改情况

[矢量 PDF](ws41-sor-writeback.pdf) · [高清 PNG](ws41-sor-writeback.png) · [可编辑 SVG](ws41-sor-writeback.svg) · [图中数值](points.csv) · [来源复核](verification.json) · [验收单](../../../writeback/figure/验收单.md)

固定 SOR 的参考帧搜索和写回规则，在 8 个验证视频的 773 个片段上比较全局阈值（空心圆）与逐关节阈值（实心方块）。每条横线连接同一输入条件、同一训练集目标报警比例下的两个方案。左侧的 0.4% 为探索性补充档，0.5% 为原计划档。Clean 使用原始输入。Off-1L、Off-2L 采用 WS-41 训练集 P99.9 估计的关节权重抽样，同轮共用偏移位置和方向。L 表示参考躯干尺度。

(a) 偏移修复躯干归一化平均误差（NME<sub>off</sub>）覆盖每轮全部 225,619 个人工偏移点，包括漏检和未写回的位置。逐点误差除以对应的原始参考躯干尺度后取平均。Clean 无人工偏移，不计算该指标。(b) 未扰动点修改率（UMR）的分母为全 41 帧有原始观测且没有人工偏移的位置，Clean 有 4,975,288 个，两个偏移条件每轮各有 4,749,669 个。输出坐标距原始坐标超过 10⁻⁶ px 计一次修改。(c) 修改距离中位数仅统计各方案实际修改的未扰动点，各方案所含位置可以不同。

每轮先汇集片段，点和右列数字为三轮统计量的等权均值，横向误差线为正负一个轮间样本标准差，较短时被点标记遮盖。图 (c) 先逐轮计算中位数，再对三个中位数取平均。Clean 仅计算一次，不绘制误差线。

**读图示例**　在 0.4% 档的 Off-1L 条件下，全局和逐关节阈值的偏移修复误差分别为 0.3127 和 0.4819，未扰动点修改率分别为 0.0278% 和 0.0793%，已修改未扰动点的修改距离中位数分别为 77.20 和 341.90 px。修改距离反映相对原始观测的改动幅度，现有数据无法据此判定真实姿态误差。

## Offset repair error and changes to unperturbed observations under four PAD threshold settings on the weakly supervised Volleyball validation split

Each line connects global (open circle) and joint-specific (filled square) thresholds at the same training target alarm rate, with SOR fixed. The 0.4% target was added for exploratory analysis. The 0.5% target was planned. The 773 clips come from eight validation videos. Off-1L and Off-2L share the same positions and directions within each draw, using joint sampling weights derived from the WS-41 training P99.9 statistics. L denotes the reference torso scale.

(a) Mean post-repair error normalized by each person's original torso scale includes all 225,619 injected offsets per draw, including missed and unchanged offsets. This metric is undefined for Clean. (b) UMR is the percentage of originally observed, unperturbed points across all 41 frames that moved by more than 10⁻⁶ px. (c) Median displacement is computed only among these modified points, which can differ across methods. Counts and distances are pooled across clips within each draw. Markers and numbers show the unweighted mean of three draw-level estimates, including the three medians in (c). Horizontal error bars show one sample standard deviation and may be obscured by markers. Clean is measured once without error bars.

# 弱监督 Volleyball 验证集上缺少结构证据时的偏移修复误差与未扰动点修改

[高清图](ws41-scg-fallback.png) · [矢量 PDF](ws41-scg-fallback.pdf) · [可编辑 SVG](ws41-scg-fallback.svg) · [图中读数](points.csv) · [配对变化](paired.csv) · [验收单](../../../scg/figure/验收单.md)

8 个验证视频共 773 个原生 41 帧片段。PAD 采用全局阈值，训练集目标报警比例为 0.4%，最大参考跨度 6 帧。SCG 骨长偏差接受阈值固定为 0.18359375。有结构证据时，两种方案均要求骨长偏差减少量严格超过该阈值。仅在候选有效且无可用结构证据时，F1 直接接受候选，F2 保留输入观测。横线连接同一条件的两种方案。

(a) 偏移修复躯干归一化平均误差（NME<sub>off</sub>）覆盖每轮全部 225,619 个人工偏移点，包含未检出或未写回的位置。逐点误差除以相应的原始参考躯干尺度 L 后取平均。Clean 无人工偏移，不计算该指标。(b) 全窗未扰动点修改率以输出坐标距原始坐标超过 10⁻⁶ px 的未扰动点为分子，分母为全窗有原始观测且未注入偏移的位置数。(c) 将上述实际修改距离之和除以与 (b) 相同的分母，再乘 1,000。Clean 的分母为 4,975,288，Off-1L 与 Off-2L 每轮均为 4,749,669。

Off-1L 和 Off-2L 采用按 WS-41 训练集 P99.9 估计的关节权重抽样。每轮汇集所有片段，点和右侧读数表示三轮等权均值，横向误差线为正负一个样本标准差，较短时会被标记遮盖。Clean 为单次测量。各面板横轴范围不同。

**读图示例**　在 Off-2L 条件下，由直接接受改为保留输入观测，偏移修复误差由 0.3152 升至 0.3370，每千个未扰动点的累计修改距离由 59.44 px 降至 8.86 px。这一取舍仅反映固定阈值下的坐标变化，未评价群体活动识别表现。

## Offset repair error and changes to unperturbed observations when structural evidence is unavailable on the weakly supervised Volleyball validation split

The 773 native 41-frame clips come from eight validation videos. The global PAD threshold targets a 0.4% alarm rate on the training set. The maximum reference span is six frames, and the SCG threshold is 0.18359375. Only when a valid candidate lacks structural evidence does F1 accept the candidate directly while F2 retains the input observation. Lines connect the two policies under the same condition.

(a) Mean error normalized by the original reference torso scale L covers all 225,619 offsets per draw, including unchanged offsets. It is undefined for Clean. (b) The modification rate counts displacements greater than 10⁻⁶ px among observed, unperturbed points across the full window. (c) Total displacement at those modified points is divided by the same full-window denominator and multiplied by 1,000. Both offset magnitudes use WS-41 P99.9 joint sampling weights. Points and numbers represent means across three equally weighted draws after pooling clips within each draw. Error bars show one sample standard deviation and can be hidden by markers. Clean is measured once. Horizontal scales differ across panels.

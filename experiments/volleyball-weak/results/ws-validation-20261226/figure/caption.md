# 弱监督 Volleyball 验证集上两种 PAD 阈值的检出表现与报警代价

[矢量图](ws41-pad-validation.pdf) · [高清图](ws41-pad-validation.png) · [可编辑图](ws41-pad-validation.svg) · [图中数值](points.csv) · [来源复核](verification.json) · [验收单](../../../validation/figure/验收单.md)

原生 41 帧窗口覆盖 8 个验证视频的 773 个片段。横轴为训练集目标报警比例。空心圆虚线表示全局阈值（G），实心方块实线表示逐关节阈值（J）。0.1% 和 0.2% 两档仅评估 G。连线帮助追踪同一方法的实测点。

(a)、(b) 分别给出 1L、2L 偏移的召回率，(c)、(d) 给出相应的精确率。L 为参考躯干尺度。按 WS-41 训练集 P99.9 估计的关节权重抽样，两种幅度在同一轮共用偏移位置和方向。每轮先汇集全部片段的点计数，再计算各项比例。点为三轮等权均值，误差线为正负一个样本标准差，较短时被标记遮盖。(e) 为原始输入（Clean）中心区未扰动点报警率的单次实测值。各面板纵轴范围不同，尤其 (b) 放大了 96% 至 99% 的范围。

**读图示例**　在 0.5% 档，1L 召回率分别为 94.52%（G）和 75.36%（J）。全局阈值从 0.5% 档调到 1.0% 档时，1L 召回率升至 96.54%，精确率从 87.94% 降至 79.58%，Clean 未扰动点报警率由 0.710% 升至 1.384%。这些读数用于比较验证集上的取舍，未据此选定阈值。

## PAD detection performance and alarm cost on the weakly supervised Volleyball validation split

The 41-frame inputs cover 773 clips from eight validation videos. The horizontal axis shows the target alarm rate on the training split. Open circles with dashed lines denote global thresholds (G). Filled squares with solid lines denote joint-specific thresholds (J). Only G was evaluated at 0.1% and 0.2%. Lines connect measured points for each method.

Panels (a) and (b) show recall at offsets of 1L and 2L, where L denotes the reference torso scale. Panels (c) and (d) show precision at the corresponding offsets. Sampling weights were estimated at P99.9 on the WS-41 training split. The two magnitudes share locations and directions within each draw. Point counts were pooled across clips within each draw. Markers show the unweighted mean across three draws. Error bars show one sample standard deviation in each direction and can be hidden by the markers. Panel (e) shows the alarm rate at unperturbed observations in the central frames of the original input, measured once. Vertical scales differ across panels, with panel (b) expanded around 96%–99%.

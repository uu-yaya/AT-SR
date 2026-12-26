# WS-41 验证集 PAD 目标报警比例的探索性补充分析

[矢量 PDF](ws41-pad-exploratory.pdf) · [高清 PNG](ws41-pad-exploratory.png) · [可编辑 SVG](ws41-pad-exploratory.svg) · [逐点数值与来源](points.csv) · [原始方案图](../../figure/caption.md)

全局阈值（G，空心圆虚线）与逐关节阈值（J，实心方块实线）各含 20 档训练集目标报警比例。浅灰色带便于比较 0.4% 和 0.5% 两档，不表示置信区间或最终选档。**0.4% 为探索性补算，0.5% 为原计划档位。** 两种阈值均补算 0.3%、0.4% 及 0.6% 至 0.9%，逐关节阈值另补算 0.1% 和 0.2%。全部结果均来自同一验证集。

8 个视频共 773 个原生 41 帧片段。对每轮人工偏移，按 WS-41 训练集 P99.9 估计的关节权重抽样，两种幅度共用位置和方向。L 为参考躯干尺度。(a)、(b) 分别为 1L、2L 偏移的召回率，(c)、(d) 为对应的精确率。每轮汇集各片段点计数，点和误差线表示三轮等权均值及正负一个样本标准差。较短的误差线会被标记遮盖。(e) 为原始输入（Clean）中心区未扰动点报警率，单次测量。各面板纵轴范围不同。

| 方法 | 目标报警比例 | 1L 召回率 | 2L 召回率 | 1L 精确率 | 2L 精确率 | Clean 未扰动点报警率 |
|---|---:|---:|---:|---:|---:|---:|
| 全局 | 0.4% | 93.00% | 98.56% | 89.83% | 90.86% | 0.570% |
| 全局 | 0.5% | 94.52% | 98.60% | 87.94% | 89.00% | 0.710% |
| 逐关节 | 0.4% | 74.14% | 98.26% | 87.07% | 90.45% | 0.597% |
| 逐关节 | 0.5% | 75.36% | 98.36% | 84.58% | 88.41% | 0.749% |

## Exploratory sensitivity analysis of PAD target alarm rates on the WS-41 validation split

Open circles with dashed lines indicate global thresholds (G). Filled squares with solid lines indicate joint-specific thresholds (J). Shading highlights the exploratory 0.4% and originally planned 0.5% targets for comparison. Both methods were supplemented with 0.3%, 0.4% and 0.6% through 0.9%. J also gained 0.1% and 0.2%. All 20 targets per method were evaluated on the same 773 clips from eight validation videos.

Panels (a) and (b) show recall at 1L and 2L, where L is the reference torso scale. Panels (c) and (d) show the corresponding precision. Both magnitudes share the same locations and directions within a draw, weighted by joint using the WS-41 training P99.9 estimates. Markers and error bars represent the mean and one sample standard deviation over three equally weighted draws after pooling counts within each draw. Short error bars may be obscured by markers. Panel (e) shows the alarm rate at unperturbed observations in the central frames of the original input, measured once. Vertical scales differ across panels.

## 工程复核

[复算脚本](../../../../validation/figure/extended.py) · [输入与输出校验](verification.json) · [预检](proof/report.json) · [字体](proof/figure-fonts.json) · [彩色清样](proof/color.png) · [灰度清样](proof/gray.png)

2026-12-26 核验两批回执并按逐轮计数复算 280 行、120 组、200 个图点。原图 130 个点逐项相同，70 个新增点在 points.csv 中标注为 exploratory。PDF 和 SVG 预检均为 READY_FOR_MANUAL，字体 PASS，彩色与灰度清样已目检。147 × 163 mm，PNG 450 dpi。未试排论文或打印。

```bash
PYTHONPATH=$PWD:$PWD/models uv run --locked --no-sync python -B experiments/volleyball-weak/validation/figure/extended.py
```

# F07 合成窗口的端点、剩余缺失和四路特征

本入口只在内存中使用 F02–F06 的合成 Verify。没有真实样本、权重或识别前向。下文的两片段仅用于检查分母与成员顺序。计划中的 1,337 个片段不进入这些合成分母。

## 复验

在仓库根目录使用已锁定的项目环境运行 `python -B -m unittest -v tests.test_preflight_features`。完整调用见 [定向测试](../../tests/test_preflight_features.py)。准备方持有 F03 的 `private`，预测方只接 [F05](preflight-pad.md) 的 `P,K` 和 [F06](preflight-sor.md) 的 16 组 `S,H`。

```python
from utils.experiment import preflight_sor as sr, preflight_features as ft

extended, upstream_pin = sr.supplement_sor(S, H, P, K)
F, L = ft.seal_features(extended, upstream_pin, P, K)
anonymous = ft.feature_handoff(F, L)
report = ft.score_features(F, L, lambda: private)
ft.verify_report(report, F, L, lambda: private)
```

外部独立保留每次返回的摘要。若已持有 25 组完整交接，直接使用其中的封存和摘要。补齐函数只新增 C1、C2、C14 的 9 组。实验 3.1 的 15 组与 3.2 的 10 组共用 C2、C6 各三轮。19 组中 C0、C5、C6、C7 的 10 组复用完整 SCG。C3、C4 不进入本次评分。C14 验证专项另列。

## 交给识别输入检查

`anonymous[token]` 仅保留同件公开观测的处理结果及来源摘要。M-B 的 `B` 覆盖全部 19 组。M-A 的 `A` 只在 3.1 有值，两者共享 `xoff` 和 `accepted`，缺口端点坐标分别取自输入骨架和偏移校正骨架。读取 `endpoints` 时，−1 表示该侧无端点，权重为零。有效窗口下标由 `source_frames` 和 `persons` 映射回原帧和槽位。

`pre` 与 `post` 同用 M-B 的最终骨架、有效掩码、剩余缺失和原球的第 10 至 29 帧（从 0 起）。构建精度为 float64。交接的 `features` 采用 float32，`AT-SR` 取 M-B 屏蔽后，`w/o RMFM` 取 M-B 屏蔽前，`w/o OFMR` 取 M-A 屏蔽后。C0、C14 不构建 M-A。单窗补充调用 `ft.feature_window(trace, ball, full)`，使用已验封的 B 轨迹、原 41 帧球和同件完整 SCG。单窗不加入本次 19 组评分。

[纯 NumPy 接口](../../utils/experiment/preflight_feature_numpy.py) 的 `build_features(xy, valid, remaining, occupied, ball)` 接 20 帧球，返回屏蔽前后四路张量。独立工作树缺少本地另装的上游图构造程序。该接口核对冻结的 216 节点图摘要，按 J、V、B、M 的顺序计算，调用原有剩余缺失特征屏蔽。验封时另用图依赖核对屏蔽数值，无需启动识别器。

## 离线核对

评分先验整批公开件，再调用私有读取函数。逐片段 `members` 和逐轮 `rounds` 均按条件数值和轮次排列，轮内保持 F03 成员顺序。下游按 `token`、原帧、槽位及关节或分量下标连接。

- D11 的 `points` 只列人工缺失点。共同填补点中，至少一侧端点实际移动超过 10⁻⁶ 像素就计入 `modified`。两端位移抵消时仍计入，填补结果本身移动超过该阈值才计 `changed`。误差除以该槽原始躯干尺度，尺度无效时保留点位并排除误差。
- D12 的 `endpoints` 用 F03 偏移清单的顺序去重。`links` 对应 D11 记录中的 `index`，同一端点可关联多个缺口。
- D13 的 `residual` 分开记录原生与人工剩余缺失。逐组 `dependent` 计引用剩余缺失的标量，`changed` 计构建值的变化。运动分支最后两帧和空槽不计入有定义分量。精度复核先在目标精度下保存，再转双精度相减，绝对差严格大于 10⁻⁶ 才计变化。
- D14 的 `bias.indices` 依次为路、通道、窗口帧和图节点。与 `reference`、`pre`、`post` 逐行配对。仅计依赖人工剩余缺失且原始依赖有效的分量，含可评价但值未变化者。C0 不参加。轮内按标量汇总，跨轮按有效轮等权，空分母返回空值和原因。

定向测试以错位、改写权重、替换 M-A 入网值、无端点和双向精度差集检查拒绝与恢复。拒绝后保留原始封存，恢复可信同版来源及独立摘要再复验。仅更换外层摘要不能修复错件。合成结果不用于判断修复收益。

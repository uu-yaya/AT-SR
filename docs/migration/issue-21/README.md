# 工单 21 坐标评分验收

使用工单 20 留存的 `3-25020 / P5_s1` 封存副本，核对原报告、预测、正式坐标、共享输入、注入清单和标签的 SHA-256。以相同标签重新评分，再独立按帧、球员和关节遍历原始记录。所有旧坐标字段逐项相等，MP-GCN 和 COMPOSER 的识别指标及配对统计也逐项相等。[机器可读回执](acceptance.json)

| 方法 | UMR（修改数 / 未扰动有效点数） | 全部 163 个偏移点的 NME | 已恢复缺失点的 NME | 有限恢复数 / 人工缺失数 |
|---|---:|---:|---:|---:|
| 输入 | 0 / 3,505（0%） | 2.000000 | — | 0 / 412 |
| 修复 | 7 / 3,505（0.199715%） | 0.279282 | 0.177936 | 412 / 412 |

整数像素回归额外核对了两种情况：肩髋纵坐标为 10 和 160 时，躯干长度为 150 像素；无符号坐标从 100 变为 95 时，欧氏距离为 5 像素。

两项 NME 均以该片段内各球员的扰动前躯干长度归一化。输入组没有正式恢复点，缺失点 NME 的分母为零。该片段用于验证评分实现。

在仓库根目录执行，第二条命令的输出路径应为新目录。

```bash
uv run --locked python -m unittest discover -v
uv run --locked python -m tests.verify_coordinate_rescore \
  --archive ../archives/issue-20_bd125cc/checks/legacy \
  --output ../archives/issue-21-recheck
```

完整复算报告位于输出目录的 `legacy/results/off-rescore-*.json`。坐标结果的分子、分母、异常诊断和跨 draw 口径见[评分指南](../../../experiments/coordinate-metrics.md)。

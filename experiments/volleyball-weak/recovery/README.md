# WS-6 复算说明

[结果说明及逐轮数据](../results/ws-recovery-20261227/README.md) · [已确认的写回设置](../scg/selection.yaml) · [原有验证协议](../validation/protocol.yaml)

## 直接核对

在 AT-SR 根目录执行。仅持有精简结果时可单独执行最后一行。全量回放使用已有 WS-3、WS-4、WS-5 和本轮本地批次目录。

```bash
set -e
umask 077
ws=experiments/volleyball-weak
export TZ=Asia/Shanghai OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/models:$PWD/$ws/pad:$PWD/$ws/validation:$PWD/$ws/writeback:$PWD/$ws/scg:$PWD/$ws/recovery"
nice -n 12 uv run --locked --no-sync python -B -u "$ws/recovery/verify_recovery.py"
nice -n 12 uv run --locked --no-sync python -B -u -m unittest discover -s tests -p 'test_volleyball_weak*.py'
nice -n 12 uv run --locked --no-sync python -B -u -m unittest tests/test_ofmr*.py tests/test_rmfm*.py tests/test_nba_rmfm.py
(cd experiments/volleyball-weak/results/ws-recovery-20261227 && shasum -a 256 -c SHA256SUMS)
```

两组各 63 项测试通过。脚本复核输入及产物摘要、端点与特征代码版本、轮次完整性、点数分解、误差分母和跨轮统计。完整逐点回放在下述评分阶段执行。首遍计算后规范了局部变量名和代码排版，再次封存与评分。两次逐片段封存索引和四份统计 CSV 经 `cmp` 逐字节一致。

## 从本地上游重新运行

沿用上方环境。在单独的工作副本中保留上游数据与回执，确保 `workdir/ws-recovery-20261227` 和 `results/ws-recovery-20261227` 两个固定批次路径不存在，避免混入其他运行。每阶段单进程 CPU。只需原始排球轨迹、已有验证输入与评分清单、上游配置和封存记录，无需模型权重。

```bash
nice -n 12 uv run --locked --no-sync python -B -u "$ws/recovery/ws_inputs.py"
nice -n 12 uv run --locked --no-sync python -B -u "$ws/recovery/ws_seal.py"
nice -n 12 uv run --locked --no-sync python -B -u "$ws/recovery/ws_score.py"
nice -n 12 uv run --locked --no-sync python -B -u "$ws/recovery/verify_recovery.py"
```

- 准备输入时核对主组 `ws_p999` 的 C0–C7 与原始球轨迹。C14 使用独立的 `Part-41f` 随机流，沿用三轮种子 656422696、1670989958、1479325634。每段从有观测槽位与五个部位的组合中不放回抽取与槽位数相同的组合，保留原有空槽。逐次记录重抽。
- 封存时复用已核验的 WS-5 决策，逐一核实 C14 的跳过条件。使用原生 41 帧和二维坐标。每段保存端点、写回和剩余缺失状态、两种填补结果及屏蔽前后四路特征的摘要。算法不读取人工位置清单、跟踪编号或识别标签。
- 评分时先重放并逐段对照摘要。用独立实现双向扫描端点，再核对每个版本的人工与原生缺失。八组特征按原始 216 节点图逐项核对，方向角屏蔽为 π/2，其他受影响标量为零。位置和向量改变量超过 10⁻⁶ 像素时计入改变，方向角使用 10⁻⁶ 弧度。填补误差采用注入前的参考躯干尺度，归一化误差变化绝对值不超过 10⁻⁶ 记为近似不变。
- 逐轮表的 `NME_miss_input` 是固定校正结果、用受扰端点填补的对照。`difference` 为 OFMR 减该对照。`dependent` 和 `changed` 分别表示依赖剩余缺失和实际改变的标量数。`eligible` 为配对评价标量数。`delta_MAE` 为屏蔽后减屏蔽前。统计空白表示分母为零或轮次不足。

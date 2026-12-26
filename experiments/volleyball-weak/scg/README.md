# WS-5 复算与验收

[验证结果](../results/ws-scg-20261227/README.md) · [写回策略图验收](figure/验收单.md) · [SCG 图验收](calibration_figure/验收单.md)

只处理原生 41 帧二维坐标。保持 MP-GCN 人物槽位和现有抽样规则。主组使用训练集 P99.9 关节权重，偏移倍数与随机流沿用 [WS-3](../validation/protocol.yaml)，种子为 656422696、1670989958、1479325634。不同数据划分以独立随机键生成。验证集的 Rand、Part-5f 从此前只用于筛选偏移位置的同轮清单读取，首次在本批实际遮挡。Rand 在原有观测中按 10% 概率抽取，Part-5f 在 41 帧内选连续 5 帧的身体部位。配对偏移不与任一缺失掩码相交。输出截至偏移校正骨架。未调用 OFMR、剩余缺失特征屏蔽或识别器。

## 固定规则与数据流

1. [branch.py](branch.py) 核对 WS-4 的封存回执及 G004，实现已确认的全局 0.4% 档。对原迁移阈值 0.18359375，先封存两种策略的判定摘要，再评价原 19 个版本。F1 表示直接接受有效候选，F2 表示保留输入观测。仅对四肢及头肩均无可用证据的有效候选应用该分支。G0 单独表示所有有效候选写回。
2. [train_grid.py](train_grid.py) 用 31 个训练视频的 22 个版本汇集有效四肢证据，按 float64 有序表示的前 20 位分箱。取向上取整的 5%、10%、15%、25%、50%、75% 秩所在箱的下界。与零及原阈值乘以 1/64、1/32、k/16（k 从 1 到 32）、2.5、3、3.5、4、5、6、7、8、10、12、16 的各档合并去重。负值仅诊断。训练集按轮次优先排列，验证集按条件优先排列，以条件和轮次定位。
3. [validation_candidates.py](validation_candidates.py) 的 prepare 阶段将旧清单转为独立掩码与输入摘要。seal 阶段仅将 22 个输入版本的坐标交给预测函数。使用每个版本自己的临时填补、尺度、峰值和报警，按独立时序参考构建候选。双侧独立参考帧最大间隔为 6 帧。原窗口拒检时没有可用中心，不产生候选，评分时继续统计所有分母。初次预检在第 73 个片段发现遮挡后整条关节轨迹缺失，随后按既有拒检语义从头重跑。未改动上游算法、掩码和原始数据。
4. [calibrate.py](calibrate.py) 以相同候选为所有阈值封存决策。按升序阈值，用严格小于骨长偏差减少量的阈值个数表示可通过的档位数。封存后才连接扰动前坐标与人工偏移位置评分。以归一化误差变化、实际移动距离和对应分母按视频累加。
5. [compare_scg.py](compare_scg.py) 先逐轮汇点，再取轮均值和条件均值。以受扰输入误差减去 G0 误差为参照收益。1L 与 2L 各自的参照收益至少为 0.05 时保留至少 95%。大于零且小于 0.05 时要求误差不超过受扰输入且至多比 G0 高 0.01。非正时要求不超过受扰输入。分别在两种策略内对通过双门槛的非负阈值排序，不自动改变跨数据集共用的算法。逐视频排除时保持训练网格不变，重算误差、分母和门槛。
6. [audit_scg.py](audit_scg.py) 从 WS-3 的原始阵列和掩码重新拼出 22 个版本，独立核对各阈值的判定、排序及七组代表方案的逐点结果。[diagnose_scg.py](diagnose_scg.py) 复核同阈值下策略差异并列出各条件拒检数。逐轮表的 umr 为比例，图表以 % 表示。分母为零的偏移误差和单次观测的标准差留空。

## 核验已有运行

从仓库根目录执行。第一条仅需要精简结果。逐点审计另需 WS-3、WS-4 和本批的 workdir 缓存。训练集摘要、验证集逐视频统计及无标签回执位于结果目录。逐点坐标与随机掩码仅留在本地工作目录。

```bash
ws=experiments/volleyball-weak
(cd "$ws/results/ws-scg-20261227" && shasum -a 256 -c SHA256SUMS)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/models:$PWD/$ws/pad:$PWD/$ws/validation:$PWD/$ws/writeback:$PWD/$ws/scg"
nice -n 12 uv run --locked --no-sync python -B "$ws/scg/audit_scg.py"
```

## 完整运行记录

脚本固定本批路径，新运行使用保留上游文件的隔离工作副本，并确保 WS-5 的 workdir 和 results 子目录均为空。不要覆盖当前证据。训练网格与验证输入可独立执行，评分要求两份回执均已存在。训练网格使用两个单线程进程，其余计算均单进程。脚本与输入版本见 [training_manifest.json](../results/ws-scg-20261227/training_manifest.json)、[choice.json](../results/ws-scg-20261227/choice.json) 和 [gate.json](../results/ws-scg-20261227/gate.json)。

```bash
set -e
ws=experiments/volleyball-weak
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/models:$PWD/$ws/pad:$PWD/$ws/validation:$PWD/$ws/writeback:$PWD/$ws/scg"
run_ws_scg() { local script="$1"; shift; nice -n 12 uv run --locked --no-sync python -B -u "$ws/scg/$script" "$@"; }
run_ws_scg branch.py
run_ws_scg train_grid.py
run_ws_scg validation_candidates.py prepare
run_ws_scg validation_candidates.py seal
run_ws_scg calibrate.py
run_ws_scg compare_scg.py
run_ws_scg audit_scg.py > "$ws/results/ws-scg-20261227/audit.json"
run_ws_scg diagnose_scg.py
```

上列命令按依赖串行列出。原始运行在两个独立进程中并行准备训练网格和验证集，审计输出复验后再复制归档。图件及预检命令见两份图件验收单。

## 回归测试

```bash
uv run --locked --no-sync python -B -m unittest discover -s tests -p 'test_volleyball_weak*.py'
uv run --locked --no-sync python -B -m unittest tests.test_sor_writeback tests.test_sor_candidates tests.test_sor_blce tests.test_sor_gates tests.test_sor_offsets tests.test_pad_calibration tests.test_pad_metrics tests.test_pad_policies tests.test_pad_transfer tests.test_pad_sweep
```

分别通过 42 和 67 项。两张图均核对彩色、灰度和 PDF 嵌入字体。制图环境提示字体表长度警告，显示和数值回读通过。未做论文排版或实物打印检查。

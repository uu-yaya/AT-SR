# 怎样检查运行并解释评分？

[返回实验指南](../README.md)

先检查有没有生成预期的片段、条件和方法，再解读指标。以下路径均以本次实验目录为起点。命令示例则从仓库根运行。

## 哪些文件表明这次运行完整？

| 想核对什么 | 打开哪个文件 | 成功标志 |
|---|---|---|
| 输入是否正确 | `workdir/inputs/<条件名-摘要>/manifest.json` | `request.samples` 的数量、顺序与实验一致。`files` 中每个片段都有观测和评分数组各自的文件指纹 |
| 实际运行了哪些设置 | `workdir/<运行名>/effective.yaml`、`run.json` | 生效配置列出样本、条件、方法和模型。`run.json` 的 `input_versions` 指向实际读取的输入版本，识别器记录实际权重指纹及设备 |
| 哪些关节经过修复 | `workdir/<运行名>/<片段>/<条件>/coordinates.npz` | `input`、`observed`、`occupied` 描述受扰输入与占用。运行修复时另有 `repaired`、`recovered` 和 `remaining`。`recovered` 表示已恢复的显式缺失，在评分时还须与人工缺失掩码取交集 |
| 预测能否交给评分 | `predictions.json`、`predictions_frozen.json`（均在运行目录） | 前者每行有片段、条件、方法、识别器、原生帧、得分及预测类别。后者登记预测行数和各文件 SHA-256。仅坐标实验行数为零，仍有坐标文件 |
| 评分读的是哪次运行 | `results/<运行名>.json` | `seal_sha256` 对应该运行的封存文件。`rows` 按条件列出输入身份、坐标或模型指标。评分程序先验证封存、文件身份与样本连接，再计分 |

正常结束的 `run.log` 记录开始和封存摘要。一次预测需用一个新运行名。评分成功的同名结果也会受保护。需要重做对照时用新名称保留两次结果。[预测实现](../../utils/experiment/predict/runner.py) · [评分校验](../../utils/experiment/scoring/score.py)

## 怎样给封存预测配上活动标签？

`top1`、`mpca`、`confusion` 和 `paired_flips` 都需要真实类别。CSV 表头为 `sample,label`，每个评分片段一行，按原始样本 ID 对齐，`label` 是数据配置中从 0 开始的类别编号。输入准备、修复和预测使用观测，读标签的步骤放在封存之后。

下面承接首页的训练片段。先核对视频 3 的原始标注，`25020.jpg` 的活动是 `l-pass`，对应数据配置中的 `l_pass`，索引为 5。若实验含多个片段，需逐个对齐原始标注。[类别顺序](../../config/datasets/volleyball_group.yaml)

```bash
REC=experiments/clip-recognition
RAW="${ATSR_VOLLEYBALL_RAW:-data/volleyball}"
rg -m 1 '^25020\.jpg ' "$RAW/videos/3/annotations.txt"
mkdir -p "$REC/workdir/evaluation_only"
printf 'sample,label\n3-25020,5\n' > "$REC/workdir/evaluation_only/labels.csv"
uv run --locked atsr-score "$REC/workdir/first" \
  --labels "$REC/workdir/evaluation_only/labels.csv" \
  --annotation-source "$RAW/videos/3/annotations.txt"
```

成功后打开 `$REC/results/first.json`。`label_provenance` 记录数据集身份、CSV 和调用方提供的原标注文件指纹。多份原标注可分别传入 `--annotation-source`。只提供 CSV 时，回执会注明原始标注来源未提供。`implementation_sha256` 登记评分代码，采用 MP-GCN 的运行回执另登记四路特征适配器指纹。只比较类别是否改变时可用 `prediction_changed`，仅看坐标可用 `coordinates`，这两项都可在没有活动标签时评分。

## 坐标指标的分母是什么？

在同一条件中，`rows[].coordinates` 按 `input` 和 `repaired` 分列。程序先累计所有选定片段的点数和误差，再相除。一个点是“帧 × 球员 × 关节”。`input` 保留受扰坐标，人工缺失的恢复数和背景修改数均为零。

| 字段 | 计算方法 | 应如何解释 |
|---|---|---|
| `missing_sampling`、`actual_missing_pct` | 前者是条件登记的缺失抽样设置。后者为 100 × `missing_positions / original_observed_positions` | 前者在条件记录上，后者在各坐标组中。归档回放可以没有已知的生成设置，仍可按保存的掩码统计实际比例 |
| `offset_before_mean_px`、`offset_after_mean_px` | 分别对修复前后坐标求到扰动前参考的欧氏距离，除以全部人工偏移点数 `offset_positions` | 包含漏检、无法判定及未写回的位置。两列使用同一分母 |
| `recovery_rate`、`recovered_mean_px` | 恢复率为 `recovered / missing_positions`。平均像素误差只除以恢复的人工缺失点数 `recovered` | 同时报覆盖和误差。零恢复时即使恢复率为 0，已恢复点误差也为 `null` |
| `background_change_rate` | `background_changed / background_observations`。分母为受扰输入中仍有观测且未注入偏移的位置，分子为其中正式坐标有改变的位置数 | 标明原始观测的修改代价。要判断一次改动在真实场景是否正确，还需要相应参考 |

`*_pct` 的值已经是百分数。`recovery_rate`、`background_change_rate` 以 0–1 比例保存。分母为零的率或均值为 `null`。原始 HRNet 观测用作人工扰动前的参照，坐标误差说明与这份观测的一致程度。[评分公式的实现](../../utils/experiment/scoring/coordinates.py)

## 怎样解释类别变化与配对翻转？

- **整体与类别表现。** `top1_pct` 是正确片段数除以评分片段数再乘 100。平均类别准确率 `mpca_pct` 先对每类求召回率再等权平均。配置中的类别有缺席时返回 `null`，`represented_classes` 给出实际出现的类数。`confusion` 为整数计数矩阵，行为真实类别，列为预测类别，顺序见报告的 `classes`。
- **比较方向。** `comparisons` 中的 `baseline → candidate` 按同一模型、输入版本及片段配对。`wrong_to_correct` 是候选方法新认对的片段，`correct_to_wrong` 是由对变错的片段，两者之差为 `net_correct`。`wrong_to_different_wrong` 属于两种方法都认错的子集，也计入 `prediction_changed`。因此“改了预测”可以与“增加正确预测”取不同数值。
- **核对计数。** 错转对、对转错、两者都对、两者都错四项之和应等于配对片段数 `n`。准确率差 `delta_accuracy_pp` 以百分点表示，等于 100 × 净增正确数 / `n`。每个比较保留模型、双方方法、输入身份和封存指纹。[识别指标与计数恒等式](../../utils/experiment/scoring/recognition.py)

第 20 项验收在片段 3-81940 演示了为何要看方法名。左腕整条轨迹缺失时，MP-GCN 的 `input`、`repaired` 均预测为 `r_winpoint`，加入剩余缺失特征屏蔽的 `repaired_rmfm` 预测为真实类别 `r_set`。这个例子验证了输入和计分的区别。估计识别收益仍需报告所用划分、样本数和固定权重。[逐类得分与验收回执](../../docs/migration/issue-20/README.md)

## 想看一个点发生了什么，应该开哪个日志？

`atsr-inputs` 在构建时显示原始观测 `X_clean`、选中的缺失或偏移位置和受扰输入 `X_in`。缓存命中时显示校验复用。`atsr-predict` 先显示检测器 PAD 的分数与报警，再显示选择性偏移修复 SOR 的候选和写回、缺失恢复 OFMR 的端点与坐标。有识别器时继续显示源帧、模型原生特征形状、类别得分和预测。仅使用 `input` 时跳过修复步骤。

实时时间按北京时间显示。默认每片段每种处置最多展示 2 个点，计数覆盖全部位置。`--log-points all` 展开全部点，`--log-points 0` 隐藏逐点明细，`--quiet` 关闭组件日志。详细日志走标准错误，阶段输出路径走标准输出。已有首页的共享输入时，以下命令会在新运行中保存完整的逐点日志。

```bash
EXP=experiments/mixed-check
uv run --locked atsr-predict --experiment "$EXP/experiment.yaml" --run-name trace \
  --log-points all 2> "$EXP/workdir/trace.stderr.log"
```

要逐帧检查数组，在预测前按需加入下列**局部 YAML**。`temporary.npz` 保存检测器的临时填补坐标，`after_offsets.npz` 保存通过门控写回后的骨架。两者带源帧、球员槽、关节索引和输入身份，位于该次运行的 `<片段>/<条件>/`。只需分析一个片段时，在列表中仅填写该 ID，空列表即关闭。`keep_features` 设为 `true` 后，还会按识别器和方法保存原生特征，整划分运行前先评估空间。

```yaml
debug:
  temporary: [3-25020]
  after_offsets: [3-25020]
keep_features: false
```

## 运行中断，先查哪里？

| 现象 | 先查什么 | 怎样继续 |
|---|---|---|
| 准备阶段报样本缺件、缺框或缺球 | 报错的片段路径、`split/samples`、模型的必需字段 | 补足原文件，或在确实只需要一个模型时调整实验配置，再准备输入 |
| 提示找不到共享版本，或输入指纹不符 | 实验 YAML、样本清单、输入版本指针和 `manifest.json` | 先核对原始材料与配置，按[复现指南](replay.md)找回相符版本或重新准备 |
| 预测目录已存在，或只有部分文件 | 是否产生 `predictions_frozen.json`。运行目录创建后的执行异常会写入 `failure.json` | 查出原因，用新运行名重试。保留旧目录以便追查 |
| 评分找不到运行、缺标签或校验失败 | 从终端当前目录解析的 `workdir/<运行名>`、标签表的样本 ID、封存文件与输入身份 | 指向正确运行并补齐资料。在评分校验中捕获的异常会另存 `results/<运行名>-failure-*.json` |
| 查到 0 条预测、空均值或 `null` | 先看 `metrics`、识别器清单、各字段分母及实际类别数 | 纯坐标运行允许零条类别预测。零个恢复点不能报告已恢复点平均误差，类别不全不能报告八类均值 |

查看本机支持的开关可运行 `uv run --locked atsr-inputs --help`、`uv run --locked atsr-predict --help` 或 `uv run --locked atsr-score --help`。[终端显示实现](../../atsr/terminal.py)

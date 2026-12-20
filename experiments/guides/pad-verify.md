# 完整 PAD 单方案核验

实验 1.1 的完整 PAD 方案可以独立运行到姿态异常检测为止。这里给出 [#40](https://github.com/uu-yaya/AT-SR/issues/40) 的工程 Verify 路径。输入来自[已验收的 P0 批次](research-inputs.md)。无需准备活动标签、识别器配置、模型权重或修复结果。

## 选择已有成员

在独立实验目录保存 `pad.yaml`。`batch_receipt` 填 `atsr-inputs --verify-batch` 或 `--restore-batch` 成功返回的回执路径，支持相对于本 YAML 的路径。`batch_sha256` 填该文件的完整 SHA-256，可用 `shasum -a 256` 核对。回执文件名中的 ID 是内容身份，计算方式和文件字节摘要不同。

```yaml
schema: atsr.pad.verify.v1
mode: Verify
scope: registered-Verify
split: validation
conditions: [C5]
batch_receipt: /path/to/verified-receipt.json
batch_sha256: "<已核对的 64 位文件摘要>"
```

真实来源仅接受已登记的验证集，在本批条件与[表 29 实验 1.1](../../config/volleyball/p0-batches.yaml) 的交集中选取。可单取 C5 或合取 C0、C4、C5。合成夹具使用 `scope: synthetic-Verify`，按其已登记的划分和条件选择。合成的 `test` 夹具支持 C0、C1、C2、C4、C5、C6。C0 无轮次和种子，其他条件分别取三轮。本入口不接受真实测试集、Formal、待补齐的筛选记录或方法参数覆盖。

## 分别调用三个入口

在已按仓库说明配置的源码工作树运行。每次准备新建 `workdir/pad/Verify/<ID>/`。可分别保存命令打印的路径，在另一个进程接续。

```sh
set -e
ticket=$(uv run --locked atsr-inputs --experiment /path/to/pad.yaml --prepare-pad)
base=$(dirname "$(dirname "$ticket")")
run=$(uv run --locked atsr-predict --pad "$ticket" --run-name full-pad)
uv run --locked atsr-score "$run" --pad "$base/private.json"
uv run --locked atsr-score "$run" --pad "$base/private.json" --rescore
```

1. 准备阶段只读 P0 批次、同版独立验收记录和现行登记。核对成员、轮次、实际输入身份与文件摘要。`private.json` 保留请求、来源及成员绑定，`prepared.json` 记录其摘要。单取条件直接选取原有成员。
2. 预测只传 `public/` 下的票据。该目录只含不透明成员编号、文件摘要和受限数组。`xy` 屏蔽无观测位置的有限占位，保留非有限值供跳过检查。`observed` 是输入观测，`occupied` 使用扰动前的槽位分类。`frames`、`persons`、`anchor` 保留真实帧、原槽位和标注帧。沿用 P0 的 Python 文件访问审计，读取票据及处理单个成员时限制文件访问，覆盖同进程普通工作线程。这个检查不提供操作系统级隔离。
3. 预测产生 `runs/<运行名>/`，内有逐成员 NPZ、`predictions.json` 和 `predictions_frozen.json`。`seals/<运行名>.ref` 在运行目录外登记封存摘要。请保留整个目录结构。评分先核对全部成员的封存、输入和定位信息，再打开评价数组。每次评分在 `scores/<运行名>/` 下另存 JSON，`--rescore` 标记复算且不重跑检测。核验失败时查看对应阶段的 `failure-*.json`，按记录定位输入和首个错误。不要手工重签回执。

## 从分数查回报警和计数

由 `private.json` 的 `members` 按划分、视频、标注帧、条件、轮次和 `input_id` 定位 `token`，再看 `runs/<运行名>/<token>.npz`。位置轴为窗口帧、槽位、关节，窗口帧从 0 开始。源帧与原槽位分别查 `source_frames` 和 `persons`。

| 数组 | 核对方法 |
| --- | --- |
| `raw`、`observed`、`occupied`、`temporary` | 对照受限输入和临时检测骨架。`filled`、`gap_length`、`left_frame`、`right_frame` 给出填补和端点，缺侧为 −1。`gap_kind` 的 1、2、3、4 依次表示仅左、仅右、双侧、无端点 |
| `pre_score`、`score_valid`、`score_reason` | 对应 `score_frames` 的 1–18 帧。对窗口中心 `t` 读取 `pre_score[t-2:t+1]`。有效零分参与比较，无效值记 NaN。原因码见封存的 `score_reasons` |
| `reference_vector`、`scale`、`scale_valid_frames` | 按同帧同一球员的 17 个关节计算二阶差分的分量中位数。窗口躯干尺度由合格帧估计。不可用尺度对应的分数无效 |
| `detection_domain`、`state`、`reject` | 全窗掩码与状态。`reject` 为 0 表示通过，1 表示临时骨架仍不完整，3 表示输入含非有限值。跳过时保留检测域 |
| `score`、`reason`、`primary_reason`、`can`、`peak`、`alarm` | 对应 `frames` 的 2–17 帧，窗口帧 `t` 用行 `t-2`。峰值须高于前帧且不低于后帧，严格超过冻结的全局报警阈值才报警。原缺失中心没有报警资格 |

评分回执 `members` 保留逐片段计数，`rounds` 按条件和轮次累加整数分子、分母后计算覆盖率、召回率、精确率及未扰动点报警率。`value` 用 0–1 表示，分母为零时为 `null`，原因记在 `undefined`。整窗跳过仍计入适用分母。单方案不输出配对差。参见[四项指标实现](../../utils/experiment/scoring/detection.py)和[冻结 PAD](../../atsr/pad/temporal_offset_detector.py)。

手算和异常回归可用 `uv run --locked python -m unittest tests.test_pad_trace tests.test_pad_verify tests.test_detection_scoring -v`，均使用合成数据。

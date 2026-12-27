# WS-41 主组补充对照

[原协议](../frozen/protocol.json)与[原始结果](../results/ws41-recognition-v1/README.md)维持原样。本次在查看原结果后追加，回答在同一报警阈值下，完整方法与朴素邻帧修复在各类扰动下的识别表现有何差异。范围仅为原生 41 帧的 13 个识别条件，使用 W 组的阈值和第 55 轮权重。C8–C12 及共同 20 帧仍只做局部评价。没有使用测试结果重新标定参数。

- C1、C2、C3、C4、C7、C13、C14、WS-FS、WS-S1 各补三轮 Naive-Rep-W。该方法沿用同一报警器，使用两侧邻帧的均值，写回全部有效候选，按输入端点恢复缺失，最后屏蔽剩余缺失特征。
- C14 另补三轮 Unrepaired，直接以受扰骨架和原始球轨迹构建特征。原有 w/o RMFM 已做坐标修复，保留为单独的组件对照。
- 新增 30 个版本。其余 81 个版本取自已核验的云端原始预测，共 111 个版本。C0 一轮，其他条件各三轮，每轮按同一名册顺序覆盖 1,337 个片段。

## 预测和核验

使用[原执行环境](../cloud/README.md)中已运行完毕的 A10 作业。保留原有 app、runs 和回传包。在 app 外部新建独立目录，放入本目录的 predict.py。下列命令的工作目录是原作业的 app，supp 指向新目录。先核对原始模型、原始预测和无标签输入。补充脚本独立构建 C14 两种对照，逐片段复核原 AT-SR-W 的 float32 特征摘要，其他八组还核对原未修复输入摘要。首批与末批重放 C5 第一轮 Naive-Rep-W，检查输入摘要和预测类别。

```bash
export PYTHONPATH="$PWD:$PWD/models" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c --quiet files.sha256
.venv/bin/python -B experiments/volleyball-weak/cloud/data.py verify predict
flock -n ../job.lock .venv/bin/python -B "$supp/predict.py" \
  --runs runs --output "$supp/predictions" --workers 5 --authorize-predict
```

在云端日志出现 verified 和封存摘要后，把 predictions 目录及日志回传至独立的本地工作目录。将云端打印的摘要写入该目录的 remote.sha256。测试活动标签只在本机评分时读取。以下命令在仓库根目录执行，output 必须为新目录。

```bash
export PYTHONPATH="$PWD:$PWD/models" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ws=experiments/volleyball-weak
base="$ws/workdir/ws41-a10-v1"
trial="$ws/workdir/ws41-supplement-v1"
core=$(awk '{print $1}' "$base/release/core.sha256")
uv run --locked --offline --no-sync python -B "$ws/supplement/collect.py" \
  --runs "$base/returns/$core/predict/runs" --predictions "$trial/predictions" \
  --seal-sha256 "$(cat "$trial/remote.sha256")" --output "$output" --authorize-score
(cd "$output" && shasum -a 256 -c SHA256SUMS)
uv run --locked --offline --no-sync python -B "$ws/supplement/verify.py" \
  "$base/returns/$core/predict/runs" "$trial/predictions" "$output"
```

[汇总和逐轮结果](../results/ws41-supplement-v1/README.md)采用原协议的八类定义和视频重抽样。核对与原归档重合的 81 个版本、16 个配对后再导出。audit.json 中逐轮记录与 AT-SR-W 相比输入完全相同的片段数，以及至少一个特征分量差值超过容差的片段数。

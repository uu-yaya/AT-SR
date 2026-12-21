# 含球 MP-GCN 的分项工程核验

适用 P5 的 #86、#87、#89、#91。所有命令只生成 Verify 证据。以下操作不读真实人球样本、活动标签、测试目录、混合划分数据或历史检查点。不能由这些回执推断识别准确率、实际获选轮次或正式模型身份。

## 准备

在已按 [MP-GCN 集成说明](../../models/mpgcn/INTEGRATION.md) 准备作者源码并具备离线缓存的仓库根目录执行。将 `P0` 指向包含两份已登记表 21 的受控根目录，保持 `workdir/inputs/table21` 和 `store/Verify/table21` 的相对布局。其余三项可以独立执行。每条命令输出一个新回执的绝对路径，失败时先查对应的 `failure.json`，修复后另起目录复核。

```bash
uv sync --locked --offline
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PATH="$PWD/.venv/bin:$PATH"
out="$(mktemp -d)"
pick() {
  python -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"
}
```

## V01–02　名册和后续固定成员

```bash
roster="$(atsr-inputs --mpgcn-roster "$P0" --output-root "$out")"
python - "$roster" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    r = json.load(f)
assert r["ok"] and r["scope"] == "registered-metadata"
for split, group in r["partitions"].items():
    print(split, group["p0"], group["order_sha256"], group["fixed_keys"])
PY
```

按 [两份登记](../../config/volleyball/mpgcn-roster.yaml) 逐件核验片段键、人体、球、标注来源的记录和摘要。训练为 31 个视频、2,720 段，验证为 8 个视频、773 段。每个划分只打开一份 P0 回执和它绑定的单划分产物，不调用原包清点。此步核对的是登记信息，`class_counts` 留空。八类顺序核对配置，群体活动列的别名与错列用合成标注测试。

V04 起的固定批次由本步预先给出。各划分先按视频号和标注帧的整数值升序，训练用独立的 CPU `torch.Generator` 按配置种子 1 初始化，对 2,720 个位置执行一次 `torch.randperm`，保留前 16 个。验证取升序前 16 个。读取端须按同一份 `fixed_keys` 和对应来源摘要逐件核验。保持划分、顺序、成员和版本不变，遇缺件停下，不替换。该选择仅作固定单批工程核验。这里没有打开这两批样本，也没有执行 V04 或 V05。

## V03　原始直接识别

```bash
direct="$(atsr-predict --mpgcn-direct --output-root "$out")"
```

合成窗口用真实帧号编码。人体 90–109 帧，球 80–120 帧只裁一次 [10,30)。核对原始 12 槽、COCO-17 顺序、球缺失、216 节点的邻接、中心及父节点。独立构造 J、V、B、M，与作者网络前钩子记录的 69,120 个 float32 分量逐个精确比较。检查 `actual`、`expected`、`masked_placeholder`、`wrist` 和 `forbidden_calls`。有限但被掩码排除的占位 313 在模型输入中置零，右腕横坐标 2,720 保持不变。

`predict.mpgcn_direct.direct_only()` 包围同步特征构造及前向，按实际 Python 调用的定义模块拦截 PAD、SOR、OFMR、RMFM 和修复流水线，包括预绑定别名及结果被丢弃的调用。退出时恢复原有分析器。调用检查针对当前同步线程。无标签读取检查沿用进程内 Python 审计，覆盖常规文件打开和目录枚举，覆盖范围不含系统级隔离。后续真实单批应在同一核验范围内复用原始直识别路径。

## V06　优化器及学习率

```bash
schedule="$(atsr-predict --mpgcn-schedule --output-root "$out")"
```

无梯度标量承载 SGD 和作者余弦倍率。每步先记录实际学习率，再按优化器、调度器的顺序各推进一次。独立核对 `trace` 的 11,050 个更新位置和末尾零值，绝对容差为 1e−15。位置 0、1、849、850、11,049、11,050 预期分别为 0、0.1/850、0.1×849/850、0.1、约 2.372×10⁻⁹、0。检查 `validation` 的 65 个轮末计划及边界前后的状态。此处只排验证批次，`model_steps` 为 0，`actual_validation` 为假。

## V08　合成一轮的预测与只读复评

```bash
input="$(atsr-inputs --mpgcn-synthetic --output-root "$out")"
for model in A B; do
  pred="$(atsr-predict --mpgcn-validation "$(pick "$input" public)" \
    --model "$model" --epoch 1 --output-root "$out")"
  printf '%s\n' "$pred" > "$out/$model.ref"
  atsr-score --score-mpgcn "$(pick "$pred" seal)" \
    --seal-sha256 "$(pick "$pred" seal_sha256)" \
    --binding "$(pick "$input" binding)" --model "$model" --epoch 1 --output-root "$out"
done
tail_report="$(atsr-predict --mpgcn-tail --output-root "$out")"
```

A、B 是固定的合成线性探针。公开票据仅含格式、合成成员和观测。预测阶段禁止读取私有绑定。复评时从 `$out/A.ref` 或 `$out/B.ref` 取回原预测回执路径，沿用该回执的 `seal_sha256`，只重跑相应评分命令。禁止改用待验文件现算的摘要。评分核验完整预测、轮次、版本、模型及配置、成员顺序、八类得分、最高分并列取首类和末批记录后，才按片段键关联逆序保存的合成标签。

每组只计 48×16+5=773 条。合成探针末批直接计算和复制最后一条补齐至 16 后裁回的 5 条，得分要求逐项相同。预期 A 前 768 条判对 700、末批 0，B 对应为 698 和 1。用 `batch_correct` 的整数和与 `matrix` 对角线之和交叉核对。按批准确率等权平均会反转这组样例的高低关系。

`--mpgcn-tail` 单独以作者网络、配置种子和初始权重核验 5 个不同的合成窗口。CPU float32，评估模式，关闭梯度。所有参数及缓冲的摘要前后一致。逐件比较 `direct` 和 `cropped` 的键、原始八类得分和预测，键和类别完全一致。此合成干跑的数值容差按每窗最大绝对差不超过 1e−5 × max(1, 该窗直接得分最大绝对值) 登记。两次计算的原始值均保留。该容差仅适用于本合成核验。

## 回归

```bash
uv run --locked --offline python -B -m unittest -v \
  tests.test_mpgcn_roster tests.test_mpgcn_direct tests.test_mpgcn_schedule \
  tests.test_mpgcn_validation tests.test_ofmr tests.test_rmfm tests.test_ofmr_fill.Fill tests.test_rmfm_bias
```

上述回归覆盖本批和相邻入口的合成样例。真实单批推理、训练更新、逐轮选模、重载、恢复和冻结均不在本批范围内。

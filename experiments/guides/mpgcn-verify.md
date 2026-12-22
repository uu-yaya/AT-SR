# 含球 MP-GCN 的分项工程核验

适用 P5 的 #86–96。所有命令只生成 Verify 证据。V04 在授权区读取已固定的训练、验证各 16 份人球输入。V05 仅复用训练批快照，并仅在监督环节读取该批的群体活动标签。V07 仅评分端在验封后取固定验证批的群体活动标签。禁止访问测试目录、混合划分数据或历史检查点。不能由这些回执推断识别准确率、实际获选轮次或正式模型身份。

## 准备

在已按 [MP-GCN 集成说明](../../models/mpgcn/INTEGRATION.md) 准备作者源码并具备离线缓存的仓库根目录执行。将 `P0` 指向包含两份已登记表 21 的受控根目录，保持 `workdir/inputs/table21` 和 `store/Verify/table21` 的相对布局。合成核验和调度干跑均可独立执行。每条命令输出一个新回执的绝对路径，失败时先查对应的 `failure.json`，修复后另起目录复核。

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

## V04　真实训练批与验证批的输入对照

先完成 V01–02。授权区已有快照时直接设置 `FIXED` 为现有 `--mpgcn-fixed` 回执的路径，跳过首次读取。只有首次建立受控材料时才使用原始根目录 `RAW`，并将 `SECURE` 指向授权的私有输出区。包含人球文件的快照不能提交或随日志发布。

```bash
umask 077
FIXED="$(atsr-inputs --mpgcn-fixed "$P0" --raw-root "$RAW" --output-root "$SECURE")"
```

每个分区只读固定 16 个成员的人体和球文件，各自先核摘要再解码。真实标签、历史模型和混合包不进入这一步。若实现版本改变需要另建票据，用 `--snapshots "$(dirname "$FIXED")"` **替换** `--raw-root "$RAW"`。程序从两份受信 P0 登记重新计算选中成员，再逐份验证已有快照，保留旧件。无标签票据逐项对照[成员指纹](../../config/volleyball/mpgcn-fixed.yaml)与整批摘要，错误位置按 1 起算，括号内 index 从 0 起算。

```bash
for split in train validation; do
  pair="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["tickets"][sys.argv[2]])' "$FIXED" "$split")"
  atsr-predict --mpgcn-batch "$pair" --split "$split" --output-root "$out"
done
```

两次运行可独立执行。按原帧号、原槽和观测掩码解码，从同一份人球字节独立按帧号重建 Clean-Ref。每个片段比较原始窗口，再逐项比较作者网络前钩子捕获的输入与独立复算值。每批预期 16 × 4 × 4 × 20 × 216 × 1 = 1,105,920 个 float32 分量，`different` 必须为零。检查 `raw` 中的成员、帧和槽位以及 `members` 中的两份摘要。使用配置种子初始化作者网络，评估模式下只检查输入和前向可执行性。没有梯度更新，不将该前向计作训练或验证成绩。

后续 V05、V07 复用同一票据与受控快照。调用 `utils.experiment.predict.mpgcn_batch.inputs` 时传入票据路径和划分，得到无标签的成员、模型输入张量、独立参考值和逐项依据。监督和评分在各自允许读取标签的阶段另行接续，禁止用验证标签检查输入。发现成员、来源、帧或数值差异时暂停该批，查看首次差异，不替换或删减成员。

## V05　一次受控的两步更新

只允许明确启动一次。已有更新回执时直接进入离线核对。首次执行必须先核实训练票据、合成双步检查及可用容量。设 `FIXED` 为 V04 的受控准备回执，`ANNOTATIONS` 为已授权的 `videos` 根目录，`P0` 为 V01 的登记根目录，`PRIVATE` 为仓库外新建的私有运行区。保持先前约定的线程设置。

```bash
umask 077
train_ticket="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["tickets"]["train"])' "$FIXED")"
report="$(atsr-predict --mpgcn-two-steps "$train_ticket" --p0 "$P0" \
  --annotations "$ANNOTATIONS" --output-root "$PRIVATE")"
printf '%s\n' "$report"
shasum -a 256 "$report"
```

在受控登记中单独保存原回执路径与 SHA-256。不要用待验副本生成新摘要。每个运行区在监督开始前独占登记，保留失败和中断痕迹。失败先核对实际完成的步骤，禁止自动重训或换目录补跑。

只读训练划分的表 21 登记、固定训练票据及 16 组人球快照。对入选视频的标注文件核对完整字节摘要，用锚帧键定位且只解码这 16 个群体活动字段。回执的 `access.annotation_files` 和 `annotation_bytes` 记录整文件核验范围，`activities` 记录实际取值数。原列、字段字节区间和监督值仅保留在私有 `training.json`。人员动作、其余片段标签和验证标签均不进入监督。严禁发布训练文件、输入张量、得分和权重。

以 seed=1 在 CPU 初始化作者含球网络，使用单线程 float32 和确定性算法。交叉熵取批均值。每次更新只把同一份 `batch.pt` 对应的四路输入传给网络，先反向，再做 SGD 更新，最后推进一次调度。首步学习率 0，动量建立，参数不变。第二步学习率为 0.1 × (1 / 850)，至少一个可训练参数改变。沿用 V06 的倍率运算顺序和独立公式容差。BatchNorm 缓冲单独统计。无梯度权限的参数不建立动量。

### 离线核对及 V07 接续

```bash
atsr-score --check-mpgcn-updates "$report" --receipt-sha256 "$receipt_sha256" \
  --p0 "$P0" --output-root "$out"
```

`receipt_sha256` 取自上述独立登记。离线入口只需受控运行文件、P0 训练登记和同版本工程。先核验来源和分量摘要，重建初值，检查 `state-0.pt` 至 `state-2.pt` 的参数、缓冲、优化器、动量、调度器和 CPU 随机状态。两份 `step-*.pt` 保留更新前 16×8 原始得分、逐项及平均损失、未加权重衰减的梯度。从得分以双精度 logsumexp 复算损失，逐项绝对及相对容差均为 1e−6。按 SGD 原运算顺序先加权重衰减，再计算动量与 Nesterov 方向，核对全部参数和动量精确相等。此入口不读原始标注、不做前向、反向或参数更新，不独立求导。

## V06　优化器及学习率

```bash
schedule="$(atsr-predict --mpgcn-schedule --output-root "$out")"
```

无梯度标量承载 SGD 和作者余弦倍率。每步先记录实际学习率，再按优化器、调度器的顺序各推进一次。独立核对 `trace` 的 11,050 个更新位置和末尾零值，绝对容差为 1e−15。位置 0、1、849、850、11,049、11,050 预期分别为 0、0.1/850、0.1×849/850、0.1、约 2.372×10⁻⁹、0。检查 `validation` 的 65 个轮末计划及边界前后的状态。此处只排验证批次，`model_steps` 为 0，`actual_validation` 为假。

## V07　固定验证批的两次重载与独立复评

仅核验 V05 同一运行第二步的已存状态。保持原受控目录和固定环境。控制端通过 `training_state` 核验 V05 回执和 `state-2.pt`，不读取训练监督、原训练输入或梯度。预测函数只接收模型、固定批的有序成员键和输入张量。其文件访问由 Python 审计钩子限制，覆盖普通文件操作，不提供系统级沙箱。

在首次运行前登记 CPU 单线程、float32、绝对及相对容差均为 0。两次分别严格加载同一检查点，第二次还对模型状态做内存保存和读回。每次都在评估模式关闭梯度，前钩子记录实际入网张量。两份 `passes` 逐项比较成员顺序、张量摘要、16×8 未舍入得分和预测类别。同分取类别顺序的首项。`before` 和 `after` 分列参数、缓冲、优化器、动量和调度器摘要及步数，`restored_train` 记录训练模式恢复。没有观察 V05 进程退出前的验证输出。这一批不计为完整轮，不参与选模、续训或正式冻结。

### 首次受控执行

以下仅供首次授权执行，有回执时跳到只读复评。`FIXED` 和 `report` 是 V04 准备回执和 V05 两步回执。`receipt_sha256` 从 V05 初次登记取得。使用受控、仓库外的 `PRIVATE`。不要在公共日志中输出模型、标签或得分。

```bash
umask 077
validation_ticket="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["tickets"]["validation"])' "$FIXED")"
seal="$(atsr-predict --mpgcn-validate-fixed "$validation_ticket" \
  --training "$report" --receipt-sha256 "$receipt_sha256" --output-root "$PRIVATE")"
shasum -a 256 "$seal"
```

立即在独立登记中留存首次 `seal` 路径和摘要 `seal_sha256`。验封前不读标注。评分端核实两个有序批、模型绑定及训练状态后读取验证集表 21 登记。仅核验涉及视频标注文件的完整字节摘要并定位键，只解码 16 个对应的群体活动字段。原键、区间和活动字段保存在受控 `activity.json`。

```bash
scored="$(atsr-score --score-mpgcn-fixed "$seal" --seal-sha256 "$seal_sha256" \
  --training "$report" --receipt-sha256 "$receipt_sha256" --p0 "$P0" \
  --annotations "$ANNOTATIONS" --output-root "$PRIVATE")"
shasum -a 256 "$scored"
pick "$scored" binding
pick "$scored" binding_sha256
```

首次评分完成后，独立留存评分回执及其摘要、`binding` 路径和 `binding_sha256`。后续核对的信任依据是这些首次留存的值。评分回执自身也须先与单独留存的原摘要相符，才可从中取回绑定信息。

### 只读复评

```bash
atsr-score --score-mpgcn-fixed "$seal" --seal-sha256 "$seal_sha256" \
  --training "$report" --receipt-sha256 "$receipt_sha256" --p0 "$P0" \
  --binding "$binding" --binding-sha256 "$binding_sha256" --output-root "$PRIVATE"
```

复评复用受控绑定和固定登记，`decoded` 应为 0。不得从待验副本现场计算摘要替代原登记。复制品中即使保留同一片段键、仅将类别与字段同步换成另一个合法类，也必须因原摘要不匹配被拒绝。用其自报新摘要无法证明与原件一致。保留故障回执，恢复原件后再复评，全程不重读原标注、不重做前向或更新。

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

## V09–10　合成运行的完整账本与选模复核

本项不依赖 V04。沿用 V08 的合成公开票据和独立标签绑定。每个场景单独生成一次运行，保存完整 65 轮、每轮 773 条预测及合成探针的参数和缓冲。合成探针按轮次改变类别轮换的起始位置，不训练，也不能作为正式识别模型。

```bash
input="$(atsr-inputs --mpgcn-synthetic --output-root "$out")"
for scenario in tie zero; do
  run="$(atsr-predict --mpgcn-series "$(pick "$input" public)" --scenario "$scenario" --output-root "$out")"
  series="$(pick "$run" series)"
  digest="$(pick "$run" series_sha256)"
  scored="$(atsr-score --score-mpgcn-series "$series" --series-sha256 "$digest" \
    --binding "$(pick "$input" binding)" --output-root "$out")"
  reviewed="$(atsr-score --review-mpgcn "$(pick "$scored" ledger)" \
    --ledger-sha256 "$(pick "$scored" ledger_sha256)" --series "$series" \
    --series-sha256 "$digest" --binding "$(pick "$input" binding)" --output-root "$out")"
  printf '%s\n' "$run" "$scored" "$reviewed"
  atsr-predict --mpgcn-reload "$series" --series-sha256 "$digest" \
    --epoch "$(pick "$reviewed" epoch)" --output-root "$out"
done
```

初评和复核均核完全部轮次、对应状态和封存预测后才关联标签。对本项固定合成探针，用公开输入前八项中首个最大值的位置、从零开始的成员序号及已验封的边界参数和轮换量，逐项核对八类原始得分。整轮错换或类别相同但分量不同均会在关联标签前被拒绝，并报告轮次、成员和首个异常分量（从零编号）。该检查不执行模型前向。复核从八类原始得分独立推求每条预测，复算逐批、逐轮判对数及混淆矩阵，并逐轮对照初评账本。检查 `correct_by_epoch`、`ties` 和 `epoch`。并列场景应在第 32、47 轮同为 735，取第 32 轮。全零场景应 65 轮并列，取第 1 轮。缺轮、重复轮、同数换件、跨运行、错摘要和不实计数均应阻止选模。

单独复核只需保存两份原始索引及其各自回执摘要、相应明细文件和绑定，重放 `--review-mpgcn`。该入口严格装入所选参数及缓冲，不执行前向。显式运行 `--mpgcn-reload` 才对指定轮执行无标签重放，检查 `state_sha256` 和 `prediction_sha256` 与复核回执一致，并要求 773 条完整输出精确相等。重载指定轮本身不构成选模证明。任何合成凭据均无正式效力。

## V11–12　连续运行、中断恢复和只读检查

仅使用内置可训练标量探针、合成成员及群体活动。每轮 2,720 个整数成员、170 步，严格按 49 个批次验封 773 项，最后 5 项同时核对补齐裁回结果。优化器与时钟沿用 V06。运行只到第 20 轮，不进行 65 轮选模。合成判对数用于构造并列与新最佳故障，不表示含球网络的识别表现。

```bash
recovery="$(atsr-predict --mpgcn-recovery --output-root "$out")"
shasum -a 256 "$recovery"
```

独立留存原始入口回执和摘要 `recovery_sha256`。在同环境从新进程执行下列只读核验。指定完整运行回执，保留其同级 `continuous` 和 `interrupted` 两个运行目录。该入口不做模型前向、反向或优化器更新。

```bash
atsr-score --check-mpgcn-recovery "$recovery" \
  --receipt-sha256 "$recovery_sha256" --output-root "$out"
```

- 连续对照不重启。中断组每段由新进程执行，从受信的上一完整边界读回。第 6 轮首步后中断，恢复第 5 轮的第 850 步状态，下一步学习率应为 0.1。第 20 轮依次在首个验证批、账本落盘、最近检查点写至一半、新最佳写至一半时中断。每次均须回到第 19 轮。第 18、19 轮并列时保留第 18 轮最佳，但继续训练必须使用第 19 轮状态。
- 每个独立尝试目录保存 `train.json` 的抽样序列和逐步加载成员、输入摘要、损失、学习率及各项更新摘要。`validation.json` 保存原始验证分量。`ledger.json` 记录已验轮次，`latest.pt` 保存最新模型、缓冲、优化器、动量、时钟及 Python、NumPy、PyTorch CPU、采样器和加载器的随机状态。`best.pt` 独立保存历史最佳模型。四阶段核验全部通过后才写 `commit.json` 并原子替换 `current.json`。中断的 `failure.json` 和残件不作为恢复来源。
- `interrupted.stages` 记录每个进程的起止边界和失败位置。`comparison.next_batches` 对照第 6、20 轮首批，`comparison.epochs` 对照所有轮的逐步轨迹摘要、验证、随机状态与模型。每步与连续组精确比较，学习率另按公式以绝对容差 1e−15 复核。`blocked` 列出篡改和跨运行等拒绝原因。恢复后到下一次更新前还核对内存、受信指针与既有逐轮文件，漂移时保留前一指针和失败记录。只在副本开展故障演练。

## V13–14　合成模型复核与下游交接

沿用 V09–10 的三个入口。下例独立运行第 50 轮首次最高场景。把 `scenario` 分别改成 `tie`、`zero` 可重放另两种边界。V11–12 的训练恢复文件、V07 的验证快照和历史权重都不参与交付。这里用固定合成探针演练状态和身份核验，同时核对项目登记的作者源码、216 节点图、J/V/B/M 特征顺序、输入形状、类别顺序与训练配置。探针没有经过训练。

```bash
scenario=first50
input="$(atsr-inputs --mpgcn-synthetic --output-root "$out")"
run="$(atsr-predict --mpgcn-series "$(pick "$input" public)" --scenario "$scenario" --output-root "$out")"
series="$(pick "$run" series)"
digest="$(pick "$run" series_sha256)"
binding="$(pick "$input" binding)"
scored="$(atsr-score --score-mpgcn-series "$series" --series-sha256 "$digest" \
  --binding "$binding" --output-root "$out")"
ledger="$(pick "$scored" ledger)"
ledger_sha="$(pick "$scored" ledger_sha256)"
reviewed="$(atsr-score --review-mpgcn "$ledger" --ledger-sha256 "$ledger_sha" \
  --series "$series" --series-sha256 "$digest" --binding "$binding" --output-root "$out")"
review_sha="$(shasum -a 256 "$reviewed" | awk '{print $1}')"
printf '%s\n' "$run" "$scored" "$reviewed" "$review_sha"
```

在首次签收时独立留存原始回执及摘要。复验沿用受控端最初保存的 `digest`、`ledger_sha` 和 `review_sha`。不得从待验副本重算后代替原摘要。下列命令重新核对同次运行的 65 轮、50,245 条原始得分和逐轮账本，选取最早达到最高判对数的轮次，逐项核对获选状态后按原始字节交付。该步骤不做前向。另用 V09–10 的 `--mpgcn-reload` 指定同轮，核对 773 项输出及两个摘要。

```bash
package="$(atsr-score --freeze-mpgcn "$reviewed" --review-sha256 "$review_sha" \
  --series "$series" --series-sha256 "$digest" --ledger "$ledger" --ledger-sha256 "$ledger_sha" \
  --binding "$binding" --output-root "$out")"
identity="$(pick "$package" identity)"
identity_sha="$(pick "$package" identity_sha256)"
printf '%s\n' "$package" "$identity_sha"
```

- `first50` 应仅第 50 轮达到 735。并列和全零分别选第 32、1 轮。获选依据是同次登记、逐轮证据和独立复核。旧 `mpgcn_epoch50` 仍须核对其原始指纹及轮次。本项只用登记值和合成替身验证旧入口的拒绝行为，禁止读取历史模型。原版 #93 的 v1 运行只按既有版本约束复评分与重放，缺少 v2 图和特征登记时不得补签交付。
- 受控端保留全部回执、标签、账本及原始状态。下游只接收 `inference/` 中只读的 `identity.json` 和 `model.json`，另由受控端传递原始 `identity_sha`。允许两件一起移到新目录。身份记录中的 `evidence_id` 指向核验依据的摘要，`approval` 绑定该依据和具体运行、获选轮、模型、推理约定及读取器版本。同次运行另一轮的合法状态也不能沿用旧批准记录。二者均不能替代独立保存的 `identity_sha`。

```bash
atsr-predict --check-mpgcn-frozen "$identity" --identity-sha256 "$identity_sha" --output-root "$out"
```

下游可调用 `utils.experiment.predict.mpgcn_frozen.load(path, identity_sha, purpose="Verify")`，其中 `path` 是身份文件的 Path。只返回评估模式且不求梯度的合成模型。核对回执的 `strict_reload=true`、`formal_eligible=false` 和获选模型摘要。另在命令末尾加 `--require-formal` 应在读模型前拒绝，返回 2 并给出 `failure.json`。正式推理仍须等待独立验收的正式模型，不自动回退或训练。

遇到摘要、版本、轮次或内容异常，保留失败回执。只在副本演练故障。从同一登记恢复已核实的原件及原摘要，再在新输出目录重放失败步骤。缺复核依据时不得交付，缺模型或身份时阻断下游。合成演练不影响已核实的其他运行。

## 总验收与 P6 交接

总验收使用一个干净提交及其锁定环境。先按上文准备作者源码，在仓库根目录执行以下跨入口回归。它只使用临时合成文件，离开测试时删除。命令无需 P0 名册、历史模型或真实数据。

```bash
uv run --locked --offline python -B -m unittest -v tests.test_mpgcn_acceptance
```

测试从 `atsr-inputs` 的合成票据开始，依次通过 `atsr-predict` 封存 65 轮、`atsr-score` 初评、独立复核和交付。移走合成模型后，分别检查正式用途被拒、Verify 重载缺件、原账本仍能逐轮复评。恢复同一模型后沿用原身份摘要重载，核对运行与第 32 轮身份。全程禁用 SGD 更新及历史检查点加载。保留逐步回执时，按 V09–10、V13–14 的命令另建输出目录，仅在移交副本上模拟缺件。

### 分项汇总

每项记录运行、入口和命令、代码及配置摘要、原回执及受信摘要、预期与实得、首差及恢复结果。使用同一项的首次受控证据时，逐文件核对回执登记的实际依赖。缺证或版本失配时标记受阻，保留原件。重复复核不增加样本量。

| 项目 | 可独立复核的证据 | 计数与边界 |
|---|---|---|
| V01–02 | 两份单划分登记、固定顺序、读取审计和错件反例 | 2,720 与 773 是登记条数。不得据此声称全部样本已送入网络 |
| V03–04 | 合成直接路径及原有两份输入核验回执、固定票据与逐件摘要 | 真实两批各 16 件。核对原槽位、帧号、来源及实收四路特征与 Clean-Ref 的逐件一致性。复查时不重跑真实前向 |
| V05–06 | 用 V05 离线入口核验保留的两步更新。单独执行 V06 | 只有固定训练批执行过两次更新。11,051 个调度位置含终点，不能计作模型更新次数 |
| V07–08 | V07 只重放已验封预测与原绑定的评分。另跑合成 A、B 和作者网络合成末批 | 两次重载检查同一验证批的 16 件。合成 773 件按整数累计，末批只计 5 件 |
| V09–10 | 分别核验并列、全零及首个最高值在第 50 轮的账本，独立复算获选轮 | 每种场景各 65 × 773 条。并列取最早轮。不得据此报告真实选模结果 |
| V11–12 | 在新目录执行合成恢复与只读检查，保存最近完整轮、历史最佳和失败残件 | 验证独立进程中断和续跑，不续接真实训练批 |
| V13–14 | 同源模型、账本、批准记录、原始摘要及下游拒绝回执 | 仅合成移交。旧权重限制用登记和合成替身核对。没有正式模型时局部实验仍可独立运行 |

### 正式训练前置条件

本阶段结束时保持 `formal_eligible=false`。不得用 Verify 的任一状态启动或续接正式训练。以下为后续需单独完成的条件，本指南没有启动正式训练的命令。

1. 另获明确的 Formal 启动授权。核准完整输入和标签的读取范围，逐件重验两份登记、按视频互斥的划分、固定帧槽、原始直通特征与类别顺序。测试集始终排除在训练和选择之外。
2. 单独登记生效配置、种子、作者版本、执行环境、设备与精度、批次和随机顺序、验证策略及恢复规则。全新初始化网络、优化器、调度、抽样和加载器状态。禁止使用历史权重或 Verify 检查点。
3. 在同一正式运行中完成 65 轮，每轮 170 次更新、49 个验证批。先封存全部 773 份逐片段预测，再关联标签。只接受同次运行最近的完整边界用于恢复。保存每轮整数判对数、逐件得分、状态及最佳模型。
4. 独立复核全部 65 轮及最早最高轮，严格重载并核对模型、配置、类别、图、特征和输出。仅在正式模型验收之后向 P6 移交单一只读模型、推理身份和独立摘要。P6 启动前须再次核验正式用途及依赖。当前合成加载器只支持 Verify，不能通过改名、改模式或取消检查转为正式入口。


## 回归

```bash
uv run --locked --offline python -B -m unittest -v \
  tests.test_mpgcn_roster tests.test_mpgcn_direct tests.test_mpgcn_schedule \
  tests.test_mpgcn_validation tests.test_mpgcn_batch tests.test_mpgcn_series \
  tests.test_ofmr tests.test_rmfm tests.test_ofmr_fill.Fill tests.test_rmfm_bias \
  tests.test_mpgcn_supervision tests.test_mpgcn_updates \
  tests.test_mpgcn_fixed_validation tests.test_mpgcn_recovery tests.test_mpgcn_freeze tests.test_mpgcn_acceptance
```

上述回归覆盖本批和相邻入口的合成样例。V04、V05、V07 的真实单批证据在授权区独立核对。回归测试不触发真实更新、验证、选模、整轮恢复或冻结。

# P4 工程核验 · 缺口、端点与特征分量

本页覆盖 [P4 规格](https://github.com/uu-yaya/AT-SR/issues/72) 中的上游交接、恢复封存、表 D12 与单窗检查。仓库根目录运行 `uv sync --locked` 后，三个命令可在不同进程调用。批次入口仅处理已登记的合成 Verify，可从完整 SOR 继续封存 M-A 或 M-B 的最终骨架。单窗检查使用冻结的缺失恢复与特征构建函数，不启动识别器。

## 查询范围

```sh
dir=$(mktemp -d)
cat > "$dir/plan.yaml" <<'YAML'
schema: atsr.ofmr.plan.v1
adapter: volleyball_hrnet
mode: Verify
YAML
.venv/bin/atsr-inputs --prepare-ofmr --experiment "$dir/plan.yaml"
```

查询依据[表 29 的版本矩阵](../../config/volleyball/p0-batches.yaml)，输出的 `plan.requests` 按条件和轮次排列。3.1 共 15 份，3.2 共 10 份，C2、C6 各重合三轮，去重共 19 份。每份计划包含 1,337 个片段，共 25,403 条。与 2.3 重合的 10 份为 C0、C5、C6、C7。其余 9 份为 C1、C2、C14。上述计数仅说明计划。验证集 C14 另列在 `special`，三轮各 773 个片段，计入定量的份数为零。计划查询不会执行该专项。

## 准备、封存、复核

从[已独立回放的 P0 批次](research-inputs.md)取得合成批次回执及独立记录的文件摘要。以下示例使用已设置的绝对路径 `batch_receipt` 与对应的 `batch_sha256`。按需在 YAML 加入选择项。

```sh
cat > "$dir/verify.yaml" <<YAML
schema: atsr.ofmr.verify.v1
adapter: volleyball_hrnet
mode: Verify
scope: synthetic-Verify
split: test
batch_receipt: "$batch_receipt"
batch_sha256: "$batch_sha256"
YAML
ticket=$(.venv/bin/atsr-inputs --prepare-ofmr --experiment "$dir/verify.yaml")
run=$(.venv/bin/atsr-predict --ofmr "$ticket" --run-name complete)
binding="$(dirname "$(dirname "$ticket")")/private.json"
.venv/bin/atsr-score --score-ofmr "$run" --binding "$binding" --output-root "$dir/review"
```

- 两种 YAML 都可指定 `experiments: ["3.1"]`、`conditions: [C2, C6]` 或 `draws: [1, 3]`。条件须属于请求的实验，缺省按实验并集展开。C0 单次，轮次和种子为空。单取 C0 时省略 `draws`。合取时轮次仅限制受扰条件。
- 若已有同一 P0 批次的 [2.3 B 完整写回](sor-verify.md)，在 verify.yaml 指定 `writeback_run` 为该次 `runs/<名称>` 的绝对路径。准备端通过 `read_xoff` 检查整批，再按各匿名成员的标识投影请求交集。旧件损坏、批次不同、无交集或用途不符时停止。未提供旧件或请求还包含旧件未覆盖的组时，只为未复用的成员从观测生成 PAD-G 与完整 SOR。
- 在 YAML 同目录的 `workdir/ofmr/Verify/<ID>` 中，`public` 保存匿名票据和窗口。每组成员按视频与标注帧的数字顺序排列，保留原槽位、源帧和同件球轨迹。`prepared.json` 绑定票据、私有登记和实现版本。预测读取本次登记，核实冻结配置和 216 节点图，再在单件读取限制内逐件计算。`private.json` 仅供准备和复核。读取约束依赖 Python 审计事件。
- `runs/<名称>/predictions_frozen.json` 绑定公开成员清单、输出文件和版本。每次预测使用新名称。复评分只需重复最后一条命令。评分端先验封全部公开成员，再重查私有绑定、当前 P0 登记、选中的稀疏清单及实际用到的旧件。它不重做检测、候选构造或写回决策。复核成功后 `verification.json` 中 `plan.expected_records` 是计划，顶层 `expected`、`actual` 和 `reused` 分别是本次请求、实核和复用的成员数。
- 若读取失败，查看本次目录的 `failure-*.json` 和当前成员。恢复可信的原登记或对应文件后可另开复核目录重试。预测未封存时换运行名，准备失败时重新准备。版本或用途变动需要重新核对来源和准备，不改旧件摘要。

## 分别封存 M-A 和 M-B

以下命令承接上文的完整上游。也可将 `run` 和 `binding` 指向此前已登记的同版完整 SOR 运行目录及对应私有文件，并将 `dir` 设为新的工作目录。准备端重新核对登记，把原样输入、Xoff、接受掩码、PAD 记录、槽位、帧映射及球轨迹投影到本次匿名窗口。两方案只改变端点坐标的读取来源。

```sh
window=$(.venv/bin/atsr-inputs --prepare-recovery "$run" --binding "$binding" --output-root "$dir")
private="$(dirname "$(dirname "$window")")/private.json"
b=$(.venv/bin/atsr-predict --recover-ofmr "$window" --method M-B --run-name complete)
.venv/bin/atsr-score --score-recovery "$b" --binding "$private" --output-root "$dir/check-b"
```

3.2 单跑时在上游 YAML 指定 `experiments: ["3.2"]`，到此可取得 C0、C2、C6、C14 的完整恢复输出。3.1 单跑时指定 `experiments: ["3.1"]`，还需执行下方两行。两实验合跑时 M-A 只处理 3.1 组，M-B 处理两者并集，C2、C6 同轮各保留一份 B。单跑与合跑按 `token` 核对 `group`、`window_id` 及 `methods.M-B.result_id`。

```sh
a=$(.venv/bin/atsr-predict --recover-ofmr "$window" --method M-A --run-name original)
.venv/bin/atsr-score --score-recovery "$a" "$b" --binding "$private" --output-root "$dir/pair"
```

恢复票据位于 `workdir/recovery/Verify/<ID>/public`。每个运行目录的 `predictions.json` 按匿名组及成员顺序登记 NPZ 文件与内容摘要。逐件读取前先复核相应封存。文件中的 `idx` 依次为单窗批内序号、窗口帧、槽位下标和关节。用同一匿名窗口的 `source_frames` 和 `persons` 回查原帧、原槽。连续缺口 `gap` 含首尾。两侧 `endpoints`、`endpoint_xy`、`weights` 依次为帧号、读数和权重。`filled` 与 `temporary` 来自临时填补。`reason` 的 0、1、3、4 分别表示成功、无端点、整条轨迹有非有限值及插值非有限。`written` 对应逐缺失点决定，`write` 为全窗掩码。最终骨架、有效掩码和剩余缺失分别读取 `coordinates`、`post_valid`、`M_remain`。

复评分只重复评分命令。先验封所有请求的方案，逐件核实端点、权重、写回原因、坐标及终态掩码，再重查上游与评价登记。`verification.json` 的 `actual` 和 `paired` 是成员并集数及配对数。`rounds` 保留分子、分母和同轮核对结果。GFR 的分母是全部人工缺失点，UMR 的分母是全窗未扰动观测，NMEoff 使用全部人工偏移点。比例按 0–1 保存。空分母对应 `null`，没有成功填补的人工缺失点时填补误差无定义。配对遇到同数异位时查看失败回执中的 `current` 和 `differences`，禁止截成共同成功子集。仅 A 的封存故障时可按上方第一段单验 B。公共上游损坏时须先恢复可信原件。

## 从上游单独复核 D12

使用包含 3.1 复合条件的完整 SOR 封存和它的上游绑定。该命令不读取 M-A、M-B 的预测或填补误差。

```sh
.venv/bin/atsr-score --score-ofmr "$run" --binding "$binding" --d12 --output-root "$dir/d12"
```

`D12` 依次列请求的 C7、C5、C6。每轮按片段、原槽位、帧和关节去重。`members[].missing` 包含全部人工缺失位置，含无端点和未成功填补者。`offset_indices` 指向该片段 P0 偏移清单中的零基序号，与 `endpoints[].index` 对应。`endpoints[].links` 反向指向本片段的 `missing` 行。`frame` 为原帧，`t`、`left` 和 `right` 为窗口帧。接受但坐标未实际改变的端点归入检出未修改。检出率、修改率和修复前后两项 NME 使用同一批端点。点数按轮累加，比例与 NME 按各自有效轮等权汇总。零端点轮仍保留计数及无定义原因。

C5、C6 从同轮已封存 PAD 记录按 1.4 B 的实际临时填补定义重建 `pad_endpoints`。这一步不要求 C4 或已有 D4 表格。`comparison` 的 `shared`、`pad_only`、`d12_only` 在片段内保留偏移序号，逐轮汇总时记录点数，`pad_n` 和 `d12_n` 分别保留两个分母。C7 不做该比较。

## 单窗算例与冻结实现对照

以下调用用于另做单窗对照。重复评分已有恢复封存时只用上面的 `atsr-score`。

对已核验的同一成员，按 `verification.json` 的 `members` 取 `token`，分别用 `utils.experiment.pad_contract.arrays` 按 `sha256` 和 `result` 加载 `public/<token>.npz` 与 `runs/<名称>/<token>.npz`。下例的 `data` 和 `result` 是这两个已验数组字典。

```python
from utils.experiment.ofmr_contract import recovery_args
from utils.experiment.predict.ofmr import recover, compare_recovery
from utils.experiment.predict.rmfm import features
from utils.experiment.scoring.rmfm import audit, trace

z, xoff, accepted = recovery_args(data, result)
a = recover(z, xoff, accepted, "M-A")
b = recover(z, xoff, accepted, "M-B")
paired = compare_recovery(a, b)
f = features(b["coordinates"], b["post_valid"], b["M_remain"],
             z["occupied"], data["ball"])
table57 = audit(f["pre"], f["post"], f["remaining"], f["occupied"])
ball_motion = trace("M", 2, 0, 17)
```

`data["xy"]` 保留原样 Xin，`result["pad_raw"]` 是检测时的观测投影。`converted` 记录被置零的有限非零占位。`sor_accepted` 和 `sor_changed` 分别表示接受与实际改动。以接受掩码在原样输入上还原 `xoff`，未接受位置保持原值。PAD 的 16 个中心对应窗口帧 2–17，`alarm` 已映射到全窗。缺侧端点帧为 −1、权重为零、坐标无定义。两侧均使用修改端点时，填补坐标变化可能相互抵消。

单独复核 3.2 可只调用 M-B。Fpre 和 Fpost 保持 float64，J、V、B、M 顺序固定。表 57 的异常索引依次为路、通道、起始帧、节点，均从零开始。V 和 M 的末两帧结构零单列，排除整窗空槽。球节点的两帧骨向量差分依赖对应两帧的球与本槽右腕，隔帧时不取中间帧。表 57 检查覆盖全部有定义分量。偏差能否评价还取决于原始观测及所需球帧的有效性。

```sh
.venv/bin/python -m unittest -v tests.test_ofmr_verify tests.test_ofmr tests.test_ofmr_recovery tests.test_ofmr_endpoints tests.test_rmfm
```

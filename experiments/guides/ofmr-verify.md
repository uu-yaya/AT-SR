# P4 工程核验 · 缺口、端点与特征分量

本页覆盖 [P4 规格](https://github.com/uu-yaya/AT-SR/issues/72) 中的上游交接及两个单窗检查。仓库根目录运行 `uv sync --locked` 后，三个命令可在不同进程调用。批次入口仅处理已登记的合成 Verify，当前封存止于完整 SOR。单窗检查使用冻结的缺失恢复与特征构建函数，不启动识别器。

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

## 从单件追溯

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
.venv/bin/python -m unittest -v tests.test_ofmr_verify tests.test_ofmr tests.test_rmfm
```

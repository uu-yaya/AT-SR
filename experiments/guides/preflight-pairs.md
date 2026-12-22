# F03 合成配对输入与独立回放

只使用 [F02 合成投影](../../utils/experiment/preflight_sources.py)。所有接口均在内存中操作，保持 `synthetic-Verify` 和 `formal_eligible=False`。正式扰动三轮种子和视频重采样种子留空。本模块没有正式登记、模型或原包入口。

## 从一个人工片段核对配对关系

在仓库根目录用项目环境运行下例。若使用独立工作树，可将 `.venv/bin/python` 换为主工作树同一解释器的绝对路径。

```sh
.venv/bin/python -B - <<'PY'
from utils.experiment.preflight_sources import synthetic_view
from utils.experiment.preflight_pairs import (
    pair_plan, pair_request, synthetic_b2, prepare_pairs, replay_pairs
)
view = synthetic_view("prepare", "test")
request = pair_request("test", ["C4", "C13"], draws=[1])
evidence = synthetic_b2()
bundle, pin = prepare_pairs(view, request, evidence)
public = replay_pairs(view, request, bundle, pin, evidence)
print(pair_plan()["records"], len(public["rows"]))
PY
.venv/bin/python -B -m unittest -v tests.test_preflight_pairs
```

`pair_plan()` 从固定表 29 展开验证 10 份、测试 43 份。1.3 A 验证 7 份均包含在 2.3 A2 内。九项局部测试去重 40 份，另有 C13 三轮。C15 关闭。验证 C14 三轮由 `pair_request("validation", special=True)` 单取，计入定量 0 份。计划 7,730 和 57,491 条均按完整划分计算。

`pair_request` 默认取当前划分全部定量条件。先通过 F02 核对整份有序合成名册，再取前 `sample_size` 个成员做几何验证。小样本默认 1，可选 1 至 3。上例仅实算两条。每个成员按条件编号和轮次排列。C0 无轮次，单独请求时省略 draws。批次、版本、派生方式和用途由适配器指定。每轮的合成随机源只由合成协议、合成批次、流说明和轮次派生。P0 再按来源、划分、视频、标注帧、轮次、用途、尝试和位置区分各流。

## 估权与短缺

F02 的匀速骨架无法提供本例所需的非均匀偏离。为核验估权链，`synthetic_b2()` 独立构造人工训练统计，每个关节 1,800 个偏离量，共 30,600 个。其中 31 个取 2，其余取 1。由 P0 六档估计器复算 P99.9，前 14 项权重为 2/31，末三项为 1/31。独立核对训练证据、17 项未舍入值、冻结记录和人工验证复核。该样例不代表真实训练估权。C13 及单独缺失条件不需要也不读取 B2。

每个片段同一轮只生成一次各用途清单。C1、C5、C7 共用离散缺失，C2、C6 共用 5 帧部位遮挡。部位从 5n 个组合中无放回取 n 个。C3–C12 共用位置、方向和七档落点。C4 与 C13 共用筛选池、计划数和 2L 倍数，使用相互独立的选点及方向流，允许偶然重合。计划数在扣除两种缺失之前计算。

选点短缺、方向拒绝或 C14 重抽耗尽会抛出 `PairBlocked`。例外的 `failure` 含原片段身份、条件、轮次和失败明细。调用者保留原始投影和失败记录。不会删片、减点、改种子或返回半批。排除故障后按同一请求重验并对照原摘要。测试中由替身注入选点耗尽返回值，另用固定部位组合实际触发 C14 的 512 次拒绝。

## 给预测端和评分端的边界

- 准备侧保管 `view`、`bundle`、估权证据和首次生成时独立留存的 `pin`。不从待验材料重新生成基准。清单和外部基准同时被替换时不提供来源证明。
- `bundle["manifest"]["rows"][i]` 记录来源、条件、轮次与匿名 token，`records` 存稀疏清单。同一位置的 `observable` 和 `evaluation` 分存可观测输入及评分参照。先核名册、指纹、用途和绑定，再调用 P0 的 `reconstruction.reconstruct` 无随机回放。三层全部通过后才返回独立副本。
- 预测只接收 `public["rows"]`。每项含 token、xy、observed、occupied、persons、frames、anchor、ball。沿用原 41 帧球轨迹，源帧为 anchor−20 至 anchor+20。不得交付原始投影、分组清单或评分层。仅有 token 不表示已封存预测。
- 后续评分应先验封预测，按 token 对齐清单后才能关联 `evaluation[i]` 中的 reference、reference_observed、missing、offset 和偏移条件的 direction。本模块不运行预测、评分或授权审批。

## 从已封存的混合批次单独核对 C13

适用于含 C13 及至少一种加权条件的测试批次。准备方保管两个外部摘要。原 `pin` 仍核对整份清单。另存的 `projection_pin` 绑定该原摘要、请求与版本、F02 来源绑定、C13 位置和逐行身份。两者都应与待验材料分开保存。

```python
from utils.experiment.preflight_pairs import prepare_projectable_pairs, replay_projection

bundle, pin, projection_pin = prepare_projectable_pairs(view, request, evidence)
public_c13 = replay_projection(view, request, bundle, pin, projection_pin)
```

若沿用 `prepare_pairs` 的历史混合批次，准备方先调用 `seal_projection(view, request, bundle, pin, evidence)`。只有当前版本的整批材料通过完整验封和回放，才返回可另存的 `projection_pin`。缺原摘要、B2 证据不全或加权件已损坏时均不能补签。

局部回放传入原混合请求，按原顺序核对其中全部 C13。它先核两份外置摘要与所取行的绑定，再读取对应的共同筛选掩码、均匀选点、方向、可观测输入和评分层。它不访问 B2、加权行或其他条件的专用记录，不重抽或补建摘要。请求 C4 会在读批次之前被拒绝。局部检查成功仅说明 C13 当前可回放，不能据此判断加权件或整批仍然完整。

定向测试使用 `python -B -m unittest -v tests.test_preflight_pair_projection tests.test_preflight_pairs`。

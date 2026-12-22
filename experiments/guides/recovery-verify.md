# 缺失填补和人工偏移端点三表的合成核验

第 4.3.1 节的三张表均从 P4 成功评分回执逐点复算。仅支持本版 Volleyball 的合成 Verify 和三轮固定种子 36、4、5，拒绝 Formal、缺轮、成员串换和汇总代替明细。测试片段数按实际合成名册取得。

| 稳定标识 | 设计稿工作号 | 所需回执 | 复核对象 |
|---|---|---|---|
| `fill-overall` | 正文 D11(a) | D11 | 两种端点来源的填补误差和共同评价点的差值 |
| `fill-modified` | 正文 D11(b) | D11 | 使用已修改端点的范围、占比和误差变化 |
| `offset-endpoints` | 附录 D12 | D12 | 人工偏移端点的检出率、修改率、前后误差和关联点数 |

## 独立生成

在项目根目录使用已有锁定环境。`D11` 和 `D12` 各指向对应评分目录的 `verification.json`。`PIN11` 和 `PIN12` 是独立保管的 SHA-256，不能临时从待验文件取值。按需只执行其中一条命令。`OUT` 指向来源目录以外的输出根目录。

```sh
uv run --locked --offline atsr-score --verify-presentation fill-overall \
  --receipt "$D11" --receipt-sha256 "$PIN11" --output-root "$OUT"
uv run --locked --offline atsr-score --verify-presentation fill-modified \
  --receipt "$D11" --receipt-sha256 "$PIN11" --output-root "$OUT"
uv run --locked --offline atsr-score --verify-presentation offset-endpoints \
  --receipt "$D12" --receipt-sha256 "$PIN12" --output-root "$OUT"
```

回执旁的 `index.json` 列生成代码、输入和各文件摘要。在稳定标识子目录检查原生三线表 `table.tex`、双语题注和首引 `caption.json`、读回并核对的每格数值 `cells.json` 和全精度 `detail.json`。各轮原值、分子、分母与有效轮见 `cells.json`。计数按轮累加，比例和误差按有定义的轮次等权。多轮报告均值和样本标准差，单轮只列原值。比例以百分数显示两位小数，NME 与差值显示三位小数。真零保留，空分母显示“—”。

## 追溯一个单元格

1. 按条件和轮次查 `rounds`，再按 `members` 中的视频、片段、原槽位、帧和关节定位。`token` 用划分、视频、片段、条件、轮次、输入与观测标识复核。成员名册、顺序、轮次分组及版本均与已锁定 P4 记录核对。每轮的分母先由明细取得，再同原评分统计对照。
2. D11 的 A 从输入骨架读取端点，B 从偏移校正骨架读取。`written` 是 P4 已比对两方案填补掩码后的共同标志。两侧坐标与填补状态、参考尺度、端点权重或实际修改记录矛盾时阻断并定位。`points` 保存原坐标、误差、逐点差值、排除原因及两侧端点是否改变。成功填补且尺度有效才计入各自误差。差值先按共同可评价位置逐点计算 B 减 A，再在轮内求均值。
3. 共同填补点中至少一端实际修改即入组。端点的作用相抵时也保留。分母含尺度无效的共同填补点。该组中仅可评价点参与误差统计。逐点差值低于 −0.000001 为减小，高于 0.000001 为增大，其余为近似不变。三类总和逐轮及合计均须等于该组可评价点数。
4. D12 从全部人工缺失位置出发，依据原端点帧重新核对双向关联。`missing[].offset_indices` 对应本片段 `endpoints[].index`，反向 `links` 指向 `missing` 数组行号。轮内按端点位置去重，检出率和修改率均以去重后的端点数为分母。未检出和检出但未实际修改分开保留。修复前后的误差比较输入骨架与偏移校正骨架。关联缺失点取并集，双端命中只计一次，未成功填补也计入。
5. `metadata` 中的版本、封存和上游标识来自独立锁定的评分记录。程序不访问其中记载的历史路径，不重新验封上游数组，不重跑修复、预测或原评分，也不重新测定参考尺度。D11 的逐端点修改标记及 D12 的检出、接受标记由原评分提供。D12 的实际位移、归一化误差和关联均从回执明细复核。

## 可选的同批联合核验

D12 评分发生在最终填补之前，独立导出时 `linked_recovery[].not_recovered` 为 `null`，附缺少填补状态的原因。需要区分关联点中有多少未恢复时，才附加同批 D11。下例把已验收文件按原字节复制到一个新目录 `BUNDLE`。先核对两份独立摘要，再生成带相对路径的清单。单独保存输出的清单摘要，后续重放使用该值。

```sh
uv run --locked --offline python -B - "$BUNDLE" "$D11" "$PIN11" "$D12" "$PIN12" <<'PY'
from pathlib import Path
import sys
from utils.io import save, sha
from utils.experiment.pad_contract import checked_bytes

base = Path(sys.argv[1])
base.mkdir()
sources = {}
for kind, pos in (("D11", 2), ("D12", 4)):
    pin = sys.argv[pos + 1]
    data = checked_bytes(Path(sys.argv[pos]).absolute(), pin)
    dest = base / kind / "verification.json"
    dest.parent.mkdir()
    dest.write_bytes(data)
    sources[kind] = dict(path=dest.relative_to(base).as_posix(), sha256=pin)
manifest = base / "joint.json"
save(manifest, dict(schema="atsr.presentation.ofmr.join.v1", entry="atsr-score",
                    mode="Verify", scope="synthetic-Verify", formal=False, sources=sources))
print(sha(manifest))
PY
```

将清单与其独立保管的摘要分别指定为 `ATSR_P4_JOIN` 和 `ATSR_P4_JOIN_SHA256`。清单中的两份回执均须在清单目录下，禁止绝对路径、符号链接和上级目录。批次、上游封存、成员、人工缺失点、左右端点及实际修改标记对齐后，才附加逐位置的最终填补状态与未恢复数量。

```sh
uv run --locked --offline atsr-score --verify-presentation offset-endpoints \
  --receipt "$ATSR_P4_JOIN" --receipt-sha256 "$ATSR_P4_JOIN_SHA256" --output-root "$OUT"
export ATSR_P4_JOIN ATSR_P4_JOIN_SHA256
uv run --locked --offline python -B -m unittest -v tests.test_presentation_recovery tests.test_presentation
```

测试不指定清单时只运行手算部分及共享回归。指定后还检查同值串轮、关联错位、缺件、损坏、恢复和禁调用探针。缺少一侧时保留联合核验的失败回执，可以用另一侧的独立命令复算所支持的表。恢复后写入新运行目录，比对各文件摘要。校样在学校模板副本正文放入两张 D11 表，在 `appendixcontent` 环境放入 D12。分别用 `\input` 引用表源，按 147 mm 宽度核对自动编号和双语题注。自动回执只证明原生表的可见读数核对，不代表模板试排或实体打印通过。

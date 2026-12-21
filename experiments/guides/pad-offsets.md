# 实验 1.4 的偏移点配对核验

## 准备与验封

先用 [完整 PAD 入口](pad-baseline.md) 和 [训练标定入口](pad-calibration.md) 分别生成观测、完整 PAD 预测与同版训练复核。`--runs` 取得 `atsr-predict --pad` 输出的运行目录，`--calibration-run` 取得完整标定的运行目录。真实 Verify 只用已登记验证集，按 `purpose: P2-check` 分别准备 C3、C4、C5。同一 C4 目录可给两项共用。测试划分只在合成夹具用 `purpose: 1.4A` 或 `1.4B` 检测。合成标定只查流程，完整 PAD 始终用冻结 τG。

每项请求可以提供一个或多个运行目录。程序先验全部提交的封存、受限输入及登记，再按请求选取同版记录。检测方案须为完整 PAD，各轮各片段在所选条件中恰有一份。独立提交各条件可使单侧损坏时仍能评分其他用途。重评分加 `--rescore`，每次都写新目录。入口源码变动后保留旧封存，按新版本重新核验训练标定及预测。

## D4(a) 偏移幅度

```sh
uv run --locked atsr-score --score-pad-offsets A --runs "$C3" "$C4" --calibration-run "$FIT"
```

验证回查只给 C3、C4 和 C4 减 C3，`partial` 为真，不计算七档的相邻差。合成全量用七档运行目录替换示例中的两个目录。可复用已有包含 C3、C4 的完整 PAD 封存，补齐 C8、C9、C10、C11、C12。矩阵顺序决定幅度次序。不同档位的临时骨架、尺度和峰位独立计算。

打开返回的 `report.json`，通过 `result.rounds` 查询每轮计数和比例，`result.figure` 给出四条曲线的百分数，`result.increments` 给出后一档减前一档的百分点差。轮间汇总按有效轮等权，至少两轮才给样本标准差。`above_nonpeak` 只计可判定非峰值中严格超过阈值的点。零计数保留，空分母的比例为 null。

同目录 `members.jsonl` 每行是一轮的同一片段。`ordered` 中 `point` 依次为内部槽索引、关节、窗口帧，`person` 和 `frame` 是原槽和源帧。`members` 中各条件的 `points` 与其按下标对应。`state` 为 `result.states` 从零开始的下标。`reasons` 按前、中、后三帧对应回执的 `score_reasons`。逐片段 `token`、`prediction` 可在 `sources` 对应的运行目录回查原始分数、判定及填补记录。

## D4(b) 缺口端点

```sh
uv run --locked atsr-score --score-pad-offsets B --runs "$C4" "$C5" --compound C5 --calibration-run "$FIT"
```

模拟测试划分默认需要 C4、C5、C6。单项复核时传入 C4 和指定复合条件的目录，并用 `--compound C5` 或 `--compound C6` 选择。验证集只比较 C4、C5。若有同版 D1(c) 的停用 MCTI 封存，追加 `--without-mcti "$RUN_A"`，按同一 P0 成员重新核对 D1(c) 三种去向。未提供时 `d1` 为 null。补算时显式重新准备受影响的成员并生成对应预测，不改旧版本。

每个运行目录必须覆盖同一份按划分、视频和锚帧核对的片段名册。还需核对来源、协议与冻结依据，同一条件的同一成员不能重复提交。不同用途可用相同成员，故单取 C4 与合跑后提取 C4 都可核验。已验封的未选条件不纳入计算。

`result.comparisons` 按 C5、C6 分开，`rounds` 逐轮列出两组的计数和比例。`base_rec` 指按当前复合条件分组的同位置 C4，`compound_rec` 指该复合条件。`gap_pp` 取复合条件非端点减端点，`delta_pp` 取本组复合条件减 C4。`result.figure` 按组给出成对的 Rec 和差值。比例用百分数，`check_sum` 只供核对合计点次。有效轮等权，`sd` 为轮间样本标准差，空组仍参与整数还原。

- `decrease` 和 `crossing` 分别以有效中心分数对和其中 C4 严格超阈的点为分母。邻帧缺分不排除有效中心。`loss` 以 C4 命中为分母，`destinations` 按表 40 排列，前三项均计入漏检。`intersection` 逐点核对分数下降且检出转漏检的交集。`unpaired_reasons` 的数字对应 `score_reasons`。
- `members.jsonl` 的 `gaps.gaps` 按 `gap_columns` 读取，帧号从 0 开始，起止帧均在缺口内。`kind` 为 1、2、3、4 时依次表示复制左侧、复制右侧、双侧插值、无端点。缺侧记为 −1，权重为 0。`used` 保留全部使用过的端点，`endpoint` 是与偏移清单相交后的零基下标。`references` 按该下标列出被引用的缺失行。C4 保留自己的记录，分组另取各复合条件的身份。
- `artificial_rows` 从人工缺失位置回查原观测，保存缺失行号和两侧索引。`artificial_references` 供 3.1 按人工缺失核对。`shared`、`mcti_only`、`artificial_only` 是两种定义的交集和特有偏移点下标。这里不执行偏移校正或正式缺失恢复。

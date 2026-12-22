# 图 D6、表 D8 节选和候选质量附图

仅适用于 P3 已验合成测试分支。使用预先由复核方记录的摘要，按需提交 ranking 或 gate 分支的 verification.json。D8 采用仅四肢和加入头肩虚拟骨段的配对，不可用 D9 代替。两个独立入口各自保留以下相对布局。

```text
<该侧归档>/prepared.json
<该侧归档>/scores/<评分号>/{verification.json,clips.json}
<该侧归档>/public/<成员标识>.npz
<该侧归档>/runs/<登记运行名>/{predictions_frozen.json,predictions.json,<成员标识>.npz}
```

`--binding` 指向两侧各自登记的 P0 合成批次 `shared/Verify/batches/<批次号>.json`。保留批次各成员对应的合成参照文件，路径相对 shared 根不变。单独迁移评分文件及同目录 clips.json 时，可通过 `--seal` 另指该侧 prepared.json。两幅图需要在 `ATSR_FONT_DIR` 提供 SimHei.ttf，并由系统或 `ATSR_ARIAL` 提供 Arial。

图 D6 需联合清单。其两条相对路径从清单所在目录起算，不许上跳或使用符号链接。保留各侧完整相对布局并分别绑定已核摘要。再由复核方记录联合清单的独立摘要。

```json
{
  "schema": "atsr.presentation.d6.v1",
  "entry": "atsr-score",
  "mode": "Verify",
  "scope": "synthetic-Verify",
  "formal": false,
  "sources": {
    "rank": {"path": "rank/scores/rank/verification.json", "sha256": "<排序签收摘要>"},
    "D8": {"path": "D8/scores/D8/verification.json", "sha256": "<骨段比较签收摘要>"}
  }
}
```

```sh
uv run --locked --offline atsr-score --verify-presentation candidate-evidence \
  --receipt "$JOINT" --receipt-sha256 "$JOINT_SHA" --binding "$BATCH" --output-root "$OUT"
uv run --locked --offline atsr-score --verify-presentation candidate-density \
  --receipt "$RANK" --receipt-sha256 "$RANK_SHA" --binding "$BATCH" --output-root "$OUT"
uv run --locked --offline atsr-score --verify-presentation added-evidence \
  --receipt "$D8" --receipt-sha256 "$D8_SHA" --binding "$BATCH" --output-root "$OUT"
uv run --locked --offline python -m unittest tests.test_presentation_ranking -v
```

每次运行生成新目录。verification.json 和 index.json 指明通过、缺来源、缺字体或失败。detail.json 保存条件、轮次、成员、原始索引、分母、有效轮次、排除原因、方案和未舍入读数。表源和图源在各稳定标识目录内。以 `\input{added-evidence/table}` 和 `\input{candidate-density/figure}` 等方式校样。图件另交 PDF、SVG 和 visible.json，表件另交 cells.json。合成校样不回填主稿。

- 排序以每轮有效人工偏移候选中三项分数均有限者为共同集合。G 是受扰输入的归一化误差减候选误差。容差为正负 0.000001，含端点归近似不变。逐分数组内累计胜出与同分半胜。某轮缺有益或有害类，三项 AUC 及单侧减 PAD 的差均无定义。按有效轮次等权，至少两轮才计算样本标准差。
- 密度先查 C5 三轮，确证为空才依次检查 C3、C4、C6、C7。缺轮、损坏或从未执行均阻止替补。近似不变类保留，分数恒定时按实值画点。五项全空时保留各项计数并省图。每类示例取首次出现轮次中最接近 G 中位数者，同距按视频、锚点、人员、关节和帧号依次取小。只从对应成员取偏移前、受扰和候选坐标。
- 合成演示采用零点对齐的矩形网格，横纵初始步长为 0.25 和 0.125。分别按二倍数放大到数据跨度能落在 44 和 26 个步长内，向两端各留一格，包含阈值、零线和容差带。误差带按真实比例。大于 0.18359375 才落入接受区，等号拒绝。这里只展示冻结规则，不重新写回。此网格约定只支持合成演示，不为正式分析作冻结证明。
- 结构证据覆盖率以所有有效候选为分母。新增证据、由写回转拒和实际避免的未扰动点修改分别计数。变化均为加入头肩虚拟骨段后减之前。逐轮回查转拒偏移候选的 G 之和除以全部人工偏移数。Clean 没有人工偏移，误差差值记“—”。
- 错版、同数调序、重复成员、混用批次或标识、可见值偏离逐轮读数均拒绝。可在独立副本上暂移或损坏一件 NPZ，确认失败后恢复原件，用同一独立摘要重建。不得以故障件现算摘要自证。

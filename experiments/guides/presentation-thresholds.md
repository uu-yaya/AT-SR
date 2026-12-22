# 表 D2、图 D3 与附表 D3 的合成复核

三个入口均只读合成 Verify。输出集中在 `$OUT/demo/Verify/<新运行号>/` 下。每次保留独立的 verification.json、index.json、图表目录和失败记录。结果不具备正式实验资格。

## 独立输入

两张表各自使用 P2 的评分回执，路径为 `comparison/<运行号>.json`，入口摘要来自独立签收。D2 要求用途 1.2 的四方案主比较。附表 D3 要求 1.3B 的五条件 G 与 J 配对。保留评分目录的同级 `private.json`、`runs/<名称>/{predictions_frozen.json,predictions.json,*.npz}` 和 `decisions/<名称>/{decision.json,alarm.npz}`。搬迁允许变更根目录，逐件名称和原始文件字节保持不变。命令参数另给两项证据。

- `--seal` 指向该侧全局标定 `calibration/<名称>/calibration.json`。保留同目录 G.json。D2 另需 calibration 目录旁的 `components/<名称>/<方案>/{receipt.json,parameter.json}`。D3 另需 J.json。图 D3 还需同一标定目录的 predictions.json 和其指向的训练 Clean 合成轨迹。
- `--binding` 指向 P0 合成批次 `shared/Verify/batches/<批次号>.json`。保留其中列出的合成评分用掩码文件，相对于 shared 的路径不变。禁止传真实材料。

图 D3 联合清单采用以下结构。示例中的两个路径和两处摘要按已独立锁定的合成材料替换。路径相对于清单，不允许绝对路径、符号链接或上跳。清单生成后由复核方另行记录其摘要。B 侧文件及其相邻目录同上。两表不需要联合清单。

```json
{
  "schema": "atsr.presentation.d3.v1",
  "entry": "atsr-score",
  "mode": "Verify",
  "scope": "synthetic-Verify",
  "formal": false,
  "sources": {
    "validation": {"path": "A/comparison/sweep.json", "sha256": "<1.3A 评分摘要>"},
    "test": {"path": "B/comparison/transfer.json", "sha256": "<1.3B 迁移评分摘要>"}
  }
}
```

```sh
uv run --locked --offline atsr-score --verify-presentation pad-ablation \
  --receipt "$D2" --receipt-sha256 "$D2_SHA" --seal "$D2_CAL" --binding "$D2_BATCH" --output-root "$OUT"
uv run --locked --offline atsr-score --verify-presentation threshold-policies \
  --receipt "$B" --receipt-sha256 "$B_SHA" --seal "$B_CAL" --binding "$B_BATCH" --output-root "$OUT"
ATSR_FONT_DIR="$FONT_DIR" ATSR_ARIAL="$ARIAL_TTF" uv run --locked --offline atsr-score \
  --verify-presentation threshold-transfer --receipt "$JOINT" --receipt-sha256 "$JOINT_SHA" \
  --seal "$B_CAL" --binding "$B_BATCH" --output-root "$OUT"
uv run --locked --offline python -m unittest tests.test_presentation_thresholds -v
```

字体目录需含 SimHei.ttf。Arial 可用系统同名字体。图件保留可编辑 SVG、矢量 PDF、带中英文题注的 figure.tex 以及记录标记、折线、误差线、参考线和字体身份的 visible.json。将图表目录放在模板编译根下，以 `\input{threshold-transfer/figure}` 等方式引用。表件使用原生 longtable，按条件分组换页。cells.json 对每个可见单元格回查逐轮计数。

## 核对范围

- 逐件用匿名标识、来源身份、输入、条件、轮次及视频定位。只在签收完整时读取明确指定的合成材料。按原分数和相邻帧核验可判定范围与峰位，再核各方案的共同掩码、报警和评分掩码。去 MedSub 和去 ScaleNorm 的独立分数及峰位在历史判定回执中只留数组指纹，保留这些指纹并逐件比较可判定掩码摘要。两项消融的报警阵列从封存读取，不重跑检测。合成 Full 固定用冻结全局阈值，标定值与实际应用值在 detail.json 的 source.policies 中分列。
- 两表逐轮先加总整数分子与分母，再按有效轮次等权，标准差为样本标准差。Clean 单次，只报 Cov 和 UAR。配对差在同轮先减，再汇总。表 D2 为完整方案减去除组件的方案，附表 D3 为 G 减 J，单位 pp。保留有效轮数、无定义原因和未舍入计数。严禁把零分母算成零表现。
- 验证集的五档材料仅留逐成员评分和新增点清单。核对档位、单调性、相邻档新增点、成员分母及逐轮汇总，不声称复核已回收的验证轨迹。左栏横轴按目标报警比例取对数间距，预设档为 0.5%。右栏仅展示全局策略，保留逐关节策略供查。上图先在每个视频内对 C4 有效轮次等权，16 个视频齐备且均有有效值时才画视频均值。下图按相同视频顺序画 Clean 单次值，参考线为合成训练 Clean 全部未扰动点的实际 UAR。该分母与阈值标定时的可判定点数分列。
- 缺输入记 needs_source，缺字体记 needs_font，错版、损坏或计数不符记 failed。只在独立副本上做破坏性试验，恢复原件后使用同一独立摘要在新目录复验。若来源变更，重新签收并独立锁定，不可现场从待验件计算新摘要作为其正确性证明。

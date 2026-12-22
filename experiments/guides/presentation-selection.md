# 相同写回量下的候选选择

使用成功的合成 Verify 测试评分 `atsr.sor.matched.v1`，用途 2.3C，阶段 matched。可移动材料为同目录的 verification.json 与 clips.json。前者使用归档时另行留存的摘要，后者按签收摘要核对。读签收的版本、来源和成员摘要，重建原始条件 C0 及 C3 至 C7 各三轮的成员、排序和评价集合。只读取已签收的候选与人工偏移明细，不再次从像素复验预测，不读取原始测试数据、模型或私有登记。

在准备好的锁定环境内，分别将 RECEIPT、PIN 和 DEST 设为签收路径、独立保存的 SHA-256 和新目录。绘图还需显式指定模板字体目录 ATSR_FONT_DIR。两项支持单独调用。

```sh
uv run --locked --offline atsr-score --verify-presentation equal-budget \
  --receipt "$RECEIPT" --receipt-sha256 "$PIN" --output-root "$DEST"
uv run --locked --offline atsr-score --verify-presentation selection-quality \
  --receipt "$RECEIPT" --receipt-sha256 "$PIN" --output-root "$DEST"
uv run --locked --offline python -B -m unittest -v tests.test_presentation_selection tests.test_presentation
```

签收输出在新运行目录。按 index.json 验文件摘要，再进入稳定标识子目录。逐项全精度和来源在 detail.json。缺条件、成员换位、签收摘要错误、名次不符或验收版本变化都会阻断。恢复原档后另起目录。不要用当前待验件的摘要代替原始记录。

## 表 D10(c)

每个条件每轮先合并全部片段。有结构证据的有效候选共 N 个，K 是其中完整 SCG 实际接受的数量。按 PAD 原始异常分数降序取前 K 个，同分依次按视频号、标注帧、原槽位、窗口帧和关节号升序。无结构证据的 M 个有效候选均写回。三方案都接受 K+M 个，实际修改数还要求坐标变化。按条件累计这些计数，UMR 按全窗未扰动点计算，偏移误差保留全部人工偏移点。

均匀随机选择不抽样。每个有结构证据的候选入选概率为 K/N。对有固定分母的加性统计，期望为只写回无证据项的值乘以 1−K/N，再加上全写值乘以 K/N。N 为零时取固定项。计数和比例先按有理数计算。误差值使用签收的浮点精度。table.tex 是原生三线表，caption.json 和 cells.json 保留说明、显示值与逐轮分子分母。

## 图 D7-2

- 三种方案共用可评价的有结构证据人工偏移候选。候选写回让归一化误差减少超过 0.000001 时归为有益，增加超过同值时归为有害，其他归为近似不变。保留率和拒绝率分别用全部有益数和全部有害数作分母。
- 图中均值和样本标准差按本项分母非零的轮次计算，保留没有选择余地的轮次。单轮不画误差线，无定义不画柱。三角标出超界误差线。随机组误差线来自逐轮期望的波动。可见读数及图形位置见 visible.json，题注含各项有效和可判断轮数。矢量源 figure.svg、figure.pdf、preview.png 和带首引的 figure.tex 同目录，模板可定义 `\ATSRSelection` 指向该图。
- H7b 按条件对随机与 PAD 排序分别核对。差值为完整 SCG 减对照，单位为百分点。单项判断另限 0＜K＜N。联合判断用同时满足两个分母均为正的共同轮重新计算。只有共同轮至少两轮且两项平均差都严格为正，both_means_higher 才为真。共同轮不足时该值为空。同轮两项都提高的次数与共同轮数另见 both_positive 和 n。方向在显示舍入前判断。
- 只用于合成流程核对，不能作为研究结果、正式校样或印刷验收。

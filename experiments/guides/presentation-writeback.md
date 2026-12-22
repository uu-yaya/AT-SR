# 完整写回与九种终态

仅将测试划分的合成 Verify 档案用于工程核验。表 D10(a) 选 `writeback-effect`，图 D7-1 选 `offset-states`。两项分别调用既有入口，均不读验证阈值表、原数据、私有标签或模型。不能据此更新论文实测结果。

## 从哪份记录复算

使用事先独立留存的 P3 写回签收 SHA-256。归档最少包括同目录的 `verification.json` 和 `clips.json`。前者须为成功的 `atsr.sor.stage.v1`、`writeback`、`2.3B`、`test`、`synthetic-Verify` 且只有 O-FB 封存。成员和实现版本、条件、种子、顺序、公开登记摘要及后者摘要逐项校验。归档可移动，程序不追随原记录内的绝对路径。

在已按主指南准备依赖和字体的仓库执行。将三个变量分别设为签收路径、事先记录的摘要、全新的输出根目录。图另需指定合法模板字体目录 `ATSR_FONT_DIR`。

```sh
uv run --locked --offline atsr-score --verify-presentation writeback-effect \
  --receipt "$RECEIPT" --receipt-sha256 "$PIN" --output-root "$DEST"
uv run --locked --offline atsr-score --verify-presentation offset-states \
  --receipt "$RECEIPT" --receipt-sha256 "$PIN" --output-root "$DEST"
```

默认只从签收和逐片段明细复算，标记 `level=receipt`。要独立核验每个位置，给相应命令追加 `--seal "$ARCHIVE/runs/prove/predictions_frozen.json"`。保留根目录的 prepared.json、public 下逐成员 NPZ、runs/prove 下 predictions.json 和逐成员 NPZ。该封存摘要由签收锁定，其余文件摘要沿封存链检查。深核使用同片段 C0 的原始有效坐标、人体尺度、各条件公开输入和两套写回后的坐标逐点交叉验证，标记 `level=sealed`。显式要求深核但缺件会失败，不降级。错误摘要或顺序、错误划分、残差不守恒、错版成员会阻断。恢复同版原件后用新目录重试。不得用待验件现算的摘要替代独立记录。

## 如何查分母和读数

- 在新运行目录的 `index.json` 中取文件摘要，按稳定标识进入子目录。两项均有 `detail.json`，以成员 token、片段、轮、位置追溯。受扰输入与原始输入按同人、同关节、同帧比较。输出保留全部 16 组，C0 只计一次，C3 至 C7 各三轮。
- 表格取 `table.tex`、`caption.json`、`cells.json`。未扰动点修改率的分母为全窗未扰动有效点数，分子为其中实际移动超过 0.000001 的数量。偏移点归一化平均误差按所有人工偏移位置汇总，使用偏移校正后的坐标，保留未报警、拒绝等未修改点。多轮显示均值及样本标准差，单轮显示原值，无定义用横线。表内还原到各轮数值后才取整。
- 图只汇总 C5、C6。按可判定、峰值、越阈、候选、接受、修改逐步划分，接受但没改坐标单列。实改后按归一化误差减少量是否超过正负 0.000001 区分减小、近似不变、增大。九态分别除以当轮人工偏移点总数和残余归一化距离总和。无偏移时两者均无定义，总距离恰为零且有偏移时保留点数占比。各项有效轮等权。各态距离之和除以总点数可还原总体误差。逐轮检查拒绝点收益之和能否还原方案差。
- 图源 `figure.svg`、矢量 `figure.pdf`、`preview.png`、带首引与双语题注的 `figure.tex`、`caption.json` 和 `visible.json` 同目录。可在模板中定义 `\ATSRStates` 指向该图。校验可见文字、柱位及长度后仍需整页校样和灰度复核，程序不宣称完成打印检查。

离线回归用 `uv run --locked --offline python -B -m unittest -v tests.test_presentation_writeback tests.test_presentation`。归档复原时先比对独立记录的签收摘要，再执行上述命令。两级复算应生成相同的图表和读数，各自明细标注不同的核验层次。

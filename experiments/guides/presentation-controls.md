# 表 59(b) 和 62(a/b) 的合成核验

从仓库根目录运行[共用入口](presentation-verify.md)。只接受已通过的 P6 联合合成评分回执。设 `score` 为该批 `verification.json`，`pin` 为独立验收时留存的回执 SHA-256。不可把待验文件自身的摘要用作独立依据。没有读真实测试、加载模型、启动预测或重新评分的步骤。

```bash
out=artifacts/p7
for q in recognition-controls recognition-ablation module-scope
do
  uv run --locked --offline atsr-score --verify-presentation "$q" \
    --receipt "$score" --receipt-sha256 "$pin" --output-root "$out"
done
uv run --locked --offline python -m unittest -v tests.test_presentation_controls tests.test_presentation
```

每次命令生成独立的 `demo/Verify/<运行号>`。需要评分目录中的 `report.json`、`chain.json`，另需同一预测批次的 `seal.json`、有关 NPZ 和已签收的合成标签绑定。如另行搬迁，显式追加 `--seal "$prediction/seal.json" --binding "$inputs/binding.json"`。两个含区间的请求还读取评分目录中的 `intervals.json`、`table59b-pairs.json` 和 `replicates.npz`。

| 稳定标识 | 主表取数 | 区间与交付 |
|---|---|---|
| `recognition-controls` | 59(b) 八行及四项辅助比较，共 45 份预测。C7 仅列 Miss-Only | 24 个读数。C5、C6 的四项区间另见表后的 `intervals.tex` |
| `recognition-ablation` | 62(a) 按模块和条件排列八行，共 36 份预测 | 32 个读数，含八格区间。另提供不含区间的 `estimates-table.tex` |
| `module-scope` | 62(b) 与 62(a) 同序，36 份预测，24 轮逐项核对五组片段 | 40 个读数。独立于区间文件 |

## 从一个数回查成员

在各标识目录中，`table.tex` 含首引、自动编号、双语表题和表注。学校模板中先引入表 59(b) 的 `table.tex`，再引入同目录的 `intervals.tex`。表 62(a) 的两个版本使用同一引用标签，只选其一。另有 `caption.json` 与按行键记录的 `cells.json`。MCA 以百分数显示，变化量和区间为百分点，均保留三位小数。片段数列出三轮均值和样本标准差，保留一位小数。C0 仅观测一次，无标准差。

1. 在 `detail.json` 的 `order` 依次取 `rows[行键]`。例如 `62/C5/ITRC` 的 `rounds` 逐轮给出两份预测名 `a`、`b`。第 i 个片段对应 `roster[i]` 的划分、来源视频、窗口中心帧，匿名键为 `members[i]`。查 `labels[i]`、`predictions[a][i]` 和 `predictions[b][i]`。经 `pieces[a][assignment[i]]` 可在 `cases` 回查八类得分、调用和文件摘要。全部合成片段参与，不排除未变化的片段。
2. 对照和消融行均以完整 AT-SR 为 B。逐轮用判对数除以全部片段数得到 MCA，用 100 × (PF − NF) 除以全部片段数核验 B 减 A。三轮差值等权。59(b) 的 `auxiliary` 另给 C1、C2 的 Mask-Only 减 Unrepaired，以及 C0 下 Naive-Rep 和 AT-SR 分别相对 Clean-Ref 的变化。C0 的 `cost` 保留全窗已观测点数、实际移动点、未扰动点修改率、像素距离、涉及片段及接受但未动的计数。
3. 62(b) 的 `rounds[].indices` 分别列出局部处理、入网特征、预测类别变化和 PF、NF。双错异类见 `flips.wrong_to_wrong`，只贡献类别变化。局部判据依次为 ITRC 候选有效性或坐标、SCG 偏移校正坐标、OFMR 填补状态或共同填补坐标、RMFM 实际入网特征。坐标欧氏距离和特征分量绝对差均须严格大于 1e−6。C14 先查封存的 float32 入网值，再按双精度求差，两列逐轮核片段集合。非有限输入、缺轮及无独立依据的阈下翻转均阻断本项。当前版本未接入单独的阈下翻转冷回放审核。

## 共同区间和故障范围

两项含区间的请求各自独立取 48 份预测，重核同一组 12 项比较。各项每轮保留 16 个视频的片段数和判对数。按[合成抽样登记](../../config/volleyball/recognition-bootstrap.yaml)复核 10,000 行原始索引及视频重数，所有轮次和比较共用同一次抽样。每次按抽中次数纳入视频中的全部片段，按片段总数计算逐轮差，再将三轮等权。复核全部 120,000 个值及 24 个端点。精确分数线性插值取第 2.5 和 97.5 百分位数。任一端点为零或跨零时，方向不确定。

`intervals.json` 含 12 项的逐轮来源、抽样参数、精确端点与判读。按 `comparisons[].key` 连接表行，`comparison` 是 `replicates.npz` 第二维的零基列号。表 59(b) 另核对 16,044 个左右方案成员引用。合成区间只供工程核验。

例如在独立副本中移走 `replicates.npz`，两项含区间的请求应失败，`interval-failure.json` 给出受影响的 12 项及已核对文件的摘要。59(b) 主表和 62(a) 不含区间的估计表保留，62(b) 可继续导出。换错行、同数换件、缺失轮次和真实零值分开处理。用可信原件恢复后，沿用原始回执摘要重新运行，核对先前通过版与新输出的 `index.json` 和每份产物的摘要。失败不会触发补跑。

## 只重建已有版本的一份 TeX

使用已验收的 **P7** 回执与独立摘要 `p7`、`pin7`。下例只需 P7 的回执、`index.json` 和 `recognition-controls/intervals.json`。不打开 P6。重建文本需和登记的原 TeX 摘要完全一致，目标用独占创建防止覆盖。

```bash
uv run --locked --offline python - "$p7" "$pin7" recognition-controls intervals.tex <<'PY'
from pathlib import Path
import sys
from utils.experiment.scoring.presentation_controls import redraw

receipt, digest, query, name = sys.argv[1:]
text = redraw(Path(receipt), digest, query, name)
with Path("rebuilt-" + query + "-" + name).open("x", encoding="utf-8") as target:
    target.write(text)
PY
```

表 59(b)、62(b) 的 `table.tex` 和 62(a) 的 `estimates-table.tex` 只用各自的 `detail.json`。两份 `intervals.tex` 只读区间明细。62(a) 含区间的 `table.tex` 同时需要两份明细。自动回读不代替学校模板副本试排、彩色与灰度目检或实物打印。

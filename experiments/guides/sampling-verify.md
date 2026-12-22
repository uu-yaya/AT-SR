# 训练尾部、抽样分布与权重稳定性离线核验

入口为 **atsr-score --verify-presentation**，仅作工程 Verify。图 14、表 24 可使用获准的 P0 训练汇总，图 16 只读合成明细。两种来源单独建单，分别出图和试排。全程不读取真实逐片段材料，不重放预测、修复或评分。

## 从空目录生成合成校样

在仓库根目录执行。RUN 指向可写工作目录，synthetic 必须尚不存在。先导出 ATSR_FONT_DIR 指向模板目录。临时目录用 pwd -P 取得物理路径，避免 macOS 的 /var 别名。图内字体由 ATSR_FONT_DIR 下的 SimHei.ttf 和系统 Arial 提供，必要时用 ATSR_ARIAL 指定 Arial 文件。表无需图形字体。

~~~sh
uv sync --locked --offline
export RUN="$(cd "$(mktemp -d)" && pwd -P)"
: "${ATSR_FONT_DIR:?请先指定含 SimHei.ttf 的学校模板目录}"
.venv/bin/python -c 'import os; from pathlib import Path; from tests.test_presentation_sampling import fixture; print(fixture(Path(os.environ["RUN"])/"synthetic"))'
pin="$(cat "$RUN/synthetic/synthetic.pin")"
for q in motion-tail joint-sampling weight-stability; do
  .venv/bin/atsr-score --verify-presentation "$q" \
    --receipt "$RUN/synthetic/synthetic.json" --receipt-sha256 "$pin" \
    --output-root "$RUN/plots"
done
.venv/bin/python -m unittest -v tests.test_presentation_sampling
~~~

合成夹具在建档时调用原 P0 训练统计和选点函数，并同时记录入口摘要。请另存该摘要，重放时使用保存的值。原件及其摘要一起替换后无法证明原始来源。默认合成夹具有 31 个训练视频、16,861 个合格中心和 31 个零偏离。测试部分仅含两个人造片段，每组每轮实选 28 点。即使合成记录含 test 标记，也与真实测试集无关。

每次运行独立写入 plots/demo/Verify 下的新目录。verification.json 与 index.json 记录范围、入口、代码和文件摘要。失败时查 failure.json 及对应条目，缺源、缺字体和内容错误分别为 needs_source、needs_font、failed。修复来源后从新目录重试。保留旧目录供审查。

## 输入清单

入口为带独立 SHA-256 的 JSON。相对路径从清单所在目录解析，禁止外部路径、链接、重名键及未核摘要。

~~~json
{
  "schema": "atsr.presentation.sampling.v1",
  "entry": "atsr-inputs",
  "scope": "synthetic-Verify",
  "ok": true,
  "mode": "Verify",
  "formal": false,
  "level": "P99.9",
  "sources": {
    "training": {"path": "training.npz", "sha256": "<建档时保存的摘要>"},
    "evidence": {"path": "evidence.json", "sha256": "<建档时保存的摘要>"},
    "selections": {"path": "selections.json", "sha256": "<建档时保存的摘要>"}
  }
}
~~~

完整可运行示例由上面的 fixture 生成。合成训练 NPZ 含视频与片段编号、20 帧观测掩码、逐槽位尺度及双精度坐标。evidence 是六档原始统计与留一记录。图 16 另读 selections 的名册、观测、尺度、两种筛选掩码及两组有序选点、位移和分布。按视频、片段、轮次、组对齐，点坐标顺序为槽位、关节、帧。只核对清单所载的已选点和位移，不能由此推出生成时每次重试的过程。

### 已获准的训练统计

这一路径只核验已登记的非敏感训练汇总。将清单 scope 改为 training-summary-Verify，sources 中只需对应行的材料。每项仍是 path、sha256，使用 [训练统计登记](../../utils/experiment/scoring/presentation_sampling_summary.py) 中独立保存的 PINS。分档摘录以 BINS 的训练行另存 JSON，用 utils.io.save 编码时摘要为 33a4b7d5f9c33d56893e145faa5c0b744c0a21a6676cff657454504194799e6a。先与原始授权材料核对和锁定，再提供入口摘要。仓库不分发这些汇总。使用同一命令，指定独立的训练清单、已保存的摘要及不同输出根目录。

| 稳定标识 | 核准的训练来源 | 核验范围 |
| --- | --- | --- |
| motion-tail | bins 为表 21 训练摘录，tail 为 x、exceed、rate 三列完整 NPZ，compact 为 table24_compact.csv | 从累计次数恢复六个顺序统计量及严格超阈数，对照表 24 |
| weight-stability | compact、counts 为 06_counts.csv、sources 为 07_sources.csv、loo 为 leave_one_out.csv | 按逐视频计数核对来源和超阈数，按每次留一记录重构权重及总变差距离 |

训练汇总不含测试选点，查询 joint-sampling 会报缺件。汇总中的留一阈值由两份统计交叉核对，不据此声称从真实片段重估。合成档案则对 31 个训练视频逐一移除，独立重估每档阈值。训练汇总核对的 P99.9 全精度阈值为 2.7139171691065367，严格超阈 8,821 个。最少超阈 208 个的是关节 14，最少来源视频 29 个的关节为 0、12、13、14。

## 复核和重绘

- **图 14** 从有观测槽位的第 2 至 17 帧、17 个关节开始，依次排除中心缺失、邻帧不全和尺度无效。全空槽位另列，正尺度 4 像素可估权。零偏离计入分母。每个唯一横坐标扣除相等记录，纵轴为严格超阈比例。训练汇总有 8,820,144 个合格中心，含 38,681 个零偏离。完整 8,197,579 个结点随 tail.npz 保存，末端零值不取对数。全图与局部图仅合并横向同一 0.001 mm 内的垂线。保留六档左右相邻结点及最后非零平台。visible.json 记录显示上限、实际横差、合并数和六档标记坐标。没有完整来源时不以六点连线。
- **图 16** 训练超阈频率按各关节合格中心计，再归一化到 17 项权重。原计划按尺度至少 5 像素的中心数 E 取整为 (E+10)//20，候选池统一扣除 Rand 和 Part-5f，C4 另排除零权重。逐片段检查选点数、相邻限制及两倍尺度的位移。C13 不依赖权重。右图比较冻结权重、两组逐轮实际入选比例的等权均值和 1/17 参考。图注的总变差距离比较加权组每轮实选比例与冻结权重。空轮不写零比例。
- **表 24** 每档各做 31 次留一，比较留一和全量训练权重。两种距离都用绝对差之和的一半。最少超阈中心数和最少来源视频数独立求取，保留并列索引。table.tex 七列，table6.tex 省去来源视频数，两版共用同一全精度明细。visible.json 给出逐格原值和显示值。

各项的 detail.json 保留成员或汇总来源、未舍入值和核验范围。caption.json 为题注。图保留 figure.svg、figure.pdf、preview.png 和 figure.tex。优先从只读清单和同一代码版本重新生成。两图同时试排时分别定义 ATSRTailPath、ATSRJointPath 指向各自 PDF。表和图均按 147 mm 通栏，保留首引、自动编号和双语题注。程序自动回读 TeX 或 SVG 标记，学校模板试排与纸质打印单独记验收结果。

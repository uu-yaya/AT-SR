# 图 19　缺失边界与整窗屏蔽案例

按研究设计 §3.6.4、§4.6.1 复查两类案例。仅限 P6 联合合成 Verify。画面来自封存的合成坐标，可能出现关节共线、轨迹重合或整组零误差。图及读数均不可用作真实比赛或模型效果证据。

## 运行与来源

按[图表入口指南](presentation-verify.md)准备锁定的离线环境。令 `score` 指向 P6 联合评分的 `verification.json`，`pin` 为独立验收时已经留存的 SHA-256，勿用当前待验文件重算摘要自证。令 `school_fonts` 指向含 SimHei.ttf 的目录。未安装 Arial 时另设 `ATSR_ARIAL` 指向其常规体文件。

```bash
export ATSR_FONT_DIR="$school_fonts"
uv run --locked --offline atsr-score --verify-presentation missing-examples \
  --receipt "$score" --receipt-sha256 "$pin" --output-root artifacts/p7
uv run --locked --offline python -m unittest tests.test_presentation_missing -v
```

单独核一侧时在第一条 uv 命令追加 `--panel 19a` 或 `--panel 19b`。搬迁后用 `--seal "$prediction/seal.json" --binding "$inputs/binding.json"` 明确指向封存及合成绑定，保留原摘要。所需 NPZ 与封存同目录，输出另置。程序先核整个批次的登记身份，再读取所选侧实际用到的 NPZ、缺失清单和评分指针。19a 需要原始一次和 C2 受扰、仅屏蔽、完整三种方案各三轮，共 10 份。19b 需要原始一次和 C14 关闭、开启 RMFM 各三轮，共 7 份。联合去重后共 16 份。无需重跑修复、屏蔽、推理或评分，不读取真实画面。

## 从可见读数回查

入口打印新的回执路径。同级 `index.json` 登记代码与文件摘要。打开 `missing-examples/detail.json`，按 `19a` 或 `19b` 取记录。两侧先各自核完全部轮次，再按轮次、来源视频、片段索引升序各取首例，不按误差筛选。

- `rounds` 保存逐轮候选成员、模板和检查依据。`selected.member` 是名册下标，`roster` 和 `members` 分别为合成片段键和匿名标识，`assignment` 指向模板。片段索引只用于名册排序。画面原帧号取自该模板 `scene.source_frames`，不能从名册片段索引推算。由模板 `reference.jobs` 的预测名和原件标识回查 `cases`，由 `reference.paths` 回查联合报告。模板编号、方法、片段顺序或原件不符都会阻断。
- 19a 在同一球员的单关节轨迹内按槽位、关节、起帧排序。仅选连续缺失五帧、起帧 1–13 的轨迹。进入和离开两边界均需原始可观测且 V、M 的横向一步差分可评价。起帧 13 的离开帧对为 17→18，起帧 14 会落到 18→19，后者不作图例，不改变实验总体。查 `selected.pairs` 的 19 对位移及 `motion`。V 是相邻关节坐标差分，M 是相邻骨向量差分。仅 0–17 为差分起帧，最后一对仍可保留位移。各分量按受扰时的依赖划分，受扰和修复同位计算与原始值的绝对误差。底纹表示受影响分量，其他可比项一并显示。有效零在基线有标记，无定义位置留空。
- 19b 只在未恢复的人工缺失点中，按槽位、关节、帧号升序选出首个有可评价分量依赖的点。先取相对位置、相邻帧关节差分、相邻帧骨向量差分，再按表 13 八组次序补足至多三组。组内按节点、起帧、通道依次排序，槽内球节点在人体关节后。查 `selected.components` 的分量索引、人体与球依赖、原始参照、屏蔽前后值和两次绝对误差。三者同用构建态 float64 精度，另核对入网 float32 转换。屏蔽前后相同仍保留。单例 AE 与表 D14 的总体 MAE 分开，角度用 rad，其余为 px。
- `visible.json` 记录文字、目标标记、坐标变换、误差刻度和帧对中点。复用图 20 的骨架全景定位和等比变换。窗口从 0 起算，同一案例的局部图共用缩放与方向，缺失位置不绘关节及相关骨段。自动核验回读 SVG 的文字和标记坐标。将 `missing-examples` 目录按相对位置置于学校模板副本下，用 `\input{missing-examples/figure}` 引用 147 mm 矢量 PDF，双编译后复核首引、编号、灰度、字体和版心。自动核验不含正式入稿或打印。

## 空集和故障

`panels.json` 按侧区分 `selected`、`omitted`、`needs_source` 和 `failed`。已核全但没有合格案例时保留原因与轮次人数，只省对应子图。两侧均无例时只留明细。缺件或损坏时整图返回非零，保留另一侧已验明细，可用 `--panel` 单验。字体不足时查看索引的 `needs_font`。从可信副本补齐来源，沿用独立摘要另起运行，比较文件摘要。不要以手选片段、示意骨架或零值代替缺件。

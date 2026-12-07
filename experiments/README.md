# 新建与复现实验

每个实验包含自己的 README 和 experiment.yaml。README 记录研究问题、对照方法、抽样单位与指标分母。例如运行以下命令建立一个真实片段的工程验收实验，然后按自己的实验设计编辑 YAML。

```bash
uv run --locked python -m utils.experiment.new_experiment experiments/clip-check --sample 3-25020 --split official_train
uv run --locked atsr-inputs --experiment experiments/clip-check/experiment.yaml
uv run --locked atsr-predict --experiment experiments/clip-check/experiment.yaml --run-name first
```

| YAML 字段 | 作用 |
|---|---|
| project_root、dataset、repair、recognizers | 相对 experiment.yaml 指定项目根、数据配置、冻结修复配置和识别器配置。权重与网络路径从项目根解析。 |
| split、samples | 省略 samples 时读取整划分；显式列表按给定顺序读取，各条件及模型共用行序。 |
| conditions | 每项包含独立 id、整数 seed、operations。相同条件和种子在同片段上复现同一输入。 |
| methods、model_controls | input 直接识别共享观测，repaired 识别正式修复坐标。MP-GCN 可加 repaired_rmfm，使用剩余缺失掩码屏蔽派生特征。 |
| debug、keep_features | temporary 和 after_offsets 分别列出要保存的片段 ID，空列表表示关闭。keep_features 控制原生识别特征的保存。 |
| metrics | 支持 top1、mpca、confusion、paired_flips、prediction_changed、coordinates。 |

例如，下列条件先制造连续部位缺口，再对剩余可用位置施加偏移。`missing.mode: part` 按「球员 × 身体部位」抽样。每名有观测的球员有五个部位，每个选中组合连续遮挡 `length` 帧，只有原本有坐标的关节计入人工缺失。对于片段 `3-25020`，下面的种子选中 60 个组合中的 12 个，实际遮挡 4,080 个原始观测中的 168 个，关节位置缺失率为 4.12%。

逐点缺失使用 `missing: {mode: point, percent: 10}`，每个原本有观测的位置以 10% 概率被遮挡。偏移的 `percent` 以指定帧段内仍有观测、满足尺度条件的候选位置为分母，`frame_range` 使用半开区间。偏移幅度可用 `pixels` 或 `torso_lengths`。加权抽样使用 `sampling: weighted` 和按 COCO 关节顺序排列的 17 个非负权重。

```yaml
conditions:
  - id: mixed
    seed: 42
    operations:
      missing: {mode: part, percent: 20, length: 4}
      offset: {percent: 5, torso_lengths: 2, sampling: uniform, min_gap: 2, frame_range: [2, 18]}
debug:
  temporary: [3-25020]
  after_offsets: []
```

生成器将受扰人体、原球、真实帧号、关节类型和人物框保存到本实验的 `workdir/inputs/<条件名-摘要>/`。再次执行输入准备时，程序核验原始文件、共享观测和评分真值的指纹，核验通过即复用。条件或种子变化会产生另一目录。同一条件的原始文件指纹改变时，准备工具会为新材料登记独立输入版本。评分专用参考及注入掩码位于该版本的 `evaluation_only/`。

每次预测在 `workdir/<运行名>/` 中保存生效 YAML、算法和模型指纹、每个片段的正式修复坐标与剩余掩码、预测、日志和封存回执。按片段启用的中间骨架以真实帧号、球员槽位和关节编号标识。使用 `--recognizer mpgcn_epoch50` 或 `--recognizer composer_original` 可单独运行一个模型。

## 封存后评分

论文表 2-3 的分母、单位及历史封存复算命令见[坐标评分指南](coordinate-metrics.md)。

活动标签 CSV 有 sample、label 两列；label 对应数据配置中的零起始类别顺序。以 3-25020 为例，视频 3 标注的 l-pass 对应 5。预测封存后执行以下命令。

```bash
mkdir -p experiments/clip-check/workdir/evaluation_only
printf 'sample,label\n3-25020,5\n' > experiments/clip-check/workdir/evaluation_only/labels.csv
uv run --locked atsr-score experiments/clip-check/workdir/first --labels experiments/clip-check/workdir/evaluation_only/labels.csv
```

评分时可为每个原始标注文件传入一次 `--annotation-source PATH`。含标签的回执记录数据集、CSV 和调用方提供的标注文件及其 SHA-256。只提供 CSV 时，来源标为“原始标注来源未提供”。仅评价坐标时无需传入标签。评分回执的 `implementation_sha256` 列出本次评分入口和所用指标模块。使用 MP-GCN 的预测回执还登记四路特征适配器的实现指纹。

选择坐标指标时，每个条件的 `missing_sampling` 记录配置的缺失模式和设定比例。各坐标组的 `actual_missing_pct` 等于人工缺失位置数（`missing_positions`）除以扰动前有效观测位置数（`original_observed_positions`）再乘以 100。多个片段先合计点数，分母为零时记为 `null`。

`results/first.json` 记录来源运行、输入版本与封存指纹。Top-1 以全部评分片段为分母。MPCA 对八类分别计算召回率再平均，类别缺席时记为 null 并列出实际类别数。混淆矩阵按真实类别分行，配对翻转按同一模型、条件和有序样本计数。坐标统计按 input 和 repaired 分列。repaired_rmfm 与 repaired 共用正式修复坐标。input 单独运行时保留受扰坐标，恢复数和修改量均为零。坐标统计覆盖全部人工偏移点，包括未检出点；缺失恢复同时报告人工缺失总数、恢复率和已恢复点平均像素误差。背景修改率以受扰输入中仍有观测且未注入偏移的位置为分母。


## 整划分与坐标实验

`python -m utils.experiment.new_experiment experiments/train-check --split official_train` 建立整划分模板。Volleyball 依配置的视频顺序，按已登记的片段号数值排序。内置清单取自核验过的原包姿态文件名，准备阶段可独立于活动标注运行。自定义片段清单可在数据集 YAML 设置 `clip_roster`，如 `{"3": [100, 200]}`。准备时报告样本数，缺件会列出应有数量、样本和路径。整划分的有序清单保存在 `workdir/inputs/rosters/`，每个条件的 manifest 都保存实际顺序。预测从共享产物重载，无需打开标注。

视频编号 `3` 和 `"3"` 可以混用。例如，`clip_roster: {3: [100, 200], "3": [200, 300]}` 会选出 `3-100`、`3-200`、`3-300` 三个片段，并提示 `3-200` 重复登记、仅计一次。

先与 Codex 确认数据集、划分或子集、条件、种子、骨架、识别器和指标，再将选择写入实验 YAML。例如确认比较原样与 5%、10%、20% 逐点缺失对坐标的影响，可采用以下配置。依次运行 `atsr-inputs`、`atsr-predict` 和 `atsr-score workdir/<运行名>`，评分路径从实验目录解析。

```yaml
conditions:
  - {id: original, seed: 42, operations: {}}
  - {id: missing05, seed: 42, operations: {missing: {mode: point, percent: 5}}}
  - {id: missing10, seed: 42, operations: {missing: {mode: point, percent: 10}}}
  - {id: missing20, seed: 42, operations: {missing: {mode: point, percent: 20}}}
methods: [input, repaired]
recognizers: []
metrics: [coordinates]
```

## 接入其他数据集

在数据集包的 `[project.entry-points."atsr.readers"]` 中将 YAML 的 `adapter` 名登记为 `"包.模块:读取器类"`，安装在执行三个命令的同一环境中。构造函数接受实验对象。实现下列三个方法，示例见[仅含姿态的测试读取器](../tests/fixture_reader.py)。

| 方法 | 读取器的职责 |
|---|---|
| `samples(split, selected)` | 核对划分归属、所需文件，返回非空、有序、唯一的原始样本 ID。selected 为 None 时枚举整个划分。ID 须能作为单个文件名使用。 |
| `read(sample)` | 返回 [Clip](../utils/readers/clip.py)，含真实有序帧号、时间锚点、固定人物/轨迹顺序及二维姿态。可选字段包括逐点观测掩码、人物占用、关节类型、逐帧球坐标和人物框。 |
| `source_hashes(sample)` | 提供与 Clip.sources 相同的源文件指纹。匿名数据集以稳定的逻辑角色为键，例如 pose、ball，各值为来源内容的 SHA-256，可选且缺席的来源记为 null。 |

在数据 YAML 的 fields 中声明实际字段。按帧偏移配置读取器的真实帧窗。可用 COCO17 原序，或在 joint_names 中依原生顺序给出关节英文名称。准备时依据名称统一关节顺序，缺少部位或肩髋映射会报告具体条件。模型取帧依据已保存的锚点、帧号及人物顺序。MP-GCN 需要球；COMPOSER 另需关节类型及人物框。正式坐标、调试中间骨架、评分参考及人工注入掩码分别保存。
读取器若显式标记非零位置为未观测，准备工具将有限占位值归零，评分目录另存原始数值和观测状态。像素偏移和以像素报告的坐标误差均要求输入单位为 pixels。清单登记实际读取器的实现指纹；已安装插件另登记可获取的发行版本与文件清单指纹。

已有归档扰动可用条件 `{id: P5_s1, replay: {3-25020: {path: evaluation_only/P5_s1.npz, sha256: …}}}`。每个样本的 NPZ 绑定 sample、version、split、adapter、reference_sha256、frames 和 persons，并提供受扰 xy 与布尔 missing、offset 掩码。reference_sha256 为共享关节顺序下原始坐标连续字节的 SHA-256。此入口在准备阶段核对原始观测及归档指纹。预测仍只接触可观测的共享输入。真实片段的归档生成与分母复算见[迁移验收程序](../tests/verify_migration.py)。

## 跨条件配对与指定预测对照

研究缺失对偏移修复的影响时，将需要共用偏移点的条件放在同一 `pair_group`，用 `draw` 标识一次随机重复。偏移比例的分母是施加人工缺失之前、在指定帧段且满足尺度要求的原始可注入位置数。实际偏移中心在各组均可见。目标数按 `floor(N × percent / 100 + 0.5)` 取整；共同位置或帧间距不能满足目标数时，输入准备报告片段、重复及数量。

```yaml
pair_groups:
  comparison: {seed: 42, unit: pixels, percent: 5, frame_range: [2, 18], min_gap: 2}
conditions:
  - {id: clear, pair_group: comparison, draw: 1, magnitude: 20}
  - id: gap
    pair_group: comparison
    draw: 1
    magnitude: 20
    operations: {missing: {mode: point, percent: 10}}
comparisons:
  mpgcn_epoch50:
    - {baseline: input, candidate: repaired}
    - {baseline: input, candidate: repaired_rmfm}
    - {baseline: repaired, candidate: repaired_rmfm}
  composer_original:
    - {baseline: input, candidate: repaired}
```

按躯干长注入时，每帧须在原始观测中同时取得左右肩和左右髋。每名球员以这些帧中有限正肩髋中点距离的中位数作为尺度，再应用配置的尺度下限。每个片段的清单在 `injection` 中按原球员槽位记录有效尺度帧数、尺度和排除槽位，并给出抽样分母及施加间距限制前各槽位可选的位置数。零权重关节计入原协议的目标分母，实际可选位置只计正权重关节。独立条件以人工缺失后、经尺度筛选且尚未应用抽样权重的观测位置数作为分母。

准备入口核对读取器提供的布尔占用掩码，并将其随受扰输入保存。读取器省略掩码时，若人工遮挡使在场球员失去最后一个观测，入口会报告片段、槽位及条件，拒绝发布该条件或配对组。整段不可见且已明确登记在场的球员可按冻结 PAD 的规则处理。

同组同次重复使用相同偏移位置和方向。不同的 `magnitude` 仅改变位移距离。通常按数据集、划分、组名、片段及重复派生随机流。数据集省略 `id` 时，依据读取器、数据解释配置、规范关节顺序下的坐标和按角色登记的来源内容指纹派生随机流。读取器可通过 `sampling_config()` 补充影响数据解释的选项。根路径和文件别名仅用于定位。历史回放所用的 `split_stream` 是已登记的数值划分编号；`guard_magnitudes` 可补入原协议同时检查的其他幅度。开发片段的可运行示例含原始 17 关节权重、半开帧段和登记种子。[完整示例](examples/paired-volleyball.yaml)

共享输入清单记录生成器或归档导入器的版本、实现文件 SHA-256、源文件及同组抽样条件。重新准备时，来源、实现或共同抽样条件的变化会生成新版本。预测从准备阶段发布的指针读取输入，封存记录保留该次使用的目录、清单指纹及生成来源。评分真值中的 `direction` 是逐点单位方向，供生成输入的事后核对。

上例在每个输入版本上生成五组预测，得到四项配对结果。两个模型各自的 `input → repaired` 比较坐标修复收益。MP-GCN 的 `input → repaired_rmfm` 比较完整方法，`repaired → repaired_rmfm` 单独衡量剩余缺失特征屏蔽的贡献。单窗口的 `U` 和 `Full` 分别对应 `input` 和 `repaired_rmfm`。两入口都按有效状态清理有限占位坐标，修复后的有效性由 `post_valid` 和球员占用状态确定。[开发片段验收记录](../docs/migration/issue-20/README.md)

`comparisons` 以识别器配置的 `id` 为键，每项按基线到候选的方向统计。预测先封存，再按同一片段、输入版本和识别器连接。评分报告的 `comparisons` 保存双方名称、样本数、输入身份和预测封存 SHA-256。仅计算坐标指标时可使用空识别器清单。MP-GCN 的默认主比较要求已启用 `repaired_rmfm`。单独研究坐标修复时，可显式声明 `input → repaired`。历史封存按其原有对照复查。

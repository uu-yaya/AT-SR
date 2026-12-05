# 新建与复现实验

每个实验包含自己的 README 和 experiment.yaml。README 记录研究问题、对照方法、抽样单位与指标分母。例如运行以下命令建立一个真实片段的工程验收实验，然后按自己的实验设计编辑 YAML。

```bash
uv run --locked python -m utils.new_experiment experiments/clip-check --sample 3-25020 --split official_train
uv run --locked atsr-inputs --experiment experiments/clip-check/experiment.yaml
uv run --locked atsr-predict --experiment experiments/clip-check/experiment.yaml --run-name first
```

| YAML 字段 | 作用 |
|---|---|
| project_root、dataset、repair、recognizers | 相对 experiment.yaml 指定项目根、数据配置、冻结修复配置和识别器配置。权重与网络路径从项目根解析。 |
| split、samples | 指定官方划分和有序片段 ID。模型使用同一行序。 |
| conditions | 每项包含独立 id、整数 seed、operations。相同条件和种子在同片段上复现同一输入。 |
| methods、model_controls | input 直接识别共享观测，repaired 识别正式修复坐标。MP-GCN 可加 repaired_rmfm，使用剩余缺失掩码屏蔽派生特征。 |
| debug、keep_features | temporary 和 after_offsets 分别列出要保存的片段 ID，空列表表示关闭。keep_features 控制原生识别特征的保存。 |
| metrics | 支持 top1、mpca、confusion、paired_flips、prediction_changed、coordinates。 |

例如，下列条件在原本有观测的人物上制造连续部位缺口，并对剩余可用位置施加偏移。percent 的单位为百分比，frame_range 使用半开区间。单独研究逐点缺失时可用 `missing: {mode: point, percent: 10}`。偏移可指定 pixels 或 torso_lengths。加权抽样使用 sampling: weighted 和按 COCO 关节顺序的 17 个非负 weights。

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

生成器将受扰人体、原球、真实帧号、关节类型和人物框保存到本实验的 `workdir/inputs/<条件名-摘要>/`。不同运行共享同一输入。条件或种子变化会产生另一目录；源数据变动导致已登记版本内容冲突时，需为新材料设置新的条件 ID。评分专用参考及注入掩码位于该版本的 `evaluation_only/`。

每次预测在 `workdir/<运行名>/` 中保存生效 YAML、算法和模型指纹、每个片段的正式修复坐标与剩余掩码、预测、日志和封存回执。按片段启用的中间骨架以真实帧号、球员槽位和关节编号标识。使用 `--recognizer mpgcn_epoch50` 或 `--recognizer composer_original` 可单独运行一个模型。

## 封存后评分

活动标签 CSV 有 sample、label 两列；label 对应数据配置中的零起始类别顺序。以 3-25020 为例，视频 3 标注的 l-pass 对应 5。预测封存后执行以下命令。

```bash
mkdir -p experiments/clip-check/workdir/evaluation_only
printf 'sample,label\n3-25020,5\n' > experiments/clip-check/workdir/evaluation_only/labels.csv
uv run --locked atsr-score experiments/clip-check/workdir/first --labels experiments/clip-check/workdir/evaluation_only/labels.csv
```

`results/first.json` 记录来源运行、输入版本与封存指纹。Top-1 以全部评分片段为分母。MPCA 对八类分别计算召回率再平均，类别缺席时记为 null 并列出实际类别数。混淆矩阵按真实类别分行，配对翻转按同一模型、条件和有序样本计数。坐标统计按 input 和 repaired 分列。repaired_rmfm 与 repaired 共用正式修复坐标。input 单独运行时保留受扰坐标，恢复数和修改量均为零。坐标统计覆盖全部人工偏移点，包括未检出点；缺失恢复同时报告人工缺失总数、恢复率和已恢复点平均像素误差。背景修改率以受扰输入中仍有观测且未注入偏移的位置为分母。

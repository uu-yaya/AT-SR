# AT-SR · Volleyball 群体活动识别

AT-SR 1.0.0 接收 20 帧人体关键点，检测疑似偏移，选择候选坐标写回，再用更新后的端点恢复缺失。识别时将修复后的 12 人 COCO-17 骨架与原始球轨迹送入 MP-GCN，输出八类群体活动的分数。

![AT-SR 与 MP-GCN 的连接方式](assets/architecture.svg)

## 先运行一个片段

在本项目根目录执行。示例取自历史开发视频 3 的片段 25020，输入为 P5 第一次抽样。权重的位置和完整 SHA-256 见[权重说明](weights/README.md)。

```sh
uv sync --locked
uv run --locked atsr-predict examples/volleyball/human.npy examples/volleyball/ball.npy \
  --weights weights/volleyball/epoch50.pth.tar
```

该片段输出类别 5，左侧传球（`l_pass`）。第 6 个 logit 为 9.751372。命令只读取人体观测、球和模型。加 `--method U` 可对同一片段直接识别。调用独立安装的包时，通过 `--weights` 或 `ATSR_WEIGHTS` 指定本机权重路径。

```sh
uv run --locked atsr-repair examples/volleyball/human.npy workdir/repaired.npz
uv run --locked python -m unittest discover -v
```

修复文件提供 `coordinates`、`post_valid`、`M_remain`、偏移接受及修改掩码、缺失恢复掩码和 PAD 状态。Python 入口为 `atsr.repair_window(human, observed=..., occupied=...)`。单独修复允许可变人数。冻结识别模型要求人体形状 `(20,12,17,2)`，球形状 `(20,2)`，坐标单位为像素。若要单独检查 PAD，可调用 `atsr.pad.detect_window(human, profile="PAD-G")`。

## 代码位置

| 路径 | 功能 |
|---|---|
| [src/atsr](src/atsr/) | 姿态修复。PAD 检测，SOR 生成并筛选偏移候选，OFMR 按原端点帧号读取偏移修复后的坐标，MSFE 提供残余缺失特征屏蔽。 |
| [src/mpgcn](src/mpgcn/) | 官方读数、构图、四路特征、网络、训练和评测。初始化器位于此包。 |
| [Volleyball 接入](src/mpgcn/dataset/atsr_feeders/volleyball.py) | 将人体和原球拼接为 216 节点，调用官方 `graph_processing` 和 `multi_input`，随后屏蔽依赖剩余缺失的人体及球派生特征。 |
| [冻结参数](src/atsr/resources/volleyball/) | AT-SR、PAD、Epoch 50 有效配置及图指纹。运行时使用官方 Graph 构图，将 216 个中心与父节点分别和冻结快照逐项核对。 |
| [正式评测](evaluation/) | 共享扰动生成、方法及消融、无标签预测、预测冻结、坐标与识别评分。 |
| [运行结果](results/volleyball/group/) | F1 原始交付、从封存预测和坐标复算的统计，以及本次迁移验收回执。 |

`main.py` 保留官方数据生成、训练和带标签评测入口。安装包也提供 `mpgcn --help`。冻结识别使用上方的 `atsr-predict`。[原始全监督配置](config/volleyball/mpgcn.yaml) 与 [AT-SR 全监督配置](config/volleyball/atsr_mpgcn.yaml) 共用含球图和识别网络，通过 `dataset_args.pose_preprocessing` 选择输入处理。

## 数据集支持

| 设置 | 官方入口 | AT-SR 状态 |
|---|---|---|
| Volleyball 全监督群体识别 | [含球 12 人，J/V/B/M](config/volleyball/mpgcn.yaml) | 已接通并验收，八类，20 帧。 |
| Volleyball 弱监督群体识别 | [弱监督配置](config/volleyball-weak/mpgcn.yaml) | 保留官方基线，41 帧和跟踪连续性待适配。 |
| Volleyball 个体动作 | [个体配置](config/volleyball/mpgcn-individual.yaml) | 保留官方单人图、类别注册和专用特征。 |
| NBA 群体识别 | [NBA 配置](config/nba/mpgcn.yaml) | 保留官方 72 帧、人、球、篮网输入。 |
| Kinetics-400 动作识别 | [四路及各单路配置](config/kinetics/) | 保留官方基线，长序列与跨帧人物对应待验证。 |

## 鲁棒性评测

下面用两个开发片段运行完整矩阵，包括 22 个扰动版本、六种主方法在适用条件下的比较及三项消融。输出目录应为本次运行新建的目录。

```sh
uv run --locked atsr-evaluate run --run workdir/volleyball/group/my_dev_run \
  --human examples/volleyball/development_clean.npy --ball examples/volleyball/development_ball.npy \
  --roster examples/volleyball/development_roster.json --profile development \
  --weights weights/volleyball/epoch50.pth.tar \
  --labels examples/volleyball/evaluation_only/development_labels.csv
```

`generate`、`predict`、`score` 也可单独运行。同一次抽样的条件共享缺失掩码、偏移位置和方向。推理只读观测和球，所有方法的预测与指纹封存后，评分程序才连接有序活动标签和注入记录。每次运行分别保存 `inputs/`、`evaluation_only/`、`coordinates/`、`predictions/`、`scores/` 和 `receipts/`。两个示例片段适合检查流程，正式性能取下节的全量结果。[数据与输入格式](data/README.md) · [22 个版本的比较矩阵](evaluation/protocols/volleyball/group/matrix.csv)

## 正式结果与复核

历史 F1 使用官方 39 个训练视频及 16 个测试视频，测试集共 1,337 个片段。Epoch 50 检查点的历史选择参考过官方测试 Top-1，以下结果按同一权重下的配对比较解释。

| 条件 | 直接识别 Top-1 | 完整 AT-SR Top-1 |
|---|---:|---:|
| P0 原始姿态 | 95.363% | 95.288% |
| P3 1 倍躯干长偏移，5% 错点 | 94.739% | 94.914% |
| P4 2 倍躯干长偏移，5% 错点 | 93.069% | 95.188% |
| P5 随机缺失与 2 倍偏移 | 15.782% | 95.113% |
| P6 部位缺失与 2 倍偏移 | 70.057% | 94.989% |

项目内保留了完整封存预测和评分时使用的样本清单。以下命令在新的输出目录重算 Top-1、MPCA、混淆矩阵、翻转和视频级 Bootstrap，并和原始交付逐项比较。无需权重或原始视频。

```sh
uv run --locked atsr-evaluate replay-predictions \
  --run results/volleyball/group/F1-V1.0.1 --output workdir/volleyball/group/my_f1_replay
```

坐标误差、缺失恢复和背景修改的完整复算需要原封存运行中的坐标及注入记录。`atsr-evaluate replay-f1 --run <完整封存运行目录> --output <新目录>` 可重算并核对全部 23 项评分产物。已执行的结果见[完整复算回执](results/volleyball/group/f1_recomputed/receipts/f1_replay.json)。

[正式实验报告](results/volleyball/group/F1-V1.0.1/reports/F1官方评价实验报告.md) · [迁移验收](results/volleyball/group/migration/迁移验收.md) · [来源与版本](SOURCES.md)

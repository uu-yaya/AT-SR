# Volleyball 数据与冻结输入

单片段推理可从[随库样例](../examples/volleyball/)开始。跨模型预测还需要相同帧、相同球员的人物框和原始球轨迹。[首次运行](../README.md#第一次运行这个例子)

| 在 data/volleyball/ 下查找 | 内容 |
|---|---|
| `raw/` | HRNet 姿态、球轨迹、人物框，以及离线数据准备使用的作者标注 |
| `derived/mpgcn/` | 官方读取器根据 raw 生成的 train/eval 骨架、球数组和标签文件 |
| `derived/joint_types/` | 冻结坐标回放使用的帧号和关节类型，只含 `frames`、`joint_types`。预测单独使用 P5 时无需打开包含原始人体坐标的文件。 |
| [splits/](volleyball/splits/) | 四份按原始行序保存的片段 ID。官方训练 39 个视频、3,493 个片段，测试 16 个视频、1,337 个片段。训练侧内部标定 31 个视频、2,720 个片段，开发 8 个视频、773 个片段。 |
| [开发版本清单](volleyball/frozen_inputs/development/manifest.json) · [官方测试版本清单](volleyball/frozen_inputs/official_test/manifest.json) | 每份数组的文件名、SHA-256、形状、dtype、条件和重复号，以及与数组配对的有序身份清单。各划分的主协议均为 P0 加 P1–P7 各三次。开发另存 12 个均匀抽样版本。 |

## 按片段取数

`3-25020` 表示视频 3、中心帧 25020。人体来自 `raw/joints/3/25020.pickle`，球来自 `raw/volleyball_ball_annotation/3/25020.txt`。识别用的 `raw/tracks_normalized.pkl` 以 `(3, 25020)` 和真实帧号索引人物框。带动作标签的轨迹只用于离线生成。MP-GCN 取 25010–25029 帧，COMPOSER 取 25015–25024 帧。两个识别器共享修复后的坐标与原始球轨迹。

该片段同时属于官方训练和内部开发。在[开发清单](volleyball/splits/development.json)中，它位于从零起算的第 0 行，`2-19915` 在第 605 行。按开发清单取 `frozen_inputs/development/P5_s1.npy` 第 0 行，即得到随库 `human.npy` 的坐标。开发主数组均为 float64，形状为 `(773,20,12,17,2)`。

## 准备完整本机数据

在仓库根目录运行。第一条准备作者发布的框和单片段资产。第二条要求已有预实验归档，将原始文件、派生数组及冻结输入按已登记的身份放到上述目录。冻结数组通过链接共享历史文件，迁移机器时须连同历史源或完整数组一起携带。

```bash
python3 scripts/prepare_mpgcn_source.py
uv run --locked python scripts/prepare_composer_assets.py
uv run --locked python scripts/prepare_volleyball_archive.py --history ../../pre-experiment --receipt workdir/volleyball_inventory.json
uv run --locked python scripts/verify_volleyball_inputs.py --config experiments/volleyball_cross_model/archive_example.yaml --receipt workdir/development_coverage.json
```

元数据可通过 `ATSR_VOLLEYBALL_JOINT_METADATA` 指定目录。完整准备、单片段准备和正式冻结回放均相对项目根目录解析相对路径，也支持绝对路径。开发覆盖验收逐片段读取该目录的帧号和关节类型，与原始姿态核对后，再检查 22 份冻结坐标。

公开仓库保存有序 ID、版本清单和获准的单片段样例。批量数组、训练标签、原始姿态和权重在本机准备。可用 [MP-GCN 数据准备配置](../config/volleyball_gendata.yaml)从 `raw/` 重新生成 `derived/mpgcn/`。使用官方读取器时会读取离线标注。正式预测从原生观测和所选冻结版本取数。活动标签由评分命令在核对预测封存后读取。[输入与评分配置](../experiments/volleyball_cross_model/README.md)

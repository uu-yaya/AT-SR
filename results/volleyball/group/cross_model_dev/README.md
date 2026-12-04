# 四层配置与跨模型开发样本验收

历史预测及回执记录基线提交 `309fb0f` 所使用的路径。当前目录的复现结果和输入覆盖见[迁移验收](../layout_migration/README.md)。


2026-12-02，Volleyball 全监督群体识别，开发样本 `3-25020`。同一份实验文件先单独运行 MP-GCN，通过 C2 对照后再运行双模型。两次都使用冻结的 AT-SR 1.0.0。实际运行环境为 Python 3.11.9、NumPy 1.26.4、PyTorch 2.11.0。[实验配置](../../../../experiments/volleyball_cross_model/experiment.yaml) · [四层配置、权重和实现指纹](paired_run/run.json)

| 验收项 | 参照 | 实测最大绝对差 |
|---|---|---:|
| P5_s1 修复坐标、剩余缺失掩码 | C2 V4 中有相同样本编号的第 0 行，分别比较 8,160 个坐标分量和 4,080 个掩码值 | 0 |
| MP-GCN 的 J、V、B、M | 用历史四路函数和冻结图从 C2 坐标及掩码独立重建，并核对 C2 所存的整组特征指纹 | 四路各 0 |
| MP-GCN 八类得分 | 历史 C2 V4，MPS，允许最大绝对差 0.0002，并核对最高分类别 | 0 |
| COMPOSER 干净关节输入和球输入 | 作者原版 Volleyball 取样方法，形状分别为 (12, 17, 10, 11) 和 (10, 6) | 两路各 0 |
| COMPOSER 干净八类得分 | 单独实例化作者原版网络，选择末层群体活动分类头，同一权重和标准化统计，CPU | 0 |

MP-GCN 读取原始帧 25010–25029。COMPOSER 从原始姿态字典取第 6 至第 15 个位置，实际帧号为 25015–25024。原始球文件第一帧是 25000，适配器按上述帧号取球。人物框以视频、片段、帧号和作者的 0–11 跟踪槽编号对应人体。每条预测记录其帧号、球轨迹指纹、所用人物编号及特征指纹。[双模型独立核对](acceptance.json) · [MP-GCN 单独核对](mpgcn_only_acceptance.json)

## 同一样本修复前后的预测

真实活动为左侧传球。标签在两个模型的预测冻结后连接。表中的“修复后”采用相同的正式修复坐标。

| 输入条件 | MP-GCN 修复前 → 修复后 | COMPOSER 修复前 → 修复后 |
|---|---|---|
| P0，原始 HRNet | 左侧传球 → 左侧传球 | 左侧传球 → 左侧传球 |
| P5_s1，冻结受扰观测 | 右侧扣球 → 左侧传球 | 左侧扣球 → 左侧传球 |

每种输入都只调用一次修复。P5_s1 的 4,080 个关节位置中，3,668 个有原始观测，修复后剩余缺失数为 0。该样本的 MP-GCN 专用 RMFM 对照与仅坐标修复得到相同的得分。这里只覆盖一个开发片段和一个真实类别，MPCA 记为不可计算，跨样本的识别收益需要另行评价。[10 条预测及完整得分](paired_run/predictions.json) · [冻结清单](paired_run/predictions_frozen.json) · [配对评分](paired_run/scores/metrics.json)

## 资源和复现条件

- MP-GCN 采用历史全监督含球 Epoch 50 权重，SHA-256 为 `0f0440aa8373b38d8a69b3f48ad45048cc6b1d70553bb300b85181199e21e74e`。该检查点历史上参考过官方测试表现，当前单样本用于工程复现。[安装后旧入口验收](installed_legacy.json)
- COMPOSER 采用作者常规划分的 `composer_volleyball.pth`，SHA-256 为 `1a452136dc5e83c03fe9fe33235b99122f456a7dab0e28d4596ae83dd961b7fa`。源码提交为 `02825e44dd15c83c72938ec3ca1e97c4e01ebc45`。原生参照直接调用作者读取器和网络，单独将 CUDA 张量放置映射到 CPU。作者读取器接口中仅随样本返回的两个标签字段使用占位值。网络输入只有关节和球特征。[作者测试入口和权重](https://github.com/hongluzhou/composer/blob/02825e44dd15c83c72938ec3ca1e97c4e01ebc45/README.md#test)
- 作者规定测试前从训练数据生成标准化统计。此次按作者阶段一的统计程序，使用 39 个训练视频、3,493 个片段及其 5 组处理，共 17,465 个版本。为便于重建，固定随机种子 1，在每个视频内按片段编号排序，按 64 个片段分块合并总体均值和方差。由此得到的统计供两个 COMPOSER 入口共用。权重发布包未附作者训练当天的统计，此项对齐针对本次固定的统计和运行设备。[冻结统计及来源](../../../../atsr/resources/volleyball/composer_training_stats.json)

以下命令在正式项目根目录运行。准备 MP-GCN 权重后，执行以下命令可复现两个模型的预测及独立验收。换一次运行时使用新的输出目录。历史对照路径指向原预实验仓库。

```bash
python3 scripts/prepare_mpgcn_source.py
uv run --locked python scripts/prepare_composer_assets.py
uv run --locked atsr-predict --experiment experiments/volleyball_cross_model/experiment.yaml --run-dir workdir/replay_models
uv run --locked python -m evaluation.paired.score workdir/replay_models --labels examples/volleyball/evaluation_only/development_labels.csv
uv pip install --python .venv/bin/python --target workdir/composer_native_deps --no-deps kmeans-pytorch==0.3
PYTHONPATH="$PWD/workdir/composer_native_deps" uv run --locked python -m experiments.volleyball_cross_model.verify --experiment experiments/volleyball_cross_model/experiment.yaml --run-dir workdir/replay_models --history ../../pre-experiment/AT-SR --output workdir/replay_models/acceptance.json
uv run --locked python -m unittest discover -s tests -v
```

原版 COMPOSER 的模型文件在导入时加载 `kmeans-pytorch`。上面的独立验收加载该依赖，Volleyball 的实际预测使用作者的排球分组。重建训练侧统计时，在 `--raw` 后提供完整官方训练姿态及球文件目录。单片段验收直接使用已核验的随包统计。[实测测试日志](tests.log)

```bash
uv run --locked python scripts/prepare_composer_stats.py --source models/composer --raw ../../pre-experiment/data/raw/volleyball --output workdir/composer_training_stats_replay.json --seed 1
```

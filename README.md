# AT-SR · Volleyball 群体活动识别

以视频 3、中心帧 25020 为例，HRNet 关节来自 `data/volleyball/joints/3/25020.pickle`，球来自 `data/volleyball/volleyball_ball_annotation/3/25020.txt`。AT-SR 对 20 帧人体观测执行 PAD 检测、偏移选择性修复和缺失恢复。MP-GCN 读取 25010–25029 帧，COMPOSER 读取 25015–25024 帧及同帧人物框。两者共用正式修复坐标和原球轨迹。

![AT-SR 与 MP-GCN 架构](assets/architecture.png)

## 从真实片段开始

在项目根目录准备模型。MP-GCN 的固定第 50 轮权重需按权重说明单独放置。人体、球和人物框均从已准备的 Volleyball 原包读取。COMPOSER 准备命令校验或获取作者源码、配置和权重。[权重来源](weights/README.md) · [数据准备](data/README.md)

```bash
python3 -m utils.prepare.mpgcn.prepare_source
uv sync --locked
uv run --locked python -m utils.prepare.composer.prepare_model
uv run --locked python -m utils.experiment.new_experiment experiments/clip-check --sample 3-25020 --split official_train
uv run --locked atsr-inputs --experiment experiments/clip-check/experiment.yaml
uv run --locked atsr-predict --experiment experiments/clip-check/experiment.yaml --run-name first
```

打开 `experiments/clip-check/workdir/first/3-25020/original/coordinates.npz` 查看输入、修复坐标和剩余缺失掩码。`predictions.json` 记录两种识别器的原生帧号、八类得分和预测类别。`predictions_frozen.json` 登记文件指纹。每次运行使用新名称。

如需单独核对修复入口，可从同一份共享输入导出人体数组。

```bash
uv run --locked python -c 'import numpy as np; from pathlib import Path; p=next(Path("experiments/clip-check/workdir/inputs").glob("original-*/3-25020.npz")); np.save("experiments/clip-check/workdir/human.npy",np.load(p)["xy"])'
uv run --locked atsr-repair experiments/clip-check/workdir/human.npy experiments/clip-check/workdir/repair.npz
```

## 按研究问题选择实验

新模板只包含 `original`。省略 `--sample` 可建立整划分模板，保留 `samples` 列表可按指定顺序运行子集。只评价坐标时，设置 `recognizers: []`、`methods: [input, repaired]`、`metrics: [coordinates]`。输入准备、预测封存之后执行 `atsr-score experiments/clip-check/workdir/first` 即可得到两组坐标指标。识别指标所需标签、四种条件的配置示例与读取器接入契约见[实验指南](experiments/README.md)。

## 代码与数据

| 用途 | 入口 |
|---|---|
| 自研姿态修复 | [处理顺序与返回值](atsr/pipeline.py) · [PAD](atsr/pad/) · [冻结配置](atsr/resources/volleyball/atsr_1.0.0.yaml) |
| 作者网络与本机权重 | [MP-GCN](models/mpgcn/INTEGRATION.md) · [COMPOSER](models/composer/INTEGRATION.md) · [权重](weights/README.md) |
| 模型选择 | [适配器注册表](atsr/recognizers/registry.py)将 YAML 的 adapter 映射到实现。[识别器配置](config/recognizers/)指定取帧、特征、类别顺序与权重。 |
| 实验与评分 | [实验指南](experiments/README.md) · [共用工具](utils/) · [测试](tests/) |
| 研究来源与历史归档 | [来源说明](SOURCES.md) · [目录迁移验收](docs/migration/README.md) · [实验开发约定](CONTRIBUTING.md) |

运行 `uv run --locked python -m unittest discover -v` 检查接口与算法。官方数据的训练和测试划分、历史权重的选模方式均见数据及权重说明。这里的真实片段用于工程等价核验。

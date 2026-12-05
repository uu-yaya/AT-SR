# Volleyball 原包

将 Volleyball 关节、球、视频标注及轨迹置于同一根目录。默认入口为 `data/volleyball/`。环境变量 `ATSR_VOLLEYBALL_RAW` 可指定另一个完整原包根目录。相对值从实验的 `project_root` 解析。

| 根目录下的路径 | 来源与用途 |
|---|---|
| `joints/3/25020.pickle` | 原包 HRNet，按真实帧号索引，每人 17 个关节，最后一维为横坐标、纵坐标和关节类型 |
| `volleyball_ball_annotation/3/25020.txt` | 原包 41 帧球轨迹，以中心帧前 20 帧为起点 |
| `videos/3/annotations.txt` | 原包群体活动标注，供离线准备与评分使用 |
| `tracks_normalized_with_person_action_label.pkl` | MP-GCN 官方批量派生输入所需的人物动作标签 |
| `tracks_normalized.pkl` | COMPOSER 作者数据包的补充人物框，按视频、中心帧、真实帧号和人物槽位与关节对齐 |

完整数据共 55 个视频，姿态与球各 4,830 个片段，另有 55 份标注和两份轨迹文件。官方 39 个训练视频含 3,493 个片段，16 个测试视频含 1,337 个片段。视频 ID 列表与作者读取器对应。[数据配置](../config/datasets/volleyball_group.yaml) · [作者 MP-GCN](https://github.com/mgiant/MP-GCN) · [COMPOSER 数据来源](https://github.com/hongluzhou/composer#readme)

仅校验已有原包时，运行 `python -m utils.prepare.volleyball.import_dataset data/volleyball --manifest /tmp/volleyball.json`。需要复制导入时，在项目根目录运行以下命令。先核对源文件及目标重名文件，再安装并重读目标全部文件。校验清单包含每个相对路径和 SHA-256。[登记清单](../docs/migration/volleyball-sha256.json)

```bash
uv run --locked python -m utils.prepare.volleyball.import_dataset /path/to/volleyball --destination data/volleyball --manifest /tmp/volleyball.json
cmp /tmp/volleyball.json docs/migration/volleyball-sha256.json
```

批量派生数组可用 `uv run --locked python -m utils.prepare.mpgcn.build_arrays --source data/volleyball --destination /path/to/new-output --phase train`。如需在同一目的地准备两个划分，传入 `--phase train eval`。两种识别器的单片段实验直接使用原包，准备和封存入口见[实验指南](../experiments/README.md)。

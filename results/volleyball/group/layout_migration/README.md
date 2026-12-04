# 模型与数据目录迁移验收

基线提交为 `309fb0f8c0a4ef6f6771d5d7eaff7076aa7fcbc0`。[迁移工单](https://github.com/uu-yaya/AT-SR/issues/1) · [基线文件指纹](baseline.json)

| 基线位置 | 当前入口 | 核验依据 |
|---|---|---|
| `src/atsr/` | [atsr](../../../../atsr/) | [干净环境 wheel 安装](wheel.json)，逐字段比较原版修复输出，复跑旧命令 |
| `src/mpgcn/`、两份包内识别 YAML | [MP-GCN](../../../../models/mpgcn/INTEGRATION.md) · [识别器配置](../../../../config/recognizers/) | 冻结配置内的旧路径用于定位相同文件内容 |
| 本机运行目录中的作者网络 | [COMPOSER](../../../../models/composer/INTEGRATION.md) | [两模型原生实现对照](model_equivalence.json) |
| 本机姿态、球、框和 MP-GCN 批量数组 | [Volleyball 数据入口](../../../../data/README.md) | [逐划分与文件清单](data_inventory.json) · [独立重建的 8 个派生文件](derived_replay.json) |
| 单片段受扰输入 | [完整版本读取配置](../../../../experiments/volleyball_cross_model/archive_example.yaml) | [开发集取数](dev_coverage.json) · [批量版与历史单例的封存预测对照](paired_replay.json) · [独立网络对照](archive_equivalence.json) |

完整开发取数逐个读取 773 个片段的姿态、球、人物框和 22 个主版本，验证了 17,006 份输入。双模型推理复现针对 `3-25020` 的 P0 和 P5_s1，10 条预测的全部八类得分与历史一致。两种访问规模分别记录在对应回执中。

仓库外安装验收使用 `uv build --wheel` 及 `scripts/verify_installation.py`。将迁移前 `atsr-repair examples/volleyball/human.npy baseline_repair.npz` 生成的文件传给 `--reference-repair`，可核对包括坐标和剩余缺失掩码在内的全部字段。仓库内的[复现实例](../../../../experiments/volleyball_cross_model/README.md#从已冻结的批量输入运行)先生成预测封存文件，再由评分进程核对指纹并读取标签。

## 复核后的修正

- 新换行设置在 Git 使用自动换行时仍保留清单指纹。MP-GCN 的 25 份作者文件由[固定提交获取脚本](../../../../scripts/prepare_mpgcn_source.py)在本机重建，GitHub 提供清单、适配器、获取方式和校验值。
- 冻结坐标回放单独加载离线提取的真实帧号与关节类型。仅运行 P5_s1 时，两个识别器的 5 条预测与历史对应行一致。[P5_s1 独立访问记录](frozen_only_access.json) · [P0 与 P5_s1 的访问记录](prediction_access.json)
- 原始数据准备同时验证历史姿态、球和标注的汇总指纹，开发清单行序与历史训练清单逐行核对。人物框覆盖按实际读到的对齐帧计数。

发布范围及干净检出核对见 [发布验收](publication.json)。[导航回执](navigation.json)记录仓库内链接和标题锚点。[测试记录](tests.log)覆盖按 ID 取行、顺序变动、错误划分、文件篡改或缺失，以及只回放受扰坐标时的原始观测隔离。

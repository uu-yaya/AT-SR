# 工单 #8 目录迁移验收

工程基线为 `71ce4a104e855d05b2574308759050d3abea50a8`。标签覆盖旧协议、执行代码、已提交图表和结果。Git 忽略的原包、检查点、实验运行、链接目标、原工作区与暂存区补丁另存本机。[历史标签](https://github.com/uu-yaya/AT-SR/tree/archive/pre-issue8-f1-71ce4a1) · [工单](https://github.com/uu-yaya/AT-SR/issues/8)

| 原位置 | 现位置 |
|---|---|
| `data/volleyball/raw/`，另有两份单片段副本 | 完整原包直接位于 `data/volleyball/`。重名的两份样本逐字节核对后合并。 |
| `data/volleyball/{splits,frozen_inputs,derived}/` | 历史归档。官方划分保存在 [数据配置](../../config/datasets/volleyball_group.yaml)。 |
| `experiments/f1/`、跨模型示例和根 `results/` | 历史标签。新的实验从[实验指南](../../experiments/README.md)创建。 |
| 根 `evaluation/`、`scripts/` | 可复用读数、扰动、运行与评分在 [utils](../../utils/)。历史矩阵及复算脚本随标签恢复。 |
| 根 `workdir/`、`examples/` | 历史本机运行和真实片段对照保存在外部归档；新输入和运行分别位于各实验自己的 workdir。 |
| `atsr-evaluate` | 历史标签保留原命令。新实验分步使用 atsr-inputs、atsr-predict 和 atsr-score。 |

## 归档与复查

本机基于仓库父目录的归档位置为 `../archives/issue-8_71ce4a1/`。`baseline.bundle` 可恢复已提交历史，`tree/` 是迁移前工作树副本，`inventory.json` 登记相对路径和 SHA-256。清单中的链接行另列原绝对目标和可恢复副本。归档内的链接已重定向到本机快照或 `referents/`；`staged.patch`、`unstaged.patch` 单独保存。`baseline/` 保存迁移前以公开入口生成的两种输入、坐标、掩码、特征、预测和封存清单。找回历史文件示例：

```bash
git show archive/pre-issue8-f1-71ce4a1:experiments/f1/protocol/protocol.yaml
git bundle verify ../archives/issue-8_71ce4a1/baseline.bundle
```

原包验收比对 55 个视频的 4,830 份关节、4,830 份球轨迹、55 份标注和两份轨迹。关节与球具有相同的片段集合。逐文件复核来源包括历史原包与 COMPOSER 作者补充文件。[逐文件 SHA-256](volleyball-sha256.json) · [来源与复算命令](../../data/README.md)

## 双模型与安装验收

对照使用官方训练划分中的 3-25020。用原始观测和同片段已有的受扰坐标各比对五条预测，核对帧窗、人物顺序、模型输入特征、类序、八类得分、修复坐标及剩余掩码。另用 2-19915 检查按片段保存，用混合扰动检查坐标统计。在四种调试开关组合下逐元素对照正式输出。历史 MPS MP-GCN 容差为 0.0002，原生 CPU COMPOSER 容差为 0.00001。[安装与实测回执](acceptance.json) · [验收程序](../../tests/verify_migration.py)

复查需提供一份新的输出目录，以及安装本次 wheel 的独立 Python 3.11 环境。运行程序仅在本机夹具准备阶段读取历史对照；识别子进程从仓库外启动，读取实验目录的共享观测。验收结果适用于工程迁移和单片段等价性。历史权重的选模条件见[权重说明](../../weights/README.md)。

在项目根目录准备作者源码后，可用以下命令复查。将 `A` 指向本机归档，工作目录名应为新的空闲名称。wheel 的打包过程使用独立的临时构建目录。安装前直接检查 wheel 文件清单、必需模块以及命令入口。每次执行会在验收目录中保留逐次预测及评分。

```bash
A=../archives/issue-8_71ce4a1
uv build --wheel --out-dir "$A/recheck-wheels"
python3 -m tests.verify_wheel "$A"/recheck-wheels/*.whl
uv venv "$A/recheck-env" --python 3.11
uv export --locked --no-emit-project --no-hashes --output-file "$A/recheck-constraints.txt"
uv pip install --python "$A/recheck-env/bin/python" --constraint "$A/recheck-constraints.txt" "$A"/recheck-wheels/*.whl
uv run --locked python -m tests.verify_migration --project . --baseline "$A/baseline" --independent "$A/tree/results/volleyball/group/cross_model_dev/acceptance.json" --envdir "$A/recheck-env" --output "$A/recheck"
```

复核还包括三项边界检查。仅运行 input 时修复调用次数为 0，坐标指标归在 input 名下。将全部 4,080 个位置置为缺失时，实际恢复数为 0。重复拼写同一片段，如同时给出 3-25020 与 03-25020，会在读数前被拒绝。两种基准输入的独立数值对照、调试开关、逐方法评分复算和工单清单均见本页回执。

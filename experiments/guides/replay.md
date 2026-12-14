# 怎样复用同一份输入，或重现历史实验？

[返回实验指南](../README.md)

先确定你已经有什么。**比较新方法**时，最直接的是让它读取与基线相同的共享输入。**复核一份老结果**时，从那次运行的封存和输入清单出发。只有条件名和随机种子时，还需要核对生成协议与源材料，才能声称复现了历史输入。

## 在现有实验中再次使用缓存

完成首页示例后，在仓库根目录再次准备同一份输入。

```bash
EXP=experiments/mixed-check
uv run --locked atsr-inputs --experiment "$EXP/experiment.yaml"
```

准备程序核对样本和源文件指纹，并检查版本清单、共享观测及评分专用文件。匹配时终端显示“缓存复用”，输出同一个 `workdir/inputs/<条件名-摘要>/`。这里的 `3-25020.npz` 是预测可读的受扰骨架。`evaluation_only/3-25020.npz` 含扰动前参考、原观测掩码、人工缺失和偏移掩码，生成偏移的版本还可含单位方向 `direction`。

条件、源文件、样本顺序、读取器、生成器实现或同一配对组的抽样设置发生变化，都可能产生新版本。已发布版本中的文件损坏会触发校验错误。预测程序通过 `.prepared/` 下的绑定选择当前版本，同一配对组同次重复的成员一起发布。整划分另在 `rosters/` 登记有序样本表。预测从这些已准备好的观测加载，不需要读取评分数据。[版本生成与校验](../../utils/experiment/inputs/build.py)

## 从一份旧评分找到当时用的输入

1. 打开 `results/<运行名>.json`。核对 `run` 和 `seal_sha256`，找到同一实验的 `workdir/<运行名>/predictions_frozen.json`。封存记录包括文件名及其 SHA-256，表示那次运行的实际产物。
2. 打开该运行的 `run.json → input_versions → 条件名`。`directory` 是当时使用的目录，`manifest_sha256` 校验其中的清单，`identity` 是输入身份。使用这组记录可以在同名条件的多个版本中选对一个。
3. 核对 `manifest.json` 中的 `request.samples`、数据划分、源文件及生成协议，以及 `files` 中每个样本的观测和评分文件指纹。若要复算识别，继续核对 `effective.yaml`、实际权重与设备，以及预测行保存的帧、人物、坐标、球、适用的人物框和模型特征指纹。复算有标签指标还要核对评分报告中登记的标签来源。

下面的只读命令可在首页实例中核对“评分 → 封存 → 输入清单”三者是否对应，并打印当时实际使用的输入版本。

```bash
EXP=experiments/mixed-check
uv run --locked python - "$EXP" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

experiment = Path(sys.argv[1])
report = json.loads((experiment / "results/first.json").read_bytes())
run = experiment / report["run"]
seal = run / "predictions_frozen.json"
assert hashlib.sha256(seal.read_bytes()).hexdigest() == report["seal_sha256"]
versions = json.loads((run / "run.json").read_bytes())["input_versions"]
for row in report["rows"]:
    entry = versions[row["version"]]
    path = run.parent / "inputs" / entry["directory"] / "manifest.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["manifest_sha256"]
    assert json.loads(path.read_bytes())["identity"] == entry["identity"] == row["identity"]
    print(row["version"], path, row["identity"])
PY
```

这条命令核对文件之间的关联。要复现数值，比较同一参考下的坐标数组、掩码、预测得分和计数。封存包含运行时间，独立复跑会产生自己的回执。移机复查应连同输入版本目录、运行目录、配置、评分材料和匹配的模型资产一起保留。早期封存按其原有预测对照评分，当前模板的默认比较只适用于新的相应运行。

## 有原作者归档 NPZ 时怎样导入？

导入器需要**每个选定片段一份已绑定的归档文件**。历史批次 NPZ 与此接口可能有不同布局。可参考迁移验收程序如何从原批次提取同一片段、校验其身份并写出逐片段归档。[归档生成与历史复算示例](../../tests/verify_migration.py)

以下是**局部 YAML 格式示例**。用实际归档的路径和完整 SHA-256 替换占位值。相对归档路径从实验目录解析，`id` 必须与归档中保存的 `version` 相同。

```yaml
conditions:
  - id: P5_s1
    replay:
      3-25020:
        path: evaluation_only/P5_s1.npz
        sha256: "<原归档文件的64位SHA-256>"
```

| 归档内字段 | 导入器核对什么 |
|---|---|
| `sample`、`version`、`split`、`adapter` | 与当前片段、条件名、划分、数据集读取器逐项对应 |
| `reference_sha256`、`frames`、`persons` | 前者是规范关节顺序下原始坐标数组连续字节的 SHA-256。帧号和人物顺序与读取器输出逐项一致 |
| `xy`、`missing`、`offset` | 受扰坐标与参考同形状，两张布尔掩码与点位同形状、互不重叠，且注入点原本有观测。人工缺失位置为零，偏移后须有有效坐标，未注入的有效背景与参考一致 |

和新生成的输入一样，执行 `atsr-inputs --experiment "$EXP/experiment.yaml"` 后核对清单，再执行预测。`request.generator.kind` 为 `archive_import` 表示本次使用导入器。导入器的实现指纹只能说明本次如何读取归档。原生成器参数与来源要从历史回执核对。[归档校验](../../utils/experiment/inputs/replay.py)

## 手里只有生成协议时，可以复现到哪一层？

按协议重新抽样需保留数据身份、原始坐标、样本和人物顺序、种子、抽样权重、帧段和间距，以及配对组及其全部成员、重复编号和幅度。常规配对随机流包含数据集、读取器、划分、组名、片段和 `draw`。历史配置中的 `split_stream` 登记数字划分编号，`guard_magnitudes` 还可列出原协议一并检查的幅度，使共享方向满足相同的近原点保护条件。匿名数据集的身份规则见[读取器指南](dataset-readers.md)。[已登记的完整历史配置](../examples/paired-volleyball.yaml) · [配对规则](perturbations.md)

**已有验证范围。** 在 773 个开发片段上，历史验收逐点比较了 P3–P7、每条件 3 次重复的受扰坐标、缺失掩码、偏移掩码和方向，共 11,595 个片段版本，四项差异计数均为零。识别器数值等价另在指定片段核对。比如同样是 `3-25020`，归档 P5_s1 有 412 个缺失点、163 个偏移点，首页的独立混合条件是 168 个缺失点、156 个偏移点。引用数值时同时写清输入版本。[全开发集回放记录](../../docs/migration/issue-19/README.md) · [指定片段历史评分](../../docs/migration/issue-17/README.md) · [正式 F1 报告及来源](../../SOURCES.md)

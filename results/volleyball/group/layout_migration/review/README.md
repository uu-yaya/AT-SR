# 模型与数据目录迁移复审

2026-12-04 对照迁移规格复审。四项反例均可复现，均按原规格修复。复审基准为 `8cbd787`，实现提交为 `30d11b5`、`cdd4143`。最终 39 项测试全部通过。[迁移规格 #1](https://github.com/uu-yaya/AT-SR/issues/1) · [开发集正式读取回执](development_coverage.json)

## 四项发现

| 发现 | 修复前复现 | 修复位置和实测结果 |
|---|---|---|
| Spec P1 · P5 样例冒用 P6 | 在历史版本上只把随库样例的 ID 改为 `P6_s1`。正式入口返回了标为 P6 的数组，逐元素等于开发集 `P5_s1` 第 0 行，与 `P6_s1` 第 0 行不同。 | [独立校验的便携样例清单](../../../../../atsr/resources/volleyball/portable_inputs.json)登记数据集、划分、批量文件指纹、片段行号、样例指纹、版本和片段。配置读取时拒绝已登记样例的错误身份。[冻结读取器](../../../../../evaluation/paired/frozen.py)核验实际文件哈希，其他切片按所属版本、有序片段行、形状、dtype 和坐标字节核对。P5 改为 P6、换抽样重复、换片段、使用未知版本的反例均被拒绝。正确的便携样例可独立回放。 |
| Standards P2 · 三处元数据目录规则不同 | 设置相对覆盖路径后，旧的完整准备报成功，指定目录仍不存在。从项目外启动单片段准备时，文件落在启动目录下。 | [共享路径解析](../../../../../evaluation/paired/pose_metadata.py)供完整准备、单片段准备和正式读取调用。用相对路径从项目外准备样例，再向同一位置准备完整资料，得到 4,830 个片段的元数据文件。开发集冻结回放从这个目录通过。 |
| Standards P2 · 损坏标注被安装后阻塞重试 | 在隔离目录损坏视频 3 的标注。旧脚本先安装坏副本，再报整体指纹不符。恢复源文件后重试，仍被已安装副本的 SHA-256 错误阻塞。 | [归档准备](../../../../../scripts/prepare_volleyball_archive.py)先校验整组源文件，再按各自已核验的指纹安装。回归测试确认第二个视频的源标注损坏时，两份目标标注均不存在；修好源文件后原地重试，两份均与原件一致。正式 55 个视频的标注汇总指纹与历史登记一致。 |
| Spec P2 · 773 片段覆盖验收绕过正式元数据 | 旧脚本指向空元数据目录仍报告 17,006 份通过。 | [覆盖验收](../../../../../scripts/verify_volleyball_inputs.py)先按正式冻结入口读取每个片段，再单独用原始姿态核对帧号、关节类型及 P0 坐标。隔离目录仅缺 `2/19915.npz` 时，验收在第 605 行报错；单测中篡改同形状、有限的关节类型值也会失败。完整目录通过 773 个片段、15,460 帧、22 个版本及 17,006 份坐标核验。 |

## 复现命令

在仓库根目录执行。回归测试均使用独立临时目录。正式归档命令需要本机已有的历史数据、模型和权重。为新一轮运行选择新的输出目录。

| 发现 | 验证命令 |
|---|---|
| 冻结版本错配 | `uv run --locked python -m unittest tests.test_paired_profiles.ProfileTests.test_inline_frozen_sample_cannot_claim_another_version tests.test_paired_profiles.ProfileTests.test_known_portable_slice_rejects_wrong_identity_at_config_load tests.test_frozen_split.FrozenSplitTests.test_extracted_window_matches_only_its_registered_row_and_dtype -v` |
| 元数据路径 | `uv run --locked python -m unittest tests.test_volleyball_migration.ArchiveTests.test_preparation_and_replay_share_relative_metadata_override tests.test_volleyball_migration.ArchiveTests.test_sample_preparation_resolves_relative_override_from_project -v` |
| 损坏标注与重试 | `uv run --locked python -m unittest tests.test_volleyball_migration.ArchiveTests.test_corrupt_annotation_leaves_no_installed_copy_and_retry_succeeds -v` |
| 正式冻结读取 | `uv run --locked python -m unittest tests.test_volleyball_migration.FormalReadTests -v`，随后执行下面的完整开发集读取命令。 |

```bash
export ATSR_VOLLEYBALL_JOINT_METADATA=workdir/migration_review_dec04/new_meta
mkdir -p workdir/migration_review_dec04
uv run --locked python scripts/prepare_composer_assets.py
uv run --locked python scripts/prepare_volleyball_archive.py --history ../../pre-experiment --receipt workdir/migration_review_dec04/final_inventory.json
uv run --locked python scripts/verify_volleyball_inputs.py --config experiments/volleyball_cross_model/archive_example.yaml --receipt workdir/migration_review_dec04/final_coverage.json
uv run --locked python -m unittest discover -s tests -v
```

完整数据准备清单的 SHA-256 为 `3d3ae5bd0c8a3adfee2b03c6e7207f2db2960634e172148a3af79c816edffe22`，与[迁移时的库存清单](../data_inventory.json)逐字节一致。

旧脚本已留下坏副本时，新脚本会报告具体目标路径与 SHA-256 差异。保留该副本作备份、将它移出归档目录后，可从校验通过的源重新准备。本次完整归档核验通过，本机正式目录未发现这类坏副本。

复制数据集 YAML 并把便携登记改成 P6 的反例也已加入测试。有完整清单和没有清单的两代旧配置，在仅存在合法样例文件时均能读取 P5。从本次构建的 wheel 独立读取便携登记，也通过了 P5 正例和 P6 反例。

## 双模型样例复验

在 `3-25020` 上分别运行便携配置和批量配置。每个配置各有 10 条预测，包含 P0 和 P5_s1、两种识别器及各自的对照。两次预测文件 SHA-256 均为 `d5123a0691b2e12b8ce346d495a5e4dc4a92ee10795701627ef7adfa280580e5`，与[历史预测](../../cross_model_dev/paired_run/predictions.json)相同。两份回执各自封存的坐标、掩码、特征和预测文件均通过指纹比对，封存后独立评分的各行指标也与历史一致。全开发集验收的范围是读取与对齐，模型推理复验的范围是上述单片段。[两次封存复核回执](paired_verification.json)

```bash
uv run --locked atsr-predict --experiment experiments/volleyball_cross_model/experiment.yaml --run-dir workdir/migration_review_dec04/checked_sample
uv run --locked atsr-predict --experiment experiments/volleyball_cross_model/archive_example.yaml --run-dir workdir/migration_review_dec04/checked_archive
uv run --locked python -m evaluation.paired.score workdir/migration_review_dec04/checked_sample --labels examples/volleyball/evaluation_only/development_labels.csv
uv run --locked python -m evaluation.paired.score workdir/migration_review_dec04/checked_archive --labels examples/volleyball/evaluation_only/development_labels.csv
```

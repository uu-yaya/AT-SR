# WS-3　复核弱监督 Volleyball 验证集 PAD 比较

[验证结果与判断依据](../results/ws-validation-20261226/README.md) · [原定配置](protocol.yaml) · [接入与训练集标定](../README.md)

本批次只使用 WS-41 的验证集骨架。训练集决定分数阈值。验证集只比较候选，不使用群体活动标签，不运行识别模型。原定 27 套和事后补充的 14 套分别保存，补充档位不回写原清单。

## 核对归档

在 AT-SR 根目录运行。精简归档只含汇总表、图件及回执。原始坐标、人工偏移明细和逐点封存输出保留在本机工作目录。仅凭精简归档可以验证文件完整性，逐点复算还需要本机原件和训练分数。

```bash
(cd experiments/volleyball-weak/results/ws-validation-20261226 && shasum -a 256 -c SHA256SUMS)
```

## 从项目原件复算

使用已安装锁定依赖的项目环境。复核 WS-0 数据、抽样规则和 WS-2 训练回执后，选用未使用过的批次名。脚本按协议核对配置、抽样和训练集证据的文件摘要。工作目录和结果目录均按批次隔离。为降低本机负载，采用单线程、低优先级执行。

```bash
set -e
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/models:$PWD/experiments/volleyball-weak/pad"
uv run --locked --no-sync python -B -m experiments.volleyball-weak.sampling.policy verify
uv run --locked --no-sync python -B experiments/volleyball-weak/pad/fit.py --run ws-pad-20261226 --verify
run=ws-validation-replay-01
folder=experiments/volleyball-weak/validation
for entry in prepare predict score sensitivity compare; do
  nice -n 12 uv run --locked --no-sync python -B -u "$folder/$entry.py" --run "$run"
done
```

1. `prepare` 生成共享候选池和配对扰动。核对三组、三轮中每组每轮的样本数及 1L、2L 的位置和方向。C0 每片段只保留一份。
2. `predict` 从公开输入生成分数、局部峰值和二值判定并封存。原定候选的逐轮得分由 `score` 连接偏移位置计算。每轮先汇集点数，再计算比例。
3. `sensitivity` 从训练集分数补齐相邻档位。另存补充阈值和封存回执，报告与原定档位区分。
4. `compare` 核对独立复算记录，输出各组逐视频结果及八次留一比较。回放时对比数值表与审计误差，批次名和时间等元数据可以不同。

制图脚本 `figure/draw.py` 和 `figure/extended.py` 绑定已核实的原批次，分别读取原定档位和补齐后的 20 对档位。制图要求见[图件验收单](figure/验收单.md)。图中点值可直接查阅[原定图点](../results/ws-validation-20261226/figure/points.csv)和[补充图点](../results/ws-validation-20261226/sensitivity/figure/points.csv)。

## 回归检查

```bash
uv run --locked --no-sync python -B -m unittest discover -s tests -p 'test_volleyball_weak*.py'
uv run --locked --no-sync python -B -m unittest tests.test_pad_sweep tests.test_pad_calibration tests.test_pad_policies tests.test_pad_metrics tests.test_pad_transfer
```

静态检查中，Ruff 对 `ws_validation.py` 第 9 行的 `ROOT` 导入提示 F401。该名称由 `prepare.py` 和 `score.py` 从此模块导入。为保持[本批次共享代码摘要](../results/ws-validation-20261226/receipts/protocol.json)可复核，保留当时的源文件。

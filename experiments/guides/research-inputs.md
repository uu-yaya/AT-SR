# P0 输入核验

从项目根执行。按项目安装说明核对 MP-GCN 作者读取器并安装锁定依赖。将以下 YAML 放在独立实验目录的 `experiment.yaml`，两个相对路径均从配置所在目录解析。

```yaml
schema: atsr.experiment.v2
project_root: ../..
dataset: ../../config/datasets/volleyball_group.yaml
p0:
  mode: Verify
  splits: [train, validation, test]
```

```bash
uv run --locked atsr-inputs --experiment experiments/my-check/experiment.yaml --audit-raw
```

`ATSR_VOLLEYBALL_RAW` 可指向已登记的原包。允许一次只核验一个划分。默认共享目录为项目下的 `artifacts`，可在 `p0.artifacts` 指定绝对路径或相对项目根的路径。命令打印本次实验的 `workdir/inputs/raw/` 回执路径，其中的 `artifact` 和 `sha256` 用于定位并核对共享明细。每次都复核来源，成功退出 0，数据异常时写出明细并退出 2。无法识别的配置或登记版本直接拒绝。Debug 与 Verify 分开存放，两个模式都不发布正式输入。

## 阅读原始核验回执

先查看 `ok`、`status` 和 `coverage`。按划分区分人体、球、标签绑定和配对状态。再查 `issues` 的成员差异、`unassigned` 的未登记视频以及 `records` 的逐片段诊断。未通过的范围只用于排查。恢复同一登记版本后重跑命令，保留旧回执。

- 人体原索引由 `slots` 的位置给出，值为原始观测数。0 表示整窗无观测，340 表示全窗完整。`unavailable` 按窗口帧、原槽位、关节列出有观测槽位中的无效位置。`F` 与 `empty_F` 分列两类槽位中的异常坐标位置数。轨迹次数按无观测、部分观测、全窗完整排列。
- `frames[t]` 对应源球文件零基行 10+t。`missing_ball` 仅记对齐窗口的帧号。评分端的 `ball_dependency_mask` 标记需要排除的 J/V/B/M 分量，不能传入模型或用作 RMFM 掩码。
- `alignment` 比较原始字段、作者训练派生读取器的中间 20 帧和实验读取器。源字段受阻时不以填零后的数组替代。应用工作副本补齐时，`restored` 逐帧记录原行对应的槽位索引。

## 合成原包

用 `p0.fixture` 指向配置旁独立的可信 JSON 登记表，包含 `version`、`reader`（volleyball-raw-v1）、`raw_root`（相对实验目录）、`roster`（划分到视频-标注帧数组）、`hashes`（相对原包路径到 SHA-256）。可选 `observed[片段]` 为 20×12×17 的布尔观测掩码，`slot_ids[片段][真实帧]` 为逐行原槽位编号。仅对受信来源的 pickle 进行核验。合成与原包回执独立，构造方法和预期见 [联合算例及异常测试](../../tests/test_raw_audit.py)。

# 完整 PAD 的训练标定与 C0 核验

标定、参数复用和评分各自单独运行。本入口不需要验证集输入、活动标签、分类模型或识别权重。只在工程 Verify 范围内使用。训练人体来自 P0 表 21 已核验的原始观测。抽样权重和人工扰动不参与标定。

## 准备原始训练观测

在独立目录保存 `train.yaml`。`table21_receipt` 指向已验收的训练专用回执，`table21_sha256` 为回执文件的 SHA-256。真实回执须与 [数据集标定配置](../../config/volleyball/pad-calibration.yaml) 登记的版本一致。合成夹具另用 `synthetic-Verify`，不能充当真实训练证据。

```yaml
schema: atsr.pad.calibration.v1
mode: Verify
scope: registered-Verify
purpose: calibration
split: train
table21_receipt: /path/to/train-only-table21-receipt.json
table21_sha256: "<SHA-256>"
```

```sh
ticket=$(uv run --locked atsr-inputs --prepare-calibration --experiment train.yaml)
```

准备端核对数据集配置、读取与统计实现、训练名册、人体原料、逐片段明细和关节次序。真实 Volleyball 训练集有 31 个视频、2,720 个唯一片段。历史表 21 的调度入口版本随原回执留存，现行读取和人体统计依赖须匹配。训练用途只接受无人工扰动的训练原始观测。不会从混合名册中临时筛出训练子集。

输出位于配置旁的 `workdir/calibration/Verify/<批次>/`。只把 `public` 下的票据路径交给预测入口。它从登记摘要核对公开票据，按匿名标识读取坐标、观测与槽位标记、帧和原槽位映射。`private.json` 只在评分验封后关联。这里的匿名标识用于匹配文件，不提供扰动或评价信息。

## 标定与复用

```sh
run=$(uv run --locked atsr-predict --calibrate-pad "$ticket" --run-name train)
uv run --locked atsr-predict --verify-calibration "$run" --strategy G
uv run --locked atsr-predict --verify-calibration "$run" --strategy J
```

新标定须用新运行名。每次只对完整 PAD 的可判定中心取样。峰值使用实际分数，非峰值只在分位样本中记零。每片段封存实际分数、资格、峰值与失效原因。`zeros` 表示可判定的实际零分数，`sample_zeros` 另含筛峰后置零的样本。按 `float64` 把样本升序排列，位置从 0 起，在 `(n−1) × (1−α)` 线性插值。分数按躯干尺度归一化。

`calibration.json` 的 `global` 记录五档全局结果，`joints` 记录 COCO-17 顺序下每一类关节的 0.5% 档。每项含纳入、排除、峰值、零分、阈值、实际报警数和比例。关节行另存相邻次序统计量及插值位置。`contract` 记录单位、精度、配置与源码摘要。`predictions.json` 逐项指向同目录的封存明细。`decisions` 中每份数组按该名单顺序展开，行依次为片段、中心帧、原球员槽位，列为关节。五档 G 均逐点核对集合包含关系。

按 `checks.G` 和 `checks.J` 分别判断可用性。`verified` 表示本用途已核对，`fixture_only` 仅供合成核验，`blocked` 保留故障依据且不登记对应参数。全局 0.5% 档须精确重现冻结 τG，绝不改写冻结文件。包内 PAD-J 只作参照，参数来自本次复算。缺项、空关节、无法解释的差异均阻断 J。出现差异时依次复核训练名单和顺序、可判定集合、实际分数、峰值和零分、精度及相邻插值值。当前真实配置只接受完全相同的结果。受控回归另验已知参照算式的舍入差异，要求由同一样本的相邻值逐值还原，无容差放行。

复用时核对封存登记、参数、逐点判定及同版明细摘要，不重新加载训练原包或执行检测。只交付 `--verify-calibration` 返回的 G 或 J 参数文件及其版本，不向后续检测端传递标定明细。文件损坏或版本变化时用原环境复查旧结果，需重跑时另建运行，保留原件。

## 评分

```sh
uv run --locked atsr-score --score-calibration "$run"
uv run --locked atsr-score --score-calibration "$run" --rescore
```

评分直接读取验封后的 0.5% 档全局判定，真实来源还须与冻结 PAD 的报警逐点一致。实际报警比例的分母为可判定点数，UAR 的分母为中心区全部未扰动点数。两个分母可能不同。例如 100 个未扰动点中 80 个可判定，4 个报警，实际报警比例为 5%，UAR 为 4%。C0 只报告 Cov 和 UAR。复评分另存结果，不修改封存或重新标定。

## 登记与读取边界

准备端的 `training.sha256` 锁定 `training.ref` 的文件摘要。后者只登记公开票据和 `prepared.json` 两个文件摘要。`prepared.json` 只登记同一公开票据和私有名册的摘要。标定开始前核对字段、摘要格式、文件内容与两处公开票据绑定，之后才读取训练观测。准备完成后请保留这三份登记和公开票据 JSON。

原标定封存包含公开票据标识及上述文件摘要。参数复用及评分验封时会重新核对登记、票据、封存名册与每个观测的摘要。参数复用只核对原始观测的登记摘要，不重新读取训练观测数组或评分私有映射。评分端验封成功后才读取私有映射。早期缺少新登记的回执由原版本复核，当前版本需从准备端重新生成，不手工补签。

标定分位、参考值复核和报警计算均受 Verify 进程内 Python 文件访问审计约束，参数复用与评分验封也对参考值复核应用同一约束。审计在串行作用域内生效，退出后解除，覆盖普通工作线程。该机制用于检查工程数据流，不提供操作系统级隔离。计算检查失败不会签发参数。

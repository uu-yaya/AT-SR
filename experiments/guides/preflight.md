# F01 启动前只读计划

在包含 uv.lock 和 config 的仓库内，使用项目本地环境。命令向标准输出返回 JSON，不写运行目录、不取锁、不探测设备。所有计划都保持 execution=false、formal_eligible=false。没有训练或正式执行分支。原有 Verify 凭据审核仍由原入口处理。

```sh
atsr-inputs --preflight-plan --request 1.1 --request 1.2
atsr-predict --preflight-plan --request 4.4 --request 4.5
atsr-score --preflight-plan --request 3.2
atsr-score --preflight-plan --request intervals
python -B -m utils.experiment.train_preflight --preflight-plan
```

前三个入口默认 all。可重复选取 1.1、1.2、1.3、1.4、2.1、2.2、2.3、3.1、3.2、1.3A、2.3A2、calibration、train、4.4、4.5、intervals。验证专项 C14-validation 需显式请求。与 all 同选时，input_groups 和 input_records 中的验证定量仍为 10 份、7,730 条。special 单列 3 份、2,319 条，check/C14-validation 只核验专项，不进入定量评分。独立训练入口只接受 train。工作量按各份完整划分计，计时与图表另核。150 GiB 为全流程规划预留，字节估计仅覆盖所列张量，不预测峰值。

selected 给出当前角色的任务。tasks 中 depends 列直接依赖，invalidates 列受影响的下游，blocked_by 列缺件或损坏的直接来源。restart_at 给出最早需检查的任务。来源未提供为 missing，未声明产物为 unbuilt。历史来源不得复用。

- C3–C12 通过 B2 关联训练与验证两侧的人体、名册，以及训练估计证据、冻结与验证复核。球轨迹不参与 B2。C13 独立均匀选点。
- 训练图按各轮汇总。train 用训练人球输入与训练标签，validation-seal 关联该轮模型和无标签验证输入，score/validation 只在验封后关联验证标签，selected-model 按整数判对数首次最高轮选取。更换验证标签仅使评分、选模及其下游失效。
- 同时选择 4.4 和 4.5 时自动包含 intervals。单独选择 intervals 时，表 59(b) 四项和表 62 八项共需要 C4、C5、C6、C14 三轮的 48 份预测，另依赖测试标签与共用重采样索引。C0 或 C13 预测缺失会影响对应表图，但不会使区间失效。预检只读取合成重采样配置的工作量，不生成索引。

识别的失效范围只跟踪实际入网值依赖。Miss-Only 从 Xin 填补后执行 RMFM，Mask-Only 直接执行 RMFM。两者均不依赖 PAD 标定。w/o OFMR 与完整方法共用偏移校正结果，改从 Xin 取填补端点。w/o RMFM 与完整方法共用最终骨架，跳过屏蔽。

## 合成核验接口

调用 utils.experiment.preflight.plan(role, requests, inventory, adapter=...)。适配器接收去重排序后的请求列表，返回拓扑有序的任务字典、工作量和来源摘要。每项任务须提供 role、depends、version 与必要范围，版本和上游输出共同绑定 identity。未提供适配器时使用 Volleyball 配置。训练配置只取计划字段，训练种子只引用已有约定。

inventory 也可通过 --inventory-json 内联传递。以当前计划的任务名为键，值须恰含 mode（仅 synthetic-Verify）、identity、complete（布尔值）、expected_sha256 与 observed_sha256 五个字段。额外字段或其他来源模式返回 ineligible，包括附加历史来源或正式资格声明。调用方从同一合成产物提供原封存和独立复核摘要。按依赖顺序补入后重新查询下游身份。已声明缺件用 observed_sha256=null，并保留有效原摘要。摘要错版、缺件、损坏、同版完整分别返回 wrong_version、declared_missing、damaged、reusable。复用仅表示输入摘要自洽，计划不会自行打开文件核验内容或签发许可。

定向复验使用项目解释器执行 `python -B -m unittest -v tests.test_preflight`。只覆盖静态配置、合成回执、入口分派和拒绝路径。

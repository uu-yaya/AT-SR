# 弱监督 Volleyball · WS-41 单卡执行

使用 [冻结回执](../frozen/verification.json) 和 [协议](../frozen/protocol.json)。训练和识别使用原生 41 帧。共同 20 帧只做局部评价。运行包、SSH 主机记录、原始输入、检查点和逐片段预测均保存在本机项目的 `experiments/volleyball-weak/workdir/ws41-a10-v1/`，不纳入版本库。

## 交付包

在 AT-SR 根目录工作。离线源目录需要已验收的 Linux 依赖仓库 `wheelhouse/` 和 `atsr-nba-a10/` 中的依赖锁、环境引导文件与校验清单。仅复用环境文件，WS-41 的模型从头训练。打包时逐个匹配当前 `uv.lock` 的文件名、版本、大小和 SHA-256。首次构建时按下列顺序执行，已有归档不覆盖。

```bash
export PYTHONPATH="$PWD:$PWD/models" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cloud=experiments/volleyball-weak/cloud
linux=../../../论文辅导/codex_outputs/2026-12-26_NBA云端执行包
.venv/bin/python -B "$cloud/data.py" export
.venv/bin/python -B "$cloud/bundle.py" data
.venv/bin/python -B "$cloud/bundle.py" linux --linux-source "$linux"
.venv/bin/python -B "$cloud/bundle.py" core --linux-source "$linux"
```

| 归档 | 允许的内容 | 使用时机 |
|---|---|---|
| core | 冻结源码、配置、图、文件指纹、分区名册、Python 3.11.9 和 uv | 先核对外层 SHA-256 与解包后的文件摘要 |
| wheelhouse | 70 个锁定的 Linux 安装文件 | 在隔离环境离线安装，核对完整版本列表 |
| train | 31 个训练视频的 2,720 段，8 个验证视频的 773 段及两组标注 | 仅按训练片段更新参数，每轮验证输出封存后对照验证标签 |
| predict | 16 个测试视频的 1,337 段人体和球轨迹，无测试活动标签 | 训练结束、回传并复核选模后才能增补 |

## 启动和续训

连接前核对实例 ID、公网地址和 SSH 主机记录。环境变量 `WS_HOST` 为登录名与主机，`WS_INSTANCE` 为本次 ECS 实例 ID，`WS_SSH` 指向本机可执行的 SSH 包装器，使用独立的 known_hosts 和严格主机检查。私钥只留在本机。脚本不创建、启停或释放实例。每一行分别运行，远端作业在后台执行，启动回执仅表示命令已提交。

```bash
bash "$cloud/transfer.sh" check
bash "$cloud/transfer.sh" upload
bash "$cloud/transfer.sh" install
bash "$cloud/transfer.sh" status
```

确认安装日志退出码为 0。A10 准入采用合成输入，核对 16 个样本反向传播、16 和 5 个样本的验证批次、模型重载、优化器、调度器和随机状态。训练过程通过写入锁互斥，30 秒记录一次显存、使用率、剩余磁盘和已提交轮数。训练采用原始弱监督人体 XY 与球轨迹，随机种子 1，每批 16 段，65 轮，每轮 170 次更新。验证集判对数并列时选择最早一轮。

```bash
bash "$cloud/transfer.sh" train
bash "$cloud/transfer.sh" status
```

若运行中断，先核实进程已结束。已有完整的坐标缓存、setup.json 和 epochs.json 时以 `resume` 接续，训练入口会核对代码、数据和历次检查点。网络断开时先用 status 查看后台进程。训练已生成 trained.json 但审核未完成时用 `audit-train`。在运行目录中保留失败记录，避免把未提交轮作为训练结果。

## 预测、回传与本地评分

训练审核成功后先回传全部检查点、验证输出、缓存、选模回执、运行监控和日志。在本地复核每轮判对数、最早最佳轮及导出模型后，再分步执行下列命令。预测使用同一个冻结模型，覆盖 218 个输入版本、125 项配对与 351 条逐轮比较。预测入口只在整个矩阵结束时封存，监控中的 GPU 使用率不能直接换算为完成比例。

```bash
bash "$cloud/transfer.sh" receive-train
bash "$cloud/transfer.sh" add-predict
bash "$cloud/transfer.sh" predict
bash "$cloud/transfer.sh" status
```

如预测因故中断，已封存时用 `audit-predict` 复查。未封存时保留失败目录，从已校验的本地训练快照恢复整个 runs 树，核对 train-return.json 后重新预测，不拼接残缺输出。审核退出码 2 表示需要独立复查翻转，暂停评分。回传按目录清单逐文件核对，任何多余、损坏或缺失文件都要处理后再继续。

```bash
bash "$cloud/transfer.sh" receive-predict
bash "$cloud/transfer.sh" score
```

本地归档位于 `returns/<core 的 SHA-256>/`。仅 score 在本地用测试活动标签关联已核验的预测，输出 `score/scores.json` 与独立复算回执。MCA 按片段计，MPCA 对八类等权。配对变化取 B 减 A，以视频为单位重抽样 10,000 次。完成全部回传与复验后再考虑释放服务器。

## 连续执行与结果归档

训练任务的启动回执应另存为文本，保留脚本打印的作业号和日志名。若需要跟随同一任务连续执行，可以在本机保持一次以下命令运行。使用它时跳过上面的手动回传、预测和评分命令。脚本核对实例和作业退出码，依次执行训练回传复验、增补无标签输入、预测、预测回传复验和本地评分。监看中断时先检查 status 和本地回执，再从未完成步骤续接。

```bash
bash "$cloud/continue.sh" "$train_receipt"
```

最终复核通过后，可用 `publish.py` 从已验收记录导出训练曲线、逐轮和汇总指标、配对差值、混淆矩阵和预测状态。以下变量分别指向本地回传根目录、该目录下的最终审核 JSON 和新的输出目录。导出阶段不再打开原始标注。

```bash
.venv/bin/python -B "$cloud/publish.py" --root "$dest" --audit "$final_audit" --output "$new_results"
(cd "$new_results" && shasum -a 256 -c SHA256SUMS)
```

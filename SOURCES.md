# 源码和结果来源

| 来源 | 迁移内容 | 定位依据 |
|---|---|---|
| MP-GCN 官方仓库 | reader、dataset、graph、model、scheduler 及训练入口。[获取脚本](utils/prepare/mpgcn/prepare_source.py)将固定作者版本安装到本机 `models/mpgcn`，`main.py` 的导入及数据集工厂接入了新包。 | [固定提交 341740a](https://github.com/mgiant/MP-GCN/tree/341740a1572fa608862799112d921d6e5979af5d)，[关键文件指纹](atsr/resources/volleyball/provenance.json) |
| COMPOSER | 作者原划分网络、训练统计和 Epoch 5 权重。 | [固定版本与准备方法](models/composer/INTEGRATION.md) |
| AT-SR C4 发布包 | PAD、O-FB、G2/F3/F1、M-B、R0、冻结参数与图快照。按职责组织到正式包。 | [C4 发布版本](https://github.com/uu-yaya/pre-AT-SR/tree/53d667f2efc4b4f25962db031b913b1dedafbe94)，发布包 SHA-256 见上方指纹文件 |
| 历史 F1 正式运行 | 输入生成、方法对照、冻结预测及评分。迁移自正式运行保存的 15 个执行脚本。 | [原执行快照](https://github.com/uu-yaya/AT-SR/tree/archive/pre-issue8-f1-71ce4a1/results/volleyball/group/F1-V1.0.1/executed_source.zip) 与[原验收回执](https://github.com/uu-yaya/AT-SR/tree/archive/pre-issue8-f1-71ce4a1/results/volleyball/group/F1-V1.0.1/receipts/delivery_validation.json) 逐文件核验 |
| 历史 F1 结果 | 封存预测、原报告、图、统计及回执按原文件保留；新项目的复算单列。 | [原报告](https://github.com/uu-yaya/AT-SR/tree/archive/pre-issue8-f1-71ce4a1/results/volleyball/group/F1-V1.0.1/reports/F1官方评价实验报告.md) · [新项目复算](https://github.com/uu-yaya/AT-SR/tree/archive/pre-issue8-f1-71ce4a1/results/volleyball/group/f1_recomputed/receipts/f1_replay.json) |

[当前架构图](assets/architecture.png)采用项目作者于 2026 年 12 月 3 日提供的版本，展示 AT-SR 姿态修复、人球全景图与四路特征，以及 MP-GCN 群体活动识别流程。官方弱监督 Volleyball、个体动作、NBA 和 Kinetics 的代码与配置随项目保留，各任务的 AT-SR 效果需要分别验证。

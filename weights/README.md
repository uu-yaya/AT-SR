# Volleyball 全监督含球识别权重

## MP-GCN

本机路径为 `weights/mpgcn/volleyball_epoch50.pth.tar`，也可通过 `--weights` 指向文件。模型来自项目已复现的历史含球 MP-GCN，识别入口在加载前核对以下身份。

| 项目 | 冻结值 |
|---|---|
| Epoch | 50 |
| 权重 SHA-256 | `0f0440aa8373b38d8a69b3f48ad45048cc6b1d70553bb300b85181199e21e74e` |
| 有效训练配置 SHA-256 | `4633277dfc5ffb25160268acb05ee3ec1fd00ee7f9efea52deba6d2c157fd1e3` |
| 官方 MP-GCN 提交 | `341740a1572fa608862799112d921d6e5979af5d` |
| 数据和图 | 官方 39 个训练视频、COCO-17、原始球轨迹、`coco_ball-12`、J/V/B/M |

历史文件位于 `pre-experiment/baselines/mpgcn_volleyball_hrnet_ball/weights/best.pth.tar`。权重从该文件核验后复制。迁往其他机器时需单独携带同一权重。其历史选模参考了官方测试集表现。R2 的 31 个标定视频和 8 个开发视频均属于这 39 个训练视频。

`config/volleyball/baseline.yaml` 使用 `coco_ball`，`12.yaml` 使用 `coco-12`。本权重对应 [mpgcn.yaml](../config/volleyball/mpgcn.yaml) 及[保存的实际训练配置](../atsr/resources/volleyball/effective_train_mps.yaml)。

## COMPOSER

COMPOSER 使用作者 Volleyball 原划分 Epoch 5 权重 `weights/composer/composer_volleyball.pth`，SHA-256 为 `1a452136dc5e83c03fe9fe33235b99122f456a7dab0e28d4596ae83dd961b7fa`。准备脚本从作者归档提取该文件。[COMPOSER 配置](../config/recognizers/composer_original.yaml)支持 `COMPOSER_WEIGHTS` 和 `COMPOSER_SOURCE`。MP-GCN 支持 `ATSR_WEIGHTS` 或单片段命令的 `--weights`。[MP-GCN 配置](../config/recognizers/mpgcn_epoch50.yaml)

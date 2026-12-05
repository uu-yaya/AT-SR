# COMPOSER 排球识别

本目录是作者网络的本机入口。执行 `uv run --locked python -m utils.prepare.composer.prepare_model` 取得固定提交的必要文件并逐个核验。网络定义位于 `models/composer/models/composer.py`。作者仓库在所用提交未提供独立许可证，项目发布获取脚本、配置和校验值。已有本机作者 README 保留原文。[作者版本](https://github.com/hongluzhou/composer/tree/02825e44dd15c83c72938ec3ca1e97c4e01ebc45)

[项目适配器](../../atsr/recognizers/composer.py)对齐人体、球与人物框，加载时处理设备和图文件路径。[识别配置](../../config/recognizers/composer_original.yaml)记录作者文件、训练统计、类别、权重与环境变量。[权重说明](../../weights/README.md)

重建作者格式的训练侧输入统计量可执行 `python -m utils.prepare.composer.build_training_stats --source models/composer --raw data/volleyball --output /tmp/composer-stats.json --seed 1`。输出记录训练片段清单指纹、数据版本数及种子。识别复现使用已登记的统计量。

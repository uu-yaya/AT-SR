# MP-GCN 排球识别

作者网络定义位于本机 `models/mpgcn/model/MPGCN/nets.py`。在项目根目录、首次执行 uv 安装前运行以下命令。脚本使用 Python 标准库和 Git，取得作者固定提交，并逐个核对 25 份 Python 源文件。已有相同提交的上游 Git 仓库可用 `--checkout /path/to/MP-GCN` 离线准备。

```bash
python3 -m utils.prepare.mpgcn.prepare_source
uv sync --locked
```

固定提交中未找到独立许可证。仓库提供[获取脚本](../../utils/prepare/mpgcn/prepare_source.py)、[逐文件原始与安装后 SHA-256](upstream.json)及项目自有的[输入适配器](dataset/atsr_feeders/volleyball.py)。脚本将作者命令注册为 `mpgcn`，在数据集工厂中接入姿态修复选项。冻结指纹中的历史前缀 `src/mpgcn/` 对应今天的本机目录。[作者仓库](https://github.com/mgiant/MP-GCN/tree/341740a1572fa608862799112d921d6e5979af5d) · [网络定义](https://github.com/mgiant/MP-GCN/blob/341740a1572fa608862799112d921d6e5979af5d/src/model/MPGCN/nets.py)

[识别适配器](../../atsr/recognizers/mpgcn.py)按模型要求构建人球四路输入。[识别配置](../../config/recognizers/mpgcn_epoch50.yaml)记录帧窗、类别和权重。[权重说明](../../weights/README.md)

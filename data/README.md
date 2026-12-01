# 数据准备与身份对应

正常预测只需要人体和球两份数值数组。开发示例见 [examples/volleyball](../examples/volleyball/)。正式识别保持时间、球员和 COCO-17 关节的原顺序。

| 输入 | 形状或文件 |
|---|---|
| 单片段人体与球 | `(20,12,17,2)`、`(20,2)`，最后一轴为 x、y |
| 掩码，可选 | 人体原始有效观测 `(20,12,17)`，占用球员槽 `(12,)`，布尔值 |
| 批量扰动生成 | 人体 `(N,20,12,17,2)` 和球 `(N,20,2)`，也接受官方 41 帧含第三通道的原始容器。截取零基帧 10 至 29 并取 x、y。 |
| 独立身份清单 | UTF-8 JSON 字符串数组或无 pickle 的 NumPy 字符串数组，每行对应一个 `视频号-片段号` |
| 评分标签 | UTF-8 CSV，至少含 `sample,label`，与封存身份逐行匹配，标签取 0 至 7。评分阶段单独传入。 |

官方读取流程使用 [Volleyball 数据准备配置](../config/volleyball_gendata.yaml) 中的 `data/raw/volleyball`，输出至 `data/volleyball`。可在根目录运行 `uv run --locked python main.py -c config/volleyball_gendata.yaml --generate_data`。弱监督、NBA、Kinetics 各有独立的数据准备配置及读取器。[官方数据仓库说明](https://github.com/mgiant/MP-GCN/tree/341740a1572fa608862799112d921d6e5979af5d)

正式 39/16 评测的 `--profile official` 核验官方 1,337 个样本的有序身份、原球、人体和全部 22 份扰动输入的登记指纹。历史开发重放采用开发视频和种子 27001。正式评测种子为 2026112902。扰动用于固定模型的鲁棒性评价。训练数据增强需单独定义训练协议。

本目录的大型容器仅在本机按需准备。工作目录中的推理输入、坐标、评分真值、预测与回执分区保存。历史 F1 的原运行与保存位置见[迁移验收](../results/volleyball/group/migration/迁移验收.md)。

"""NBA 原生 J/V/B/M 输入。接收已恢复的坐标和可见度，保留原始人物顺序及物体观测。"""
from functools import lru_cache

import numpy as np

from .nba_rmfm import HUMAN_SHAPE, STREAM_SHAPE, mask_residual_features
from ..graphs import Graph
from ..utils import graph_processing, multi_input


@lru_cache(maxsize=1)
def nba_graph():
    """与 config/nba/mpgcn.yaml 一致，无需访问数据文件或模型权重。"""
    return Graph("nba", graph="coco_ball_net-12", labeling="intra-inter",
                 part="person", inter_link="pairwise", hop=1, dilation=2)


def build_features(xy, visible, objects, remaining=None):
    """使用同一份 XYV 构建四路特征。remaining=None 返回屏蔽前的原生特征。"""
    nodes = np.empty((72, 12, 19, 3), dtype=np.float64)
    for array, expected in ((xy, (*HUMAN_SHAPE, 2)), (visible, HUMAN_SHAPE),
                            (objects, (72, 2, 3))):
        value = np.asarray(array)
        if (value.shape != expected or value.dtype.kind not in "fiu"
                or not np.isfinite(value).all()):
            raise ValueError(f"NBA 输入应为形状 {expected} 的有限实数数组")
    nodes[:, :, :17, :2] = xy
    nodes[:, :, :17, 2] = visible
    if np.any((nodes[:, :, :17, 2] < 0) | (nodes[:, :, :17, 2] > 1)):
        raise ValueError("关节可见度须在 [0,1] 内")
    nodes[:, :, 17:] = np.asarray(objects)[:, None]
    graph = nba_graph()
    data = graph_processing(nodes.transpose(3, 0, 2, 1), graph.graph, "default")
    streams = multi_input(data, graph.connect_joint, "JVBM", graph.center)
    if streams.shape != STREAM_SHAPE or not np.isfinite(streams).all():
        raise ValueError("NBA 原生四路特征形状或数值无效")
    if remaining is not None:
        mask_residual_features(streams, remaining, graph.center, graph.connect_joint)
    return streams

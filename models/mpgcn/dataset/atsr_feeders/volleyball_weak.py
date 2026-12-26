"""弱监督 Volleyball 的 WS-41 与 WS-20 输入。只使用人体二维坐标和原始球轨迹。"""

import numpy as np

from ..utils import graph_processing, multi_input
from .volleyball import volleyball_graph


def _window(array, tail):
    if array.shape[1:] != tail or array.shape[0] not in (20, 41):
        raise ValueError(f"弱监督排球需要 41 帧或 20 帧，单帧形状须为 {tail}")
    return array.shape[0]


def dependency_mask(remaining):
    """逐标量标记四路特征对剩余缺失点的依赖，保留 MP-GCN 最后一维。"""
    remaining = np.asarray(remaining)
    frames = _window(remaining, (12, 17))
    if remaining.dtype != np.bool_:
        raise ValueError("剩余缺失掩码须为布尔数组")

    graph = volleyball_graph()
    affected = np.zeros((4, 4, frames, 216, 1), dtype=bool)
    joint, velocity, bone, motion = affected[..., 0]
    # 球不属于人体缺失点。相对位置依赖本槽鼻部，骨向量和骨方向角依赖右腕。
    missing = joint[0].reshape(frames, 12, 18)
    missing[:, :, :17] = remaining
    joint[1] = joint[0]
    joint[2:] = joint[0] | joint[0][:, graph.center]
    bone[:] = joint[0] | joint[0][:, graph.connect_joint]
    # 官方 multi_input 的相邻帧与隔帧差分均只从前 T−2 帧出发。
    for step, channels in ((1, slice(0, 2)), (2, slice(2, 4))):
        end = slice(step, frames - 2 + step)
        velocity[channels, :-2] = joint[0, :-2] | joint[0, end]
        motion[channels, :-2] = bone[0, :-2] | bone[0, end]
    return affected


def apply_rmfm(streams, remaining):
    """按 OFMR 掩码原地屏蔽并返回特征，不从零坐标推断缺失。"""
    affected = dependency_mask(remaining)
    if (
        not isinstance(streams, np.ndarray)
        or streams.shape != affected.shape
        or streams.dtype.kind != "f"
        or not streams.flags.writeable
    ):
        raise ValueError("四路特征须为与掩码窗口一致的 (4,4,T,216,1) 可写浮点数组")
    np.copyto(streams, 0.0, where=affected)
    np.copyto(streams[2, 2:], np.pi / 2, where=affected[2, 2:])
    return streams


def build_features(human, ball, remaining=None):
    """按已选窗口构建 J/V/B/M。WS-20 由调用方先取原生分配结果的 [10:30]。"""
    human, ball = np.asarray(human), np.asarray(ball)
    frames = _window(human, (12, 17, 2))
    if ball.shape != (frames, 2):
        raise ValueError("球轨迹须与人体窗口对应，形状为 (T,2)")
    if any(
        a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (human, ball)
    ):
        raise ValueError("人体和球坐标须为有限实数")

    nodes = np.empty((frames, 12, 18, 2), dtype=np.float64)
    nodes[:, :, :17] = human
    nodes[:, :, 17] = ball[:, None]
    graph = volleyball_graph()
    data = graph_processing(nodes.transpose(3, 0, 2, 1), graph.graph, "default")
    streams = multi_input(data, graph.connect_joint, "JVBM", graph.center)
    if streams.shape != (4, 4, frames, 216, 1) or not np.isfinite(streams).all():
        raise ValueError("弱监督排球四路特征形状或数值无效")
    return streams if remaining is None else apply_rmfm(streams, remaining)

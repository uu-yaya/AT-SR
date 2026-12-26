"""NBA 原生 72 帧、12 人含球与篮网图的剩余缺失特征屏蔽。"""
import numpy as np


HUMAN_SHAPE = (72, 12, 17)
STREAM_SHAPE = (4, 6, 72, 228, 1)


def _check_remaining(remaining):
    mask = np.asarray(remaining)
    if mask.dtype != np.bool_ or mask.shape != HUMAN_SHAPE:
        raise ValueError("NBA 剩余缺失掩码须为 (72,12,17) 布尔数组")
    return mask


def dependency_mask(remaining, centers, parents):
    """逐标量标记 J/V/B/M 中读取了剩余缺失关节的 x、y 或 v 的分量。"""
    nodes = np.zeros((72, 12, 19), dtype=bool)
    nodes[:, :, :17] = _check_remaining(remaining)
    # 球与篮网本身没有人工缺失。相对位置和骨向量还需检查中心或父节点。
    joint = nodes.reshape(72, 228)
    for indices in (centers, parents):
        idx = np.asarray(indices)
        if (idx.shape != (228,) or idx.dtype.kind not in "iu"
                or np.any(idx < 0) or np.any(idx >= 228)):
            raise ValueError("NBA 图索引须对应 228 个有效节点")
    bone = joint | joint[:, parents]
    affected = np.zeros(STREAM_SHAPE, dtype=bool)
    j, v, b, m = affected[..., 0]
    j[:3] = joint
    j[3:] = joint | joint[:, centers]
    # 三个方向角共用包含可见度差的范数。骨段两端任一缺失则六个分量都受影响。
    b[:] = bone
    # 官方 multi_input 的两个时间步长都只从第 0 至 69 帧出发。
    for step, channels in ((1, slice(0, 3)), (2, slice(3, 6))):
        target = slice(step, step + 70)
        v[channels, :70] = joint[:70] | joint[target]
        m[channels, :70] = bone[:70] | bone[target]
    return affected


def mask_residual_features(streams, remaining, centers, parents):
    """原地屏蔽新构建的浮点特征。只认 OFMR 输出的掩码，保留有效零值和空槽。"""
    if streams.shape != STREAM_SHAPE or streams.dtype.kind != "f":
        raise ValueError("NBA 四路特征须为 (4,6,72,228,1) 浮点数组")
    mask = _check_remaining(remaining)
    if mask.any():
        affected = dependency_mask(mask, centers, parents)
        np.copyto(streams, 0., where=affected)
        np.copyto(streams[2, 3:], np.pi / 2, where=affected[2, 3:])
    return streams

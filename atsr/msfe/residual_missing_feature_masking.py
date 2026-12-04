"""Apply R0 to official J/V/B/M tensors for the 12-player Volleyball graph."""
import numpy as np


def mask_residual_features(streams, remaining, centers, parents):
    """Modify the freshly constructed feature tensor in-place. Ball observations are preserved."""
    mask = np.asarray(remaining)
    if mask.shape != (20, 12, 17) or mask.dtype != np.bool_:
        raise ValueError("剩余缺失掩码须为 (20,12,17) 布尔数组")
    if streams.shape != (4, 4, 20, 216, 1):
        raise ValueError("四路特征形状与 Volleyball 含球图不符")
    if not mask.any():
        return streams
    nodes = np.zeros((20, 12, 18), dtype=bool)
    nodes[:, :, :17] = mask
    missing = nodes.reshape(20, 216)
    bone_missing = missing | missing[:, parents]
    joint, velocity, bone, bone_velocity = streams[..., 0]
    np.copyto(joint[:2], 0., where=missing)
    np.copyto(joint[2:], 0., where=missing | missing[:, centers])
    np.copyto(bone[:2], 0., where=bone_missing)
    np.copyto(bone[2:], np.arccos(0.), where=bone_missing)
    for step, channels in ((1, slice(0, 2)), (2, slice(2, 4))):
        target = slice(step, 18 + step)
        np.copyto(velocity[channels, :18], 0., where=missing[:18] | missing[target])
        np.copyto(bone_velocity[channels, :18], 0., where=bone_missing[:18] | bone_missing[target])
    return streams

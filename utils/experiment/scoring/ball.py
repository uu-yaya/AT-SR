"""Volleyball 含球 MP-GCN 的评价排除项。此掩码只作用于特征偏差分母。"""

from importlib.resources import files
import json

import numpy as np


def ball_dependency_mask(missing_frames):
    """J/V/B/M 中实际引用缺球帧的分量。末两帧的差分占位无坐标依赖。"""
    graph = json.loads(files("atsr.resources.volleyball").joinpath("graph.json").read_bytes())
    nodes = np.zeros((20, 216), bool)
    for frame in missing_frames:
        if type(frame) is not int or frame not in range(20):
            raise ValueError("Invalid ball frame")
        nodes[frame, 17::18] = True
    bone = nodes | nodes[:, graph["connect_joint"]]
    result = np.zeros((4, 4, 20, 216, 1), bool)
    joint, motion, bones, bone_motion = result[..., 0]
    joint[:2] = nodes
    joint[2:] = nodes | nodes[:, graph["center"]]
    bones[:] = bone
    for step, channels in ((1, slice(2)), (2, slice(2, 4))):
        motion[channels, :18] = nodes[:18] | nodes[step : 18 + step]
        bone_motion[channels, :18] = bone[:18] | bone[step : 18 + step]
    return result

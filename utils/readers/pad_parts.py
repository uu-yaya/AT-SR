"""识别 COCO-17 的统计部位，独立于生成遮挡用的肢体分组。"""

from .anatomy import COCO


def parts(joints):
    if tuple(joints) != COCO:
        raise ValueError("Unexpected anatomical joint order")
    return dict(
        head=[0, 1, 2, 3, 4],
        shoulder_hip=[5, 6, 11, 12],
        elbow=[7, 8],
        knee=[13, 14],
        wrist_ankle=[9, 10, 15, 16],
    )

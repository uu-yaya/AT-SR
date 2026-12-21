"""Volleyball 原始直识别。仅按显式观测转零，人体已是目标窗口。"""

import numpy as np
from mpgcn.dataset.atsr_feeders.volleyball import build_features
from atsr.observations import observed_coordinates

SHAPE = (4, 4, 20, 216, 1)


def streams(
    *, anchor, frames, xy, observed, occupied, persons, joints, ball_frames, ball
):
    if not isinstance(anchor, (int, np.integer)) or isinstance(anchor, bool):
        raise ValueError("Expected annotation frame")
    for name, data, order in (
        ("frames", frames, np.arange(anchor - 10, anchor + 10)),
        ("ball_frames", ball_frames, np.arange(anchor - 20, anchor + 21)),
        ("persons", persons, np.arange(12)),
        ("joints", joints, np.arange(17)),
    ):
        if np.asarray(data).dtype.kind not in "iu" or not np.array_equal(data, order):
            raise ValueError(f"{name}: original order or window mismatch")
    for name, values, shape in (("xy", xy, (20, 12, 17, 2)), ("ball", ball, (41, 2))):
        if (
            values.shape != shape
            or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"{name}: invalid original coordinates")
    if (
        observed.shape != xy.shape[:-1]
        or observed.dtype != bool
        or occupied.shape != (12,)
        or occupied.dtype != bool
        or not np.array_equal(occupied, observed.any((0, 2)))
        or (observed & (xy == 0).all(-1)).any()
    ):
        raise ValueError("Invalid original observation or occupied slots")
    result = build_features(observed_coordinates(xy, observed), ball[10:30]).astype(
        np.float32
    )
    if result.shape != SHAPE or not np.isfinite(result).all():
        raise ValueError("Invalid MP-GCN input")
    return result

"""保留完整 PAD 的原始输出，从临时检测骨架复核峰值筛选前的分数。"""

from dataclasses import fields
from enum import IntEnum

import numpy as np

from atsr.pad import detect_window
from utils.io import need


class ScoreReason(IntEnum):
    VALID = 0
    EMPTY_SLOT = 1
    INCOMPLETE_WINDOW = 2
    NONFINITE_INPUT = 3
    INVALID_SCALE = 4
    NONFINITE_SCORE = 5


def trace(xy, *, observed=None, occupied=None):
    result = detect_window(xy, observed=observed, occupied=occupied, profile="PAD-G")
    data = {
        f.name: np.asarray(getattr(result, f.name))
        for f in fields(result)
        if f.name != "parameters"
    }
    temp = result.temporary
    frames = np.arange(1, len(temp) - 1)
    score = np.full((len(frames), *result.can.shape[1:]), np.nan)
    reference = np.full((*score.shape[:2], 2), np.nan)
    reason = np.full(score.shape, ScoreReason.EMPTY_SLOT, dtype=np.uint8)
    present = result.occupied
    if result.reject:
        reason[:, present] = (
            ScoreReason.NONFINITE_INPUT
            if result.reject == 3
            else ScoreReason.INCOMPLETE_WINDOW
        )
    else:
        usable = present & np.isfinite(result.scale) & (result.scale > 0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            d = temp[:-2] - 2 * temp[1:-1] + temp[2:]
            reference[:, present] = np.median(d, axis=2)[:, present]
            norms = np.linalg.norm(d - reference[:, :, None], axis=-1)
            np.divide(
                norms,
                2 * result.scale[None, :, None],
                out=score,
                where=usable[None, :, None],
            )
        reason[:, present] = ScoreReason.INVALID_SCALE
        reason[:, usable] = ScoreReason.NONFINITE_SCORE
        reason[np.isfinite(score)] = ScoreReason.VALID
    valid = reason == ScoreReason.VALID
    score[~valid] = np.nan
    # 中间帧资格取原观测，前后比较值取临时骨架（包括已填补中心）。
    domain = result.detection_domain[result.frames]
    left, centre, right = score[:-2], score[1:-1], score[2:]
    can = domain & valid[:-2] & valid[1:-1] & valid[2:]
    peak = can & (centre > left) & (centre >= right)
    for field, expected in (
        ("score", np.where(domain, centre, np.nan)),
        ("can", can),
        ("peak", peak),
        ("alarm", peak & (centre > result.parameters.threshold)),
    ):
        need(
            np.array_equal(data[field], expected, equal_nan=True),
            f"Frozen PAD output differs: {field}",
        )
    return dict(
        data,
        pre_score=score,
        score_frames=frames,
        score_valid=valid,
        score_reason=reason,
        reference_vector=reference,
    )

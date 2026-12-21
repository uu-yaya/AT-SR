"""Volleyball 单窗解码。P0 的逐件摘要检查通过后才接收字节快照。"""

import pickle
from io import BytesIO
import numpy as np
from utils.io import need, observed
from .volleyball_audit import raw_rows


def decode(anchor, human, ball):
    frames = list(range(anchor - 10, anchor + 10))
    try:
        pose = pickle.loads(human, encoding="latin1")
    except (
        pickle.UnpicklingError,
        EOFError,
        AttributeError,
        ImportError,
        OverflowError,
    ) as exc:
        raise ValueError("human: unreadable registered snapshot") from exc
    errors: dict = {}
    joints = raw_rows(pose, frames, {}, {"errors": errors})
    if errors:
        name = next(iter(errors))
        first = errors[name][0]
        if name == "frames":
            raise ValueError("human: frame keys differ from the registered 20 frames")
        raise ValueError(
            f"human {name}: first difference at frame {first.get('frame')}, slot {first.get('slot')}, joint {first.get('joint')}"
        )
    need(
        joints is not None and joints.shape == (20, 12, 17, 3),
        "human: incomplete original slots",
    )
    xy = joints[..., :2].astype(np.float64)
    mask = observed(xy)
    lines = ball.splitlines()
    need(len(lines) == 41, f"ball: expected 41 frames, got {len(lines)}")
    track = np.empty((41, 2), dtype=np.int64)
    for i, line in enumerate(lines):
        try:
            x, y = map(int, line.split())
            track[i] = x, y
        except (ValueError, OverflowError):
            raise ValueError(f"ball: invalid frame {anchor - 20 + i}") from None
    return dict(
        anchor=anchor,
        frames=np.array(frames),
        xy=xy,
        observed=mask,
        occupied=mask.any((0, 2)),
        persons=np.arange(12),
        joints=np.arange(17),
        ball_frames=np.arange(anchor - 20, anchor + 21),
        ball=track,
    )


def clean_ref(anchor, human, ball):
    """独立按原始帧键和球的相对帧映射取值，只使用同一次已验摘要的快照。"""
    pose = pickle.loads(human, encoding="latin1")
    frames = np.array(sorted(pose))
    xy = np.stack([np.asarray(pose[t], dtype=np.float64)[..., :2] for t in frames])
    mask = (xy[..., 0] != 0) | (xy[..., 1] != 0)
    points = np.loadtxt(BytesIO(ball), dtype=np.int64, ndmin=2)
    return dict(
        anchor=anchor,
        xy=xy,
        observed=mask,
        occupied=np.any(mask, axis=(0, 2)),
        frames=frames,
        persons=np.arange(xy.shape[1]),
        joints=np.arange(xy.shape[2]),
        ball_frames=np.arange(len(points)) - len(points) // 2 + anchor,
        ball=points,
    )

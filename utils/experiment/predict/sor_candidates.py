"""从已验封的完整 PAD 单窗轨迹构建时序候选。仅实验 2.1 在此直接写回。"""

from dataclasses import dataclass

import numpy as np

from atsr.pipeline import _config
from atsr.point_indices import idxs
from atsr.sor.independent_temporal_reference_construction import (
    OffsetContext,
    apply_offsets,
    offset_candidates,
)
from atsr.sor.reference_features import full_states, trace_neighbors
from utils.io import need


@dataclass(frozen=True)
class DirectOffsets:
    """rows 的索引为（0，帧，原槽位，关节）。各掩码保留完整窗口。"""

    rows: dict
    after_offsets: np.ndarray
    observed: np.ndarray
    occupied: np.ndarray
    accepted: np.ndarray
    changed: np.ndarray


def _alarms(pad, threshold):
    raw, obs = pad["raw"], pad["observed"]
    need(
        raw.ndim == 4
        and raw.shape[0] == 20
        and raw.shape[2:] == (17, 2)
        and 1 <= raw.shape[1] <= 32768
        and raw.dtype.kind in "fiu",
        "Expected a single 20-frame COCO17 window",
    )
    shape = raw.shape[:-1]
    centres = (16, *shape[1:])
    need(
        np.array_equal(pad["frames"], np.arange(2, 18))
        and pad["frames"].dtype.kind in "iu"
        and pad["temporary"].shape == raw.shape
        and pad["scale"].shape == (shape[1],)
        and pad["score"].shape == centres
        and pad["left_frame"].shape == pad["right_frame"].shape == shape,
        "PAD frame or coordinate layout mismatch",
    )
    for name, size in (
        ("occupied", (shape[1],)),
        ("observed", shape),
        ("explicit_missing", shape),
        ("filled", shape),
        ("can", centres),
        ("peak", centres),
        ("alarm", centres),
    ):
        need(pad[name].shape == size and pad[name].dtype == bool, f"Invalid PAD {name}")
    finite = np.isfinite(raw).all(axis=-1)
    present = pad["occupied"][None, :, None]
    need(
        not np.any(obs & (~present | ~finite | ~np.any(raw != 0, axis=-1)))
        and np.array_equal(pad["explicit_missing"], present & finite & ~obs)
        and not np.any(pad["filled"] & ~pad["explicit_missing"]),
        "Inconsistent PAD observations",
    )
    peak, can, score = pad["peak"], pad["can"], pad["score"]
    need(
        not np.any(can & (~obs[2:18] | ~np.isfinite(score)))
        and not np.any(peak & ~can)
        and np.array_equal(pad["alarm"], peak & (score > threshold))
        and (not pad["reject"] or not can.any()),
        "Inconsistent PAD-G alarms",
    )
    alarm = np.zeros_like(obs)
    alarm[pad["frames"]] = pad["alarm"]
    return alarm


def _context(pad):
    """只构造冻结 ITRC 所需的邻帧记录，跳过旧助手附带的运动和骨段评价。"""
    threshold = _config()["detector"]["threshold"]
    alarm = _alarms(pad, threshold)
    t, p, j = np.nonzero(alarm)
    temp = pad["temporary"]
    usable = pad["observed"] | pad["filled"]
    both = usable[t - 1, p, j] & usable[t + 1, p, j]
    with np.errstate(over="ignore", invalid="ignore"):
        xy = (temp[t - 1, p, j] + temp[t + 1, p, j]) / 2
    available = both & np.isfinite(xy).all(axis=1)
    xy[~available] = np.nan
    raw = np.asarray(pad["raw"], dtype=np.float64)
    score = pad["score"][t - 2, p, j]
    refs = trace_neighbors(pad, t, p, j, full_states(pad, alarm), available)
    # 冻结 O0 的失败码 2 为相邻帧不可用，4 为计算结果非有限。
    refs.update(
        idx=idxs(0, t, p, j),
        observed_xy=raw[t, p, j],
        candidate_xy=xy,
        available=available,
        reason=np.where(~both, 2, np.where(available, 0, 4)),
        L_obs=pad["scale"][p],
        score=score,
        ratio=score / threshold,
        threshold=np.full(len(t), threshold),
        selection_threshold=np.full(len(t), threshold),
        is_g=np.ones(len(t), bool),
        is_high_only=np.zeros(len(t), bool),
    )
    return OffsetContext(raw=raw, o0=refs)


def _rows(context, method):
    cfg = _config()["offset"]
    need(method in ("O0", "O2", "O-FB"), "Unknown P3 candidate method")
    result = offset_candidates(
        context,
        method,
        max_span=None if method == "O0" else cfg["max_span"],
        base=cfg["independent_reference"] if method == "O-FB" else None,
    )
    # 旧接口将候选可用记为写回，按坐标不等记为修改。实际决定由各实验另行保存。
    del result["write"], result["changed"]
    return result


def candidate_rows(pad, method="O-FB"):
    """只生成候选，不写回。含失败行、尝试的独立参考帧和实际使用的参考帧。"""
    return _rows(_context(pad), method)


def direct_offsets(pad):
    """在同一份原始观测上固定三组候选，再分别将全部有效候选写回副本。"""
    context = _context(pad)
    choices = {name: _rows(context, name) for name in ("O0", "O2", "O-FB")}
    return {name: write_direct(pad, rows) for name, rows in choices.items()}


def write_direct(pad, rows):
    """一个完整候选集，只向当前方案的副本写回。"""
    observed, occupied = pad["observed"].copy(), pad["occupied"].copy()
    observed.setflags(write=False)
    occupied.setflags(write=False)
    valid = rows["available"]
    accepted = np.zeros_like(observed)
    accepted[tuple(rows["idx"][valid, 1:].T)] = True
    xoff = apply_offsets(pad["raw"], rows)
    changed = np.zeros_like(observed)
    changed[accepted] = (
        np.linalg.norm(xoff[accepted] - pad["raw"][accepted], axis=-1) > 1e-6
    )
    return DirectOffsets(rows, xoff, observed, occupied, accepted, changed)

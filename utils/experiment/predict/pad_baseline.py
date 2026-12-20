"""表 33 的 PAD w/o MCTI。所有上下文只由当前输入观测构建。"""

from enum import IntEnum

import numpy as np

from atsr.pad.missing_state_parser import PADState, get_parameters, parse_observations
from atsr.pad.temporal_offset_detector import _body_scale


class BaselineReason(IntEnum):
    VALID = 0
    EMPTY_SLOT = 1
    NONFINITE_INPUT = 3
    INVALID_SCALE = 4
    NONFINITE_SCORE = 5
    NO_REFERENCE = 6
    INCOMPLETE_TRIPLET = 7


def reference(d, triplet):
    # 每个分量独立排序。缺失项排在最后，偶数个有效关节取中间两项平均。
    count = triplet.sum(axis=2)
    ordered = np.sort(np.where(triplet[..., None], d, np.inf), axis=2)
    n = np.maximum(count, 1)
    lo = np.take_along_axis(ordered, ((n - 1) // 2)[..., None, None], axis=2)[:, :, 0]
    hi = np.take_along_axis(ordered, (n // 2)[..., None, None], axis=2)[:, :, 0]
    vector = np.where((n % 2 == 0)[..., None], (lo + hi) * 0.5, lo)
    available = (count > 0) & np.isfinite(vector).all(axis=-1)
    vector[~available] = np.nan
    return vector, count, available


def baseline(xy, *, observed=None, occupied=None):
    pars = get_parameters("PAD-G")
    raw, values, finite, valid, present, missing = parse_observations(
        xy, observed, occupied, pars
    )
    first, last = pars.centres
    frames = np.arange(first, last + 1)
    scope = (np.arange(len(raw)) >= first) & (np.arange(len(raw)) <= last)
    domain = valid & scope[:, None, None]
    five = np.stack([valid[frames + i] for i in range(-2, 3)], axis=-1)
    triplet = valid[:-2] & valid[1:-1] & valid[2:]
    reject = 0 if finite.all() else 3
    # 复用同一距离定义，仅以原观测有效的双肩、双髋入选。无临时坐标。
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scale, scale_frames = _body_scale(np.where(valid[..., None], values, 0.0))
        usable = np.isfinite(scale) & (scale > 0)
        d = values[:-2] - 2 * values[1:-1] + values[2:]
        vector, count, ref_valid = reference(d, triplet)
        pre = np.linalg.norm(d - vector[:, :, None], axis=-1) / (
            2 * scale[None, :, None]
        )
    reason = np.full(pre.shape, BaselineReason.NONFINITE_SCORE, np.uint8)
    reason[np.isfinite(pre)] = BaselineReason.VALID
    reason[:, ~usable] = BaselineReason.INVALID_SCALE
    reason[~triplet] = BaselineReason.INCOMPLETE_TRIPLET
    reason[~ref_valid] = BaselineReason.NO_REFERENCE
    if reject:
        reason[:] = BaselineReason.NONFINITE_INPUT
        vector[:] = np.nan
        ref_valid[:] = False
    reason[:, ~present] = BaselineReason.EMPTY_SLOT
    available = reason == BaselineReason.VALID
    pre[~available] = np.nan
    centre = domain[frames]
    # 保存全部失效原因。主因依次为整窗、五帧、参考、尺度、中心及邻帧分数。
    flags = np.zeros_like(centre, np.uint8)
    primary = np.zeros_like(flags)
    for bit, failed in (
        (1, ~(available[:-2] & available[2:])),
        (0, ~available[1:-1]),
        (3, ~usable[None, :, None]),
        (4, ~(ref_valid[:-2] & ref_valid[1:-1] & ref_valid[2:])[:, :, None]),
        (2, ~five.all(axis=-1)),
        (5, bool(reject)),
    ):
        mask = centre & failed
        flags[mask] |= 1 << bit
        primary[mask] = bit + 1
    can = centre & (flags == 0)
    score = np.where(centre, pre[1:-1], np.nan)
    peak = can & (score > pre[:-2]) & (score >= pre[2:])
    alarm = peak & (score > pars.threshold)
    state = np.full(valid.shape, PADState.EMPTY_SLOT, dtype=np.uint8)
    state[valid] = PADState.OBSERVED_OUTSIDE_SCOPE
    state[missing] = PADState.EXPLICIT_MISSING
    state[~finite] = PADState.NONFINITE
    state[domain] = PADState.OBSERVED_UNDECIDABLE
    centre_state = state[first : last + 1]
    centre_state[can] = PADState.OBSERVED_NO_ALARM
    centre_state[alarm] = PADState.OBSERVED_ALARM
    return dict(
        raw=raw,
        observed=valid,
        occupied=present,
        nonfinite=~finite,
        explicit_missing=missing,
        state=state,
        frames=frames,
        frame_in_scope=scope,
        detection_domain=domain,
        reject=np.asarray(reject),
        scale=scale,
        scale_valid_frames=scale_frames,
        five_frame_observed=five,
        reference_vector=vector,
        reference_count=count,
        reference_valid=ref_valid,
        score_frames=np.arange(first - 1, last + 2),
        score_valid=available,
        score_reason=reason,
        pre_score=pre,
        reason=flags,
        primary_reason=primary,
        can=can,
        score=score,
        peak=peak,
        alarm=alarm,
    )

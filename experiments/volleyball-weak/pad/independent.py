"""WS-41 原始 PAD 逐点复核。仅依赖 NumPy，不读取标签或检测阈值。"""

import numpy as np


def _interpolate(xy, observed, finite):
    # 每个槽位、关节占连续 41 个索引。对有效索引做二分，禁止越过轨迹边界。
    coords = xy.transpose(1, 2, 0, 3).reshape(-1, 2)
    mask = observed.transpose(1, 2, 0).reshape(-1)
    source = np.flatnonzero(mask)
    out = np.where(mask[:, None], coords, 0.0)
    gaps = np.flatnonzero((finite & ~observed).transpose(1, 2, 0))
    if source.size and gaps.size:
        pos = np.searchsorted(source, gaps)
        left = source[np.maximum(pos - 1, 0)]
        right = source[np.minimum(pos, source.size - 1)]
        a = (left < gaps) & (left // 41 == gaps // 41)
        b = (right > gaps) & (right // 41 == gaps // 41)
        out[gaps[a & ~b]] = coords[left[a & ~b]]
        out[gaps[b & ~a]] = coords[right[b & ~a]]
        both = a & b
        lo, hi, t = left[both], right[both], gaps[both]
        # 先算斜率，再乘距左端的帧数，与冻结的浮点运算次序一致。
        slope = (coords[hi] - coords[lo]) / (hi - lo)[:, None]
        out[t] = coords[lo] + slope * (t - lo)[:, None]
    return out.reshape(12, 17, 41, 2).transpose(2, 0, 1, 3)


def _length(delta):
    return np.sqrt(delta[..., 0] ** 2 + delta[..., 1] ** 2)


def _scales(temp):
    shoulders = (temp[:, :, 5] + temp[:, :, 6]) * 0.5
    hips = (temp[:, :, 11] + temp[:, :, 12]) * 0.5
    length = _length(shoulders - hips)
    anchors = temp[:, :, [5, 6, 11, 12]]
    valid = np.isfinite(anchors).all(axis=(2, 3)) & (anchors != 0).any(axis=3).all(
        axis=2
    )
    usable = valid & np.isfinite(length) & (length > 0)
    ordered = np.sort(np.where(usable, length, np.nan), axis=0)
    n = usable.sum(axis=0)
    slot = np.flatnonzero(n)
    scale = np.full(12, np.nan)
    low, high = (n[slot] - 1) // 2, n[slot] // 2
    scale[slot] = (ordered[low, slot] + ordered[high, slot]) * 0.5
    return scale


def _verify(z, field, expected):
    if field not in z:
        raise ValueError(f"Missing PAD field: {field}")
    actual, expected = np.asarray(z[field]), np.asarray(expected)
    if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
        raise ValueError(f"Invalid PAD shape or type: {field}")
    if not np.array_equal(actual, expected, equal_nan=True):
        different = (actual != expected) & ~(np.isnan(actual) & np.isnan(expected))
        where = tuple(np.argwhere(different)[0])
        raise ValueError(
            f"PAD {field}{where}: expected {expected[where]}, got {actual[where]}"
        )


def check_native(xy, z):
    """从原始坐标独立重算，任一字段的数值、形状或 NaN 位置不符即报错。"""
    xy = np.asarray(xy)
    if xy.shape != (41, 12, 17, 2) or xy.dtype != np.float64:
        raise ValueError("Expected float64 WS-41 coordinates (41, 12, 17, 2)")
    finite = np.isfinite(xy).all(axis=3)
    observed = finite & ((xy[..., 0] != 0) | (xy[..., 1] != 0))
    occupied = observed.any(axis=(0, 2))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        temporary = _interpolate(xy, observed, finite)
        scale = _scales(temporary)
        incomplete = ~np.isfinite(temporary).all(axis=3) | (temporary == 0).all(axis=3)
        reject = 3 if not finite.all() else int(incomplete[:, occupied].any())
        pre_score = np.full((39, 12, 17), np.nan)
        if not reject:
            slots = np.flatnonzero(occupied & np.isfinite(scale) & (scale > 0))
            seq = temporary[:, slots]
            diff = (seq[:-2] - 2.0 * seq[1:-1]) + seq[2:]
            # 17 个关节在两个方向上分别取第 9 个顺序统计量。
            ref = np.partition(diff, 8, axis=2)[:, :, 8:9]
            pre_score[:, slots] = _length(diff - ref) / (2.0 * scale[slots, None])
    can = observed[2:-2] & np.lib.stride_tricks.sliding_window_view(
        np.isfinite(pre_score), 3, axis=0
    ).all(axis=-1)
    middle = pre_score[1:-1]
    peak = can & (middle > pre_score[:-2]) & (middle >= pre_score[2:])
    for field, expected in (
        ("observed", observed),
        ("occupied", occupied),
        ("temporary", temporary),
        ("scale", scale),
        ("reject", reject),
        ("pre_score", pre_score),
        ("can", can),
        ("peak", peak),
    ):
        _verify(z, field, expected)

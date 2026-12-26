"""WS-41 恢复审计。独立扫描原输入，用同一组帧号分别核对原端点和校正端点。"""

import numpy as np


def _nearest(observed, order):
    # 仅沿时间扫描，批内各片段、槽位和关节互相独立。6 帧上限只用于 SOR。
    last = np.full(observed[:, 0].shape, -1, dtype=np.int8)
    out = np.empty(observed.shape, dtype=np.int8)
    for frame in order:
        current = observed[:, frame]
        out[:, frame] = np.where(current, -1, last)
        last[current] = frame
    return out


def check(raw, corrected, accepted, result):
    """核对端点、状态及两种填补坐标，返回两路最大绝对坐标差（像素）。"""
    raw, corrected, accepted = map(np.asarray, (raw, corrected, accepted))
    if (
        raw.ndim != 5
        or raw.shape[1:] != (41, 12, 17, 2)
        or not len(raw)
        or corrected.shape != raw.shape
        or accepted.shape != raw.shape[:-1]
        or raw.dtype != np.float64
        or corrected.dtype != np.float64
        or accepted.dtype != np.bool_
        or not np.isfinite(raw).all()
        or not np.isfinite(corrected).all()
    ):
        raise ValueError("WS-41 输入形状、类型或坐标无效")
    observed = (raw[..., 0] != 0) | (raw[..., 1] != 0)
    if (accepted & ~observed).any() or ((raw != corrected).any(-1) & ~accepted).any():
        raise ValueError("偏移写回越过输入观测或接受掩码")

    # 即使校正坐标成为 (0, 0)，端点资格仍由原输入决定。
    left = _nearest(observed, range(41))
    right = _nearest(observed, range(40, -1, -1))
    seen_track = observed.any(axis=1, keepdims=True)
    occupied = seen_track.any(axis=3, keepdims=True)
    missing = occupied & ~observed
    written = (left >= 0) | (right >= 0)
    states = {
        "left": left,
        "right": right,
        "explicit_missing": missing,
        "written": written,
        "remaining": missing & ~seen_track,
        "post_valid": np.broadcast_to(seen_track, observed.shape),
    }
    for name, expected in states.items():
        actual = np.asarray(result[name])
        if actual.dtype.kind != expected.dtype.kind or not np.array_equal(
            actual, expected
        ):
            raise ValueError(f"WS-41 逐点核对失败：{name}")

    # 先取距离最近的两端。缺少一端时令两端指向同一帧，直接复制唯一观测。
    b, t, p, j = np.nonzero(written)
    lo, hi = left[b, t, p, j], right[b, t, p, j]
    start = np.where(lo >= 0, lo, hi)
    end = np.where(hi >= 0, hi, lo)
    both = end > start
    width = (end[both] - start[both])[:, None]
    w_left = (end[both] - t[both])[:, None] / width
    w_right = (t[both] - start[both])[:, None] / width
    max_error = 0.0
    for name, source in (("input_fill", raw), ("coordinates", corrected)):
        actual = np.asarray(result[name])
        if actual.shape != source.shape or actual.dtype != source.dtype:
            raise ValueError(f"WS-41 坐标形状或类型不一致：{name}")
        filled = source[b, start, p, j]
        filled[both] = (
            w_left * filled[both]
            + w_right * source[b[both], end[both], p[both], j[both]]
        )
        delta = np.abs(actual - source)
        delta[b, t, p, j] = np.abs(actual[b, t, p, j] - filled)
        err = float(delta.max())
        if not np.isfinite(err) or err > 1e-9:
            raise ValueError(f"WS-41 {name} 最大绝对坐标差为 {err} 像素")
        max_error = max(max_error, err)
    return max_error
